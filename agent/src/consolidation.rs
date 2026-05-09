//! Tier 3 idle consolidation: distill the recent trace into curated memories.
//!
//! Tier 1 (`pump::consolidate_recent_thread`) refines hippocampus episodes —
//! summaries, tags, entities, relations. Tier 2 (`pump::run_idle_reflection`)
//! produces training labels. Neither tier writes anything Naomi can read back
//! through `read_file` / `list_files`, which means the explicit
//! "knowledge engine" surface — `~/naomi/memories/*.md` — never grows on its
//! own. This module closes that loop.
//!
//! # Shape
//!
//! Pure-planner consolidation (one big call over the whole trace) doesn't fit
//! the 16K planner context, and pure-heuristic produces dumb summaries. So:
//! a heuristic walks the trace and selects "interesting windows", then for
//! each window the planner is asked, with a dedicated system prompt and the
//! existing memory-writing tools (`write_file`, `edit_file`, `link`,
//! `unlink`, `delete_file`), to produce 0–3 memory edits.
//!
//! Heuristic for "interesting window" in v1:
//!   1. Group contiguous wake cycles by `thread_id` (a single conversation
//!      or task arc).
//!   2. Drop a window unless at least one cycle inside it has a non-trivial
//!      amygdala signal (|valence| or arousal above a small floor) — i.e.
//!      something happened.
//!   3. Drop a window whose newest event is older than the
//!      "last_consolidation" stamp on disk — we already covered it.
//!
//! These are the same "handcrafted heuristics are training targets" the
//! `feedback_naomi_heuristics_are_training_targets` note flags: long-term
//! window selection should ride on amygdala Δ and planner judgment, not a
//! hand-coded floor. For tonight, the floor is the v1 substrate.
//!
//! # Constraints honored
//!
//! - Each window's prompt is capped at ~3K characters of trace content
//!   (`MAX_WINDOW_RENDER_CHARS`) so the call fits inside a 16K context with
//!   the system prompt + tool defs + reply budget.
//! - Each tool call the planner emits is dispatched **synchronously** through
//!   the existing `ctx.tools` registry — same path the wake cycle uses, so
//!   the cap-std-protected `MemoryIndexer` validates the writes and the
//!   `CorpusEmbedder` re-embeds. We don't reach into `Corpus` directly.
//! - The "last consolidation timestamp" is persisted as RFC3339 in
//!   `data_dir/state/last_consolidation.txt`. Best-effort: a stamp-write
//!   failure logs and continues; worst case is we re-cover the same window
//!   on the next idle pass, which is idempotent at the planner level
//!   (overwriting a memory with the same content is a no-op for the index).

use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde_json::Value;
use tracing::{info, warn};

use naomi_inference::{
    AmygdalaTrunk, ChatCompletionRequest, ChatMessage, Embedder, Planner, SamplingConfig,
};
use naomi_trace::{Event, Payload, ThreadId};

use crate::config::OrchestratorError;
use crate::hippocampus::Hippocampus;
use crate::pump::PumpCtx;
use crate::sleep::replay;

/// Cap on the rendered trace content per window. Holds the prompt comfortably
/// inside a 16K-context planner with room left for the system prompt, tool
/// defs, and a normal reply.
const MAX_WINDOW_RENDER_CHARS: usize = 3000;

/// Minimum |valence| or arousal in any cycle for a window to be considered
/// "interesting". The amygdala stub returns flat zeros, so test traces with
/// no real signal naturally fall below this and produce no consolidation
/// calls.
const SALIENCE_FLOOR: f32 = 0.15;

/// Maximum windows to consolidate per pass. Bounds the planner cost on a
/// long backlog so a single idle window doesn't burn ten minutes of
/// inference. Older windows are dropped first; the next idle pass picks
/// them up if their stamp still hasn't moved (rare — the moment a window
/// completes and ages out, normally only the newest few matter).
const MAX_WINDOWS_PER_PASS: usize = 3;

/// Default consolidation system prompt. Naomi is alone with her own past
/// here — no user, no in-flight task. Loaded via the standard prompt store
/// so it can be self-edited via `edit_file` against
/// `prompts/system_consolidation.txt`.
const DEFAULT_CONSOLIDATION_SYSTEM: &str = "\
You are reviewing your own recent activity, alone. There is no user listening; \
nothing you say in this turn becomes a chat reply. Your job is to decide \
which 0-3 memories under `memories/` to write, edit, link, or forget so that \
this slice of recent activity is captured in your knowledge graph.\n\n\
Use the tools available — `write_file`, `edit_file`, `link`, `unlink`, \
`delete_file` — exactly as you would during a wake cycle. Each call must \
include a `reason`. If nothing in this window is worth a memory edit, emit \
zero tool calls and a short `<think>` note explaining why.\n\n\
Do not invent facts that were not present in the window. Do not write \
memories about your own consolidation process. Memories are your long-term \
substrate — write them as you'd want to read them weeks later.";

/// One contiguous slice of the trace, grouped by `thread_id`, that the
/// heuristic picked out as worth consolidating.
#[derive(Debug, Clone)]
struct Window {
    thread_id: Option<ThreadId>,
    /// Cycles in arrival order. Non-empty.
    cycles: Vec<replay::Episode>,
    /// Wall-clock of the newest event in the window. Used to advance the
    /// last-consolidation stamp.
    newest_at: DateTime<Utc>,
    /// Peak per-cycle salience inside the window. Used to rank windows when
    /// we have to drop some to honor `MAX_WINDOWS_PER_PASS`.
    peak_salience: f32,
}

/// Walk events newer than `since`, group by `thread_id`, drop windows that
/// don't clear `SALIENCE_FLOOR`, return at most `MAX_WINDOWS_PER_PASS`
/// ordered newest-first. Pure function — exposed for tests.
fn select_windows(events: Vec<Event>, since: Option<DateTime<Utc>>) -> Vec<Window> {
    let filtered: Vec<Event> = if let Some(cutoff) = since {
        events.into_iter().filter(|e| e.timestamp_wall > cutoff).collect()
    } else {
        events
    };

    let episodes = replay::build_episodes(filtered);
    if episodes.is_empty() {
        return Vec::new();
    }

    // Group contiguous-by-arrival episodes that share a thread_id. A
    // thread_id transition closes the current window and starts a new
    // one. `None` thread_ids cluster together.
    let mut windows: Vec<Window> = Vec::new();
    let mut current: Option<Window> = None;
    for ep in episodes {
        let thread = thread_id_of_episode(&ep);
        let started_at = ep.started_at;
        let salience = peak_salience_in_cycle(&ep);
        match current.as_mut() {
            Some(w) if w.thread_id == thread => {
                w.cycles.push(ep);
                if started_at > w.newest_at {
                    w.newest_at = started_at;
                }
                if salience > w.peak_salience {
                    w.peak_salience = salience;
                }
            }
            _ => {
                if let Some(w) = current.take() {
                    windows.push(w);
                }
                current = Some(Window {
                    thread_id: thread,
                    newest_at: started_at,
                    peak_salience: salience,
                    cycles: vec![ep],
                });
            }
        }
    }
    if let Some(w) = current.take() {
        windows.push(w);
    }

    // Drop low-salience windows.
    windows.retain(|w| w.peak_salience >= SALIENCE_FLOOR);

    // Newest-first; cap to `MAX_WINDOWS_PER_PASS`.
    windows.sort_by(|a, b| b.newest_at.cmp(&a.newest_at));
    windows.truncate(MAX_WINDOWS_PER_PASS);
    windows
}

fn thread_id_of_episode(ep: &replay::Episode) -> Option<ThreadId> {
    ep.events.iter().find_map(|e| e.thread_id)
}

fn peak_salience_in_cycle(ep: &replay::Episode) -> f32 {
    let mut peak = 0.0_f32;
    for ev in &ep.events {
        if let Payload::AmygdalaReadout(readout) = &ev.payload {
            let s = readout.signal.valence.abs().max(readout.signal.arousal);
            if s > peak {
                peak = s;
            }
        }
    }
    peak
}

/// Render the window into a compact text block the planner can read.
/// Truncated head-first if it would exceed `MAX_WINDOW_RENDER_CHARS` —
/// the freshest cycle is the most important one to preserve.
fn render_window(window: &Window) -> String {
    let mut s = String::new();
    s.push_str("# Recent activity window\n\n");
    s.push_str(&format!("cycles: {}\n", window.cycles.len()));
    if let Some(tid) = window.thread_id {
        s.push_str(&format!("thread_id: {}\n", tid));
    }
    s.push_str(&format!(
        "peak_salience: {:.2}  newest_at: {}\n\n",
        window.peak_salience,
        window.newest_at.to_rfc3339()
    ));

    // Render cycles oldest-first; truncate head-first below.
    let mut parts: Vec<String> = Vec::with_capacity(window.cycles.len());
    for (i, ep) in window.cycles.iter().enumerate() {
        parts.push(render_cycle(i, ep));
    }
    let body = parts.join("\n---\n\n");
    let body = head_truncate(&body, MAX_WINDOW_RENDER_CHARS.saturating_sub(s.len()));
    s.push_str(&body);
    s
}

/// One cycle's text rendering: stimulus-style summary line, then any
/// memorable side-effects (planner reasoning excerpt, tool names + first
/// part of args, episode summary if any).
fn render_cycle(index: usize, ep: &replay::Episode) -> String {
    let mut s = String::new();
    s.push_str(&format!("## Cycle {} ({})\n", index, ep.started_at.to_rfc3339()));
    if let Some(summary) = &ep.summary {
        if !summary.trim().is_empty() {
            s.push_str(&format!("episode: {}\n", clip(summary, 240)));
        }
    }
    for ev in &ep.events {
        match &ev.payload {
            Payload::Observation(obs) => {
                s.push_str(&format!(
                    "obs[{}]: {}\n",
                    obs.channel,
                    clip(&obs.raw.to_string(), 240)
                ));
            }
            Payload::PlannerProposal(p) => {
                let reasoning = strip_think_inline(&p.reasoning_text);
                if !reasoning.is_empty() {
                    s.push_str(&format!("planner: {}\n", clip(&reasoning, 240)));
                }
            }
            Payload::ExecutorCall(c) => {
                s.push_str(&format!(
                    "tool: {} {}\n",
                    c.tool,
                    clip(&c.args.to_string(), 200)
                ));
            }
            Payload::EpisodeWrite(ew) => {
                s.push_str(&format!("ep_summary: {}\n", clip(&ew.summary_text, 240)));
            }
            _ => {}
        }
    }
    s
}

/// Drop everything from the start until total length fits `cap`. Keeps the
/// freshest content (the back of the string) intact, prefixes a marker so
/// the planner knows truncation happened.
fn head_truncate(s: &str, cap: usize) -> String {
    if s.len() <= cap {
        return s.to_string();
    }
    let drop = s.len() - cap + 32; // leave room for marker
    let mut start = drop;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    let mut out = String::with_capacity(cap);
    out.push_str("[older content truncated]\n");
    out.push_str(&s[start..]);
    out
}

fn clip(s: &str, n: usize) -> String {
    let trimmed: String = s.chars().take(n).collect();
    if trimmed.chars().count() < s.chars().count() {
        format!("{trimmed}…")
    } else {
        trimmed
    }
}

/// Strip `<think>...</think>` blocks from a planner reasoning string so we
/// don't replay stale chain-of-thought in the consolidation prompt.
/// Mirrors `cycle::strip_think_blocks` minus the line-collapsing — we
/// already pass the result through `clip` afterwards.
fn strip_think_inline(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    while cursor < text.len() {
        let next_open = text[cursor..].find("<think>").map(|i| cursor + i);
        let next_close = text[cursor..].find("</think>").map(|i| cursor + i);
        match (next_open, next_close) {
            (Some(open), Some(close)) if close < open => {
                cursor = close + "</think>".len();
            }
            (Some(open), Some(close)) => {
                out.push_str(&text[cursor..open]);
                cursor = close + "</think>".len();
            }
            (Some(open), None) => {
                out.push_str(&text[cursor..open]);
                cursor = text.len();
            }
            (None, Some(close)) => {
                cursor = close + "</think>".len();
            }
            (None, None) => {
                out.push_str(&text[cursor..]);
                cursor = text.len();
            }
        }
    }
    out.trim().to_string()
}

/// Path to the persistent "last consolidation" stamp.
fn stamp_path(data_dir: &Path) -> PathBuf {
    data_dir.join("state").join("last_consolidation.txt")
}

async fn read_stamp(data_dir: &Path) -> Option<DateTime<Utc>> {
    let path = stamp_path(data_dir);
    let body = tokio::fs::read_to_string(&path).await.ok()?;
    DateTime::parse_from_rfc3339(body.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

async fn write_stamp(data_dir: &Path, ts: DateTime<Utc>) -> std::io::Result<()> {
    let path = stamp_path(data_dir);
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    tokio::fs::write(&path, ts.to_rfc3339().as_bytes()).await
}

/// Extract `<tool_call>...</tool_call>` blocks from a Qwen3-style response
/// body. Each block must be a JSON object with a `name` and an `arguments`
/// object. Mirrors `cycle::parse_qwen_tool_calls_excluding_think` without
/// re-exporting that private helper. Malformed blocks are dropped with a
/// warning.
fn extract_tool_calls(text: &str) -> Vec<(String, Value)> {
    let cleaned = strip_think_inline(text);
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(open) = cleaned[cursor..].find("<tool_call>") {
        let block_start = cursor + open + "<tool_call>".len();
        let close = match cleaned[block_start..].find("</tool_call>") {
            Some(c) => c,
            None => break,
        };
        let body = cleaned[block_start..block_start + close].trim();
        cursor = block_start + close + "</tool_call>".len();

        let parsed: Value = match serde_json::from_str(body) {
            Ok(v) => v,
            Err(err) => {
                warn!(error = %err, "consolidation: tool_call body did not parse as JSON; skipping");
                continue;
            }
        };
        let Some(name) = parsed.get("name").and_then(|v| v.as_str()) else {
            warn!("consolidation: tool_call missing 'name'; skipping");
            continue;
        };
        let args = parsed
            .get("arguments")
            .cloned()
            .unwrap_or(Value::Object(Default::default()));
        out.push((name.to_string(), args));
    }
    out
}

/// The names this consolidation pass is willing to invoke. We deliberately
/// don't pass the planner the full wake-time tool surface — calling
/// `bash` or `python` from a consolidation pass would be a footgun
/// (no human in the loop, no observation downstream to react to).
const ALLOWED_TOOLS: &[&str] = &[
    "write_file",
    "edit_file",
    "delete_file",
    "link",
    "unlink",
];

/// Run the consolidation pass. Returns the count of memory-tool calls that
/// completed without an error. Best-effort end-to-end: a planner failure,
/// trace-load failure, or per-tool failure logs and otherwise lets the
/// idle pump keep moving.
pub async fn consolidate_to_memories<P, E, A, H>(
    ctx: &mut PumpCtx<'_, P, E, A, H>,
) -> Result<usize, OrchestratorError>
where
    P: Planner + ?Sized,
    E: Embedder + ?Sized,
    A: AmygdalaTrunk + ?Sized,
    H: Hippocampus,
{
    let since = read_stamp(&ctx.config.data_dir).await;
    let events = match replay::load_events(&ctx.config.data_dir).await {
        Ok(e) => e,
        Err(replay::ReplayError::Missing(_)) => {
            // No trace yet — nothing to consolidate. Stay quiet.
            return Ok(0);
        }
        Err(e) => {
            warn!(error = %e, "consolidation: failed to load trace; skipping");
            return Ok(0);
        }
    };

    let windows = select_windows(events, since);
    if windows.is_empty() {
        return Ok(0);
    }

    let mut total: usize = 0;
    let mut newest_seen: Option<DateTime<Utc>> = None;
    for window in windows {
        let win_newest = window.newest_at;
        match consolidate_window(ctx, &window).await {
            Ok(count) => total += count,
            Err(err) => {
                warn!(error = %err, "consolidation: window failed; continuing");
            }
        }
        // Advance the stamp regardless of per-call success — a window we've
        // already shown the planner shouldn't be replayed even if no edit
        // resulted. The whole point of the stamp is "we covered this slice."
        newest_seen = Some(newest_seen.map(|t| t.max(win_newest)).unwrap_or(win_newest));
    }

    if let Some(ts) = newest_seen {
        if let Err(e) = write_stamp(&ctx.config.data_dir, ts).await {
            warn!(error = %e, "consolidation: stamp write failed; will re-cover next pass");
        }
    }

    if total > 0 {
        info!(memory_edits = total, "consolidation: applied memory edits");
    }
    Ok(total)
}

async fn consolidate_window<P, E, A, H>(
    ctx: &PumpCtx<'_, P, E, A, H>,
    window: &Window,
) -> Result<usize, OrchestratorError>
where
    P: Planner + ?Sized,
    E: ?Sized,
    A: ?Sized,
{
    let prompt = render_window(window);
    let system = ctx
        .config
        .prompts
        .get_or("system_consolidation", DEFAULT_CONSOLIDATION_SYSTEM)
        .to_string();
    let req = ChatCompletionRequest {
        naomi_id: ctx.config.naomi_id,
        adapter_id: ctx.adapter_id.clone(),
        system,
        messages: vec![ChatMessage::user(prompt)],
        response_schema: None,
        // No structured tools — the planner emits Qwen3 `<tool_call>` blocks
        // in free text. We parse them out and dispatch through the registry
        // ourselves; the registry is the source of truth for what's
        // executable. Going this route also keeps the consolidation prompt
        // smaller (no big tool-defs payload), which matters at 3K body cap.
        tools: Vec::new(),
        sampling: SamplingConfig {
            temperature: 0.4,
            top_p: 0.9,
            // Generous upper bound: a thoughtful planner might produce a
            // long `<think>` block then 1–3 tool calls. The cycle's normal
            // budget is `planner_max_tokens` (default 4096) — same value
            // works fine here.
            max_tokens: ctx.config.tunables.planner_max_tokens,
            stop: Vec::new(),
        },
    };

    let resp = ctx.planner.propose(req).await?;
    let calls = extract_tool_calls(&resp.text);
    if calls.is_empty() {
        return Ok(0);
    }

    let mut applied = 0;
    for (name, args) in calls {
        if !ALLOWED_TOOLS.contains(&name.as_str()) {
            warn!(tool = %name, "consolidation: refusing disallowed tool");
            continue;
        }
        if ctx.tools.get(&name).is_none() {
            warn!(tool = %name, "consolidation: tool not registered; skipping");
            continue;
        }
        let result = ctx.tools.dispatch(&name, args).await;
        if let Some(err) = &result.error {
            warn!(tool = %name, error = %err.message, "consolidation: tool call failed");
            continue;
        }
        applied += 1;
    }
    Ok(applied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use naomi_trace::{
        AmygdalaReadout, AmygdalaReadoutKind, AmygdalaSignal, CycleEnd, CycleId, EpisodeId,
        EventId, HippoWrite, Observation, Payload, Sensitivity, TerminalStatus, ThreadId,
    };
    use serde_json::json;

    fn ts(secs: i64) -> DateTime<Utc> {
        Utc.timestamp_opt(secs, 0).unwrap()
    }

    fn synth_cycle(secs: i64, thread: Option<ThreadId>, salience: f32) -> Vec<Event> {
        let cycle = CycleId::new();
        let obs = Event {
            event_id: EventId::new(),
            schema_version: 1,
            timestamp_mono_ns: secs as u64 * 1_000_000_000,
            timestamp_wall: ts(secs),
            cycle_id: cycle,
            parent_id: None,
            thread_id: thread,
            payload: Payload::Observation(Observation {
                channel: "chat".into(),
                raw: json!({"text": format!("event at {secs}s")}),
                structured: None,
                source: None,
                sensitivity: Sensitivity::Public,
            }),
        };
        let readout = Event {
            event_id: EventId::new(),
            schema_version: 1,
            timestamp_mono_ns: (secs as u64 * 1_000_000_000) + 1,
            timestamp_wall: ts(secs),
            cycle_id: cycle,
            parent_id: Some(obs.event_id),
            thread_id: thread,
            payload: Payload::AmygdalaReadout(AmygdalaReadout {
                readout_kind: AmygdalaReadoutKind::Input,
                signal: AmygdalaSignal {
                    valence: salience,
                    arousal: 0.0,
                    novelty: 0.0,
                    interrupt_strength: 0.0,
                },
                rnd_loss: 0.0,
                state_hash: "stub".into(),
            }),
        };
        let hw = Event {
            event_id: EventId::new(),
            schema_version: 1,
            timestamp_mono_ns: (secs as u64 * 1_000_000_000) + 2,
            timestamp_wall: ts(secs),
            cycle_id: cycle,
            parent_id: Some(obs.event_id),
            thread_id: thread,
            payload: Payload::HippoWrite(HippoWrite {
                episode_id: EpisodeId::new(),
                summary_text: format!("ep at {secs}s"),
                summary_embedding_ref: "stub".into(),
                tags: vec![],
                thread_id: thread,
                replay_priority: 0.5,
                bulk_ingested: false,
                entities: vec![],
                relations: vec![],
            }),
        };
        let end = Event {
            event_id: EventId::new(),
            schema_version: 1,
            timestamp_mono_ns: (secs as u64 * 1_000_000_000) + 3,
            timestamp_wall: ts(secs),
            cycle_id: cycle,
            parent_id: Some(obs.event_id),
            thread_id: thread,
            payload: Payload::CycleEnd(CycleEnd {
                terminal_status: TerminalStatus::Ok,
            }),
        };
        vec![obs, readout, hw, end]
    }

    #[test]
    fn select_windows_groups_contiguous_thread() {
        let t1 = ThreadId::new();
        let t2 = ThreadId::new();
        let mut events = Vec::new();
        events.extend(synth_cycle(100, Some(t1), 0.5));
        events.extend(synth_cycle(110, Some(t1), 0.3));
        events.extend(synth_cycle(120, Some(t2), 0.7));
        let windows = select_windows(events, None);
        // Two windows: (t1, 2 cycles), (t2, 1 cycle).
        // `MAX_WINDOWS_PER_PASS` is 3, so both survive.
        assert_eq!(windows.len(), 2);
        // Sorted newest-first.
        assert_eq!(windows[0].thread_id, Some(t2));
        assert_eq!(windows[0].cycles.len(), 1);
        assert_eq!(windows[1].thread_id, Some(t1));
        assert_eq!(windows[1].cycles.len(), 2);
    }

    #[test]
    fn select_windows_drops_low_salience() {
        let t1 = ThreadId::new();
        let mut events = Vec::new();
        // All cycles below SALIENCE_FLOOR (0.15).
        events.extend(synth_cycle(100, Some(t1), 0.05));
        events.extend(synth_cycle(110, Some(t1), 0.10));
        let windows = select_windows(events, None);
        assert!(windows.is_empty(), "low-salience window should be dropped");
    }

    #[test]
    fn select_windows_respects_since_cutoff() {
        let t1 = ThreadId::new();
        let mut events = Vec::new();
        events.extend(synth_cycle(100, Some(t1), 0.5));
        events.extend(synth_cycle(200, Some(t1), 0.5));
        // Cutoff at 150 — only the second cycle survives.
        let windows = select_windows(events, Some(ts(150)));
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].cycles.len(), 1);
    }

    #[test]
    fn select_windows_caps_at_max_per_pass() {
        let mut events = Vec::new();
        // Five distinct threads, each with a salient cycle. The cap should
        // truncate to MAX_WINDOWS_PER_PASS, keeping the newest.
        for i in 0..5 {
            events.extend(synth_cycle(100 + i * 10, Some(ThreadId::new()), 0.5));
        }
        let windows = select_windows(events, None);
        assert_eq!(windows.len(), MAX_WINDOWS_PER_PASS);
        // Newest first — the highest-secs cycle is first.
        let first_secs = windows[0].newest_at.timestamp();
        assert_eq!(first_secs, 100 + 4 * 10);
    }

    #[test]
    fn render_window_truncates_under_cap() {
        // Build a pathologically large window and verify the rendered body
        // stays under MAX_WINDOW_RENDER_CHARS + a small safety margin.
        let t1 = ThreadId::new();
        let mut events = Vec::new();
        for i in 0..50 {
            events.extend(synth_cycle(100 + i, Some(t1), 0.5));
        }
        let windows = select_windows(events, None);
        assert_eq!(windows.len(), 1);
        let rendered = render_window(&windows[0]);
        // Header + "[older content truncated]" marker may push slightly
        // past MAX, but well under 2x.
        assert!(
            rendered.len() <= MAX_WINDOW_RENDER_CHARS + 256,
            "rendered len {} exceeded soft cap",
            rendered.len()
        );
    }

    #[test]
    fn extract_tool_calls_parses_qwen_format() {
        let body = "<think>plan</think>\n<tool_call>{\"name\":\"write_file\",\"arguments\":{\"file_path\":\"x.md\",\"content\":\"hi\",\"reason\":\"t\"}}</tool_call>";
        let calls = extract_tool_calls(body);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "write_file");
        assert_eq!(calls[0].1["file_path"], "x.md");
    }

    #[test]
    fn extract_tool_calls_skips_malformed() {
        let body = "<tool_call>not json</tool_call><tool_call>{\"name\":\"link\",\"arguments\":{}}</tool_call>";
        let calls = extract_tool_calls(body);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "link");
    }

    #[tokio::test]
    async fn stamp_round_trips() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        assert!(read_stamp(dir).await.is_none());
        let now = ts(1234567);
        write_stamp(dir, now).await.unwrap();
        let read = read_stamp(dir).await.unwrap();
        assert_eq!(read, now);
    }
}
