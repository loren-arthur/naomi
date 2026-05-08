//! Startup recovery: replay the on-disk trace into a fresh
//! `WorkingMemory` so a restarted Naomi resumes mid-conversation rather
//! than waking up amnesiac.
//!
//! Recovery is best-effort by design. Unparseable lines are skipped with
//! a `warn!`; partial cycles at the tail of the trace are discarded
//! (we replay through the last `CycleEnd` and then stop). The amygdala
//! session is restored separately by `main.rs` from the latest
//! `AmygdalaStateCheckpoint` blob path that recovery surfaces here —
//! we don't open the blob; we just remember the path and let the
//! caller decide what to do with it.
//!
//! What recovery acts on:
//! - `Observation` → `wm.apply_observation` (mirrors the live cycle's first step)
//! - `PlannerProposal` → if `reasoning_text` carries free text outside
//!   `<think>` and `<tool_call>` blocks, stash it as pending speech for
//!   this cycle. The latest proposal in a cycle wins (retries overwrite).
//! - `PlanCommit` → `wm.apply_plan_commit`; flush any pending speech as
//!   a `Role::Naomi` turn (mirrors `cycle::deliver_speech` on the
//!   committed-plan path).
//! - `ExecutorCall { External } + ExecutorResult` (paired by tool name)
//!   → `wm.apply_executor_result(render_outcome(...))`.
//! - `CycleEnd` → flush any still-pending speech (the idle path: model
//!   emitted prose with no tool calls), then commit the cycle.
//! - `NapEnd` → cycle-boundary commit only. Nap doesn't clear WM in
//!   production any more (WM is salience-tiered + byte-bounded at
//!   request build time), so recovery doesn't either.
//! - `SleepCycleEnd` → `wm.nap_clear()` (sleep is the consolidation /
//!   training boundary; clearing keeps offline pipeline from
//!   competing with stale wake state).
//! - `NeuromodSnapshot` → keep the latest into the recovered `NeuromodBus`.
//! - `AmygdalaStateCheckpoint` → remember the latest `state_blob_ref` path.
//!
//! What recovery ignores (informational / sleep-side / annotations):
//! `WorkingMemoryUpdate`, `HippoRetrieval`, `HippoRetrievalAnnotation`,
//! `AmygdalaReadout`, `Interrupt`, `Override`,
//! `HippoWrite`, `NapStart`, `SleepCycleStart`, `Reflection`,
//! `OutcomeLabel`, `PlannerPreference`, `TrainingRun`, and internal
//! `ExecutorCall`s. The hippocampus index is not rebuilt here; it is
//! independent persistence in its own crate (or re-bulk-ingested from
//! the trace by sleep). See `docs/wake/trace.md`.

use std::path::{Path, PathBuf};

use naomi_trace::{Event, ExecutorCallKind, Payload};
use tracing::warn;

use crate::config::OrchestratorError;
use crate::cycle::extract_user_facing_text;
use crate::neuromod::NeuromodBus;
use crate::working_memory::{Message, Role, WorkingMemory};

/// What the caller gets back from `recover`. `wm` and `neuromod` are
/// safe to use directly; `last_checkpoint_path` is opaque — pass it to
/// the amygdala restore step in `main`.
#[derive(Debug, Default)]
pub struct RecoveredState {
    pub wm: WorkingMemory,
    pub neuromod: NeuromodBus,
    pub last_checkpoint_path: Option<PathBuf>,
    pub cycles_recovered: usize,
    pub turns_recovered: usize,
}

/// Replay every `*.jsonl` file under `events_dir` (chronological order
/// is the filename order, since names are `YYYY-MM-DD.jsonl`) and
/// reconstruct the wake-side state Naomi would have had at the last
/// `CycleEnd`. Safe to call against a missing or empty directory —
/// returns a default `RecoveredState`.
pub async fn recover(events_dir: &Path) -> Result<RecoveredState, OrchestratorError> {
    if !events_dir.exists() {
        return Ok(RecoveredState::default());
    }

    // Gather + sort jsonl files. `YYYY-MM-DD.jsonl` sorts chronologically
    // as a string, so we don't need to parse dates.
    let mut files: Vec<PathBuf> = Vec::new();
    let mut rd = tokio::fs::read_dir(events_dir).await?;
    while let Some(entry) = rd.next_entry().await? {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            files.push(path);
        }
    }
    files.sort();
    if files.is_empty() {
        return Ok(RecoveredState::default());
    }

    let mut state = RecoveryState::default();

    for file in &files {
        let body = match tokio::fs::read_to_string(file).await {
            Ok(b) => b,
            Err(e) => {
                warn!(path = %file.display(), error = %e, "failed to read trace file; skipping");
                continue;
            }
        };
        for (lineno, line) in body.lines().enumerate() {
            if line.is_empty() {
                continue;
            }
            let event: Event = match serde_json::from_str(line) {
                Ok(ev) => ev,
                Err(e) => {
                    warn!(
                        path = %file.display(),
                        line = lineno + 1,
                        error = %e,
                        "failed to parse trace line; skipping",
                    );
                    continue;
                }
            };
            state.apply(event);
        }
    }

    Ok(state.into_recovered())
}

/// Internal accumulator. Holds both the *committed* working memory (last
/// state at a `CycleEnd`) and an *uncommitted* mirror that we mutate as
/// events arrive; the uncommitted state is promoted to committed only
/// when we see `CycleEnd`. If the trace ends mid-cycle the uncommitted
/// changes are discarded.
#[derive(Default)]
struct RecoveryState {
    /// Committed WM: state as of the last `CycleEnd`.
    wm: WorkingMemory,
    /// Mirror that includes effects of the in-flight cycle.
    pending_wm: WorkingMemory,
    /// Pending external `ExecutorCall` waiting for its `ExecutorResult`.
    pending_call: Option<PendingCall>,
    /// Latest user-facing text seen on a `PlannerProposal` this cycle,
    /// awaiting flush at `PlanCommit` (active path) or `CycleEnd` (idle
    /// path). Retries within a cycle overwrite — only the final emission
    /// gets pushed as a Naomi turn.
    pending_speech: Option<String>,
    bus: NeuromodBus,
    last_checkpoint_path: Option<PathBuf>,
    cycles_recovered: usize,
    turns_recovered: usize,
    pending_turn_delta: usize,
}

struct PendingCall {
    tool: String,
}

impl RecoveryState {
    fn apply(&mut self, ev: Event) {
        match ev.payload {
            Payload::Observation(obs) => {
                self.pending_wm.apply_observation(&obs);
                if obs.channel == "chat" && obs.raw.get("text").and_then(|v| v.as_str()).is_some() {
                    self.pending_turn_delta += 1;
                }
            }
            Payload::PlannerProposal(p) => {
                let text = extract_user_facing_text(&p.reasoning_text);
                self.pending_speech = if text.is_empty() { None } else { Some(text) };
            }
            Payload::PlanCommit(commit) => {
                self.pending_wm.apply_plan_commit(commit.plan);
                self.flush_pending_speech();
            }
            Payload::ExecutorCall(call) => {
                // Only external calls advance WM cursor; internal helpers
                // are invisible to working memory.
                if let ExecutorCallKind::External { .. } = call.kind {
                    self.pending_call = Some(PendingCall { tool: call.tool });
                }
            }
            Payload::ExecutorResult(result) => {
                if let Some(pending) = self.pending_call.take() {
                    if pending.tool == result.tool {
                        let outcome = render_outcome(&result.tool, &result.output, &result.error);
                        // Recovery doesn't have the per-Episode amygdala
                        // signals to compute salience; treat replayed
                        // outcomes as neutral for eviction tie-breaking.
                        self.pending_wm.record_episode(outcome, 0.0);
                        self.pending_wm.mark_cursor_done();
                    } else {
                        // Mismatched pair — be defensive: ignore the
                        // result rather than corrupting WM.
                        warn!(
                            expected = %pending.tool,
                            got = %result.tool,
                            "ExecutorResult tool mismatch during recovery; skipping",
                        );
                    }
                }
            }
            Payload::NapEnd(_) => {
                // Nap no longer clears WM — it's just the hippo
                // consolidation pass. WM is byte-bounded and salience-
                // tiered at request time, so there's no static cap to
                // wipe + re-seed. Old traces with non-empty
                // `summary_text` are ignored on replay (the field is
                // retained in the schema but no longer populated).
                // Commit the in-flight cycle since NapStart/NapEnd
                // marks a cycle-boundary emitted by the pump.
                self.commit_cycle(/*nap_or_sleep=*/ true);
                self.pending_call = None;
                self.pending_speech = None;
            }
            Payload::SleepCycleEnd(_) => {
                self.pending_wm.nap_clear();
                self.commit_cycle(true);
                self.pending_call = None;
                self.pending_speech = None;
            }
            Payload::CycleEnd(_) => {
                // Idle path: planner emitted prose-only with no PlanCommit.
                // Flush any speech that's still pending so it survives
                // into the recovered conversation.
                self.flush_pending_speech();
                self.commit_cycle(false);
                // ExecutorCall without a result is dropped at cycle end.
                self.pending_call = None;
            }
            Payload::NeuromodSnapshot(snap) => {
                self.bus.arousal = snap.arousal;
                self.bus.mode = snap.mode;
                // `context_pressure` from the trace is no longer
                // routed back to the live bus — it's a derived,
                // per-cycle byte measurement, not a persistent state.
            }
            Payload::AmygdalaStateCheckpoint(cp) => {
                self.last_checkpoint_path = Some(PathBuf::from(cp.state_blob_ref));
            }
            // Everything else is informational for recovery.
            Payload::WorkingMemoryUpdate(_)
            | Payload::HippoRetrieval(_)
            | Payload::HippoRetrievalAnnotation(_)
            | Payload::AmygdalaReadout(_)
            | Payload::Interrupt(_)
            | Payload::Override(_)
            | Payload::HippoWrite(_)
            | Payload::EpisodeWrite(_)
            | Payload::NapStart(_)
            | Payload::SleepCycleStart(_)
            | Payload::Reflection(_)
            | Payload::OutcomeLabel(_)
            | Payload::PlannerPreference(_)
            | Payload::TrainingRun(_)
            | Payload::TrunkSwap(_)
            | Payload::HippoConsolidation(_)
            | Payload::EpisodeBoundary(_)
            | Payload::JudgmentDivergence(_)
            | Payload::ReflectionPromptStats(_)
            | Payload::SleepPhase(_)
            | Payload::SleepProgress(_) => {}
        }
    }

    /// Push any pending Naomi speech (from the latest `PlannerProposal`
    /// in this cycle) onto the conversation ring. Called at PlanCommit
    /// (active-path emission) and at CycleEnd (idle-path emission), so
    /// each cycle pushes at most one Naomi turn.
    fn flush_pending_speech(&mut self) {
        if let Some(text) = self.pending_speech.take() {
            self.pending_wm.push_turn(Message {
                role: Role::Naomi,
                text,
            });
            self.pending_turn_delta += 1;
        }
    }

    fn commit_cycle(&mut self, is_nap_or_sleep: bool) {
        self.wm = self.pending_wm.clone();
        self.turns_recovered += self.pending_turn_delta;
        self.pending_turn_delta = 0;
        if !is_nap_or_sleep {
            self.cycles_recovered += 1;
        }
    }

    fn into_recovered(self) -> RecoveredState {
        RecoveredState {
            wm: self.wm,
            neuromod: self.bus,
            last_checkpoint_path: self.last_checkpoint_path,
            cycles_recovered: self.cycles_recovered,
            turns_recovered: self.turns_recovered,
        }
    }
}

/// Mirrors `cycle::render_outcome` (including its WM-bound) so recovery
/// reseeds `recent_outcomes` with the same shape and size the live
/// cycle would produce. Without the cap, an old trace containing huge
/// `read_doc_chunk` payloads can blow the planner's context window
/// the moment the first post-recovery cycle ticks.
const WM_OUTCOME_MAX_CHARS: usize = 1200;

fn render_outcome(
    tool: &str,
    output: &serde_json::Value,
    error: &Option<naomi_trace::ErrorInfo>,
) -> String {
    let body = match error {
        Some(err) => format!("{} failed: {} - {}", tool, err.kind, err.message),
        None => format!("{} ok: {}", tool, output),
    };
    if body.chars().count() <= WM_OUTCOME_MAX_CHARS {
        body
    } else {
        let head: String = body.chars().take(WM_OUTCOME_MAX_CHARS).collect();
        let elided = body.chars().count() - WM_OUTCOME_MAX_CHARS;
        format!("{head}…<{elided} chars elided>")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use naomi_trace::{
        Action, CycleEnd, CycleId, Event, NapEnd, Observation, Payload, Plan, PlanCommit, PlanId,
        PlannerProposal, Sensitivity, Step, TerminalStatus, event::Clock,
    };
    use serde_json::json;
    use std::path::PathBuf;

    fn temp_events_dir(label: &str) -> PathBuf {
        let mut d = std::env::temp_dir();
        d.push(format!(
            "naomi-recovery-test-{}-{}",
            label,
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(d.join("events")).unwrap();
        d
    }

    fn write_events(dir: &Path, events: &[Event]) {
        // Group by date; mirror what TraceWriter would write.
        use std::collections::BTreeMap;
        let mut by_day: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for ev in events {
            let day = ev.timestamp_wall.date_naive().to_string();
            by_day
                .entry(day)
                .or_default()
                .push(serde_json::to_string(ev).unwrap());
        }
        let events_dir = dir.join("events");
        std::fs::create_dir_all(&events_dir).unwrap();
        for (day, lines) in by_day {
            let path = events_dir.join(format!("{day}.jsonl"));
            let body = format!("{}\n", lines.join("\n"));
            std::fs::write(path, body).unwrap();
        }
    }

    fn obs_event(clock: &Clock, cycle: CycleId, text: &str) -> Event {
        Event::new(
            clock,
            cycle,
            None,
            None,
            Payload::Observation(Observation {
                channel: "chat".into(),
                raw: json!({"text": text}),
                structured: None,
                source: Some("user".into()),
                sensitivity: Sensitivity::Personal,
            }),
        )
    }

    /// Build a `PlannerProposal` event that carries `reply` as Naomi's
    /// user-facing speech. The proposal advertises an empty candidate
    /// list (idle path): in the new design, free text in `reasoning_text`
    /// IS the speech act — no tool call needed for "say something."
    fn planner_speech(clock: &Clock, cycle: CycleId, reply: &str) -> Event {
        Event::new(
            clock,
            cycle,
            None,
            None,
            Payload::PlannerProposal(PlannerProposal {
                iteration_n: 0,
                candidates: Vec::new(),
                reasoning_text: reply.into(),
            }),
        )
    }

    /// Same as `planner_speech` but wraps the rationale in `<think>` tags
    /// so the test exercises the strip logic (think content must be
    /// stripped before becoming a Naomi turn).
    fn planner_speech_with_think(clock: &Clock, cycle: CycleId, think: &str, reply: &str) -> Event {
        Event::new(
            clock,
            cycle,
            None,
            None,
            Payload::PlannerProposal(PlannerProposal {
                iteration_n: 0,
                candidates: Vec::new(),
                reasoning_text: format!("<think>{think}</think>\n{reply}"),
            }),
        )
    }

    fn cycle_end(clock: &Clock, cycle: CycleId) -> Event {
        Event::new(
            clock,
            cycle,
            None,
            None,
            Payload::CycleEnd(CycleEnd {
                terminal_status: TerminalStatus::Ok,
            }),
        )
    }

    #[tokio::test]
    async fn recovers_a_complete_cycle() {
        let dir = temp_events_dir("complete");
        let clock = Clock::new();
        let cycle = CycleId::new();
        let events = vec![
            obs_event(&clock, cycle, "hi"),
            // Planner emits prose with no tool calls — pure speech act.
            // Wrap rationale in `<think>` so we also verify the strip.
            planner_speech_with_think(&clock, cycle, "be friendly", "hello back"),
            cycle_end(&clock, cycle),
        ];
        write_events(&dir, &events);

        let rec = recover(&dir.join("events")).await.unwrap();
        assert_eq!(rec.cycles_recovered, 1, "one CycleEnd seen");
        assert_eq!(
            rec.turns_recovered, 2,
            "user observation + naomi reply",
        );
        assert_eq!(rec.wm.conversation.turns.len(), 2);
        assert_eq!(rec.wm.conversation.turns[0].role, Role::User);
        assert_eq!(rec.wm.conversation.turns[0].text, "hi");
        assert_eq!(rec.wm.conversation.turns[1].role, Role::Naomi);
        assert_eq!(
            rec.wm.conversation.turns[1].text, "hello back",
            "<think> rationale should be stripped from the Naomi turn",
        );
        assert!(rec.wm.plan_exhausted());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn planner_proposal_with_only_think_does_not_push_turn() {
        // Idle cycle where the model deliberately stayed silent: the
        // entire emission is inside `<think>`, so there's no speech for
        // the user to see. Recovery should NOT push a Naomi turn.
        let dir = temp_events_dir("silent_think");
        let clock = Clock::new();
        let cycle = CycleId::new();
        let events = vec![
            obs_event(&clock, cycle, "hi"),
            Event::new(
                &clock,
                cycle,
                None,
                None,
                Payload::PlannerProposal(PlannerProposal {
                    iteration_n: 0,
                    candidates: Vec::new(),
                    reasoning_text: "<think>nothing pressing — stay quiet</think>".into(),
                }),
            ),
            cycle_end(&clock, cycle),
        ];
        write_events(&dir, &events);

        let rec = recover(&dir.join("events")).await.unwrap();
        assert_eq!(rec.wm.conversation.turns.len(), 1, "only the user obs");
        assert_eq!(rec.wm.conversation.turns[0].role, Role::User);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn planner_proposal_with_plan_commit_pushes_speech_at_commit() {
        // Active path: model speaks AND commits a plan in the same cycle.
        // The Naomi turn should land at PlanCommit (mirroring
        // `cycle::deliver_speech` on the plan path), with the executor
        // call advancing the cursor afterwards.
        use naomi_trace::{ExecutorCall, ExecutorCallKind, ExecutorResult};
        let dir = temp_events_dir("active_speech");
        let clock = Clock::new();
        let cycle = CycleId::new();
        let plan_commit = Event::new(
            &clock,
            cycle,
            None,
            None,
            Payload::PlanCommit(PlanCommit {
                plan: Plan {
                    plan_id: PlanId::new(),
                    steps: vec![Step {
                        action: Action {
                            tool_name: "deep_recall".into(),
                            args: json!({"query": "weather"}),
                        },
                        reason: "look up the answer".into(),
                    }],
                    parent: None,
                },
                source_proposal_id: naomi_trace::EventId::new(),
            }),
        );
        let exec_call = Event::new(
            &clock,
            cycle,
            None,
            None,
            Payload::ExecutorCall(ExecutorCall {
                tool: "deep_recall".into(),
                args: json!({"query": "weather"}),
                kind: ExecutorCallKind::External { step_index: 0 },
            }),
        );
        let exec_result = Event::new(
            &clock,
            cycle,
            None,
            None,
            Payload::ExecutorResult(ExecutorResult {
                tool: "deep_recall".into(),
                output: json!({"hits": []}),
                error: None,
                latency_ms: 1,
                job_id: None,
            }),
        );
        let events = vec![
            obs_event(&clock, cycle, "what's the weather?"),
            planner_speech(&clock, cycle, "let me check"),
            plan_commit,
            exec_call,
            exec_result,
            cycle_end(&clock, cycle),
        ];
        write_events(&dir, &events);

        let rec = recover(&dir.join("events")).await.unwrap();
        assert_eq!(rec.wm.conversation.turns.len(), 2);
        assert_eq!(rec.wm.conversation.turns[1].role, Role::Naomi);
        assert_eq!(rec.wm.conversation.turns[1].text, "let me check");
        assert!(rec.wm.plan_exhausted());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn discards_partial_trailing_cycle() {
        let dir = temp_events_dir("partial");
        let clock = Clock::new();
        let cycle1 = CycleId::new();
        let cycle2 = CycleId::new();
        let events = vec![
            // Complete cycle 1.
            obs_event(&clock, cycle1, "first"),
            planner_speech(&clock, cycle1, "ack-first"),
            cycle_end(&clock, cycle1),
            // Partial cycle 2 — Observation only, no CycleEnd.
            obs_event(&clock, cycle2, "second"),
        ];
        write_events(&dir, &events);

        let rec = recover(&dir.join("events")).await.unwrap();
        assert_eq!(rec.cycles_recovered, 1, "only cycle 1 committed");
        // Cycle 2's observation must not land in WM.
        let texts: Vec<&str> = rec
            .wm
            .conversation
            .turns
            .iter()
            .map(|t| t.text.as_str())
            .collect();
        assert!(!texts.contains(&"second"), "partial obs leaked: {texts:?}");
        assert!(texts.contains(&"first"));
        assert!(texts.contains(&"ack-first"));
        assert_eq!(rec.turns_recovered, 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn nap_does_not_clear_pre_nap_turns() {
        // Nap is just hippo consolidation now; WM persists across it.
        // Pre-nap dialogue must still be present after replay.
        let dir = temp_events_dir("nap");
        let clock = Clock::new();
        let pre = CycleId::new();
        let nap_cycle = CycleId::new();
        let post = CycleId::new();
        let nap = Event::new(
            &clock,
            nap_cycle,
            None,
            None,
            Payload::NapEnd(NapEnd {
                summary_text: String::new(),
            }),
        );
        let events = vec![
            // Pre-nap cycle.
            obs_event(&clock, pre, "pre-nap-user"),
            planner_speech(&clock, pre, "pre-nap-naomi"),
            cycle_end(&clock, pre),
            // Nap (no summary, no WM clear).
            nap,
            // Post-nap cycle.
            obs_event(&clock, post, "post-nap-user"),
            planner_speech(&clock, post, "post-nap-naomi"),
            cycle_end(&clock, post),
        ];
        write_events(&dir, &events);

        let rec = recover(&dir.join("events")).await.unwrap();
        let texts: Vec<&str> = rec
            .wm
            .conversation
            .turns
            .iter()
            .map(|t| t.text.as_str())
            .collect();
        assert!(texts.contains(&"pre-nap-user"), "pre-nap user obs survives: {texts:?}");
        assert!(texts.contains(&"pre-nap-naomi"), "pre-nap naomi turn survives: {texts:?}");
        assert!(texts.contains(&"post-nap-user"));
        assert!(texts.contains(&"post-nap-naomi"));
        // Two real cycles ran (pre + post); the nap is not counted.
        assert_eq!(rec.cycles_recovered, 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn empty_dir_returns_default() {
        let dir = temp_events_dir("empty");
        let rec = recover(&dir.join("events")).await.unwrap();
        assert_eq!(rec.cycles_recovered, 0);
        assert_eq!(rec.turns_recovered, 0);
        assert!(rec.last_checkpoint_path.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn missing_dir_returns_default() {
        let mut p = std::env::temp_dir();
        p.push(format!("naomi-recovery-missing-{}", uuid::Uuid::new_v4()));
        // Note: do NOT create p.
        let rec = recover(&p).await.unwrap();
        assert_eq!(rec.cycles_recovered, 0);
    }
}
