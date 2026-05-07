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
//! - `PlanCommit` → `wm.apply_plan_commit`
//! - `ExecutorCall { External } + ExecutorResult` (paired by tool name)
//!   → `wm.apply_executor_result(render_outcome(...))`; if the tool was
//!   `user_message`, also push a `Role::Naomi` turn so dialogue is
//!   visible (this mirrors `cycle.rs::execute_step`).
//! - `NapEnd` → `wm.nap_clear()` then push a `Role::System` "(nap summary) ..." turn.
//! - `SleepCycleEnd` → `wm.nap_clear()` (no reseed; sleep is consolidation).
//! - `NeuromodSnapshot` → keep the latest into the recovered `NeuromodBus`.
//! - `AmygdalaStateCheckpoint` → remember the latest `state_blob_ref` path.
//!
//! What recovery ignores (informational / sleep-side / annotations):
//! `WorkingMemoryUpdate`, `HippoRetrieval`, `HippoRetrievalAnnotation`,
//! `AmygdalaReadout`, `PlannerProposal`, `Interrupt`, `Override`,
//! `HippoWrite`, `CycleEnd`, `NapStart`, `SleepCycleStart`, `Reflection`,
//! `OutcomeLabel`, `PlannerPreference`, `TrainingRun`, and internal
//! `ExecutorCall`s. The hippocampus index is not rebuilt here; it is
//! independent persistence in its own crate (or re-bulk-ingested from
//! the trace by sleep). See `docs/wake/trace.md`.

use std::path::{Path, PathBuf};

use naomi_trace::{Event, ExecutorCallKind, Payload};
use tracing::warn;

use crate::config::OrchestratorError;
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
    bus: NeuromodBus,
    last_checkpoint_path: Option<PathBuf>,
    cycles_recovered: usize,
    turns_recovered: usize,
    pending_turn_delta: usize,
}

struct PendingCall {
    tool: String,
    /// Text we'd pushed as Naomi's turn (only set for `user_message`).
    /// We mirror cycle.rs by pushing the turn at call time, so nothing
    /// to do here other than tracking that it happened.
    pushed_turn: bool,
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
            Payload::PlanCommit(commit) => {
                self.pending_wm.apply_plan_commit(commit.plan);
            }
            Payload::ExecutorCall(call) => {
                // Only external calls advance WM cursor; internal helpers
                // are invisible to working memory.
                if let ExecutorCallKind::External { .. } = call.kind {
                    let mut pushed_turn = false;
                    if call.tool == "user_message" {
                        if let Some(text) = call.args.get("text").and_then(|v| v.as_str()) {
                            self.pending_wm.push_turn(Message {
                                role: Role::Naomi,
                                text: text.to_string(),
                            });
                            self.pending_turn_delta += 1;
                            pushed_turn = true;
                        }
                    }
                    self.pending_call = Some(PendingCall {
                        tool: call.tool,
                        pushed_turn,
                    });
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
                            pushed_turn = pending.pushed_turn,
                            "ExecutorResult tool mismatch during recovery; skipping",
                        );
                    }
                }
            }
            Payload::NapEnd(end) => {
                self.pending_wm.nap_clear();
                if !end.summary_text.is_empty() {
                    self.pending_wm.push_turn(Message {
                        role: Role::System,
                        text: format!("(nap summary) {}", end.summary_text),
                    });
                }
                // NapEnd is a cycle-boundary-equivalent emitted by the
                // pump, not by run_cycle. Commit immediately.
                self.commit_cycle(/*nap_or_sleep=*/ true);
                self.pending_call = None;
            }
            Payload::SleepCycleEnd(_) => {
                self.pending_wm.nap_clear();
                self.commit_cycle(true);
                self.pending_call = None;
            }
            Payload::CycleEnd(_) => {
                self.commit_cycle(false);
                // ExecutorCall without a result is dropped at cycle end.
                self.pending_call = None;
            }
            Payload::NeuromodSnapshot(snap) => {
                self.bus.arousal = snap.arousal;
                self.bus.mode = snap.mode;
                self.bus.context_pressure = snap.context_pressure;
            }
            Payload::AmygdalaStateCheckpoint(cp) => {
                self.last_checkpoint_path = Some(PathBuf::from(cp.state_blob_ref));
            }
            // Everything else is informational for recovery.
            Payload::WorkingMemoryUpdate(_)
            | Payload::HippoRetrieval(_)
            | Payload::HippoRetrievalAnnotation(_)
            | Payload::AmygdalaReadout(_)
            | Payload::PlannerProposal(_)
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
        Action, CycleEnd, CycleId, Event, ExecutorCall, ExecutorCallKind, ExecutorResult, NapEnd,
        Observation, Payload, Plan, PlanCommit, PlanId, Sensitivity, Step, TerminalStatus,
        event::Clock,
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

    fn plan_commit_event(clock: &Clock, cycle: CycleId, reply: &str) -> Event {
        Event::new(
            clock,
            cycle,
            None,
            None,
            Payload::PlanCommit(PlanCommit {
                plan: Plan {
                    plan_id: PlanId::new(),
                    steps: vec![Step {
                        action: Action {
                            tool_name: "user_message".into(),
                            args: json!({"text": reply}),
                        },
                        reason: "answer the greeting".into(),
                    }],
                    parent: None,
                },
                source_proposal_id: naomi_trace::EventId::new(),
            }),
        )
    }

    fn user_message_call(clock: &Clock, cycle: CycleId, reply: &str) -> Event {
        Event::new(
            clock,
            cycle,
            None,
            None,
            Payload::ExecutorCall(ExecutorCall {
                tool: "user_message".into(),
                args: json!({"text": reply}),
                kind: ExecutorCallKind::External { step_index: 0 },
            }),
        )
    }

    fn user_message_result(clock: &Clock, cycle: CycleId) -> Event {
        Event::new(
            clock,
            cycle,
            None,
            None,
            Payload::ExecutorResult(ExecutorResult {
                tool: "user_message".into(),
                output: json!({"delivered": true}),
                error: None,
                latency_ms: 1,
                job_id: None,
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
            plan_commit_event(&clock, cycle, "hello back"),
            user_message_call(&clock, cycle, "hello back"),
            user_message_result(&clock, cycle),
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
        assert_eq!(rec.wm.conversation.turns[1].text, "hello back");
        // After ExecutorResult the cursor advances past the last step, so
        // the plan is exhausted.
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
            plan_commit_event(&clock, cycle1, "ack-first"),
            user_message_call(&clock, cycle1, "ack-first"),
            user_message_result(&clock, cycle1),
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
    async fn nap_clears_then_post_nap_turns_survive() {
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
                summary_text: "we were debugging the build".into(),
            }),
        );
        let events = vec![
            // Pre-nap cycle.
            obs_event(&clock, pre, "pre-nap-user"),
            plan_commit_event(&clock, pre, "pre-nap-naomi"),
            user_message_call(&clock, pre, "pre-nap-naomi"),
            user_message_result(&clock, pre),
            cycle_end(&clock, pre),
            // Nap.
            nap,
            // Post-nap cycle.
            obs_event(&clock, post, "post-nap-user"),
            plan_commit_event(&clock, post, "post-nap-naomi"),
            user_message_call(&clock, post, "post-nap-naomi"),
            user_message_result(&clock, post),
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
        assert!(
            !texts.iter().any(|t| t.contains("pre-nap")),
            "pre-nap turns should be cleared: {texts:?}",
        );
        assert!(
            texts
                .iter()
                .any(|t| t.starts_with("(nap summary) we were debugging")),
            "nap summary turn missing: {texts:?}",
        );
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
