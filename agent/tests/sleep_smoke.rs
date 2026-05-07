//! End-to-end smoke test for the sleep cycle.
//!
//! Copies the captured trace into a tempdir, runs `sleep::run` against
//! a stub `ReflectionJudge` that returns a fixed JudgeOutput referencing
//! a real `AmygdalaReadout` event from the trace, and asserts that
//! reflection / training / SHY all wrote the expected event types.

use std::path::Path;

use async_trait::async_trait;
use naomi_inference::{
    ChatCompletionRequest, ChatCompletionResponse, InferenceError, NaomiId, ReflectionJudge, Usage,
};
use naomi_orchestrator::sleep::training::TrainingMode;
use naomi_orchestrator::sleep::{self, SleepCtx, replay};
use naomi_orchestrator::{InMemoryHippocampus, Tunables};
use naomi_trace::{CycleId, Payload, TraceWriter, event::Clock};
use serde_json::Value;

/// Reads the prompt body, finds the first `AmygdalaReadout` and
/// `PlanCommit` event_ids that the reflection module embedded in the
/// rendered batch, and labels them. Mirrors what a real judge would do
/// — refer back to event_ids from the prompt itself.
struct PromptScrapingJudge;

fn extract_event_id_for_kind(prompt: &str, kind: &str) -> Option<String> {
    // Prompt format from sleep::reflection::render_episode:
    //   "- <uuid> [<Kind>] <detail>"
    let needle = format!("[{kind}]");
    for line in prompt.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("- ") {
            if let Some((uuid, tail)) = rest.split_once(' ') {
                if tail.starts_with(&needle) {
                    return Some(uuid.to_string());
                }
            }
        }
    }
    None
}

#[async_trait]
impl ReflectionJudge for PromptScrapingJudge {
    async fn judge(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, InferenceError> {
        let prompt = req
            .messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let amygdala = extract_event_id_for_kind(&prompt, "AmygdalaReadout")
            .unwrap_or_else(|| "missing".into());
        let commit = extract_event_id_for_kind(&prompt, "PlanCommit")
            .unwrap_or_else(|| "missing".into());

        let body = serde_json::json!({
            "summary": "stub reflection",
            "outcome_labels": [
                {
                    "target_event_id": amygdala,
                    "label_kind": "valence",
                    "value": 0.4,
                    "rationale": "smoke test"
                },
                {
                    "target_event_id": commit,
                    "label_kind": "goal_progress",
                    "value": 0.8,
                    "rationale": "achieved stated reason"
                }
            ],
            "preferences": [
                {
                    "chosen_event_id": commit,
                    "rejected_event_id": amygdala,
                    "rationale": "same action, slightly better reason"
                }
            ]
        });
        Ok(ChatCompletionResponse {
            text: String::new(),
            structured: Some(body),
            tool_calls: Vec::new(),
            usage: Usage::default(),
        })
    }
}

async fn copy_trace(src: &Path, dst: &Path) {
    let src_events = src.join("events");
    let dst_events = dst.join("events");
    tokio::fs::create_dir_all(&dst_events).await.unwrap();
    let mut rd = tokio::fs::read_dir(&src_events).await.unwrap();
    while let Some(entry) = rd.next_entry().await.unwrap() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            let body = tokio::fs::read_to_string(&path).await.unwrap();
            let dest = dst_events.join(path.file_name().unwrap());
            tokio::fs::write(dest, body).await.unwrap();
        }
    }
}

#[tokio::test]
async fn sleep_runs_against_real_trace() {
    let src = Path::new("/home/loren/repo/naomi/naomi-data");
    let events_dir = src.join("events");
    if !events_dir.exists() {
        eprintln!("no captured trace; skipping smoke test");
        return;
    }
    let has_files = std::fs::read_dir(&events_dir)
        .map(|mut rd| rd.next().is_some())
        .unwrap_or(false);
    if !has_files {
        eprintln!("captured trace dir empty; skipping smoke test");
        return;
    }

    // Stage trace into a tempdir so we don't pollute naomi-data/.
    let tmp = tempfile::tempdir().unwrap();
    copy_trace(src, tmp.path()).await;

    let corpus = replay::load_events(tmp.path()).await.unwrap();
    assert!(!corpus.is_empty(), "captured trace is empty");

    let judge = PromptScrapingJudge;

    let trace = TraceWriter::open(tmp.path(), 64).await.unwrap();
    let clock = Clock::new();
    let mut hippo = InMemoryHippocampus::new(1024);
    let tunables = Tunables {
        // Crank the cap down so the test is fast and deterministic-ish.
        reflection_batch_cap: 2,
        ..Default::default()
    };

    let mut ctx = SleepCtx {
        naomi_id: NaomiId::new(),
        data_dir: tmp.path(),
        clock: &clock,
        trace: &trace,
        judge: &judge,
        hippo: &mut hippo,
        tunables: &tunables,
        training_mode: TrainingMode::Marker,
        supervisor: None,
        thread_id: None,
        cycle_id: CycleId::new(),
        personality: "",
    };

    let stats = sleep::run(&mut ctx).await.expect("sleep cycle runs");
    trace.fsync().await.unwrap();
    trace.shutdown().await.unwrap();

    // Reflection must have produced at least one batch and the canned
    // labels per batch.
    assert!(stats.batches >= 1, "no reflection batches: {stats:?}");
    assert!(stats.outcome_labels >= 2, "labels: {stats:?}");
    assert!(stats.preferences >= 1, "preferences: {stats:?}");
    assert!(stats.training_jobs >= 2, "training jobs: {stats:?}");

    // Re-read the trace and confirm the event types landed on disk.
    let after = replay::load_events(tmp.path()).await.unwrap();
    let mut counts = std::collections::HashMap::<&str, usize>::new();
    for ev in &after {
        let kind = match ev.payload {
            Payload::Reflection(_) => "Reflection",
            Payload::OutcomeLabel(_) => "OutcomeLabel",
            Payload::PlannerPreference(_) => "PlannerPreference",
            Payload::TrainingRun(_) => "TrainingRun",
            _ => continue,
        };
        *counts.entry(kind).or_default() += 1;
    }
    assert!(counts.get("Reflection").copied().unwrap_or(0) >= 1, "{counts:?}");
    assert!(counts.get("OutcomeLabel").copied().unwrap_or(0) >= 2, "{counts:?}");
    assert!(counts.get("PlannerPreference").copied().unwrap_or(0) >= 1, "{counts:?}");
    assert!(counts.get("TrainingRun").copied().unwrap_or(0) >= 2, "{counts:?}");

    // Suppress unused-warning on Value; the pretty-print helper here is
    // an escape hatch for debugging future regressions.
    let _ = Value::Null;
}
