//! Sleep cycle end-to-end with the real `naomi-trainer` subprocess.
//!
//! Skipped if the trainer venv hasn't been set up. With it set up, this
//! runs the full pipeline against the captured trace:
//!
//!   replay → reflection (canned judge) → trainer subprocess (mock mode)
//!   → SHY decay
//!
//! and asserts:
//!
//! - `TrainingRun` events on disk carry non-empty `checkpoint_after`.
//! - The referenced checkpoint dirs exist with the expected files
//!   (`meta.json`, the mode marker).

use std::path::{Path, PathBuf};

use async_trait::async_trait;
use naomi_inference::{
    ChatCompletionRequest, ChatCompletionResponse, InferenceError, NaomiId, ReflectionJudge, Usage,
};
use naomi_orchestrator::sleep::training::TrainingMode;
use naomi_orchestrator::sleep::{self, SleepCtx, replay};
use naomi_orchestrator::{InMemoryHippocampus, Tunables};
use naomi_trace::{CycleId, Payload, TraceWriter, event::Clock};

const REPO: &str = "/home/loren/repo/naomi";

fn trainer_binary() -> Option<PathBuf> {
    let p = Path::new(REPO).join("services/trainer/.venv/bin/naomi-trainer");
    p.exists().then_some(p)
}

struct PromptScrapingJudge;

fn extract_event_id_for_kind(prompt: &str, kind: &str) -> Option<String> {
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
                {"target_event_id": amygdala, "label_kind": "valence", "value": 0.4, "rationale": "x"},
                {"target_event_id": commit, "label_kind": "goal_progress", "value": 0.8, "rationale": "x"}
            ],
            "preferences": [
                {"chosen_event_id": commit, "rejected_event_id": amygdala, "rationale": "x"}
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
async fn sleep_runs_real_trainer_subprocess_in_mock_mode() {
    let Some(trainer) = trainer_binary() else {
        eprintln!(
            "skipping: {}/services/trainer/.venv not found. Run `cd services/trainer && python -m venv .venv && .venv/bin/pip install -e .[dev]` to set it up.",
            REPO
        );
        return;
    };

    let src = Path::new(REPO).join("naomi-data");
    let events_dir = src.join("events");
    if !events_dir.exists() {
        eprintln!("skipping: no captured trace at {}", src.display());
        return;
    }
    let has_files = std::fs::read_dir(&events_dir)
        .map(|mut rd| rd.next().is_some())
        .unwrap_or(false);
    if !has_files {
        eprintln!("skipping: captured trace dir empty");
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    copy_trace(&src, tmp.path()).await;

    let trace = TraceWriter::open(tmp.path(), 64).await.unwrap();
    let clock = Clock::new();
    let mut hippo = InMemoryHippocampus::new(1024);
    let tunables = Tunables {
        reflection_batch_cap: 1,
        ..Default::default()
    };
    let judge = PromptScrapingJudge;

    // Use a fresh sleep_cycle_id so we can filter the trace's
    // TrainingRun events to just the ones produced by *this* run.
    // The captured trace may include stale TrainingRun events from
    // earlier integration runs whose checkpoint paths no longer exist.
    let this_cycle = CycleId::new();
    let mut ctx = SleepCtx {
        naomi_id: NaomiId::new(),
        data_dir: tmp.path(),
        clock: &clock,
        trace: &trace,
        judge: &judge,
        hippo: &mut hippo,
        tunables: &tunables,
        training_mode: TrainingMode::Subprocess {
            binary: trainer,
            mode: "mock".into(),
        },
        supervisor: None,
        thread_id: None,
        cycle_id: this_cycle,
        personality: "",
    };

    let stats = sleep::run(&mut ctx).await.expect("sleep cycle runs");
    trace.fsync().await.unwrap();
    trace.shutdown().await.unwrap();

    assert!(stats.training_jobs >= 2, "stats: {stats:?}");
    assert_eq!(
        stats.training_succeeded, stats.training_jobs,
        "all trainer subprocesses should succeed in mock mode: {stats:?}"
    );

    // Walk the trace; every TrainingRun *we just produced* must have a
    // non-empty checkpoint_after that points to an actual directory.
    let after = replay::load_events(tmp.path()).await.unwrap();
    let mut checked = 0;
    for ev in &after {
        if ev.cycle_id != this_cycle {
            continue;
        }
        if let Payload::TrainingRun(run) = &ev.payload {
            assert!(
                !run.checkpoint_after.is_empty(),
                "TrainingRun({}) had empty checkpoint_after",
                run.component
            );
            let dir = Path::new(&run.checkpoint_after);
            assert!(dir.exists(), "checkpoint dir missing: {dir:?}");
            let meta = dir.join("meta.json");
            assert!(meta.exists(), "meta.json missing at: {meta:?}");
            let body = tokio::fs::read_to_string(&meta).await.unwrap();
            let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
            assert_eq!(
                parsed.get("component").and_then(|v| v.as_str()),
                Some(run.component.as_str())
            );
            assert_eq!(parsed.get("mode").and_then(|v| v.as_str()), Some("mock"));
            checked += 1;
        }
    }
    assert!(checked >= 2, "expected at least 2 TrainingRun events");
}
