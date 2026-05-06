//! Training-job dispatcher.
//!
//! Real training is out-of-process Python (`services/trainer/`,
//! Unsloth NF4 QLoRA). This module:
//!
//! 1. Decides whether each head has enough labels to train.
//! 2. Spawns the trainer as a subprocess (`naomi-trainer train …`).
//! 3. Parses the trainer's JSON stdout and stamps the resulting
//!    checkpoint path into the `TrainingRun.checkpoint_after` field.
//!
//! Modes:
//! - [`TrainingMode::Disabled`]: emit no `TrainingRun` events. For
//!   tests of the rest of the sleep pipeline.
//! - [`TrainingMode::Marker`]: emit `TrainingRun` events with empty
//!   checkpoint refs. Old behaviour — useful when the trainer venv
//!   isn't installed yet.
//! - [`TrainingMode::Subprocess { binary, mode }`]: invoke
//!   `naomi-trainer train --mode {mock,unsloth} …` and parse the
//!   resulting checkpoint dir. `mode = "mock"` is fast and
//!   GPU-free; `mode = "unsloth"` runs the real fine-tune.

use std::path::PathBuf;
use std::process::Stdio;

use naomi_inference::NaomiId;
use naomi_trace::{CycleId, Event, Payload, ThreadId, TrainingRun, TraceWriter, event::Clock};
use thiserror::Error;
use tokio::process::Command;
use tracing::{info, warn};

use crate::sleep::reflection::ReflectionStats;

#[derive(Debug, Error)]
pub enum TrainingError {
    #[error("trace error: {0}")]
    Trace(#[from] naomi_trace::WriteError),
    #[error("trainer subprocess failed: {0}")]
    Subprocess(String),
    #[error("trainer output was not parseable JSON: {0}")]
    Parse(String),
}

/// What `training::run` should do for each enabled head.
#[derive(Clone, Debug)]
pub enum TrainingMode {
    /// Skip the phase entirely.
    Disabled,
    /// Emit `TrainingRun` events with empty refs (no subprocess).
    Marker,
    /// Spawn `naomi-trainer train …` and stamp the produced checkpoint.
    Subprocess {
        /// Path to the `naomi-trainer` executable. Typically
        /// `services/trainer/.venv/bin/naomi-trainer`.
        binary: PathBuf,
        /// `"mock"` for plumbing tests, `"unsloth"` for real training.
        mode: String,
    },
}

impl Default for TrainingMode {
    fn default() -> Self {
        Self::Marker
    }
}

#[derive(Clone, Debug)]
pub struct TrainingConfig {
    pub mode: TrainingMode,
    /// Minimum preference pairs collected this cycle before planner
    /// DPO runs. Below this, the planner head is skipped.
    pub planner_dpo_min_pairs: usize,
    /// Minimum outcome labels before amygdala-heads training runs.
    pub amygdala_min_labels: usize,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            mode: TrainingMode::default(),
            planner_dpo_min_pairs: 1,
            amygdala_min_labels: 1,
        }
    }
}

#[derive(Debug, Default)]
pub struct TrainingStats {
    pub jobs_dispatched: usize,
    pub jobs_succeeded: usize,
}

pub async fn run(
    trace: &TraceWriter,
    clock: &Clock,
    naomi_id: NaomiId,
    data_dir: &std::path::Path,
    cycle_id: CycleId,
    thread_id: Option<ThreadId>,
    reflection: &ReflectionStats,
    cfg: &TrainingConfig,
) -> Result<TrainingStats, TrainingError> {
    let mut stats = TrainingStats::default();
    if matches!(cfg.mode, TrainingMode::Disabled) {
        return Ok(stats);
    }

    let planner_eligible = reflection.preferences >= cfg.planner_dpo_min_pairs;
    let amygdala_eligible = reflection.outcome_labels >= cfg.amygdala_min_labels;

    if planner_eligible {
        let after = run_one(
            cfg,
            "planner_dpo",
            data_dir,
            naomi_id,
            cycle_id,
        )
        .await;
        emit_training_run(trace, clock, cycle_id, thread_id, "planner_dpo", &after).await?;
        stats.jobs_dispatched += 1;
        if after.is_some() {
            stats.jobs_succeeded += 1;
        }
    }

    if amygdala_eligible {
        let after = run_one(
            cfg,
            "amygdala_heads",
            data_dir,
            naomi_id,
            cycle_id,
        )
        .await;
        emit_training_run(trace, clock, cycle_id, thread_id, "amygdala_heads", &after).await?;
        stats.jobs_dispatched += 1;
        if after.is_some() {
            stats.jobs_succeeded += 1;
        }
    }

    Ok(stats)
}

async fn run_one(
    cfg: &TrainingConfig,
    component: &str,
    data_dir: &std::path::Path,
    naomi_id: NaomiId,
    cycle_id: CycleId,
) -> Option<String> {
    match &cfg.mode {
        TrainingMode::Disabled | TrainingMode::Marker => None,
        TrainingMode::Subprocess { binary, mode } => {
            match invoke_trainer(binary, mode, component, data_dir, naomi_id, cycle_id).await {
                Ok(path) => Some(path),
                Err(err) => {
                    warn!(
                        component = component,
                        error = %err,
                        "trainer subprocess failed; emitting TrainingRun without checkpoint",
                    );
                    None
                }
            }
        }
    }
}

async fn invoke_trainer(
    binary: &std::path::Path,
    mode: &str,
    component: &str,
    data_dir: &std::path::Path,
    naomi_id: NaomiId,
    cycle_id: CycleId,
) -> Result<String, TrainingError> {
    info!(
        binary = %binary.display(),
        component = component,
        mode = mode,
        "spawning trainer",
    );
    let output = Command::new(binary)
        .arg("train")
        .arg("--component")
        .arg(component)
        .arg("--trace-dir")
        .arg(data_dir)
        .arg("--naomi-id")
        .arg(naomi_id.to_string())
        .arg("--sleep-cycle-id")
        .arg(cycle_id.to_string())
        .arg("--mode")
        .arg(mode)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| TrainingError::Subprocess(e.to_string()))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(TrainingError::Subprocess(format!(
            "exit={} stderr={}",
            output.status,
            stderr.trim()
        )));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    // The CLI prints exactly one JSON object on stdout. Be tolerant of
    // any trailing whitespace or pip-installed pre-banner: take the
    // last non-empty line.
    let line = stdout
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .next_back()
        .ok_or_else(|| TrainingError::Parse("trainer wrote no stdout".into()))?;
    let value: serde_json::Value =
        serde_json::from_str(line).map_err(|e| TrainingError::Parse(e.to_string()))?;
    let path = value
        .get("checkpoint_dir")
        .and_then(|v| v.as_str())
        .ok_or_else(|| TrainingError::Parse(format!("no checkpoint_dir in: {value}")))?;
    Ok(path.to_string())
}

async fn emit_training_run(
    trace: &TraceWriter,
    clock: &Clock,
    cycle_id: CycleId,
    thread_id: Option<ThreadId>,
    component: &str,
    checkpoint_after: &Option<String>,
) -> Result<(), TrainingError> {
    let ev = Event::new(
        clock,
        cycle_id,
        None,
        thread_id,
        Payload::TrainingRun(TrainingRun {
            component: component.to_string(),
            checkpoint_before: String::new(),
            checkpoint_after: checkpoint_after.clone().unwrap_or_default(),
        }),
    );
    trace.write(ev).await?;
    Ok(())
}
