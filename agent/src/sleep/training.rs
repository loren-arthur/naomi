//! Training-job dispatcher (placeholder).
//!
//! Real training (planner DPO, amygdala heads) runs out-of-process in
//! Python (Unsloth NF4 QLoRA). The Rust sleep cycle's job is to:
//!
//! 1. Confirm reflection produced enough labels to make a training pass
//!    worthwhile.
//! 2. Emit a `TrainingRun` event per enabled head so downstream consumers
//!    (the Python trainer, dashboards) can find the work.
//! 3. Stamp before/after checkpoint refs once the trainer reports back.
//!
//! For v1 the trainer is not yet wired, so each enabled head emits a
//! `TrainingRun` with empty checkpoint refs — the trace marker exists,
//! and a future Python sidecar fills the refs when it runs.

use naomi_trace::{
    CycleId, Event, Payload, ThreadId, TrainingRun, TraceWriter, event::Clock,
};
use thiserror::Error;

use crate::sleep::reflection::ReflectionStats;

#[derive(Debug, Error)]
pub enum TrainingError {
    #[error("trace error: {0}")]
    Trace(#[from] naomi_trace::WriteError),
}

#[derive(Copy, Clone, Debug)]
pub struct TrainingConfig {
    /// Minimum preference pairs collected this cycle before we mark a
    /// planner DPO run. Below this, planner training is skipped.
    pub planner_dpo_min_pairs: usize,
    /// Minimum outcome labels before amygdala training runs.
    pub amygdala_min_labels: usize,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            planner_dpo_min_pairs: 1,
            amygdala_min_labels: 1,
        }
    }
}

#[derive(Debug, Default)]
pub struct TrainingStats {
    pub jobs_dispatched: usize,
}

pub async fn run(
    trace: &TraceWriter,
    clock: &Clock,
    cycle_id: CycleId,
    thread_id: Option<ThreadId>,
    reflection: &ReflectionStats,
    cfg: &TrainingConfig,
) -> Result<TrainingStats, TrainingError> {
    let mut stats = TrainingStats::default();

    if reflection.preferences >= cfg.planner_dpo_min_pairs {
        let ev = Event::new(
            clock,
            cycle_id,
            None,
            thread_id,
            Payload::TrainingRun(TrainingRun {
                component: "planner_dpo".into(),
                checkpoint_before: String::new(),
                checkpoint_after: String::new(),
            }),
        );
        trace.write(ev).await?;
        stats.jobs_dispatched += 1;
    }

    if reflection.outcome_labels >= cfg.amygdala_min_labels {
        let ev = Event::new(
            clock,
            cycle_id,
            None,
            thread_id,
            Payload::TrainingRun(TrainingRun {
                component: "amygdala_heads".into(),
                checkpoint_before: String::new(),
                checkpoint_after: String::new(),
            }),
        );
        trace.write(ev).await?;
        stats.jobs_dispatched += 1;
    }

    Ok(stats)
}
