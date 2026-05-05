//! Orchestrator configuration and the top-level error type.

use std::path::PathBuf;

use thiserror::Error;

use naomi_inference::{InferenceError, NaomiId};

use crate::prompts::Prompts;

#[derive(Clone, Debug)]
pub struct Config {
    pub naomi_id: NaomiId,
    /// Root for `events/`, `checkpoints/`, `prompts/` — typically
    /// `naomis/<naomi_id>` so multiple instances don't collide.
    pub data_dir: PathBuf,
    pub planner_url: String,
    pub embedder_url: String,
    pub amygdala_url: String,
    pub planner_model: String,
    pub embedder_model: String,
    pub tunables: Tunables,
    /// All planner-facing prompts. Defaults compiled in; overrides read
    /// from `data_dir/prompts/<key>.txt` at startup. Each prompt is one
    /// file so a future `edit_prompt` tool can target one at a time.
    pub prompts: Prompts,
}

/// The numerical knobs the cycle reads. Defaults are starting guesses; see
/// `docs/tunables.md`.
#[derive(Copy, Clone, Debug)]
pub struct Tunables {
    /// `interrupt_strength > INTERRUPT_THRESHOLD` triggers the soft interrupt.
    pub interrupt_threshold: f32,
    /// Cap on planner retries within one cycle.
    pub planner_retry_cap: u32,
    /// Top-K for baseline hippocampus retrieval per cycle.
    pub retrieval_top_k: usize,
    /// Trace writer's bounded queue size; saturation back-pressures the
    /// cycle rather than dropping events.
    pub trace_queue_capacity: usize,
    /// How long the pump sleeps when *all* sensors returned None on a
    /// poll round. Short — just enough to avoid a busy spin on empty
    /// polls; user-input latency is bounded by this. Cycle cadence under
    /// load is paced by planner inference, not by this value.
    pub idle_poll_interval_ms: u64,
    /// How often the `ClockSensor` heartbeats. This is the cadence of
    /// "idle thought" — the planner runs this often even when no other
    /// sensor has anything to say, so Naomi can decide on her own to
    /// nap, sleep, reflect, or research.
    pub clock_interval_ms: u64,
    /// Approximate token budget the planner is configured for. Used at
    /// the top of each cycle to compute `context_pressure` from rendered
    /// WM size: `pressure = chars/4 / budget`, clamped to `[0, 1]`. Set
    /// to the planner server's `n_ctx` (or a bit smaller, to leave room
    /// for output). Default 6000 ≈ 24KB of WM ≈ comfortable inside an
    /// 8K-context server.
    pub context_token_budget: u32,
    /// Sleep replay sampler: primary episodes per reflection batch.
    pub batch_size_primary: usize,
    /// Sleep replay sampler: context episodes per reflection batch.
    pub batch_size_context: usize,
    /// Sleep replay sampler: skip episodes whose `replay_priority` is below this.
    pub replay_priority_floor: f32,
    /// Reflection: downstream cycles included as hindsight context per episode.
    pub hindsight_horizon: usize,
    /// Reflection: cap on batches processed per sleep cycle (cost ceiling).
    pub reflection_batch_cap: usize,
    /// SHY: per-cycle multiplier on hippocampus episode `replay_priority`.
    pub shy_hippo_decay: f32,
    /// SHY: bump added to `replay_priority` when a cycle's reflection labels
    /// it high-impact (`|GoalProgress| >= shy_reinforce_threshold`).
    pub shy_reinforce_bump: f32,
    /// SHY: threshold on `|GoalProgress|` for the reinforcement bump above.
    pub shy_reinforce_threshold: f32,
}

impl Default for Tunables {
    fn default() -> Self {
        Self {
            interrupt_threshold: 0.6,
            planner_retry_cap: 3,
            retrieval_top_k: 5,
            trace_queue_capacity: 256,
            idle_poll_interval_ms: 50,
            clock_interval_ms: 30_000,
            context_token_budget: 6000,
            batch_size_primary: 1,
            batch_size_context: 3,
            replay_priority_floor: 0.0,
            hindsight_horizon: 5,
            reflection_batch_cap: 8,
            shy_hippo_decay: 0.95,
            shy_reinforce_bump: 0.1,
            shy_reinforce_threshold: 0.5,
        }
    }
}

#[derive(Debug, Error)]
pub enum OrchestratorError {
    #[error("trace error: {0}")]
    Trace(#[from] naomi_trace::WriteError),
    #[error("inference error: {0}")]
    Inference(#[from] InferenceError),
    #[error("tool error: {0}")]
    Tool(#[from] crate::executor::ToolError),
    #[error("sensor error: {0}")]
    Sensor(#[from] crate::sensor::SensorError),
    #[error("plan parse error: {0}")]
    Parse(String),
    #[error("hippocampus error: {0}")]
    Hippocampus(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}
