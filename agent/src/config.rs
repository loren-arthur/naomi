//! Orchestrator configuration and the top-level error type.

use std::path::PathBuf;

use thiserror::Error;

use naomi_inference::{InferenceError, NaomiId};

use crate::prompts::Prompts;
use crate::sleep::training::TrainingMode;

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
    /// How sleep-time training dispatches. Defaults to `Marker` (emit
    /// trace markers, no subprocess). Flip to `Subprocess` to wire the
    /// `naomi-trainer` Python sidecar.
    pub training_mode: TrainingMode,
}

/// Reflection scope per sleep. See the doc comment on
/// `Tunables::reflection_mode`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ReflectionMode {
    /// Re-reflect on every substantive wake cycle in the trace each sleep.
    /// Default — yields a self-consistent training dataset (current-Naomi's
    /// judgment of her entire history) at the cost of growing per-sleep
    /// reflection time.
    #[default]
    Full,
    /// Reflect only on cycles produced since the most recent
    /// `SleepCycleStart`. Cheap; old judgments freeze.
    IncrementalOnly,
}

/// The numerical knobs the cycle reads. Defaults are starting guesses; see
/// `docs/tunables.md`.
#[derive(Copy, Clone, Debug)]
pub struct Tunables {
    /// `interrupt_strength > INTERRUPT_THRESHOLD` triggers the soft interrupt.
    pub interrupt_threshold: f32,
    /// Cap on planner retries within one cycle.
    pub planner_retry_cap: u32,
    /// Max output tokens per planner proposal. Must be large enough to
    /// hold Qwen3-Thinking's full `<think>...</think>` chain-of-thought
    /// plus every `<tool_call>{...}</tool_call>` block the planner
    /// intends to emit in one turn — running out mid-emission produces
    /// a truncated, unparseable proposal (no tool call, no closed think
    /// tag, the cycle treats it as Idle and the same problem repeats on
    /// the next heartbeat). On a debugging session Qwen3-Thinking can
    /// easily push past 4K tokens of reasoning before it acts.
    pub planner_max_tokens: u32,
    /// Top-K for baseline hippocampus retrieval per cycle.
    pub retrieval_top_k: usize,
    /// `α` in the retrieval salience bias `score *= 1 + α · tanh(|priority|)`,
    /// applied to both cosine and RRF-fused channels in the hippocampus.
    /// `0.0` disables the bias; `~0.5` is a reasonable starting point —
    /// modest rank-boundary lift without drowning out semantic match.
    pub retrieval_salience_weight: f32,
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
    /// 8K-context server. *Soft* signal — surfaces to the planner so it
    /// can choose to nap; does NOT block emission. The hard guard lives
    /// in `context_token_hard_cap` below.
    /// Retained for trace schema backwards compat — the cycle no
    /// longer derives a `context_pressure` signal from it. Context
    /// management is purely byte-driven via `context_token_hard_cap`
    /// and `shed_to_fit_chat`.
    #[deprecated(note = "no longer used; see context_token_hard_cap")]
    pub context_token_budget: u32,
    /// Hard cap on input tokens for a planner request: at request build
    /// time the cycle sheds items from `recent_trace` (lowest-salience
    /// first) until projected `chars/4 ≤ hard_cap`. Set this to
    /// `n_ctx − planner_max_tokens − headroom` so generation always has
    /// room. Default 11000 leaves ~4096 for output and ~1300 of slack
    /// inside a 16384-token planner. Pure mechanical guard — exists so
    /// a single huge tool result can't push a single cycle past `n_ctx`
    /// regardless of what the salience policy decided to keep.
    pub context_token_hard_cap: u32,
    /// Retained for backwards compat with on-disk configs; no longer
    /// honored. Tier-1 ring is unbounded at push time and trimmed at
    /// request-build time by `shed_to_fit_chat` against
    /// `context_token_hard_cap`.
    #[deprecated(note = "no longer used; see context_token_hard_cap")]
    pub recent_trace_cap: usize,
    /// Sleep replay sampler: primary episodes per reflection batch.
    pub batch_size_primary: usize,
    /// Sleep replay sampler: context episodes per reflection batch.
    pub batch_size_context: usize,
    /// Sleep replay sampler: skip episodes whose `replay_priority` is below this.
    pub replay_priority_floor: f32,
    /// Reflection: downstream cycles included as hindsight context per episode.
    pub hindsight_horizon: usize,
    /// Reflection: cap on batches processed per sleep cycle (cost ceiling).
    /// Honored only in `IncrementalOnly` mode; `Full` mode lifts it so
    /// every substantive cycle is reflected on each sleep.
    pub reflection_batch_cap: usize,
    /// Reflection scope per sleep:
    /// - `Full` (default): re-reflect on every substantive wake cycle in
    ///   the trace. The dataset builders take the most-recent
    ///   `OutcomeLabel`/`PlannerPreference` per subject, so each sleep
    ///   trains on current-Naomi's judgment of her entire history.
    ///   Append-only: old labels stay in the trace as audit history.
    /// - `IncrementalOnly`: only reflect on cycles produced since the
    ///   most recent `SleepCycleStart`. Cheaper; old judgments freeze.
    pub reflection_mode: ReflectionMode,
    /// SHY: per-cycle multiplier on hippocampus episode `replay_priority`.
    pub shy_hippo_decay: f32,
    /// SHY: bump added to `replay_priority` when a cycle's reflection labels
    /// it high-impact (`|GoalProgress| >= shy_reinforce_threshold`).
    pub shy_reinforce_bump: f32,
    /// SHY: threshold on `|GoalProgress|` for the reinforcement bump above.
    pub shy_reinforce_threshold: f32,

    // -- Nap consolidation (revision #1) ------------------------------------
    /// Master switch for the nap-time write-side consolidation pass. When
    /// off, nap retains its prior summary-then-clear behavior.
    pub nap_consolidation_enabled: bool,
    /// How many of the most-recent same-thread episodes the consolidation
    /// pass shows the planner per nap. Bounded to keep nap latency low.
    pub nap_consolidation_neighbor_k: usize,
    /// Token budget for the consolidation prompt + response. Keeps a
    /// pathological planner reply from stretching the nap.
    pub nap_consolidation_max_tokens: u32,

    // -- Episode boundaries (revision #2) -----------------------------------
    /// `|Δvalence|` between this and the previous cycle's input readout
    /// above which a `BoundaryKind::HardValence` fires.
    pub valence_boundary_delta: f32,
    /// Crossing this `arousal` threshold upward fires a
    /// `BoundaryKind::HardArousal`.
    pub arousal_boundary_high: f32,
    /// `|Δvalence| + Δarousal` below this floor (in absolute value) marks
    /// the cycle as a `BoundaryKind::SoftCoalesce` candidate.
    pub episode_coalesce_floor: f32,
    /// Cycles before boundary detection is trusted; under warmup every
    /// cycle is `BoundaryKind::Warmup`.
    pub boundary_warmup_cycles: u32,

    // -- Graph-aware retrieval (revision #4) --------------------------------
    /// PPR damping factor (`α` in PageRank). Higher = stay closer to
    /// the seed nodes; lower = explore further.
    pub ppr_damping: f32,
    /// Maximum hops the bounded PPR is allowed to walk from seed entities.
    pub ppr_hops: u32,
    /// RRF rank-fusion constant. Larger = flatter contribution from
    /// later-ranked items in each channel.
    pub rrf_k: u32,
    /// Top-K episodes pulled from the graph channel before fusion.
    pub graph_channel_topk: usize,

    // -- Training eligibility (revision #5) ---------------------------------
    /// `|GoalProgress|` floor for an outcome label to be considered
    /// training-eligible.
    pub rpe_train_floor: f32,
    /// `|wake_amygdala_valence|` floor for the cycle to clear the
    /// salience half of the eligibility AND.
    pub valence_train_floor: f32,
    /// Cycles before the amygdala valence head is trusted enough for the
    /// cross-check (#3) to influence DPO weighting and prompt feedback.
    pub amygdala_warmup_cycles: u32,

    // -- Reflection-time context management ---------------------------------
    /// Uniform per-event truncation applied by reflection's prompt builder
    /// to free-form text fields (Observation.raw, ExecutorCall.args,
    /// ExecutorResult.output, PlannerProposal.reasoning_text,
    /// Override.justification). No per-kind tiers — wake-side tools should
    /// target output ≤ this size (e.g. `read_doc_chunk`'s default).
    pub event_truncation_chars: usize,
    /// Floor for the dynamic-eviction step that halves truncation when a
    /// batch is over `batch_token_budget`. Truncation never drops below
    /// this; if budget is still busted at the floor, a `ReflectionPromptStats`
    /// event flags the over-budget call rather than dropping primaries.
    pub event_truncation_min_chars: usize,
    /// Reflection batch token budget (approximate, `chars / 4`). Enforced
    /// by `render_prompt` via context-then-hindsight-then-truncation eviction.
    pub batch_token_budget: usize,
}

impl Default for Tunables {
    #[allow(deprecated)]
    fn default() -> Self {
        Self {
            interrupt_threshold: 0.6,
            planner_retry_cap: 3,
            planner_max_tokens: 4096,
            retrieval_top_k: 5,
            retrieval_salience_weight: 0.5,
            trace_queue_capacity: 256,
            idle_poll_interval_ms: 50,
            clock_interval_ms: 30_000,
            context_token_budget: 6000,
            context_token_hard_cap: 11000,
            recent_trace_cap: 32,
            batch_size_primary: 1,
            batch_size_context: 3,
            replay_priority_floor: 0.0,
            hindsight_horizon: 5,
            reflection_batch_cap: 8,
            reflection_mode: ReflectionMode::default(),
            shy_hippo_decay: 0.95,
            shy_reinforce_bump: 0.1,
            shy_reinforce_threshold: 0.5,

            nap_consolidation_enabled: true,
            nap_consolidation_neighbor_k: 6,
            nap_consolidation_max_tokens: 1024,

            valence_boundary_delta: 0.4,
            arousal_boundary_high: 0.7,
            episode_coalesce_floor: 0.1,
            boundary_warmup_cycles: 32,

            ppr_damping: 0.85,
            ppr_hops: 2,
            rrf_k: 60,
            graph_channel_topk: 10,

            rpe_train_floor: 0.3,
            valence_train_floor: 0.3,
            amygdala_warmup_cycles: 64,

            event_truncation_chars: 1600,
            event_truncation_min_chars: 200,
            batch_token_budget: 100_000,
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
