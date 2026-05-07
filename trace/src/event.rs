//! Event envelope and the [`Payload`] enum covering every event type.
//!
//! Event variants and their semantics are defined in `docs/wake/trace.md`.
//! Adding fields with defaults is a minor schema bump; removing fields or
//! changing their semantics requires bumping [`crate::SCHEMA_VERSION`] major.

use std::time::Instant;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::{Action, CycleId, EpisodeId, EventId, JobId, Plan, PlanId, SCHEMA_VERSION, Sensitivity, ThreadId};

/// One entry in the trace. Serialized as a single JSON line.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Event {
    pub event_id: EventId,
    pub schema_version: u32,
    /// Monotonic nanoseconds since the writer's anchor `Instant`. Stable
    /// ordering within a single process run only.
    pub timestamp_mono_ns: u64,
    /// Wall-clock UTC, RFC3339-encoded in JSON.
    pub timestamp_wall: DateTime<Utc>,
    pub cycle_id: CycleId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<EventId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<ThreadId>,
    #[serde(flatten)]
    pub payload: Payload,
}

/// Hands out the monotonic / wall-clock pair stamped onto every event.
#[derive(Debug)]
pub struct Clock {
    anchor: Instant,
}

impl Clock {
    pub fn new() -> Self {
        Self {
            anchor: Instant::now(),
        }
    }

    pub fn stamp(&self) -> (u64, DateTime<Utc>) {
        let mono = self.anchor.elapsed().as_nanos() as u64;
        (mono, Utc::now())
    }
}

impl Default for Clock {
    fn default() -> Self {
        Self::new()
    }
}

impl Event {
    /// Build an event with a fresh `event_id` and timestamps from `clock`.
    pub fn new(
        clock: &Clock,
        cycle_id: CycleId,
        parent_id: Option<EventId>,
        thread_id: Option<ThreadId>,
        payload: Payload,
    ) -> Self {
        let (mono, wall) = clock.stamp();
        Self {
            event_id: EventId::new(),
            schema_version: SCHEMA_VERSION,
            timestamp_mono_ns: mono,
            timestamp_wall: wall,
            cycle_id,
            parent_id,
            thread_id,
            payload,
        }
    }
}

/// All known event payload variants. Adjacent-tagged so the wire format
/// preserves the `type` / data split documented in `docs/wake/trace.md`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", content = "data")]
pub enum Payload {
    // ---- Wake-emitted ------------------------------------------------------
    /// First event of a cycle. Either fresh sensor input or the `parent_id`
    /// chain back to a prior cycle's `ExecutorResult`.
    Observation(Observation),
    NeuromodSnapshot(NeuromodSnapshot),
    WorkingMemoryUpdate(WorkingMemoryUpdate),
    HippoRetrieval(HippoRetrieval),
    HippoRetrievalAnnotation(HippoRetrievalAnnotation),
    AmygdalaReadout(AmygdalaReadout),
    PlannerProposal(PlannerProposal),
    Interrupt(Interrupt),
    Override(Override),
    PlanCommit(PlanCommit),
    ExecutorCall(ExecutorCall),
    ExecutorResult(ExecutorResult),
    /// One Episode per executed plan step. Carries all three amygdala
    /// readouts (input, candidate, outcome) inline so reflection and
    /// retrieval don't need a cross-event join. Replaces `HippoWrite` as
    /// the canonical hippocampus-write event.
    EpisodeWrite(EpisodeWrite),
    /// Legacy per-cycle hippocampus write. Kept as a payload variant so
    /// older traces still parse; nothing emits this anymore. New code
    /// should produce `EpisodeWrite`.
    HippoWrite(HippoWrite),
    /// Back-fill of a `HippoWrite`'s summary/tags/entities, produced by
    /// the nap consolidation pass once the just-completed task's
    /// downstream is visible. Does not replace the original event; the
    /// hippocampus index reads the most recent annotation.
    HippoConsolidation(HippoConsolidation),
    /// Marker emitted when amygdala valence/arousal cross thresholds
    /// indicating a candidate boundary between episodes. Telemetry only
    /// in v1 — `HippoWrite` cadence is still cycle-aligned. The signal
    /// is recorded so we can calibrate thresholds before letting it drive
    /// episode chunking.
    EpisodeBoundary(EpisodeBoundary),
    CycleEnd(CycleEnd),
    AmygdalaStateCheckpoint(AmygdalaStateCheckpoint),
    NapStart(NapStart),
    NapEnd(NapEnd),

    // ---- Sleep-emitted -----------------------------------------------------
    SleepCycleStart(SleepCycleStart),
    Reflection(Reflection),
    OutcomeLabel(OutcomeLabel),
    PlannerPreference(PlannerPreference),
    /// Cross-check signal between reflection's hindsight valence and the
    /// amygdala's real-time valence at the same event. Surfaces drift
    /// between the planner's judgment and the amygdala's feeling. Both
    /// signals are learned, so this preserves the "no mechanical
    /// labeler" stance while giving us a second internal judgment.
    JudgmentDivergence(JudgmentDivergence),
    /// Per-batch accounting for reflection prompt size + eviction. Emitted
    /// once per reflection call so we can see when context pressure forced
    /// dropping context episodes, hindsight tail entries, or truncation.
    ReflectionPromptStats(ReflectionPromptStats),
    TrainingRun(TrainingRun),
    /// Marks the moment the amygdala trunk's representation space
    /// shifted (joint-train cycle that updated trunk weights, with or
    /// without shrink-and-perturb). Pairs the substrate move with
    /// downstream behavior in the next wake cycles.
    TrunkSwap(TrunkSwap),
    /// Phase boundary inside a sleep cycle (reflection / training / shy /
    /// merge). Lets the TUI show which sub-step is running and surface
    /// errors without trawling stderr. See `docs/sleep/overview.md`.
    SleepPhase(SleepPhase),
    /// Per-step progress inside a phase — training step + loss, merge
    /// quantization percentage, reflection batch counter, etc. The TUI
    /// streams these into a live plot; consumers that don't care can
    /// ignore the variant.
    SleepProgress(SleepProgress),
    SleepCycleEnd(SleepCycleEnd),
}

// ---------------------------------------------------------------------------
// Wake payloads
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Observation {
    /// Free-form channel name (e.g. `"chat"`, `"executor_result"`, `"reading"`).
    pub channel: String,
    /// Raw payload from the sensor, before structuring.
    pub raw: Value,
    /// Structured features extracted by the sensor. Schema is per-channel;
    /// see `docs/wake/sensor.md` open question on typed-vs-untyped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    pub sensitivity: Sensitivity,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuromodSnapshot {
    pub arousal: f32,
    pub mode: Mode,
    pub context_pressure: f32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Wake,
    Nap,
    Sleep,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkingMemoryUpdate {
    /// JSON-patch-shaped diff of the change. Concrete schema lives with the
    /// working memory implementation.
    pub diff: Value,
    pub plan_id: Option<PlanId>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HippoRetrieval {
    pub query: String,
    pub episode_ids: Vec<EpisodeId>,
    pub scores: Vec<f32>,
}

/// Back-fill annotation produced once we know which retrieved episodes the
/// planner actually referenced. `parent_id` points at the original
/// `HippoRetrieval`. See `docs/wake/trace.md` § Annotation events.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HippoRetrievalAnnotation {
    pub used_by_planner: Vec<EpisodeId>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AmygdalaSignal {
    /// `[-1, 1]`, signed.
    pub valence: f32,
    /// `[0, 1]`.
    pub arousal: f32,
    /// `[0, 1]`.
    pub novelty: f32,
    /// `[0, 1]`. Consulted as a gate only at external action commits.
    pub interrupt_strength: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AmygdalaReadoutKind {
    /// Readout taken after the cycle's `Observation` tokens have been ingested.
    Input,
    /// Readout taken after a candidate `(action, expected_outcome)` is fed as
    /// a hypothetical continuation.
    Candidate { idx: u32 },
    /// Readout taken after an `ExecutorResult` lands. Closes the CBT loop
    /// (stim → cand → outcome) and is recorded inline on the resulting
    /// `EpisodeWrite`. For async tools, the *next* tick's `Input` readout
    /// against the `tool_result` observation doubles as `Outcome` for the
    /// in-flight Episode — same numeric signal, two semantic roles.
    Outcome,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AmygdalaReadout {
    #[serde(flatten)]
    pub readout_kind: AmygdalaReadoutKind,
    #[serde(flatten)]
    pub signal: AmygdalaSignal,
    /// Latest RND predictor loss; surfaces the novelty-channel raw signal.
    pub rnd_loss: f32,
    /// Fingerprint of the trunk's hidden state at readout time. Passive —
    /// used by the TUI for display and by checkpoint/restore continuity
    /// tests; not load-bearing for training. Sleep-time training rebuilds
    /// hidden state by replaying the preceding event window.
    pub state_hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlannerProposal {
    /// Retry counter within a single planning engagement (0 = first pass).
    pub iteration_n: u32,
    pub candidates: Vec<Plan>,
    pub reasoning_text: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Interrupt {
    pub candidate_idx: u32,
    pub strength: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Override {
    pub candidate_idx: u32,
    /// Planner's stated justification for proceeding past the interrupt.
    pub justification: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanCommit {
    pub plan: Plan,
    pub source_proposal_id: EventId,
}

/// Tells reflection whether this dispatch advanced an external step (and
/// which one), was a synchronous helper inside a planning step, or
/// spawned a managed async job whose result will land on a later cycle.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExecutorCallKind {
    External { step_index: u32 },
    Internal,
    Async { step_index: u32, job_id: JobId },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExecutorCall {
    pub tool: String,
    pub args: Value,
    #[serde(flatten)]
    pub kind: ExecutorCallKind,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExecutorResult {
    pub tool: String,
    pub output: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorInfo>,
    pub latency_ms: u64,
    /// Set on results from managed async jobs; ties the result back to the
    /// `Async`-kind call event that spawned it. Sync results leave this `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<JobId>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErrorInfo {
    pub kind: String,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HippoWrite {
    pub episode_id: EpisodeId,
    pub summary_text: String,
    /// Opaque handle into the vector store; the trace is not the embedding's
    /// home. See `docs/wake/trace.md` § Storage.
    pub summary_embedding_ref: String,
    pub tags: Vec<String>,
    pub thread_id: Option<ThreadId>,
    /// `f(|valence|, novelty)` computed at write. Drives sleep-time replay.
    pub replay_priority: f32,
    /// `true` if this write is from a bulk import (e.g. seeded reading
    /// material) rather than a live cycle.
    pub bulk_ingested: bool,
    /// Entities mentioned in the episode. Empty at initial write —
    /// populated by the nap consolidation pass when the planner has time
    /// to extract them. Feeds the hippocampus's graph index for
    /// associative retrieval.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entities: Vec<EntityRef>,
    /// Relations between entities mentioned in the episode. Same
    /// timing as `entities` — populated at consolidation, not at the
    /// initial wake-time write.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relations: Vec<RelationRef>,
}

/// Outcome of an executed step. `Ok` carries the bounded summary text
/// already used in `recent_episodes`; `Err` carries the structured error
/// kind + message so reflection can label failure modes without re-parsing
/// raw tool output.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum EpisodeOutcome {
    Ok { summary: String, latency_ms: u64 },
    Err {
        error_kind: String,
        message: String,
        latency_ms: u64,
    },
}

/// One Episode in the trace. The unit Naomi *thinks/trains/remembers* in:
/// stimulus → reasoned action → outcome, with three amygdala readouts
/// inline. One per executed plan step (sync) or one per async settlement.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeWrite {
    pub episode_id: EpisodeId,
    /// Tick where the `ExecutorCall` was emitted. Equals the parent
    /// `cycle_id` for sync; differs for async dispatches whose result
    /// lands on a later cycle.
    pub cycle_id_dispatched: CycleId,
    pub thread_id: Option<ThreadId>,
    pub plan_id: PlanId,
    pub step_index: u32,
    /// Event id of the Observation (or prior ExecutorResult) that this
    /// Episode responds to.
    pub stimulus_event_id: EventId,
    pub action: Action,
    /// The planner's stated `because` for this step. Supervision target
    /// for the reason-head.
    pub reason: String,
    pub outcome: EpisodeOutcome,
    /// Amygdala readout taken on the stimulus.
    pub input_signal: AmygdalaSignal,
    /// Amygdala readout taken on the planner's candidate (action + reason)
    /// before execution.
    pub candidate_signal: AmygdalaSignal,
    /// Amygdala readout taken on the result. For async, this is the
    /// settlement-tick's input readout (dual-role).
    pub outcome_signal: AmygdalaSignal,
    /// Composed natural-language summary used for retrieval and the
    /// planner's `recent_episodes` view: "stim X → reasoned Y → did Z → got W".
    pub summary_text: String,
    pub summary_embedding_ref: String,
    pub tags: Vec<String>,
    /// Composite salience: f(|input|, |candidate|, |outcome|, novelty).
    /// Drives sleep replay and `recent_episodes` eviction.
    pub replay_priority: f32,
    /// True when this write is from a bulk import (e.g. seeded reading
    /// material) rather than a live cycle.
    pub bulk_ingested: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entities: Vec<EntityRef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relations: Vec<RelationRef>,
    /// Snapshot of `prompts/goals.txt` content as it stood when this
    /// Episode was finalized. The supervisory unit for reflection: with
    /// a goal present, score on goal-progress; absent, score on novelty
    /// / curiosity. Captured once per Episode so reflection is fully
    /// self-contained without a trace replay to reconstruct prompt-file
    /// state at past timestamps.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub goals_snapshot: String,
}

/// One entity referenced by an episode. `id` is a stable identifier
/// (slugified surface form for v1; a real entity-resolution pass would
/// canonicalize across episodes). `surface` is the literal phrase as it
/// appeared in the episode.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EntityRef {
    pub id: String,
    pub kind: String,
    pub surface: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RelationRef {
    pub src: String,
    pub dst: String,
    pub kind: String,
}

/// Back-fill of a `HippoWrite` produced at nap consolidation. The
/// payload mirrors the editable subset of `HippoWrite` — anything not
/// present here is left as the original write recorded.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HippoConsolidation {
    /// The episode being refined. The original `HippoWrite` event id is
    /// `parent_id`; this field is the episode id for downstream joins
    /// without re-walking the parent chain.
    pub episode_id: EpisodeId,
    pub summary_text: String,
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entities: Vec<EntityRef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relations: Vec<RelationRef>,
    /// True if the planner indicated this episode is substantively
    /// redundant with a sibling within the same task. Aliasing logic is
    /// future work; v1 records the verdict and otherwise treats the
    /// episode normally.
    #[serde(default)]
    pub redundant_alias_of: Option<EpisodeId>,
}

/// Why this boundary fired. Telemetry-only in v1 — the boundary does
/// not yet split or coalesce `HippoWrite` cadence.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryKind {
    /// `|Δvalence|` exceeded `valence_boundary_delta` between this and
    /// the previous cycle's amygdala input readout.
    HardValence,
    /// `arousal` rose above `arousal_boundary_high` between this and
    /// the previous cycle's amygdala input readout.
    HardArousal,
    /// Coalesce candidate — neither delta exceeded its threshold and
    /// `|Δvalence| + Δarousal` was below the coalesce floor. Once
    /// coalescing is wired up this flag means "do not write a new
    /// episode," but in v1 it is informational.
    SoftCoalesce,
    /// Default at warmup or the first cycle of a thread, when no prior
    /// signal exists to compute deltas against.
    Warmup,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeBoundary {
    pub kind: BoundaryKind,
    /// Delta from the previous input readout's valence to this cycle's.
    pub delta_valence: f32,
    /// Delta from the previous input readout's arousal to this cycle's.
    pub delta_arousal: f32,
    /// Current cycle's input-readout valence, copied for downstream
    /// consumers that don't want to walk back to the matching
    /// `AmygdalaReadout`.
    pub current_valence: f32,
    pub current_arousal: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CycleEnd {
    pub terminal_status: TerminalStatus,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalStatus {
    Ok,
    Aborted,
    Incomplete,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AmygdalaStateCheckpoint {
    /// Path or content-address of the trunk's hidden-state blob in
    /// `checkpoints/`. The blob itself is not inlined into the trace.
    pub state_blob_ref: String,
}

/// Beginning of a nap. Naps clear Tier 1+2 (WM, neuromod bus) but do not
/// run training; the planner emits a summary first so the post-nap WM
/// re-seeds with continuity rather than starting fresh.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NapStart {
    /// Free-form trigger string: `"context_pressure"`, `"user_request"`,
    /// `"planner_decision"`, etc.
    pub trigger_reason: String,
}

/// End of a nap. The summary text is the seed the post-nap WM re-injects
/// as a `channel: "self"` observation in the next cycle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NapEnd {
    pub summary_text: String,
}

// ---------------------------------------------------------------------------
// Sleep payloads
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SleepCycleStart {
    pub trigger_reason: String,
    pub checkpoint_ref: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Reflection {
    pub episodes: Vec<CycleId>,
    pub reasoning_text: String,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeLabelKind {
    /// Per-step RPE: did the step achieve what its `reason` said it would?
    GoalProgress,
    Valence,
    Arousal,
    Novelty,
    /// Hindsight call on whether the amygdala should have interrupted.
    InterruptShouldHaveBeen,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OutcomeLabel {
    pub subject_event_id: EventId,
    pub label_kind: OutcomeLabelKind,
    pub value: f32,
    pub rationale: String,
    /// Whether this label clears the eligibility floor for weight-level
    /// training. Mid-RPE / low-salience events stay in the trace and
    /// feed reflection but do not become training data. Defaults to
    /// `true` so events written before the field existed train as
    /// before.
    #[serde(default = "default_true")]
    pub training_eligible: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JudgmentDivergence {
    /// The wake-time event being cross-checked — typically an
    /// `AmygdalaReadout`.
    pub subject_event_id: EventId,
    /// The reflection-emitted `OutcomeLabel` whose value is the hindsight
    /// signal.
    pub label_event_id: EventId,
    /// Real-time signal at the wake event (from `AmygdalaReadout.signal`).
    pub wake_value: f32,
    /// Reflection-time hindsight value.
    pub hindsight_value: f32,
    /// `hindsight_value - wake_value`. Positive means reflection was more
    /// favorable than the amygdala's real-time reading; negative means
    /// reflection was harsher.
    pub divergence: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlannerPreference {
    pub chosen_event_id: EventId,
    pub rejected_event_id: EventId,
    pub rationale: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReflectionPromptStats {
    /// Approximate token count of the prompt actually sent (`chars / 4`).
    pub tokens_in: u32,
    /// `Tunables::batch_token_budget` at the time of the call.
    pub tokens_budget: u32,
    /// How many context episodes the eviction step dropped (0 if none).
    pub context_episodes_dropped: u32,
    /// How many hindsight cycles (across all primaries) the eviction step
    /// dropped from chain tails.
    pub hindsight_cycles_dropped: u32,
    /// Effective per-event truncation in chars after any halving.
    pub truncation_used: u32,
    /// True when the prompt was sent over budget because eviction couldn't
    /// fit it within `batch_token_budget` even at the truncation floor.
    pub over_budget: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainingRun {
    /// Logical name of the head/adapter trained (e.g. `"planner_dpo"`,
    /// `"amygdala_arousal_head"`).
    pub component: String,
    pub checkpoint_before: String,
    pub checkpoint_after: String,
}

/// Marks the moment the amygdala trunk's representation space shifted.
/// Emitted after a sleep-time joint train cycle that updated trunk
/// weights. The next wake's planner-as-reflector reads these to
/// correlate behavior changes with substrate moves — Naomi feeling
/// differently about a state today vs. yesterday after a TrunkSwap is
/// expected, after no swap it's signal.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrunkSwap {
    /// Path to the post-train trunk checkpoint.
    pub checkpoint_after: String,
    /// `true` when the same training cycle also fired shrink-and-perturb
    /// against the trunk parameters. Distinguishes "small drift from a
    /// normal sleep" from "noise injected to recover plasticity."
    pub shrink_perturb_fired: bool,
    /// Number of naomis whose RND predictor was reset after the swap.
    pub rnd_predictors_reset: u32,
}

/// One side of a sleep-phase boundary. `phase` is the orchestrator
/// stage (`reflection`, `training`, `merge`, `shy`); `head` qualifies
/// the training/merge head when relevant (`planner_dpo`,
/// `amygdala_heads`). `status` is `start | end_ok | end_err`; `note`
/// carries a one-line error or summary message.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SleepPhase {
    pub phase: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
    pub status: SleepPhaseStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SleepPhaseStatus {
    Start,
    EndOk,
    EndErr,
}

/// Streamed progress within a sleep phase. `step`/`total` describe the
/// integer cursor (training step, merge sub-step, reflection batch i/N);
/// `metrics` is a free-form bag of scalars (`loss`, `grad_norm`, `lr`,
/// `epoch`, `pct`, ...) the TUI plots. `message` carries a human-readable
/// line (e.g. `[merge] loading base on CPU`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SleepProgress {
    pub phase: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<u32>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub metrics: std::collections::BTreeMap<String, f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SleepCycleEnd {
    pub status: SleepStatus,
    pub checkpoint_ref: String,
    /// Fraction of `OutcomeLabel` events from this sleep cycle that
    /// cleared the training-eligibility floor. `None` when the cycle
    /// emitted no labels (no reflection ran or no batches qualified).
    /// Surfaces drift in the eligibility rule's selectivity over time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_eligibility_ratio: Option<f32>,
    /// Mean absolute `JudgmentDivergence.divergence` over this sleep
    /// cycle's cross-checks. `None` if no divergence events were
    /// emitted. A persistent non-zero value flags drift between the
    /// reflector's judgment and the amygdala's real-time signal —
    /// fed back into reflection's prompt at the next cycle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_abs_judgment_divergence: Option<f32>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SleepStatus {
    Ok,
    Crashed,
    RolledBack,
}

/// Convenience constructor for `Uuid` interop tests.
#[doc(hidden)]
pub fn _uuid_v4() -> Uuid {
    Uuid::new_v4()
}
