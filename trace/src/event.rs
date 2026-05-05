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

use crate::{CycleId, EpisodeId, EventId, Plan, PlanId, SCHEMA_VERSION, Sensitivity, ThreadId};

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
    HippoWrite(HippoWrite),
    CycleEnd(CycleEnd),
    AmygdalaStateCheckpoint(AmygdalaStateCheckpoint),
    NapStart(NapStart),
    NapEnd(NapEnd),

    // ---- Sleep-emitted -----------------------------------------------------
    SleepCycleStart(SleepCycleStart),
    Reflection(Reflection),
    OutcomeLabel(OutcomeLabel),
    PlannerPreference(PlannerPreference),
    TrainingRun(TrainingRun),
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
    pub tonic_reward: f32,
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
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AmygdalaReadout {
    #[serde(flatten)]
    pub readout_kind: AmygdalaReadoutKind,
    #[serde(flatten)]
    pub signal: AmygdalaSignal,
    /// Latest RND predictor loss; surfaces the novelty-channel raw signal.
    pub rnd_loss: f32,
    /// Hash of the trunk's hidden state at readout time. Lets reflection
    /// re-run the head MLPs without replaying the full token stream.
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
/// which one) or was a synchronous helper inside a planning step.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExecutorCallKind {
    External { step_index: u32 },
    Internal,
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
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlannerPreference {
    pub chosen_event_id: EventId,
    pub rejected_event_id: EventId,
    pub rationale: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainingRun {
    /// Logical name of the head/adapter trained (e.g. `"planner_dpo"`,
    /// `"amygdala_arousal_head"`).
    pub component: String,
    pub checkpoint_before: String,
    pub checkpoint_after: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SleepCycleEnd {
    pub status: SleepStatus,
    pub checkpoint_ref: String,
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
