//! Working memory — the small mutable state across cycles.
//!
//! See `docs/wake/working_memory.md`. WM is owned by the cycle driver;
//! the planner reads it via a render-to-text helper; the orchestrator
//! mutates it in response to events. v1 holds at most one active plan;
//! the API leaves room for `Vec<Plan>` without changing call sites.

use std::collections::{HashMap, VecDeque};

use naomi_inference::{ChatMessage, ToolCall, ToolCallFunction};
use naomi_trace::{
    Action, AmygdalaSignal, CycleId, ErrorInfo, EventId, JobId, Observation, Plan, PlanId, Step,
};
use serde_json::Value;
use uuid::Uuid;

/// Per-step lifecycle state. The cursor still names the next-to-dispatch
/// index, but `step_states` is the source of truth for "is the plan
/// done?" and "is this step claimed?". Sync dispatch transitions a
/// step `Ready → Done` in one call; async dispatch transitions
/// `Ready → Pending → Done` across cycles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepState {
    Ready,
    Pending(JobId),
    Done,
}

#[derive(Clone, Debug)]
pub struct Conversation {
    pub turns: VecDeque<Message>,
    pub max_turns: usize,
}

#[derive(Clone, Debug)]
pub struct Message {
    pub role: Role,
    pub text: String,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Role {
    User,
    Naomi,
    System,
}

#[derive(Clone, Debug)]
pub struct RetrievedSlot {
    pub content: String,
    pub score: f32,
}

/// One finalized Episode summary held in the planner-visible ring. Eviction
/// is salience-tiered, not FIFO: emotionally significant episodes hold their
/// slot longer so the planner doesn't lose the high-arousal context first.
#[derive(Clone, Debug)]
pub struct RecentEpisode {
    pub summary: String,
    /// `f(|input|, |candidate|, |outcome|)` taken on the three readouts at
    /// finalization. Drives eviction priority.
    pub abs_valence: f32,
    /// Ticks since this Episode was recorded. Incremented every
    /// `record_episode` call. Used as the recency-bonus term in eviction.
    pub tick_age: u32,
}

/// Captured at Async dispatch, finalized at result settlement. Survives
/// nap (in-flight jobs aren't cancelled by nap clearing). Replaced
/// implicitly on plan replacement only via `KillJobTool`; orphan
/// completions whose dispatch tick was replanned away still write Episodes
/// — they just don't transition any `step_states` entry.
#[derive(Clone, Debug)]
pub struct PendingEpisode {
    pub cycle_id_dispatched: CycleId,
    pub stimulus_event_id: EventId,
    pub plan_id: PlanId,
    pub step_index: u32,
    pub action: Action,
    pub reason: String,
    pub input_signal: AmygdalaSignal,
    pub candidate_signal: AmygdalaSignal,
    /// Native tool_call_id the planner emitted for this dispatch. Used at
    /// settlement to push the matching `ToolResult` into the trace ring so
    /// the next-cycle render shows a properly-keyed `tool` chat turn.
    pub tool_call_id: String,
}

/// One projection of a recent trace event into the planner's live conversation
/// view. Rendered as a chat turn (user / assistant / tool) by
/// `render_as_chat`. The ring holds these in order, oldest to newest, capped
/// by `shed_to_fit_chat` at request build time. Older / lower-salience
/// items drop out of the prompt
/// entirely — Naomi has to use `deep_recall` to bring them back. Cleared
/// on nap.
/// Per-item amygdala Δ recorded against a `TracedItem` at push time.
/// Drives salience-tiered eviction in `recent_trace`: items whose
/// consumption swung the amygdala the most hold their slot longer than
/// boring ones. `None` until the cycle's relevant readout lands and
/// back-attaches it (mirrors the existing `attach_observation_deltas`
/// pattern for `SensorObs`).
#[derive(Clone, Debug)]
pub enum TracedItem {
    /// A chat-channel observation from the user. Rendered as a `user`
    /// chat turn carrying the text body. `delta` carries the per-obs
    /// Δ for the chat observation, attached the same cycle.
    UserMessage {
        text: String,
        delta: Option<AmygdalaSignal>,
    },
    /// A non-chat sensor observation (clock heartbeat, ipc message,
    /// process status, retrieval result the cycle injected, etc).
    /// Rendered inline in the next user turn alongside other obs from
    /// the same tick. `delta` is the per-obs amygdala Δ.
    SensorObs {
        channel: String,
        raw: Value,
        delta: Option<AmygdalaSignal>,
    },
    /// A planner emission: assistant content + the tool_calls that
    /// turn issued (zero or more). Rendered as one `assistant` chat
    /// turn with native `tool_calls`. `delta` is the candidate-readout
    /// Δ (`candidate − input`) — how much the planner's emission moved
    /// the amygdala beyond the bundle that triggered it.
    AssistantTurn {
        content: String,
        tool_calls: Vec<TracedToolCall>,
        delta: Option<AmygdalaSignal>,
    },
    /// An executor result settled this turn (sync or async). Rendered as
    /// a `tool` chat turn keyed by `call_id`. `delta` is the outcome-
    /// readout Δ (`outcome − candidate`) — how much the result moved
    /// the amygdala from the state it was in when the plan committed.
    ToolResult {
        call_id: String,
        tool: String,
        output: Value,
        error: Option<ErrorInfo>,
        delta: Option<AmygdalaSignal>,
    },
    /// A hippocampus retrieval the cycle issued. Rendered as a leading
    /// `user` turn ("# recalled context") on the next emission, so the
    /// planner sees what got pulled from memory before deciding.
    /// `delta` is the post-retrieval Δ if the cycle measured it.
    HippoRecall {
        query: String,
        hits: Vec<HippoRecallHit>,
        delta: Option<AmygdalaSignal>,
    },
}

impl TracedItem {
    /// Salience for eviction: `|Δvalence|` if the cycle attached a
    /// readout, else 0. Returning 0 means the item falls back to pure
    /// recency under the salience-tiered formula — appropriate for
    /// items pushed before their readout is available, which only
    /// matters during the brief in-cycle window before back-attach.
    pub fn abs_valence(&self) -> f32 {
        let d = match self {
            TracedItem::UserMessage { delta, .. } => delta.as_ref(),
            TracedItem::SensorObs { delta, .. } => delta.as_ref(),
            TracedItem::AssistantTurn { delta, .. } => delta.as_ref(),
            TracedItem::ToolResult { delta, .. } => delta.as_ref(),
            TracedItem::HippoRecall { delta, .. } => delta.as_ref(),
        };
        d.map(|s| s.valence.abs()).unwrap_or(0.0)
    }

    /// Mutable handle to the item's optional Δ slot. Used by the
    /// cycle's back-attach helpers when a relevant readout lands.
    pub fn delta_mut(&mut self) -> &mut Option<AmygdalaSignal> {
        match self {
            TracedItem::UserMessage { delta, .. } => delta,
            TracedItem::SensorObs { delta, .. } => delta,
            TracedItem::AssistantTurn { delta, .. } => delta,
            TracedItem::ToolResult { delta, .. } => delta,
            TracedItem::HippoRecall { delta, .. } => delta,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TracedToolCall {
    pub id: String,
    pub name: String,
    /// JSON-encoded arguments, exactly as the model emitted them. Round-tripped
    /// when we echo the assistant turn back to the model.
    pub arguments: String,
}

#[derive(Clone, Debug)]
pub struct HippoRecallHit {
    pub episode_id: String,
    pub score: f32,
    pub summary: String,
}

#[derive(Clone, Debug)]
pub struct WorkingMemory {
    /// All observations from the current tick. Cleared at the top of each
    /// cycle and repopulated by `apply_observation` calls for every member
    /// of the bundle the pump handed in. The planner sees the whole list
    /// rendered as `## current observations`, so a clock heartbeat that
    /// arrives alongside a chat line doesn't disappear.
    pub current_observations: Vec<Observation>,
    /// Per-obs amygdala Δ from this tick's bundle. Populated by the cycle
    /// after taking before/after readouts around each consume; rendered
    /// alongside each observation so the planner can see "the chat line
    /// caused +0.4 valence; the heartbeat caused 0.0" rather than a single
    /// integrated reading. Empty when the cycle hasn't computed deltas yet
    /// (initial state / first tick of a fresh process).
    pub current_observation_deltas: Vec<AmygdalaSignal>,
    pub active_plan: Option<Plan>,
    pub cursor: usize,
    /// Shadow lifecycle for each step in `active_plan`. Length matches
    /// `active_plan.steps`; reset on plan commit. Populated by the cycle
    /// driver when async dispatch lands; today only `Ready` and `Done`
    /// values appear, mirroring the cursor.
    pub step_states: Vec<StepState>,
    /// Salience-tiered ring of recently-finalized Episodes. Replaces the
    /// older `recent_outcomes: VecDeque<String>`. Eviction minimizes
    /// `abs_valence + β · 1/(1 + tick_age)`: high-salience entries hold
    /// their slot, and among ties the *older* entry drops first because
    /// `1/(1+tick_age)` is larger for newer items, biasing the score up.
    pub recent_episodes: VecDeque<RecentEpisode>,
    pub retrieved: Vec<RetrievedSlot>,
    pub conversation: Conversation,
    pub recent_episodes_cap: usize,
    /// Eviction tradeoff: small β → salience dominates; large β → FIFO.
    pub salience_eviction_beta: f32,
    /// In-flight Async dispatches that haven't settled yet. Keyed by
    /// `JobId`. The cycle uses these at result-settlement time to
    /// reconstruct the prior Episode. Survives nap (jobs keep running).
    pub pending_episodes: HashMap<JobId, PendingEpisode>,
    /// Most recent committed plan's candidate-readout signal. Carried so
    /// each step's Episode can attach the candidate readout that
    /// motivated the plan. Reset on plan commit.
    pub last_candidate_signal: Option<AmygdalaSignal>,
    /// Previous cycle's input-readout signal, used to compute Δvalence
    /// and Δarousal for episode-boundary detection. Survives nap clears
    /// — boundary detection should track salience inflections across
    /// task resets, not reset along with them. Not rendered to the
    /// planner; this is orchestrator-only state.
    pub last_input_signal: Option<AmygdalaSignal>,
    /// Cycles seen since startup. Used to gate boundary detection
    /// behind a warmup window. Survives nap clears for the same reason
    /// as `last_input_signal`.
    pub cycles_seen: u32,
    /// Tier-1 ring of recent trace events projected as chat turns. The
    /// renderer walks this oldest-to-newest each cycle and emits the
    /// corresponding `ChatMessage`s. Unbounded at push time; trimmed
    /// at request-build time by `shed_to_fit_chat` using salience-
    /// weighted eviction (`abs_valence + β · 1/(1 + age)`). Cleared on
    /// nap.
    pub recent_trace: VecDeque<TracedItem>,
    /// Native tool_call_ids for the steps of `active_plan`, indexed
    /// parallel to `Plan.steps`. Set by the cycle right after
    /// `apply_plan_commit`; used to key `ToolResult` ring entries back to
    /// the assistant turn that emitted them. Cleared on plan replacement /
    /// nap.
    pub active_call_ids: Vec<String>,
}

impl Default for WorkingMemory {
    fn default() -> Self {
        Self {
            current_observations: Vec::new(),
            current_observation_deltas: Vec::new(),
            active_plan: None,
            cursor: 0,
            step_states: Vec::new(),
            recent_episodes: VecDeque::with_capacity(8),
            retrieved: Vec::new(),
            conversation: Conversation {
                turns: VecDeque::with_capacity(32),
                max_turns: 32,
            },
            recent_episodes_cap: 8,
            salience_eviction_beta: 0.25,
            pending_episodes: HashMap::new(),
            last_candidate_signal: None,
            last_input_signal: None,
            cycles_seen: 0,
            recent_trace: VecDeque::with_capacity(32),
            active_call_ids: Vec::new(),
        }
    }
}

impl WorkingMemory {
    /// Wipe the per-tick observation slot. The cycle calls this once at
    /// the top of each tick before applying the bundle, so a stale
    /// observation from the prior cycle never bleeds into rendering.
    pub fn clear_current_observations(&mut self) {
        self.current_observations.clear();
        self.current_observation_deltas.clear();
    }

    /// Install the per-obs Δ vector for this tick AND attach each Δ to
    /// the matching `TracedItem` (UserMessage / SensorObs) at the tail
    /// of `recent_trace`. The cycle calls this once after taking the
    /// bundle's anchor + per-obs after-readouts; the attach is what
    /// makes the Δs available to salience-tiered eviction. Length must
    /// match `current_observations`; mismatched lengths leave the
    /// vector empty (rendering simply omits the Δ columns).
    pub fn set_observation_deltas(&mut self, deltas: Vec<AmygdalaSignal>) {
        if deltas.len() == self.current_observations.len() {
            self.current_observation_deltas = deltas;
            self.attach_observation_deltas();
        } else {
            self.current_observation_deltas.clear();
        }
    }

    pub fn apply_observation(&mut self, obs: &Observation) {
        self.current_observations.push(obs.clone());
        // Tier-1: project the obs into the live conversation ring. Chat
        // observations become user turns; everything else becomes a sensor
        // obs the renderer collates into the next user turn. Δ is filled
        // in later by `attach_observation_deltas` once the cycle has
        // after-readouts.
        //
        // Excluded channels:
        // * `process_status` — folded into the open `tool` chat turn for
        //   the async call instead of surfacing as a separate sensor
        //   reading. Saves the model from seeing redundant "still running"
        //   signals out-of-band from the call it dispatched.
        // * `tool_result` — the cycle pushes a properly-keyed `ToolResult`
        //   ring entry from `finalize_pending_episode` instead, so the
        //   `tool` turn lines up with the assistant's tool_call. Pushing
        //   here too would double-render the same outcome.
        match obs.channel.as_str() {
            "chat" => {
                if let Some(text) = obs.raw.get("text").and_then(|v| v.as_str()) {
                    self.push_traced(TracedItem::UserMessage {
                        text: text.to_string(),
                        delta: None,
                    });
                }
            }
            "process_status" | "tool_result" => {}
            _ => {
                self.push_traced(TracedItem::SensorObs {
                    channel: obs.channel.clone(),
                    raw: obs.raw.clone(),
                    delta: None,
                });
            }
        }
        match obs.channel.as_str() {
            "chat" => {
                if let Some(text) = obs.raw.get("text").and_then(|v| v.as_str()) {
                    self.push_turn(Message {
                        role: Role::User,
                        text: text.to_string(),
                    });
                }
            }
            "tool_result" => {
                // Async job completion. Find the step Pending on this
                // job_id and mark it Done. The Episode itself is finalized
                // by `cycle::finalize_pending_episode` after this tick's
                // Input readout (which doubles as the prior Episode's
                // outcome readout) — that's where `recent_episodes` gets
                // the entry.
                if let Some(job_id) = obs
                    .raw
                    .get("job_id")
                    .and_then(|v| v.as_str())
                    .and_then(|s| Uuid::parse_str(s).ok())
                    .map(JobId)
                {
                    for slot in self.step_states.iter_mut() {
                        if matches!(slot, StepState::Pending(j) if *j == job_id) {
                            *slot = StepState::Done;
                            break;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub fn apply_plan_commit(&mut self, plan: Plan) {
        self.step_states = vec![StepState::Ready; plan.steps.len()];
        self.active_plan = Some(plan);
        self.cursor = 0;
        self.active_call_ids.clear();
        // candidate signal is set separately by the cycle when it takes
        // the candidate readout that produced this commit
    }

    /// Mark the current cursor's step Done after a sync ExecutorResult.
    /// The Episode for the step is finalized separately via
    /// `record_episode` once the cycle has the Outcome readout.
    pub fn mark_cursor_done(&mut self) {
        if let Some(slot) = self.step_states.get_mut(self.cursor) {
            *slot = StepState::Done;
        }
        self.cursor += 1;
    }

    /// Push a finalized Episode summary into `recent_episodes` with its
    /// salience tag. Ages all existing entries by one tick, then evicts
    /// to cap by minimizing `abs_valence + β · 1/(1 + tick_age)` —
    /// salience dominates; among ties, the older entry drops first.
    pub fn record_episode(&mut self, summary: String, abs_valence: f32) {
        for e in self.recent_episodes.iter_mut() {
            e.tick_age = e.tick_age.saturating_add(1);
        }
        self.recent_episodes.push_back(RecentEpisode {
            summary,
            abs_valence,
            tick_age: 0,
        });
        while self.recent_episodes.len() > self.recent_episodes_cap {
            let beta = self.salience_eviction_beta;
            let (idx, _) = self
                .recent_episodes
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let sa = a.abs_valence + beta * (1.0 / (1.0 + a.tick_age as f32));
                    let sb = b.abs_valence + beta * (1.0 / (1.0 + b.tick_age as f32));
                    sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();
            self.recent_episodes.remove(idx);
        }
    }

    pub fn capture_pending_episode(&mut self, job_id: JobId, pending: PendingEpisode) {
        self.pending_episodes.insert(job_id, pending);
    }

    pub fn take_pending_episode(&mut self, job_id: JobId) -> Option<PendingEpisode> {
        self.pending_episodes.remove(&job_id)
    }

    /// Mark a step as awaiting an async job completion and advance the
    /// cursor past it. Subsequent `next_step` calls will return the
    /// following `Ready` step (if any), letting the planner schedule
    /// independent work while the job runs.
    pub fn mark_step_pending(&mut self, step_index: usize, job_id: JobId) {
        if let Some(slot) = self.step_states.get_mut(step_index) {
            *slot = StepState::Pending(job_id);
        }
        if self.cursor == step_index {
            self.cursor += 1;
        }
    }

    /// Push a free-form breadcrumb into `recent_episodes` without
    /// touching cursor or step state. Used for notes the planner needs
    /// to see immediately that don't correspond to a completed Episode
    /// — e.g. an async-spawn note pointing at log paths before the
    /// first `process_status` tick. Tagged at zero valence so it
    /// evicts before any real outcome under salience pressure.
    pub fn push_outcome(&mut self, text: String) {
        self.record_episode(text, 0.0);
    }

    /// Append a `TracedItem` to the live conversation ring. No
    /// push-time cap: WM growth is bounded at request-build time by
    /// `shed_to_fit_chat`, which evicts lowest-salience items until
    /// the rendered prompt fits the byte budget. Push-time count caps
    /// would drop items based on an arbitrary number rather than
    /// actual context cost, so the byte-aware shed at construction is
    /// the single source of truth for eviction.
    pub fn push_traced(&mut self, item: TracedItem) {
        self.recent_trace.push_back(item);
    }

    /// Convenience: record what the planner just emitted (assistant text +
    /// any tool_calls it issued). Called by the cycle right after a planner
    /// proposal lands. Δ is attached separately by
    /// `attach_latest_assistant_delta` once the candidate readout lands.
    pub fn push_assistant_turn(&mut self, content: String, tool_calls: Vec<TracedToolCall>) {
        self.push_traced(TracedItem::AssistantTurn {
            content,
            tool_calls,
            delta: None,
        });
    }

    /// Convenience: record an executor result that just settled. `call_id`
    /// is the tool_call id the planner emitted (round-trips into the `tool`
    /// chat turn). Δ is attached separately by `attach_latest_tool_result_delta`
    /// once the outcome readout lands.
    pub fn push_tool_result(
        &mut self,
        call_id: String,
        tool: String,
        output: Value,
        error: Option<ErrorInfo>,
    ) {
        self.push_traced(TracedItem::ToolResult {
            call_id,
            tool,
            output,
            error,
            delta: None,
        });
    }

    /// Convenience: record a hippocampus retrieval the cycle issued. Hits
    /// are cached as one ring entry so the renderer can surface them as a
    /// "# recalled context" preface to the next emission.
    pub fn push_hippo_recall(&mut self, query: String, hits: Vec<HippoRecallHit>) {
        self.push_traced(TracedItem::HippoRecall {
            query,
            hits,
            delta: None,
        });
    }

    /// Replace the `## retrieved` block surfaced to the planner with the
    /// supplied slots. Called from the cycle's corpus-retrieval fan-out
    /// once per cycle (overwriting per-obs results from earlier obs in the
    /// same bundle — the last obs's hits win, since that's the freshest
    /// stimulus). Survives across cycles until cleared by nap.
    pub fn set_corpus_retrieval(&mut self, slots: Vec<RetrievedSlot>) {
        self.retrieved = slots;
    }

    /// Attach the per-obs amygdala Δ to the items pushed for this tick.
    /// Walks the suffix of `recent_trace` that corresponds to the current
    /// observation bundle and sets each `SensorObs.delta` /
    /// `UserMessage.delta` from the matching position in
    /// `current_observation_deltas`. Items without a matching Δ stay
    /// unscored (salience 0) and fall back to recency for eviction.
    pub fn attach_observation_deltas(&mut self) {
        if self.current_observation_deltas.len() != self.current_observations.len() {
            return;
        }
        // `apply_observation` pushes one TracedItem per non-suppressed
        // observation in the bundle, in order. process_status and
        // tool_result observations are suppressed at push time (folded
        // into other rendering paths), so we filter them out of the
        // Δ-pairing too — anything else gets the per-obs Δ from the
        // amygdala fan-out.
        let pairs: Vec<AmygdalaSignal> = self
            .current_observations
            .iter()
            .zip(self.current_observation_deltas.iter())
            .filter_map(|(o, d)| match o.channel.as_str() {
                "process_status" | "tool_result" => None,
                _ => Some(d.clone()),
            })
            .collect();
        if pairs.is_empty() {
            return;
        }
        let n = self.recent_trace.len();
        let needed = pairs.len();
        if n < needed {
            return;
        }
        let start = n - needed;
        let mut di = 0;
        for slot in self.recent_trace.iter_mut().skip(start) {
            // Only attach to item types `apply_observation` actually
            // pushes for this bundle. Anything else (an AssistantTurn
            // pushed mid-tick, etc) is left alone.
            let is_obs_item = matches!(
                slot,
                TracedItem::SensorObs { .. } | TracedItem::UserMessage { .. }
            );
            if !is_obs_item {
                continue;
            }
            if let Some(d) = pairs.get(di) {
                *slot.delta_mut() = Some(d.clone());
            }
            di += 1;
        }
    }

    /// Attach a Δ to the most recently pushed `AssistantTurn` in the
    /// ring. Called by the cycle right after taking the candidate
    /// readout that follows a planner emission. No-op if the most
    /// recent item isn't an AssistantTurn (defensive — the cycle pushes
    /// then immediately back-attaches with no other intervening pushes).
    pub fn attach_latest_assistant_delta(&mut self, delta: AmygdalaSignal) {
        for slot in self.recent_trace.iter_mut().rev() {
            if matches!(slot, TracedItem::AssistantTurn { .. }) {
                *slot.delta_mut() = Some(delta);
                return;
            }
        }
    }

    /// Attach a Δ to the most recently pushed `ToolResult` in the ring.
    /// Called by the cycle right after taking the outcome readout that
    /// closes the CBT loop for an executed step.
    pub fn attach_latest_tool_result_delta(&mut self, delta: AmygdalaSignal) {
        for slot in self.recent_trace.iter_mut().rev() {
            if matches!(slot, TracedItem::ToolResult { .. }) {
                *slot.delta_mut() = Some(delta);
                return;
            }
        }
    }

    /// Approximate character cost of rendering this WM as chat for the
    /// planner. Sums content + tool_call argument bodies across every
    /// `recent_trace` item plus the per-message framing the renderer
    /// emits (role tags, separators). Cheap enough to call inside the
    /// shed-to-fit loop. Conservative on the high side — it overcounts
    /// rather than under, so the hard guard never gets surprised by a
    /// late under-estimate.
    pub fn rendered_chat_chars(&self) -> usize {
        // Coarse per-item bound: pessimistic but cheap. Rendering does
        // some coalescing (multiple user-side items become one user
        // message) but coalescing only *reduces* total chars, so the
        // raw walk is a safe upper bound.
        const PER_ITEM_FRAMING: usize = 32;
        let mut chars = 0;
        for item in &self.recent_trace {
            chars += PER_ITEM_FRAMING;
            match item {
                TracedItem::UserMessage { text, .. } => chars += text.len(),
                TracedItem::SensorObs { channel, raw, .. } => {
                    chars += channel.len() + raw.to_string().len();
                }
                TracedItem::AssistantTurn {
                    content,
                    tool_calls,
                    ..
                } => {
                    chars += content.len();
                    for tc in tool_calls {
                        chars += tc.name.len() + tc.arguments.len() + 8;
                    }
                }
                TracedItem::ToolResult {
                    output,
                    error,
                    tool,
                    ..
                } => {
                    chars += tool.len();
                    chars += match error {
                        Some(e) => e.kind.len() + e.message.len() + 16,
                        None => output.to_string().len(),
                    };
                }
                TracedItem::HippoRecall { query, hits, .. } => {
                    chars += query.len();
                    for h in hits {
                        chars += h.summary.len() + 32;
                    }
                }
            }
        }
        chars
    }

    /// Drop items from `recent_trace` until `rendered_chat_chars() ≤
    /// target_chars` or the ring is empty. Eviction uses the same
    /// salience-tiered formula as `push_traced` — the *least* important
    /// item leaves first regardless of position. Called by the cycle
    /// at request-build time as a hard guard against context overflow.
    /// Returns the number of items shed.
    ///
    /// Soft signals (`context_pressure` on the bus) and the per-item
    /// salience policy do most of the work; this is the last-line
    /// mechanical backstop that fires when a single huge tool result
    /// (or a fast burst that clears the cap mid-tick) would otherwise
    /// push the next request past `n_ctx`.
    pub fn shed_to_fit_chat(&mut self, target_chars: usize) -> usize {
        let mut shed = 0;
        while self.rendered_chat_chars() > target_chars && !self.recent_trace.is_empty() {
            let beta = self.salience_eviction_beta;
            let n = self.recent_trace.len();
            let (idx, _) = self
                .recent_trace
                .iter()
                .enumerate()
                .min_by(|(ia, a), (ib, b)| {
                    let aa = (n - 1 - ia) as f32;
                    let ab = (n - 1 - ib) as f32;
                    let sa = a.abs_valence() + beta * (1.0 / (1.0 + aa));
                    let sb = b.abs_valence() + beta * (1.0 / (1.0 + ab));
                    sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();
            self.recent_trace.remove(idx);
            shed += 1;
        }
        shed
    }

    pub fn plan_exhausted(&self) -> bool {
        match &self.active_plan {
            Some(_) => self
                .step_states
                .iter()
                .all(|s| matches!(s, StepState::Done)),
            None => true,
        }
    }

    pub fn next_step(&self) -> Option<(usize, &Step)> {
        let plan = self.active_plan.as_ref()?;
        match self.step_states.get(self.cursor) {
            Some(StepState::Ready) => plan.steps.get(self.cursor).map(|s| (self.cursor, s)),
            _ => None,
        }
    }

    pub fn push_turn(&mut self, message: Message) {
        if self.conversation.turns.len() >= self.conversation.max_turns {
            self.conversation.turns.pop_front();
        }
        self.conversation.turns.push_back(message);
    }

    /// Pick a stimulus text from the current bundle, ranked by amygdala
    /// Δ. The obs whose consumption swung the amygdala the most (composite
    /// of |Δvalence|, |Δinterrupt|, |Δnovelty|) wins — that's the obs the
    /// trained listener flagged as the salient one this tick. When deltas
    /// aren't available (first tick before any readouts, or stub trunk
    /// returning zeros) we fall through to "first text-bearing obs" as a
    /// stable default; the caller falls back to the step's reason if even
    /// that is empty.
    pub fn stim_text(&self) -> Option<String> {
        if self.current_observation_deltas.len() == self.current_observations.len()
            && !self.current_observation_deltas.is_empty()
        {
            let mut best: Option<(usize, f32)> = None;
            for (i, d) in self.current_observation_deltas.iter().enumerate() {
                let score = d.valence.abs() + d.interrupt_strength.abs() + d.novelty.abs();
                if best.map(|(_, b)| score > b).unwrap_or(true) {
                    best = Some((i, score));
                }
            }
            if let Some((idx, score)) = best
                && score > 0.0
                && let Some(obs) = self.current_observations.get(idx)
            {
                if let Some(t) = obs.raw.get("text").and_then(|v| v.as_str()) {
                    return Some(t.to_string());
                }
                if let Some(t) = obs.raw.get("outcome_text").and_then(|v| v.as_str()) {
                    return Some(t.to_string());
                }
            }
        }
        for obs in &self.current_observations {
            if let Some(t) = obs.raw.get("text").and_then(|v| v.as_str()) {
                return Some(t.to_string());
            }
        }
        for obs in &self.current_observations {
            if let Some(t) = obs.raw.get("outcome_text").and_then(|v| v.as_str()) {
                return Some(t.to_string());
            }
        }
        None
    }

    pub fn nap_clear(&mut self) {
        self.current_observations.clear();
        self.current_observation_deltas.clear();
        self.active_plan = None;
        self.cursor = 0;
        self.step_states.clear();
        self.recent_episodes.clear();
        self.retrieved.clear();
        self.conversation.turns.clear();
        self.recent_trace.clear();
        self.active_call_ids.clear();
        self.last_candidate_signal = None;
        // pending_episodes survive nap — async jobs keep running
    }

    /// Render the live conversation as a `Vec<ChatMessage>` for native
    /// multi-turn delivery to the model. Walks `recent_trace` oldest-to-newest,
    /// projecting each item to the appropriate chat role:
    ///
    /// * `UserMessage` / `SensorObs` / `HippoRecall` — coalesced into user
    ///   turns. Consecutive user-side items merge into a single `user` turn
    ///   so a clock heartbeat alongside a chat line shows up as one
    ///   observation block, not two.
    /// * `AssistantTurn` — emitted as an `assistant` turn carrying native
    ///   `tool_calls`.
    /// * `ToolResult` — emitted as a `tool` turn keyed by `tool_call_id`.
    ///
    /// Drop-outs from Tier-1 simply disappear from the next prompt; Naomi
    /// can recall them via `deep_recall` if she needs to.
    pub fn render_as_chat(&self) -> Vec<ChatMessage> {
        // Pre-collect call_ids that have a matching ToolResult in the ring,
        // so we can synthesize "pending" tool turns for assistant calls
        // whose results haven't landed yet (async tools mid-flight). Without
        // these placeholders, the chat is structurally unsound — Qwen3's
        // chat template expects every assistant `tool_calls` to be followed
        // by a `tool` turn keyed by `tool_call_id`.
        let mut settled: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        for item in &self.recent_trace {
            if let TracedItem::ToolResult { call_id, .. } = item {
                settled.insert(call_id.clone());
            }
        }

        let mut messages: Vec<ChatMessage> = Vec::with_capacity(self.recent_trace.len());
        let mut pending_user = String::new();

        let flush_user = |buf: &mut String, out: &mut Vec<ChatMessage>| {
            if !buf.is_empty() {
                out.push(ChatMessage::user(std::mem::take(buf)));
            }
        };

        for item in &self.recent_trace {
            match item {
                TracedItem::UserMessage { text, .. } => {
                    if !pending_user.is_empty() {
                        pending_user.push('\n');
                    }
                    pending_user.push_str("user: ");
                    pending_user.push_str(text);
                }
                TracedItem::SensorObs { channel, raw, delta } => {
                    if !pending_user.is_empty() {
                        pending_user.push('\n');
                    }
                    pending_user.push_str(&format_sensor_obs(channel, raw, delta.as_ref()));
                }
                TracedItem::HippoRecall { query, hits, .. } => {
                    if !pending_user.is_empty() {
                        pending_user.push('\n');
                    }
                    pending_user.push_str(&format_recall(query, hits));
                }
                TracedItem::AssistantTurn {
                    content,
                    tool_calls,
                    ..
                } => {
                    flush_user(&mut pending_user, &mut messages);
                    let calls: Vec<ToolCall> = tool_calls
                        .iter()
                        .map(|c| ToolCall {
                            id: c.id.clone(),
                            call_type: "function".into(),
                            function: ToolCallFunction {
                                name: c.name.clone(),
                                arguments: c.arguments.clone(),
                            },
                        })
                        .collect();
                    messages.push(ChatMessage::assistant_with_calls(content.clone(), calls));
                    // Synthesize "pending" tool turns for any tool_calls
                    // that haven't settled yet. Async dispatches see this
                    // until the result observation lands; sync dispatches
                    // already pushed their ToolResult before we got here,
                    // so the placeholder doesn't fire for them.
                    for tc in tool_calls {
                        if !settled.contains(&tc.id) {
                            messages.push(ChatMessage::tool(
                                tc.id.clone(),
                                "{\"status\":\"pending\"}".to_string(),
                            ));
                        }
                    }
                }
                TracedItem::ToolResult {
                    call_id,
                    tool: _,
                    output,
                    error,
                    ..
                } => {
                    let body = match error {
                        Some(e) => format!("error[{}]: {}", e.kind, e.message),
                        None => serde_json::to_string(output).unwrap_or_else(|_| "{}".into()),
                    };
                    messages.push(ChatMessage::tool(call_id.clone(), body));
                }
            }
        }
        flush_user(&mut pending_user, &mut messages);
        messages
    }

    /// Render WM to text the planner sees. The internal `score` on
    /// retrieved slots is intentionally not rendered — it's an
    /// orchestrator-only field for eviction.
    pub fn render_for_planner(&self) -> String {
        let mut out = String::new();
        if !self.current_observations.is_empty() {
            out.push_str("## current observations\n");
            let have_deltas =
                self.current_observation_deltas.len() == self.current_observations.len();
            for (i, obs) in self.current_observations.iter().enumerate() {
                out.push_str(&format!("- channel: {}", obs.channel));
                if let Some(text) = obs.raw.get("text").and_then(|v| v.as_str()) {
                    out.push_str(&format!(" | text: {text}"));
                } else if obs.channel == "clock" {
                    let uptime = obs.raw.get("uptime_s").and_then(|v| v.as_u64());
                    let since_sleep = obs.raw.get("since_last_sleep_s").and_then(|v| v.as_u64());
                    if let (Some(u), Some(s)) = (uptime, since_sleep) {
                        out.push_str(&format!(" | uptime_s: {u} | since_last_sleep_s: {s}"));
                    }
                } else if obs.channel == "tool_result" {
                    if let Some(t) = obs.raw.get("tool").and_then(|v| v.as_str()) {
                        out.push_str(&format!(" | tool: {t}"));
                    }
                    if let Some(t) = obs.raw.get("outcome_text").and_then(|v| v.as_str()) {
                        out.push_str(&format!(" | outcome: {t}"));
                    }
                }
                if have_deltas {
                    let d = &self.current_observation_deltas[i];
                    out.push_str(&format!(
                        " | Δvalence: {:+.2} | Δarousal: {:+.2} | Δnovelty: {:+.2} | Δinterrupt: {:+.2}",
                        d.valence, d.arousal, d.novelty, d.interrupt_strength,
                    ));
                }
                out.push('\n');
            }
            out.push('\n');
        }
        if let Some(plan) = &self.active_plan {
            out.push_str("## active plan\n");
            for (i, step) in plan.steps.iter().enumerate() {
                let marker = if i == self.cursor { "→" } else { " " };
                out.push_str(&format!(
                    "{marker} step {i}: {} (because: {})\n",
                    render_action(&step.action),
                    step.reason
                ));
            }
            out.push('\n');
        }
        if !self.recent_episodes.is_empty() {
            out.push_str("## recent episodes\n");
            for e in &self.recent_episodes {
                out.push_str(&format!("- {}\n", e.summary));
            }
            out.push('\n');
        }
        if !self.retrieved.is_empty() {
            out.push_str("## retrieved\n");
            for slot in &self.retrieved {
                out.push_str(&format!("- {}\n", slot.content));
            }
            out.push('\n');
        }
        if !self.conversation.turns.is_empty() {
            out.push_str("## conversation\n");
            for turn in &self.conversation.turns {
                let role = match turn.role {
                    Role::User => "user",
                    Role::Naomi => "naomi",
                    Role::System => "system",
                };
                out.push_str(&format!("{role}: {}\n", turn.text));
            }
        }
        out
    }
}

fn render_action(action: &Action) -> String {
    let args = serde_json::to_string(&action.args).unwrap_or_else(|_| "{}".into());
    format!("{}({})", action.tool_name, args)
}

/// Format one sensor observation as a single line for inclusion in a user
/// turn. Mirrors the `## current observations` format the planner already
/// knows from `render_for_planner`, just emitted per-item so successive
/// observations from the same tick coalesce into one user turn.
fn format_sensor_obs(channel: &str, raw: &Value, delta: Option<&AmygdalaSignal>) -> String {
    let mut s = format!("- channel: {channel}");
    if let Some(text) = raw.get("text").and_then(|v| v.as_str()) {
        s.push_str(&format!(" | text: {text}"));
    } else if channel == "clock" {
        let uptime = raw.get("uptime_s").and_then(|v| v.as_u64());
        let since_sleep = raw.get("since_last_sleep_s").and_then(|v| v.as_u64());
        if let (Some(u), Some(sls)) = (uptime, since_sleep) {
            s.push_str(&format!(" | uptime_s: {u} | since_last_sleep_s: {sls}"));
        }
    } else if channel == "tool_result" {
        if let Some(t) = raw.get("tool").and_then(|v| v.as_str()) {
            s.push_str(&format!(" | tool: {t}"));
        }
        if let Some(t) = raw.get("outcome_text").and_then(|v| v.as_str()) {
            s.push_str(&format!(" | outcome: {t}"));
        }
    }
    if let Some(d) = delta {
        s.push_str(&format!(
            " | Δvalence: {:+.2} | Δarousal: {:+.2} | Δnovelty: {:+.2} | Δinterrupt: {:+.2}",
            d.valence, d.arousal, d.novelty, d.interrupt_strength,
        ));
    }
    s
}

fn format_recall(query: &str, hits: &[HippoRecallHit]) -> String {
    let mut s = format!("# recalled context\nquery: {query}\n");
    for h in hits {
        s.push_str(&format!("- ({:.3}) {}\n", h.score, h.summary));
    }
    s.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use naomi_inference::ChatRole;
    use naomi_trace::{Action, PlanId, Sensitivity, Step};
    use serde_json::json;

    #[test]
    fn render_as_chat_coalesces_user_side_items() {
        let mut wm = WorkingMemory::default();
        wm.push_traced(TracedItem::UserMessage {
            text: "hello".into(),
            delta: None,
        });
        wm.push_traced(TracedItem::SensorObs {
            channel: "clock".into(),
            raw: json!({"uptime_s": 5, "since_last_sleep_s": 5}),
            delta: None,
        });
        let messages = wm.render_as_chat();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, ChatRole::User);
        assert!(messages[0].content.contains("user: hello"));
        assert!(messages[0].content.contains("channel: clock"));
    }

    #[test]
    fn render_as_chat_emits_assistant_with_tool_calls_then_tool_turn() {
        let mut wm = WorkingMemory::default();
        wm.push_traced(TracedItem::UserMessage {
            text: "do a thing".into(),
            delta: None,
        });
        wm.push_traced(TracedItem::AssistantTurn {
            content: "I'll do the thing".into(),
            tool_calls: vec![TracedToolCall {
                id: "call_1".into(),
                name: "deep_recall".into(),
                arguments: r#"{"query":"thing","reason":"look it up"}"#.into(),
            }],
            delta: None,
        });
        wm.push_traced(TracedItem::ToolResult {
            call_id: "call_1".into(),
            tool: "deep_recall".into(),
            output: json!({"delivered": true}),
            error: None,
            delta: None,
        });
        let messages = wm.render_as_chat();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, ChatRole::User);
        assert_eq!(messages[1].role, ChatRole::Assistant);
        assert_eq!(messages[1].tool_calls.len(), 1);
        assert_eq!(messages[1].tool_calls[0].id, "call_1");
        assert_eq!(messages[2].role, ChatRole::Tool);
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("call_1"));
        assert!(messages[2].content.contains("delivered"));
    }

    #[test]
    fn render_as_chat_renders_tool_error_as_text() {
        let mut wm = WorkingMemory::default();
        wm.push_traced(TracedItem::AssistantTurn {
            content: "trying".into(),
            tool_calls: vec![TracedToolCall {
                id: "call_1".into(),
                name: "boom".into(),
                arguments: "{}".into(),
            }],
            delta: None,
        });
        wm.push_traced(TracedItem::ToolResult {
            call_id: "call_1".into(),
            tool: "boom".into(),
            output: Value::Null,
            error: Some(ErrorInfo {
                kind: "fail".into(),
                message: "kaboom".into(),
            }),
            delta: None,
        });
        let messages = wm.render_as_chat();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].role, ChatRole::Tool);
        assert!(messages[1].content.contains("error[fail]"));
        assert!(messages[1].content.contains("kaboom"));
    }

    #[test]
    fn push_traced_does_not_evict_at_push_time() {
        // Eviction is purely byte-driven at request build time; pushes
        // never drop items, regardless of count.
        let mut wm = WorkingMemory::default();
        for i in 0..50 {
            wm.push_traced(TracedItem::UserMessage {
                text: format!("m{i}"),
                delta: None,
            });
        }
        assert_eq!(wm.recent_trace.len(), 50);
    }

    #[test]
    fn shed_to_fit_keeps_high_delta_over_old_zero_delta() {
        // A high-Δ entry pushed *first* should survive a flood of
        // low-Δ follow-ups when shedding to a target that forces drops.
        let mut wm = WorkingMemory::default();
        wm.push_traced(TracedItem::UserMessage {
            text: "salient".into(),
            delta: Some(AmygdalaSignal {
                valence: 0.9,
                arousal: 0.9,
                novelty: 0.0,
                interrupt_strength: 0.0,
            }),
        });
        for i in 0..5 {
            wm.push_traced(TracedItem::SensorObs {
                channel: "clock".into(),
                raw: serde_json::json!({"uptime_s": i}),
                delta: None,
            });
        }
        // Force shedding by setting a tight target.
        wm.shed_to_fit_chat(120);
        let texts: Vec<&str> = wm
            .recent_trace
            .iter()
            .map(|item| match item {
                TracedItem::UserMessage { text, .. } => text.as_str(),
                TracedItem::SensorObs { channel, .. } => channel.as_str(),
                _ => "?",
            })
            .collect();
        assert!(
            texts.contains(&"salient"),
            "high-Δ user msg should hold its slot: {texts:?}",
        );
    }

    #[test]
    fn shed_to_fit_drops_lowest_salience_first() {
        // High-Δ tiny item + several low-Δ huge items. Shedding to a
        // small target should drop the huge ones first; the small
        // high-Δ entry must survive even though it's the oldest.
        let mut wm = WorkingMemory::default();
        wm.push_traced(TracedItem::UserMessage {
            text: "small but salient".into(),
            delta: Some(AmygdalaSignal {
                valence: 0.95,
                arousal: 0.95,
                novelty: 0.0,
                interrupt_strength: 0.0,
            }),
        });
        for i in 0..5 {
            wm.push_traced(TracedItem::ToolResult {
                call_id: format!("c{i}"),
                tool: "read_doc_chunk".into(),
                output: serde_json::Value::String("X".repeat(2000)),
                error: None,
                delta: None,
            });
        }
        let before = wm.rendered_chat_chars();
        let shed = wm.shed_to_fit_chat(1500);
        assert!(shed > 0, "should have shed something; before={before}");
        assert!(wm.rendered_chat_chars() <= 1500, "should fit target after shed");
        let kept_salient = wm.recent_trace.iter().any(|i| matches!(
            i,
            TracedItem::UserMessage { text, .. } if text == "small but salient"
        ));
        assert!(kept_salient, "high-Δ item should survive shed-to-fit");
    }

    #[test]
    fn shed_to_fit_noop_when_under_budget() {
        let mut wm = WorkingMemory::default();
        wm.push_traced(TracedItem::UserMessage {
            text: "hi".into(),
            delta: None,
        });
        let shed = wm.shed_to_fit_chat(10_000);
        assert_eq!(shed, 0);
        assert_eq!(wm.recent_trace.len(), 1);
    }

    #[test]
    fn shed_to_fit_drops_oldest_zero_delta_first() {
        // All items zero-Δ: salience formula reduces to recency, so
        // oldest leaves first when shedding to fit.
        let mut wm = WorkingMemory::default();
        for i in 0..4 {
            wm.push_traced(TracedItem::SensorObs {
                channel: format!("c{i}"),
                raw: serde_json::json!({}),
                delta: None,
            });
        }
        // Each empty SensorObs renders to ~36 chars (per-item framing
        // + channel name + "{}"). Target ~80 keeps two.
        wm.shed_to_fit_chat(80);
        let channels: Vec<String> = wm
            .recent_trace
            .iter()
            .filter_map(|i| match i {
                TracedItem::SensorObs { channel, .. } => Some(channel.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(channels, vec!["c2".to_string(), "c3".to_string()]);
    }

    #[test]
    fn nap_clear_wipes_recent_trace() {
        let mut wm = WorkingMemory::default();
        wm.push_traced(TracedItem::UserMessage {
            text: "hi".into(),
            delta: None,
        });
        wm.nap_clear();
        assert!(wm.recent_trace.is_empty());
    }

    fn two_step_plan() -> Plan {
        Plan {
            plan_id: PlanId::new(),
            steps: vec![
                Step {
                    action: Action {
                        tool_name: "sleepy".into(),
                        args: json!({}),
                    },
                    reason: "first".into(),
                },
                Step {
                    action: Action {
                        tool_name: "deep_recall".into(),
                        args: json!({"query": "hi"}),
                    },
                    reason: "second".into(),
                },
            ],
            parent: None,
        }
    }

    #[test]
    fn mark_step_pending_advances_cursor_and_unblocks_next_step() {
        let mut wm = WorkingMemory::default();
        wm.apply_plan_commit(two_step_plan());
        let job = JobId::new();

        wm.mark_step_pending(0, job);

        assert_eq!(wm.cursor, 1);
        assert_eq!(wm.step_states[0], StepState::Pending(job));
        assert_eq!(wm.step_states[1], StepState::Ready);
        assert!(!wm.plan_exhausted());

        let (idx, _step) = wm.next_step().expect("next step ready");
        assert_eq!(idx, 1);
    }

    #[test]
    fn tool_result_observation_transitions_pending_to_done() {
        let mut wm = WorkingMemory::default();
        wm.apply_plan_commit(two_step_plan());
        let job = JobId::new();
        wm.mark_step_pending(0, job);

        let obs = Observation {
            channel: "tool_result".into(),
            raw: json!({
                "job_id": job.to_string(),
                "tool": "sleepy",
                "outcome_text": "sleepy ok: {\"ok\":true}",
            }),
            structured: None,
            source: Some("job_registry".into()),
            sensitivity: Sensitivity::Personal,
        };
        wm.apply_observation(&obs);

        assert_eq!(wm.step_states[0], StepState::Done);
        assert_eq!(wm.cursor, 1, "cursor stays at 1 — already moved on dispatch");
    }

    #[test]
    fn plan_exhausted_only_when_all_steps_done() {
        let mut wm = WorkingMemory::default();
        wm.apply_plan_commit(two_step_plan());
        let job = JobId::new();

        wm.mark_step_pending(0, job);
        // Sync-dispatch step 1.
        wm.mark_cursor_done();

        // Step 1 done, step 0 still pending — plan not exhausted.
        assert!(!wm.plan_exhausted());

        // Async result arrives.
        let obs = Observation {
            channel: "tool_result".into(),
            raw: json!({
                "job_id": job.to_string(),
                "outcome_text": "sleepy ok: {}",
            }),
            structured: None,
            source: None,
            sensitivity: Sensitivity::Personal,
        };
        wm.apply_observation(&obs);

        assert!(wm.plan_exhausted());
    }

    #[test]
    fn orphan_completion_after_replan_is_a_noop_on_step_states() {
        let mut wm = WorkingMemory::default();
        wm.apply_plan_commit(two_step_plan());
        let job = JobId::new();
        wm.mark_step_pending(0, job);

        // Replan: new plan, fresh step_states.
        wm.apply_plan_commit(two_step_plan());
        assert!(wm
            .step_states
            .iter()
            .all(|s| matches!(s, StepState::Ready)));

        let obs = Observation {
            channel: "tool_result".into(),
            raw: json!({
                "job_id": job.to_string(),
                "outcome_text": "sleepy ok: {}",
            }),
            structured: None,
            source: None,
            sensitivity: Sensitivity::Personal,
        };
        wm.apply_observation(&obs);

        assert!(wm
            .step_states
            .iter()
            .all(|s| matches!(s, StepState::Ready)));
    }

    #[test]
    fn salience_eviction_keeps_high_valence_over_old_low_valence() {
        let mut wm = WorkingMemory::default();
        wm.recent_episodes_cap = 3;
        // Big-valence first.
        wm.record_episode("hot".into(), 0.9);
        // Then three low-valence ones to push past cap.
        wm.record_episode("cold-1".into(), 0.05);
        wm.record_episode("cold-2".into(), 0.05);
        wm.record_episode("cold-3".into(), 0.05);
        // The oldest cold should be evicted before "hot", since
        // hot's abs_valence dominates.
        let kept: Vec<&str> = wm.recent_episodes.iter().map(|e| e.summary.as_str()).collect();
        assert!(kept.contains(&"hot"), "high-valence kept: {kept:?}");
    }

    #[test]
    fn salience_eviction_drops_oldest_among_tied_valence() {
        // All entries have the same abs_valence: salience can't break
        // the tie, so the recency term must — older drops first.
        let mut wm = WorkingMemory::default();
        wm.recent_episodes_cap = 3;
        wm.record_episode("e0".into(), 0.5);
        wm.record_episode("e1".into(), 0.5);
        wm.record_episode("e2".into(), 0.5);
        wm.record_episode("e3".into(), 0.5);
        let kept: Vec<&str> = wm.recent_episodes.iter().map(|e| e.summary.as_str()).collect();
        assert!(
            !kept.contains(&"e0"),
            "oldest tied entry should drop first, kept: {kept:?}",
        );
        assert!(kept.contains(&"e3"), "newest tied entry should stay: {kept:?}");
    }
}
