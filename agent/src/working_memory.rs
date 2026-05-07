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
/// by `Tunables::recent_trace_cap`. Older items drop out of the prompt
/// entirely — Naomi has to use `deep_recall` to bring them back. Cleared
/// on nap.
#[derive(Clone, Debug)]
pub enum TracedItem {
    /// A chat-channel observation from the user. Rendered as a `user`
    /// chat turn carrying the text body.
    UserMessage { text: String },
    /// A non-chat sensor observation (clock heartbeat, ipc message,
    /// process status, retrieval result the cycle injected, etc).
    /// Rendered inline in the next user turn alongside other obs from
    /// the same tick. `delta` is the per-obs amygdala Δ if it was
    /// computed.
    SensorObs {
        channel: String,
        raw: Value,
        delta: Option<AmygdalaSignal>,
    },
    /// A planner emission: assistant content + the tool_calls that
    /// turn issued (zero or more). Rendered as one `assistant` chat
    /// turn with native `tool_calls`.
    AssistantTurn {
        content: String,
        tool_calls: Vec<TracedToolCall>,
    },
    /// An executor result settled this turn (sync or async). Rendered as
    /// a `tool` chat turn keyed by `call_id`. `output` is JSON; `error`
    /// is set when the call failed.
    ToolResult {
        call_id: String,
        tool: String,
        output: Value,
        error: Option<ErrorInfo>,
    },
    /// A hippocampus retrieval the cycle issued. Rendered as a leading
    /// `user` turn ("# recalled context") on the next emission, so the
    /// planner sees what got pulled from memory before deciding.
    HippoRecall {
        query: String,
        hits: Vec<HippoRecallHit>,
    },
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
    /// `abs_valence - β · 1/(1 + tick_age)` so high-salience entries hold
    /// their slot.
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
    /// corresponding `ChatMessage`s. Cap is `recent_trace_cap`; eviction
    /// is FIFO for now (salience-tiered eviction lands when per-call
    /// |Δvalence| is wired in). Cleared on nap.
    pub recent_trace: VecDeque<TracedItem>,
    pub recent_trace_cap: usize,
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
            recent_trace_cap: 32,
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

    /// Install the per-obs Δ vector for this tick. The cycle calls this
    /// after taking the bundle's anchor + per-obs after-readouts. Length
    /// must match `current_observations`; mismatched lengths leave the
    /// vector empty (rendering simply omits the Δ columns).
    pub fn set_observation_deltas(&mut self, deltas: Vec<AmygdalaSignal>) {
        if deltas.len() == self.current_observations.len() {
            self.current_observation_deltas = deltas;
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
    /// to cap by minimizing `abs_valence - β · 1/(1 + tick_age)`.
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
                    let sa = a.abs_valence - beta * (1.0 / (1.0 + a.tick_age as f32));
                    let sb = b.abs_valence - beta * (1.0 / (1.0 + b.tick_age as f32));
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

    /// Append a `TracedItem` to the live conversation ring, evicting from the
    /// front if at cap. The renderer walks oldest-to-newest each cycle.
    pub fn push_traced(&mut self, item: TracedItem) {
        self.recent_trace.push_back(item);
        while self.recent_trace.len() > self.recent_trace_cap {
            self.recent_trace.pop_front();
        }
    }

    /// Convenience: record what the planner just emitted (assistant text +
    /// any tool_calls it issued). Called by the cycle right after a planner
    /// proposal lands.
    pub fn push_assistant_turn(&mut self, content: String, tool_calls: Vec<TracedToolCall>) {
        self.push_traced(TracedItem::AssistantTurn {
            content,
            tool_calls,
        });
    }

    /// Convenience: record an executor result that just settled. `call_id`
    /// is the tool_call id the planner emitted (round-trips into the `tool`
    /// chat turn).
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
        });
    }

    /// Convenience: record a hippocampus retrieval the cycle issued. Hits
    /// are cached as one ring entry so the renderer can surface them as a
    /// "# recalled context" preface to the next emission.
    pub fn push_hippo_recall(&mut self, query: String, hits: Vec<HippoRecallHit>) {
        self.push_traced(TracedItem::HippoRecall { query, hits });
    }

    /// Attach the per-obs amygdala Δ to the `SensorObs` items pushed for
    /// this tick. Called by the cycle after taking the per-obs after-readouts.
    /// Pairs deltas with non-chat observations in the same order they were
    /// pushed by `apply_observation`. UserMessage items don't carry a Δ
    /// (they're a whole turn, not a sensor reading).
    pub fn attach_observation_deltas(&mut self) {
        if self.current_observation_deltas.len() != self.current_observations.len() {
            return;
        }
        let nonchat_deltas: Vec<AmygdalaSignal> = self
            .current_observations
            .iter()
            .zip(self.current_observation_deltas.iter())
            .filter_map(|(o, d)| (o.channel != "chat").then(|| d.clone()))
            .collect();
        if nonchat_deltas.is_empty() {
            return;
        }
        // The tail of recent_trace holds this tick's pushes; the SensorObs
        // entries (in order) align with `nonchat_deltas`. Find the suffix
        // of length `nonchat_deltas.len()` that is SensorObs entries.
        let n = self.recent_trace.len();
        let needed = nonchat_deltas.len();
        if n < needed {
            return;
        }
        let start = n - needed;
        let mut di = 0;
        for slot in self.recent_trace.iter_mut().skip(start) {
            if let TracedItem::SensorObs { delta, .. } = slot {
                if let Some(d) = nonchat_deltas.get(di) {
                    *delta = Some(d.clone());
                }
                di += 1;
            }
        }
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
                TracedItem::UserMessage { text } => {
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
                TracedItem::HippoRecall { query, hits } => {
                    if !pending_user.is_empty() {
                        pending_user.push('\n');
                    }
                    pending_user.push_str(&format_recall(query, hits));
                }
                TracedItem::AssistantTurn {
                    content,
                    tool_calls,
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
        });
        wm.push_traced(TracedItem::AssistantTurn {
            content: "I'll do the thing".into(),
            tool_calls: vec![TracedToolCall {
                id: "call_1".into(),
                name: "user_message".into(),
                arguments: r#"{"text":"ok","reason":"acknowledge"}"#.into(),
            }],
        });
        wm.push_traced(TracedItem::ToolResult {
            call_id: "call_1".into(),
            tool: "user_message".into(),
            output: json!({"delivered": true}),
            error: None,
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
        });
        wm.push_traced(TracedItem::ToolResult {
            call_id: "call_1".into(),
            tool: "boom".into(),
            output: Value::Null,
            error: Some(ErrorInfo {
                kind: "fail".into(),
                message: "kaboom".into(),
            }),
        });
        let messages = wm.render_as_chat();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].role, ChatRole::Tool);
        assert!(messages[1].content.contains("error[fail]"));
        assert!(messages[1].content.contains("kaboom"));
    }

    #[test]
    fn ring_evicts_at_cap() {
        let mut wm = WorkingMemory::default();
        wm.recent_trace_cap = 2;
        for i in 0..5 {
            wm.push_traced(TracedItem::UserMessage {
                text: format!("m{i}"),
            });
        }
        assert_eq!(wm.recent_trace.len(), 2);
        let messages = wm.render_as_chat();
        assert_eq!(messages.len(), 1);
        // Only the two most recent messages should appear.
        assert!(messages[0].content.contains("m3"));
        assert!(messages[0].content.contains("m4"));
        assert!(!messages[0].content.contains("m0"));
    }

    #[test]
    fn nap_clear_wipes_recent_trace() {
        let mut wm = WorkingMemory::default();
        wm.push_traced(TracedItem::UserMessage {
            text: "hi".into(),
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
                        tool_name: "user_message".into(),
                        args: json!({"text": "hi"}),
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
}
