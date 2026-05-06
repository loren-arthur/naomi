//! Working memory — the small mutable state across cycles.
//!
//! See `docs/wake/working_memory.md`. WM is owned by the cycle driver;
//! the planner reads it via a render-to-text helper; the orchestrator
//! mutates it in response to events. v1 holds at most one active plan;
//! the API leaves room for `Vec<Plan>` without changing call sites.

use std::collections::VecDeque;

use naomi_trace::{Action, AmygdalaSignal, Observation, Plan, Step};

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

#[derive(Clone, Debug)]
pub struct WorkingMemory {
    pub current_observation: Option<Observation>,
    pub active_plan: Option<Plan>,
    pub cursor: usize,
    pub recent_outcomes: VecDeque<String>,
    pub retrieved: Vec<RetrievedSlot>,
    pub conversation: Conversation,
    pub recent_outcomes_cap: usize,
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
}

impl Default for WorkingMemory {
    fn default() -> Self {
        Self {
            current_observation: None,
            active_plan: None,
            cursor: 0,
            recent_outcomes: VecDeque::with_capacity(8),
            retrieved: Vec::new(),
            conversation: Conversation {
                turns: VecDeque::with_capacity(32),
                max_turns: 32,
            },
            recent_outcomes_cap: 8,
            last_input_signal: None,
            cycles_seen: 0,
        }
    }
}

impl WorkingMemory {
    pub fn apply_observation(&mut self, obs: &Observation) {
        self.current_observation = Some(obs.clone());
        if obs.channel == "chat" {
            if let Some(text) = obs.raw.get("text").and_then(|v| v.as_str()) {
                self.push_turn(Message {
                    role: Role::User,
                    text: text.to_string(),
                });
            }
        }
    }

    pub fn apply_plan_commit(&mut self, plan: Plan) {
        self.active_plan = Some(plan);
        self.cursor = 0;
    }

    pub fn apply_executor_result(&mut self, outcome_text: String) {
        if self.recent_outcomes.len() >= self.recent_outcomes_cap {
            self.recent_outcomes.pop_front();
        }
        self.recent_outcomes.push_back(outcome_text);
        self.cursor += 1;
    }

    pub fn plan_exhausted(&self) -> bool {
        match &self.active_plan {
            Some(plan) => self.cursor >= plan.steps.len(),
            None => true,
        }
    }

    pub fn next_step(&self) -> Option<(usize, &Step)> {
        let plan = self.active_plan.as_ref()?;
        plan.steps.get(self.cursor).map(|s| (self.cursor, s))
    }

    pub fn push_turn(&mut self, message: Message) {
        if self.conversation.turns.len() >= self.conversation.max_turns {
            self.conversation.turns.pop_front();
        }
        self.conversation.turns.push_back(message);
    }

    pub fn nap_clear(&mut self) {
        self.current_observation = None;
        self.active_plan = None;
        self.cursor = 0;
        self.recent_outcomes.clear();
        self.retrieved.clear();
        self.conversation.turns.clear();
    }

    /// Render WM to text the planner sees. The internal `score` on
    /// retrieved slots is intentionally not rendered — it's an
    /// orchestrator-only field for eviction.
    pub fn render_for_planner(&self) -> String {
        let mut out = String::new();
        if let Some(obs) = &self.current_observation {
            out.push_str("## current observation\n");
            out.push_str(&format!("channel: {}\n", obs.channel));
            if let Some(text) = obs.raw.get("text").and_then(|v| v.as_str()) {
                out.push_str(&format!("text: {text}\n"));
            }
            out.push('\n');
        }
        if let Some(plan) = &self.active_plan {
            out.push_str("## active plan\n");
            out.push_str(&format!("goal: {}\n", plan.goal));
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
        if !self.recent_outcomes.is_empty() {
            out.push_str("## recent outcomes\n");
            for o in &self.recent_outcomes {
                out.push_str(&format!("- {o}\n"));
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
