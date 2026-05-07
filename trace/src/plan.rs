//! Plan structure shared between working memory and the trace.
//!
//! `Plan` is the unit the planner commits to working memory and that the
//! executor consumes step-by-step. Per-step `reason` is mandatory:
//! reflection-time RPE is computed per-step against the step's reason, and
//! "why did you do X?" is answered by lookup against the executed step's
//! reason. Goal context lives in `prompts/goals.txt` (rendered into the
//! system prompt every cycle) and is captured per-episode as
//! `EpisodeWrite.goals_snapshot` at finalize. See `docs/wake/planner.md`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::PlanId;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Plan {
    pub plan_id: PlanId,
    pub steps: Vec<Step>,
    /// Reserved for hierarchical plans (sub-plans of a longer-running goal).
    /// `None` in v1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<PlanRef>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Step {
    pub action: Action,
    /// Why this step, in service of the goal. Supervision target for RPE.
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Action {
    pub tool_name: String,
    pub args: Value,
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct PlanRef {
    pub plan_id: PlanId,
}
