//! Lifecycle tools: `take_nap`, `start_sleep`.
//!
//! These are the actions the planner picks when context is full
//! (`take_nap`) or it's time for consolidation (`start_sleep`). They
//! write the requested transition into a `LifecycleHandle` that the
//! pump reads after the cycle completes.
//!
//! "Do nothing this tick" is not a tool — it's the absence of any
//! tool call. The cycle treats an empty plan as idle and re-engages on
//! the next observation.

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::executor::{Tool, ToolError, ToolKind};
use crate::lifecycle::{LifecycleHandle, LifecycleSignal};

pub struct TakeNapTool {
    handle: LifecycleHandle,
}

impl TakeNapTool {
    pub fn new(handle: LifecycleHandle) -> Self {
        Self { handle }
    }
}

#[async_trait]
impl Tool for TakeNapTool {
    fn name(&self) -> &str {
        "take_nap"
    }
    fn description(&self) -> &str {
        "Take a nap: clear short-term memory after summarizing, re-seed with the summary. Use when context is nearly full or focus has drifted."
    }
    fn kind(&self) -> ToolKind {
        ToolKind::External
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "reason": { "type": "string" }
            }
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        self.handle.request(LifecycleSignal::RequestNap);
        let reason = args
            .get("reason")
            .and_then(|v| v.as_str())
            .unwrap_or("planner_decision");
        Ok(json!({ "scheduled": "nap", "reason": reason }))
    }
}

pub struct StartSleepTool {
    handle: LifecycleHandle,
}

impl StartSleepTool {
    pub fn new(handle: LifecycleHandle) -> Self {
        Self { handle }
    }
}

#[async_trait]
impl Tool for StartSleepTool {
    fn name(&self) -> &str {
        "start_sleep"
    }
    fn description(&self) -> &str {
        "Begin a sleep cycle: full reflection, labeling, and training. Use when there has been substantial wake activity since the last sleep."
    }
    fn kind(&self) -> ToolKind {
        ToolKind::External
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "reason": { "type": "string" }
            }
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        self.handle.request(LifecycleSignal::RequestSleep);
        let reason = args
            .get("reason")
            .and_then(|v| v.as_str())
            .unwrap_or("planner_decision");
        Ok(json!({ "scheduled": "sleep", "reason": reason }))
    }
}
