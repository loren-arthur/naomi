//! Lifecycle tools: `wait`, `take_nap`, `start_sleep`, `shutdown`.
//!
//! These are the actions the planner picks when there's nothing to do
//! ("wait"), context is full ("take_nap"), it's time for consolidation
//! ("start_sleep"), or it's time to stop ("shutdown"). They write the
//! requested transition into a `LifecycleHandle` that the pump reads
//! after the cycle completes.

use std::collections::HashMap;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::executor::{Tool, ToolError, ToolKind};
use crate::lifecycle::{LifecycleHandle, LifecycleSignal};

pub struct WaitTool;

#[async_trait]
impl Tool for WaitTool {
    fn name(&self) -> &str {
        "wait"
    }
    fn description(&self) -> &str {
        "Take no external action this cycle. Use when nothing is pressing."
    }
    fn args_schema(&self) -> Value {
        json!({ "type": "object", "properties": {}, "additionalProperties": false })
    }
    fn parse_call(&self, _attrs: HashMap<String, String>, _body: String) -> Result<Value, ToolError> {
        Ok(json!({}))
    }
    async fn execute(&self, _args: Value) -> Result<Value, ToolError> {
        Ok(json!({ "waited": true }))
    }
}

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
    fn parse_call(&self, attrs: HashMap<String, String>, body: String) -> Result<Value, ToolError> {
        let reason = attrs
            .get("reason")
            .cloned()
            .or_else(|| {
                let trimmed = body.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            })
            .unwrap_or_else(|| "planner_decision".to_string());
        Ok(json!({ "reason": reason }))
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
    fn parse_call(&self, attrs: HashMap<String, String>, body: String) -> Result<Value, ToolError> {
        let reason = attrs
            .get("reason")
            .cloned()
            .or_else(|| {
                let trimmed = body.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            })
            .unwrap_or_else(|| "planner_decision".to_string());
        Ok(json!({ "reason": reason }))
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
