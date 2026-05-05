//! Tool registry and dispatch.
//!
//! `Tool` is the per-tool trait; the registry routes a tool name to its
//! implementation. v1 ships only `user_message` so the loop is end-to-end
//! runnable without sandboxing decisions; bash / file ops follow.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use thiserror::Error;
use tokio::sync::Mutex;

use naomi_trace::{ErrorInfo, ExecutorResult};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ToolKind {
    /// Mutates the world; result triggers the next cycle; amygdala-gated
    /// at commit.
    External,
    /// Synchronous helper inside a planning step; not gated on return.
    Internal,
}

#[derive(Debug, Error)]
pub enum ToolError {
    #[error("unknown tool: {0}")]
    Unknown(String),
    #[error("invalid args for {tool}: {message}")]
    InvalidArgs { tool: String, message: String },
    #[error("tool failed: {0}")]
    Failed(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn kind(&self) -> ToolKind {
        ToolKind::External
    }
    /// JSON schema for the tool's args. Used in the planner prompt and to
    /// validate parsed plan steps before dispatch.
    fn args_schema(&self) -> Value;
    /// Convert the parsed `(attrs, body)` from a planner-emitted tool tag
    /// into the tool's `args` JSON. Default merges attrs as strings + body
    /// under `body`; tools with a different shape (e.g. `user_message`'s
    /// content-as-text mapping) override.
    fn parse_call(
        &self,
        attrs: std::collections::HashMap<String, String>,
        body: String,
    ) -> Result<Value, ToolError> {
        Ok(crate::parser::default_parse_call(attrs, body))
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError>;
}

/// Free function so the parser doesn't need to know about `Tool`'s default
/// methods directly.
pub fn parse_tool_call(
    tool: &dyn Tool,
    attrs: std::collections::HashMap<String, String>,
    body: String,
) -> Result<Value, ToolError> {
    tool.parse_call(attrs, body)
}

pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self {
            tools: HashMap::new(),
        }
    }

    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        self.tools.insert(tool.name().to_string(), tool);
    }

    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.tools.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Arc<dyn Tool>> {
        self.tools.values()
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub async fn dispatch(&self, name: &str, args: Value) -> ExecutorResult {
        let started = std::time::Instant::now();
        match self.tools.get(name) {
            None => ExecutorResult {
                tool: name.into(),
                output: Value::Null,
                error: Some(ErrorInfo {
                    kind: "unknown_tool".into(),
                    message: format!("no tool named {name}"),
                }),
                latency_ms: started.elapsed().as_millis() as u64,
            },
            Some(tool) => match tool.execute(args).await {
                Ok(output) => ExecutorResult {
                    tool: name.into(),
                    output,
                    error: None,
                    latency_ms: started.elapsed().as_millis() as u64,
                },
                Err(err) => ExecutorResult {
                    tool: name.into(),
                    output: Value::Null,
                    error: Some(ErrorInfo {
                        kind: "tool_failed".into(),
                        message: err.to_string(),
                    }),
                    latency_ms: started.elapsed().as_millis() as u64,
                },
            },
        }
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Reference impl: send a message back to the user. Stores the most recent
/// message in a shared slot so the test harness can read it. Production
/// builds wire this to whatever UI surface the user is using.
pub struct UserMessageTool {
    pub last_message: Arc<Mutex<Option<String>>>,
}

impl UserMessageTool {
    pub fn new() -> Self {
        Self {
            last_message: Arc::new(Mutex::new(None)),
        }
    }
}

impl Default for UserMessageTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for UserMessageTool {
    fn name(&self) -> &str {
        "user_message"
    }
    fn description(&self) -> &str {
        "Send a message to the user. The text is the message body."
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "text": { "type": "string" }
            },
            "required": ["text"]
        })
    }
    fn parse_call(
        &self,
        _attrs: std::collections::HashMap<String, String>,
        body: String,
    ) -> Result<Value, ToolError> {
        Ok(json!({ "text": body }))
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let text = args.get("text").and_then(|v| v.as_str()).ok_or_else(|| {
            ToolError::InvalidArgs {
                tool: "user_message".into(),
                message: "missing string field 'text'".into(),
            }
        })?;
        *self.last_message.lock().await = Some(text.to_string());
        // Surface Naomi's words to the user. stdout (not the tracing
        // sink, which goes to stderr) so they show up cleanly in the
        // chat stream and survive `2>/dev/null` log suppression.
        println!("\nnaomi: {text}\n");
        Ok(json!({ "delivered": true }))
    }
}
