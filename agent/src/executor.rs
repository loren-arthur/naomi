//! Tool registry and dispatch.
//!
//! `Tool` is the per-tool trait; the registry routes a tool name to its
//! implementation. v1 ships only `user_message` so the loop is end-to-end
//! runnable without sandboxing decisions; bash / file ops follow.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::sync::Mutex;
use uuid::Uuid;

use naomi_inference::{ToolDef, ToolFunctionDef};
use naomi_trace::{ErrorInfo, ExecutorResult, JobId};

use crate::job_registry::JobRegistry;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    /// Mutates the world; dispatched synchronously inside the cycle;
    /// amygdala-gated at commit; cursor advances on return. Default for
    /// builtin Rust tools.
    External,
    /// Synchronous helper inside a planning step; not gated on return.
    Internal,
    /// Managed async job. Dispatch spawns the body in a tracked task and
    /// returns a JobId immediately; completion arrives on a later cycle
    /// as a `tool_result` observation. Amygdala gates at spawn time only;
    /// valence on results comes through the standard observation pipeline.
    /// Default for Python self-editable skills.
    Async,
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

impl ToolError {
    /// The bare error text without the variant's display prefix
    /// (`tool failed:`, `invalid args for X:`, etc). Used at the
    /// dispatcher boundary so the trace's `ErrorInfo { kind, message }`
    /// pair carries an unwrapped message — the `kind` already names
    /// the variant. Without this, the message accumulates redundant
    /// `tool failed: tool_failed: tool failed: …` prefixes as the
    /// error hops worker → router → parent dispatch.
    pub fn bare_message(&self) -> String {
        match self {
            ToolError::Unknown(name) => format!("no tool named {name}"),
            ToolError::InvalidArgs { message, .. } => message.clone(),
            ToolError::Failed(msg) => msg.clone(),
            ToolError::Io(e) => e.to_string(),
        }
    }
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
    async fn execute(&self, args: Value) -> Result<Value, ToolError>;
    /// Variant for tools that need to know the JobRegistry-assigned
    /// `JobId` at dispatch — today that's only `PythonRemoteTool`,
    /// which forwards the id to the worker so cancellation can target
    /// the right subprocess. The default delegates to `execute` so
    /// every other tool stays oblivious.
    async fn execute_with_job_id(
        &self,
        args: Value,
        _job_id: JobId,
    ) -> Result<Value, ToolError> {
        self.execute(args).await
    }
}

/// Build the OpenAI-shaped `ToolDef` the planner sees in the chat-completion
/// `tools` array. Injects a required `reason: string` parameter into every
/// tool's schema regardless of what the tool itself registered — the loop's
/// invariant is "every call carries its reason" and we enforce it here so
/// individual tool impls don't have to remember.
pub fn tool_def_for(tool: &dyn Tool) -> ToolDef {
    let mut schema = tool.args_schema();
    inject_reason(&mut schema);
    ToolDef {
        def_type: "function".into(),
        function: ToolFunctionDef {
            name: tool.name().to_string(),
            description: tool.description().to_string(),
            parameters: schema,
        },
    }
}

/// Inject `reason: string` into an object schema. Mutates in place so we can
/// reuse whatever shape the tool registered (descriptions, nested types).
/// Removes a `false` `additionalProperties` bound — once we add a required
/// field, the strict bound becomes a footgun.
fn inject_reason(schema: &mut Value) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };
    let properties = obj
        .entry("properties")
        .or_insert_with(|| Value::Object(serde_json::Map::new()));
    if let Some(props) = properties.as_object_mut() {
        props.entry("reason".to_string()).or_insert_with(|| {
            json!({
                "type": "string",
                "description": "Why this call advances your current goal. Required on every call."
            })
        });
    }
    let required = obj
        .entry("required")
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Some(arr) = required.as_array_mut() {
        let already = arr
            .iter()
            .any(|v| v.as_str().map(|s| s == "reason").unwrap_or(false));
        if !already {
            arr.push(Value::String("reason".into()));
        }
    }
    if matches!(obj.get("additionalProperties"), Some(Value::Bool(false))) {
        obj.remove("additionalProperties");
    }
}

/// Pull the planner's stated reason out of a tool call's args. Returns an
/// empty string if absent — every emission *should* include one (the schema
/// requires it), but we don't fail dispatch over a missing reason; that gets
/// surfaced as a quality-of-emission signal at reflection time.
pub fn extract_reason(args: &Value) -> String {
    args.get("reason")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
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
                job_id: None,
            },
            Some(tool) => match tool.execute(args).await {
                Ok(output) => ExecutorResult {
                    tool: name.into(),
                    output,
                    error: None,
                    latency_ms: started.elapsed().as_millis() as u64,
                    job_id: None,
                },
                Err(err) => ExecutorResult {
                    tool: name.into(),
                    output: Value::Null,
                    error: Some(ErrorInfo {
                        kind: "tool_failed".into(),
                        message: err.bare_message(),
                    }),
                    latency_ms: started.elapsed().as_millis() as u64,
                    job_id: None,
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
    silent: bool,
}

impl UserMessageTool {
    /// Stdin/stdout chat mode: the tool prints `naomi: <text>` to stdout
    /// because that's the only surface the user sees.
    pub fn new() -> Self {
        Self {
            last_message: Arc::new(Mutex::new(None)),
            silent: false,
        }
    }

    /// Daemon / IPC mode: the TUI client renders chat from the trace
    /// event stream, so stdout printing is just noise.
    pub fn silent() -> Self {
        Self {
            last_message: Arc::new(Mutex::new(None)),
            silent: true,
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
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let text = args.get("text").and_then(|v| v.as_str()).ok_or_else(|| {
            ToolError::InvalidArgs {
                tool: "user_message".into(),
                message: "missing string field 'text'".into(),
            }
        })?;
        *self.last_message.lock().await = Some(text.to_string());
        if !self.silent {
            // Stdin/stdout chat: stdout (not the tracing sink, which
            // goes to stderr) so the line shows up cleanly and survives
            // `2>/dev/null` log suppression. In daemon mode this is
            // disabled — clients render from the trace event stream.
            println!("\nnaomi: {text}\n");
        }
        Ok(json!({ "delivered": true }))
    }
}

/// Cancels an in-flight async job by id. Sync builtin — the cycle
/// dispatches it like any other Internal/External tool. Returns
/// `{ killed: bool }`; `false` means the id wasn't tracked (already
/// completed, never existed, or in another instance's registry).
pub struct KillJobTool {
    registry: Arc<JobRegistry>,
}

impl KillJobTool {
    pub fn new(registry: Arc<JobRegistry>) -> Self {
        Self { registry }
    }
}

#[async_trait]
impl Tool for KillJobTool {
    fn name(&self) -> &str {
        "kill_job"
    }
    fn description(&self) -> &str {
        "Cancel an in-flight async tool job by id. Use when a managed \
         job (e.g. a long-running python skill) has gone bad or is no \
         longer needed. The job's completion will still arrive on a \
         later cycle, but as an error result."
    }
    fn kind(&self) -> ToolKind {
        ToolKind::Internal
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "job_id": { "type": "string", "description": "uuid returned at spawn" }
            },
            "required": ["job_id"],
            "additionalProperties": false
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let raw = args
            .get("job_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "kill_job".into(),
                message: "missing string field 'job_id'".into(),
            })?;
        let uuid = Uuid::parse_str(raw).map_err(|e| ToolError::InvalidArgs {
            tool: "kill_job".into(),
            message: format!("job_id is not a valid uuid: {e}"),
        })?;
        let killed = self.registry.kill(JobId(uuid)).await;
        Ok(json!({ "killed": killed }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyTool {
        name: String,
        schema: Value,
    }

    #[async_trait]
    impl Tool for DummyTool {
        fn name(&self) -> &str {
            &self.name
        }
        fn description(&self) -> &str {
            "dummy"
        }
        fn args_schema(&self) -> Value {
            self.schema.clone()
        }
        async fn execute(&self, _args: Value) -> Result<Value, ToolError> {
            Ok(Value::Null)
        }
    }

    #[test]
    fn injects_reason_into_simple_schema() {
        let tool = DummyTool {
            name: "t".into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "x": {"type": "string"}
                },
                "required": ["x"]
            }),
        };
        let def = tool_def_for(&tool);
        let params = &def.function.parameters;
        assert_eq!(params["properties"]["reason"]["type"], "string");
        let req = params["required"].as_array().unwrap();
        assert!(req.iter().any(|v| v.as_str() == Some("reason")));
        assert!(req.iter().any(|v| v.as_str() == Some("x")));
    }

    #[test]
    fn drops_strict_additional_properties_when_injecting() {
        let tool = DummyTool {
            name: "t".into(),
            schema: json!({
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "required": ["x"],
                "additionalProperties": false
            }),
        };
        let def = tool_def_for(&tool);
        assert!(def.function.parameters.get("additionalProperties").is_none());
    }

    #[test]
    fn preserves_existing_reason_field() {
        let tool = DummyTool {
            name: "t".into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "tool-specific override"}
                },
                "required": ["reason"]
            }),
        };
        let def = tool_def_for(&tool);
        assert_eq!(
            def.function.parameters["properties"]["reason"]["description"],
            "tool-specific override"
        );
        let req_count = def.function.parameters["required"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v.as_str() == Some("reason"))
            .count();
        assert_eq!(req_count, 1, "reason should not be duplicated");
    }

    #[test]
    fn extract_reason_returns_string_or_empty() {
        assert_eq!(
            extract_reason(&json!({"reason": "because"})),
            "because".to_string()
        );
        assert_eq!(extract_reason(&json!({})), "".to_string());
        assert_eq!(extract_reason(&json!({"reason": 42})), "".to_string());
    }
}
