//! Identifiers, errors, and shared chat-completion request/response types.

use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

/// Identifies a single naomi instance. Minted at first creation, written
/// alongside the trace, and passed in every request to inference services
/// so one host can serve multiple individuals from the same shared substrate.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NaomiId(pub Uuid);

impl NaomiId {
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }
}

impl Default for NaomiId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for NaomiId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// Stable handle for a LoRA adapter on the inference host. Sleep-side
/// produces fresh adapters; the wake side sets `adapter_id` on planner
/// requests to route to the right one.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AdapterId(pub String);

impl From<&str> for AdapterId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

impl From<String> for AdapterId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl std::fmt::Display for AdapterId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// One conversational turn handed to the model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub max_tokens: u32,
    #[serde(default)]
    pub stop: Vec<String>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            max_tokens: 1024,
            stop: Vec::new(),
        }
    }
}

#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Wall-clock first-token latency, useful for streaming-aware tuning.
    pub time_to_first_token_ms: Option<u32>,
    pub total_time_ms: u32,
}

/// Generic chat-completion request. `Planner` and `ReflectionJudge` both
/// thread one of these through their backend implementations; the difference
/// between the two traits is invocation site (wake vs. sleep) and adapter
/// routing, not request shape.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub naomi_id: NaomiId,
    /// `None` = use the host's default base; `Some(...)` = apply the named
    /// LoRA. Hosts that don't support per-request adapter selection (e.g.
    /// Anthropic) must error if `Some` is provided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_id: Option<AdapterId>,
    pub system: String,
    pub messages: Vec<ChatMessage>,
    /// JSON schema for constrained structured output. Backends translate to
    /// `response_format` (OpenAI), `guided_json` (vLLM), `grammar`
    /// (llama.cpp), etc.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_schema: Option<serde_json::Value>,
    pub sampling: SamplingConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    /// Raw model output. Always populated.
    pub text: String,
    /// Parsed JSON when `response_schema` was set and the model complied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured: Option<serde_json::Value>,
    pub usage: Usage,
}

#[derive(Debug, Error)]
pub enum InferenceError {
    #[error("inference host unavailable")]
    Unavailable,
    #[error("inference host timed out")]
    Timeout,
    #[error("adapter not found on host: {0}")]
    AdapterMissing(AdapterId),
    #[error("amygdala session not found: {0}")]
    SessionMissing(String),
    #[error("backend rejected request ({status}): {body}")]
    Backend { status: u16, body: String },
    #[error("response did not match expected schema: {0}")]
    Schema(String),
    #[error("transport error: {0}")]
    Transport(String),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

impl From<reqwest::Error> for InferenceError {
    fn from(err: reqwest::Error) -> Self {
        if err.is_timeout() {
            InferenceError::Timeout
        } else if err.is_connect() {
            InferenceError::Unavailable
        } else {
            InferenceError::Transport(err.to_string())
        }
    }
}
