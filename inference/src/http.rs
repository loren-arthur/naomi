//! OpenAI-compatible HTTP backends.
//!
//! Covers every wake-side host that matters: llama.cpp's `--server`, vLLM's
//! `--enable-lora` server, Fireworks serverless LoRA, MLX-LM's
//! `mlx_lm.server`. They all speak the same `/v1/chat/completions` and
//! `/v1/embeddings` shape; only base URL and auth differ.
//!
//! The `naomi_id` rides as a custom `X-Naomi-Id` header — naomi-aware
//! servers route on it for adapter / session lookup; OpenAI-pure servers
//! ignore it harmlessly.

use std::time::Duration;

use async_trait::async_trait;
use reqwest::{
    Client,
    header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use base64::{Engine, engine::general_purpose::STANDARD as BASE64};

use crate::amygdala::{AmygdalaTrunk, ReadoutKind, ReadoutResponse, RenderedEvent, SessionId};
use crate::common::{
    AdapterId, ChatCompletionRequest, ChatCompletionResponse, ChatRole, InferenceError, NaomiId,
    ToolCall, ToolDef, Usage,
};
use crate::embedder::{EmbedRequest, EmbedResponse, Embedder};
use crate::planner::Planner;
use naomi_trace::AmygdalaSignal;

const HEADER_NAOMI_ID: HeaderName = HeaderName::from_static("x-naomi-id");

/// Configuration shared by HTTP backends.
#[derive(Clone, Debug)]
pub struct HttpEndpoint {
    pub base_url: String,
    pub bearer_token: Option<String>,
    /// Model name to send when no adapter is selected. For llama.cpp's server
    /// this is the loaded model; for Fireworks it's the base model id.
    pub default_model: String,
    pub timeout: Duration,
}

impl HttpEndpoint {
    pub fn new(base_url: impl Into<String>, default_model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            bearer_token: None,
            default_model: default_model.into(),
            timeout: Duration::from_secs(120),
        }
    }

    pub fn with_bearer(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(token.into());
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    fn auth_headers(&self, naomi_id: NaomiId) -> Result<HeaderMap, InferenceError> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let id = HeaderValue::from_str(&naomi_id.to_string())
            .map_err(|e| InferenceError::Transport(format!("bad naomi id header: {e}")))?;
        headers.insert(HEADER_NAOMI_ID, id);
        if let Some(token) = &self.bearer_token {
            let v = HeaderValue::from_str(&format!("Bearer {token}"))
                .map_err(|e| InferenceError::Transport(format!("bad bearer header: {e}")))?;
            headers.insert(AUTHORIZATION, v);
        }
        Ok(headers)
    }
}

fn build_client(endpoint: &HttpEndpoint) -> Result<Client, InferenceError> {
    Client::builder()
        .timeout(endpoint.timeout)
        .build()
        .map_err(InferenceError::from)
}

// ---------------------------------------------------------------------------
// Planner — /v1/chat/completions
// ---------------------------------------------------------------------------

pub struct OpenAiCompatPlanner {
    endpoint: HttpEndpoint,
    client: Client,
}

impl OpenAiCompatPlanner {
    pub fn new(endpoint: HttpEndpoint) -> Result<Self, InferenceError> {
        let client = build_client(&endpoint)?;
        Ok(Self { endpoint, client })
    }
}

#[derive(Serialize)]
struct ChatRequestBody<'a> {
    model: &'a str,
    messages: Vec<ChatMessageBody<'a>>,
    temperature: f32,
    top_p: f32,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    stop: Vec<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat<'a>>,
    #[serde(skip_serializing_if = "<[ToolDef]>::is_empty")]
    tools: &'a [ToolDef],
}

#[derive(Serialize)]
struct ChatMessageBody<'a> {
    role: &'a str,
    content: &'a str,
    #[serde(skip_serializing_if = "<[ToolCall]>::is_empty")]
    tool_calls: &'a [ToolCall],
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum ResponseFormat<'a> {
    /// `{"type": "json_object"}` — minimal JSON-mode enforcement supported
    /// by llama-cpp-python's OpenAI-compat server. Forces grammar-valid
    /// JSON output without a per-field schema.
    JsonObject { #[serde(rename = "type")] fmt_type: &'static str },
    /// `{"type": "json_schema", "json_schema": {...}}` — strict schema
    /// enforcement supported by OpenAI and vLLM (`guided_json`). llama.cpp
    /// rejects this; callers via llama-cpp-python should not reach this
    /// branch (translation in `build_chat_body` falls back to JsonObject).
    #[allow(dead_code)]
    JsonSchema {
        #[serde(rename = "type")]
        fmt_type: &'static str,
        json_schema: JsonSchemaWrapper<'a>,
    },
}

#[derive(Serialize)]
#[allow(dead_code)]
struct JsonSchemaWrapper<'a> {
    name: &'static str,
    schema: &'a Value,
    strict: bool,
}

#[derive(Deserialize)]
struct ChatResponseBody {
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: ChatUsage,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ToolCall>,
}

#[derive(Default, Deserialize)]
struct ChatUsage {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
}

fn role_str(r: ChatRole) -> &'static str {
    match r {
        ChatRole::System => "system",
        ChatRole::User => "user",
        ChatRole::Assistant => "assistant",
        ChatRole::Tool => "tool",
    }
}

fn build_chat_body<'a>(
    req: &'a ChatCompletionRequest,
    default_model: &'a str,
) -> ChatRequestBody<'a> {
    let model = req
        .adapter_id
        .as_ref()
        .map(|a| a.0.as_str())
        .unwrap_or(default_model);

    let mut messages = Vec::with_capacity(req.messages.len() + 1);
    if !req.system.is_empty() {
        messages.push(ChatMessageBody {
            role: "system",
            content: &req.system,
            tool_calls: &[],
            tool_call_id: None,
        });
    }
    for m in &req.messages {
        messages.push(ChatMessageBody {
            role: role_str(m.role),
            content: &m.content,
            tool_calls: &m.tool_calls,
            tool_call_id: m.tool_call_id.as_deref(),
        });
    }

    // llama-cpp-python only accepts `text` or `json_object` for
    // `response_format.type`. We translate any `response_schema` request
    // into `json_object` mode — the model gets grammar-enforced JSON
    // output (preventing mid-object truncation) but the per-field schema
    // is informational only at this backend. Callers should still
    // validate the parsed JSON against the requested shape.
    let response_format = req
        .response_schema
        .as_ref()
        .map(|_| ResponseFormat::JsonObject { fmt_type: "json_object" });

    ChatRequestBody {
        model,
        messages,
        temperature: req.sampling.temperature,
        top_p: req.sampling.top_p,
        max_tokens: req.sampling.max_tokens,
        stop: req.sampling.stop.iter().map(String::as_str).collect(),
        response_format,
        tools: req.tools.as_slice(),
    }
}

async fn complete_chat(
    client: &Client,
    endpoint: &HttpEndpoint,
    req: ChatCompletionRequest,
) -> Result<ChatCompletionResponse, InferenceError> {
    let url = format!("{}/v1/chat/completions", endpoint.base_url.trim_end_matches('/'));
    let headers = endpoint.auth_headers(req.naomi_id)?;
    let body = build_chat_body(&req, &endpoint.default_model);

    let started = std::time::Instant::now();
    let resp = client.post(&url).headers(headers).json(&body).send().await?;

    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(InferenceError::Backend {
            status: status.as_u16(),
            body: text,
        });
    }

    let parsed: ChatResponseBody = resp.json().await?;
    let elapsed_ms = started.elapsed().as_millis() as u32;
    let message = parsed
        .choices
        .into_iter()
        .next()
        .map(|c| c.message)
        .ok_or_else(|| InferenceError::Schema("no choices in response".into()))?;
    let text = message.content.unwrap_or_default();
    let tool_calls = message.tool_calls;

    let structured = if req.response_schema.is_some() && !text.is_empty() {
        Some(serde_json::from_str::<Value>(&text)?)
    } else {
        None
    };

    Ok(ChatCompletionResponse {
        text,
        structured,
        tool_calls,
        usage: Usage {
            prompt_tokens: parsed.usage.prompt_tokens,
            completion_tokens: parsed.usage.completion_tokens,
            time_to_first_token_ms: None,
            total_time_ms: elapsed_ms,
        },
    })
}

#[async_trait]
impl Planner for OpenAiCompatPlanner {
    async fn propose(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, InferenceError> {
        complete_chat(&self.client, &self.endpoint, req).await
    }

    async fn upload_adapter(
        &self,
        naomi_id: NaomiId,
        name: AdapterId,
        bytes: bytes::Bytes,
    ) -> Result<(), InferenceError> {
        // Naomi-aware extension: POST /naomi/adapters with multipart-ish body.
        // OpenAI-pure servers won't have this endpoint and will 404; the
        // operator pushes adapters out-of-band in that case.
        let url = format!("{}/naomi/adapters", self.endpoint.base_url.trim_end_matches('/'));
        let headers = self.endpoint.auth_headers(naomi_id)?;
        let resp = self
            .client
            .post(&url)
            .headers(headers)
            .header("X-Naomi-Adapter-Id", name.0.as_str())
            .body(bytes)
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(InferenceError::Backend {
                status: status.as_u16(),
                body: text,
            });
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Embedder — /v1/embeddings
// ---------------------------------------------------------------------------

pub struct OpenAiCompatEmbedder {
    endpoint: HttpEndpoint,
    client: Client,
}

impl OpenAiCompatEmbedder {
    pub fn new(endpoint: HttpEndpoint) -> Result<Self, InferenceError> {
        let client = build_client(&endpoint)?;
        Ok(Self { endpoint, client })
    }
}

#[derive(Serialize)]
struct EmbedRequestBody<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Deserialize)]
struct EmbedResponseBody {
    data: Vec<EmbedDatum>,
}

#[derive(Deserialize)]
struct EmbedDatum {
    embedding: Vec<f32>,
}

#[async_trait]
impl Embedder for OpenAiCompatEmbedder {
    async fn embed(&self, req: EmbedRequest) -> Result<EmbedResponse, InferenceError> {
        let url = format!("{}/v1/embeddings", self.endpoint.base_url.trim_end_matches('/'));
        let headers = self.endpoint.auth_headers(req.naomi_id)?;
        let body = EmbedRequestBody {
            model: &self.endpoint.default_model,
            input: &req.texts,
        };

        let resp = self.client.post(&url).headers(headers).json(&body).send().await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(InferenceError::Backend {
                status: status.as_u16(),
                body: text,
            });
        }
        let parsed: EmbedResponseBody = resp.json().await?;
        let dim = parsed
            .data
            .first()
            .map(|d| d.embedding.len() as u32)
            .unwrap_or(0);
        let vectors = parsed.data.into_iter().map(|d| d.embedding).collect();
        Ok(EmbedResponse { vectors, dim })
    }
}

// ---------------------------------------------------------------------------
// AmygdalaTrunk — Naomi-specific session protocol
// ---------------------------------------------------------------------------
//
// Wire format matches the Python service in `services/amygdala/`. Endpoints:
//   POST /v1/sessions/open
//   POST /v1/sessions/{session_id}/restore
//   POST /v1/sessions/{session_id}/consume
//   POST /v1/sessions/{session_id}/readout
//   POST /v1/sessions/{session_id}/checkpoint
//   POST /v1/sessions/{session_id}/close
//
// `restore` and `checkpoint` ferry the hidden-state blob as base64; the
// trait exposes raw `Vec<u8>` so callers don't have to think about it.

pub struct HttpAmygdalaTrunk {
    endpoint: HttpEndpoint,
    client: Client,
}

impl HttpAmygdalaTrunk {
    pub fn new(endpoint: HttpEndpoint) -> Result<Self, InferenceError> {
        let client = build_client(&endpoint)?;
        Ok(Self { endpoint, client })
    }

    fn base(&self) -> &str {
        self.endpoint.base_url.trim_end_matches('/')
    }
}

#[derive(Deserialize)]
struct AmygdalaSessionResp {
    session_id: SessionId,
}

#[derive(Serialize)]
struct AmygdalaRestoreBody<'a> {
    blob_b64: &'a str,
}

#[derive(Serialize)]
struct AmygdalaConsumeBody<'a> {
    events: &'a [RenderedEvent],
}

#[derive(Serialize)]
struct AmygdalaReadoutBody {
    kind: ReadoutKind,
}

#[derive(Deserialize)]
struct AmygdalaReadoutResp {
    #[serde(flatten)]
    signal: AmygdalaSignal,
    rnd_loss: f32,
    state_hash: String,
}

#[derive(Deserialize)]
struct AmygdalaCheckpointResp {
    blob_b64: String,
}

async fn check_status(resp: reqwest::Response) -> Result<reqwest::Response, InferenceError> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let body = resp.text().await.unwrap_or_default();
    Err(InferenceError::Backend {
        status: status.as_u16(),
        body,
    })
}

#[async_trait]
impl AmygdalaTrunk for HttpAmygdalaTrunk {
    async fn open_session(&self, naomi_id: NaomiId) -> Result<SessionId, InferenceError> {
        let url = format!("{}/v1/sessions/open", self.base());
        let headers = self.endpoint.auth_headers(naomi_id)?;
        let resp = self
            .client
            .post(&url)
            .headers(headers)
            .json(&serde_json::json!({}))
            .send()
            .await?;
        let body: AmygdalaSessionResp = check_status(resp).await?.json().await?;
        Ok(body.session_id)
    }

    async fn restore_session(
        &self,
        naomi_id: NaomiId,
        blob: Vec<u8>,
    ) -> Result<SessionId, InferenceError> {
        // Mint a fresh session-id client-side; the server creates the
        // session under that path and echoes it back.
        let session = SessionId::new();
        let url = format!("{}/v1/sessions/{session}/restore", self.base());
        let headers = self.endpoint.auth_headers(naomi_id)?;
        let blob_b64 = BASE64.encode(&blob);
        let body = AmygdalaRestoreBody { blob_b64: &blob_b64 };
        let resp = self.client.post(&url).headers(headers).json(&body).send().await?;
        let parsed: AmygdalaSessionResp = check_status(resp).await?.json().await?;
        Ok(parsed.session_id)
    }

    async fn consume(
        &self,
        naomi_id: NaomiId,
        session: SessionId,
        events: Vec<RenderedEvent>,
    ) -> Result<(), InferenceError> {
        let url = format!("{}/v1/sessions/{session}/consume", self.base());
        let headers = self.endpoint.auth_headers(naomi_id)?;
        let body = AmygdalaConsumeBody { events: &events };
        let resp = self.client.post(&url).headers(headers).json(&body).send().await?;
        check_status(resp).await?;
        Ok(())
    }

    async fn readout(
        &self,
        naomi_id: NaomiId,
        session: SessionId,
        kind: ReadoutKind,
    ) -> Result<ReadoutResponse, InferenceError> {
        let url = format!("{}/v1/sessions/{session}/readout", self.base());
        let headers = self.endpoint.auth_headers(naomi_id)?;
        let body = AmygdalaReadoutBody { kind };
        let resp = self.client.post(&url).headers(headers).json(&body).send().await?;
        let parsed: AmygdalaReadoutResp = check_status(resp).await?.json().await?;
        Ok(ReadoutResponse {
            signal: parsed.signal,
            rnd_loss: parsed.rnd_loss,
            state_hash: parsed.state_hash,
        })
    }

    async fn checkpoint(
        &self,
        naomi_id: NaomiId,
        session: SessionId,
    ) -> Result<Vec<u8>, InferenceError> {
        let url = format!("{}/v1/sessions/{session}/checkpoint", self.base());
        let headers = self.endpoint.auth_headers(naomi_id)?;
        let resp = self.client.post(&url).headers(headers).send().await?;
        let parsed: AmygdalaCheckpointResp = check_status(resp).await?.json().await?;
        BASE64
            .decode(parsed.blob_b64.as_bytes())
            .map_err(|e| InferenceError::Schema(format!("checkpoint blob_b64 decode: {e}")))
    }

    async fn close_session(
        &self,
        naomi_id: NaomiId,
        session: SessionId,
    ) -> Result<(), InferenceError> {
        let url = format!("{}/v1/sessions/{session}/close", self.base());
        let headers = self.endpoint.auth_headers(naomi_id)?;
        let resp = self.client.post(&url).headers(headers).send().await?;
        check_status(resp).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{ChatMessage, SamplingConfig};

    fn req_with(adapter: Option<AdapterId>, schema: Option<Value>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            naomi_id: NaomiId::new(),
            adapter_id: adapter,
            system: "you are naomi".into(),
            messages: vec![ChatMessage::user("hi")],
            response_schema: schema,
            tools: Vec::new(),
            sampling: SamplingConfig::default(),
        }
    }

    #[test]
    fn chat_body_uses_adapter_when_present() {
        let req = req_with(Some(AdapterId::from("naomi-abc-2026")), None);
        let body = build_chat_body(&req, "qwen3-14b-base");
        let json = serde_json::to_value(body).unwrap();
        assert_eq!(json["model"], "naomi-abc-2026");
        assert_eq!(json["messages"][0]["role"], "system");
        assert_eq!(json["messages"][1]["role"], "user");
        assert!(json.get("response_format").is_none());
    }

    #[test]
    fn chat_body_falls_back_to_default_model() {
        let req = req_with(None, None);
        let body = build_chat_body(&req, "qwen3-14b-base");
        let json = serde_json::to_value(body).unwrap();
        assert_eq!(json["model"], "qwen3-14b-base");
    }

    #[test]
    fn chat_body_emits_response_format_when_schema_set() {
        let schema = serde_json::json!({"type": "object", "properties": {}});
        let req = req_with(None, Some(schema));
        let body = build_chat_body(&req, "qwen3-14b-base");
        let json = serde_json::to_value(body).unwrap();
        assert_eq!(json["response_format"]["type"], "json_object");
        assert!(json["response_format"].get("json_schema").is_none());
    }

    #[test]
    fn auth_headers_include_naomi_id_and_optional_bearer() {
        let endpoint = HttpEndpoint::new("http://localhost:8000", "qwen3-14b").with_bearer("secret");
        let id = NaomiId::new();
        let headers = endpoint.auth_headers(id).unwrap();
        assert_eq!(
            headers.get(HEADER_NAOMI_ID).unwrap().to_str().unwrap(),
            id.to_string()
        );
        assert_eq!(
            headers.get(AUTHORIZATION).unwrap().to_str().unwrap(),
            "Bearer secret"
        );
    }

    #[test]
    fn amygdala_readout_body_uses_kind_tag() {
        let body = AmygdalaReadoutBody {
            kind: ReadoutKind::Input,
        };
        let json = serde_json::to_value(body).unwrap();
        assert_eq!(json, serde_json::json!({"kind": {"kind": "input"}}));

        let body = AmygdalaReadoutBody {
            kind: ReadoutKind::Candidate { idx: 2 },
        };
        let json = serde_json::to_value(body).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"kind": {"kind": "candidate", "idx": 2}})
        );
    }

    #[test]
    fn amygdala_readout_resp_flattens_signal() {
        // Server emits AmygdalaSignal fields at top level alongside rnd_loss
        // and state_hash; deserialization must accept that flat shape.
        let raw = serde_json::json!({
            "valence": 0.1,
            "arousal": 0.5,
            "novelty": 0.4,
            "interrupt_strength": 0.3,
            "rnd_loss": 0.01,
            "state_hash": "abc123"
        });
        let parsed: AmygdalaReadoutResp = serde_json::from_value(raw).unwrap();
        assert!((parsed.signal.valence - 0.1).abs() < 1e-6);
        assert!((parsed.signal.arousal - 0.5).abs() < 1e-6);
        assert_eq!(parsed.state_hash, "abc123");
    }

    #[test]
    fn amygdala_consume_body_serializes_events_array() {
        let events = vec![
            RenderedEvent { kind: "obs".into(), text: "hi".into() },
            RenderedEvent { kind: "exec".into(), text: "ran tool".into() },
        ];
        let body = AmygdalaConsumeBody { events: &events };
        let json = serde_json::to_value(body).unwrap();
        assert_eq!(json["events"][0]["kind"], "obs");
        assert_eq!(json["events"][0]["text"], "hi");
        assert_eq!(json["events"][1]["kind"], "exec");
    }
}
