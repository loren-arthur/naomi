//! The wake-time planner: large LM that emits candidate plans.
//!
//! Bit-locked to Qwen3-14B + the per-instance LoRA adapter chain. Backends
//! are all "the same base, served somewhere": local llama.cpp, remote
//! llama.cpp / vLLM, Fireworks serverless LoRA. Cloud LLMs from other
//! vendors are *not* valid `Planner` backends — they break bit-matching.

use async_trait::async_trait;
use bytes::Bytes;

use crate::common::{
    AdapterId, ChatCompletionRequest, ChatCompletionResponse, InferenceError, NaomiId,
};

#[async_trait]
pub trait Planner: Send + Sync {
    /// Run a single candidate-generation pass. Caller is responsible for
    /// prompt assembly and parsing the structured output back into
    /// `naomi_trace::Plan` candidates.
    async fn propose(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, InferenceError>;

    /// Push a freshly trained LoRA adapter to the host. Default impl errors;
    /// hosts that manage adapters out-of-band (e.g. a sidecar deploy script)
    /// can leave it unimplemented.
    async fn upload_adapter(
        &self,
        _naomi_id: NaomiId,
        _name: AdapterId,
        _bytes: Bytes,
    ) -> Result<(), InferenceError> {
        Err(InferenceError::Transport(
            "upload_adapter not supported by this backend".into(),
        ))
    }

    /// List adapters the host has resident for this naomi.
    async fn list_adapters(
        &self,
        _naomi_id: NaomiId,
    ) -> Result<Vec<AdapterId>, InferenceError> {
        Err(InferenceError::Transport(
            "list_adapters not supported by this backend".into(),
        ))
    }
}
