//! Failover wrapper.
//!
//! `local_stack.md` names the policy: try the primary inference host (e.g.
//! the laptop's llama.cpp / vLLM); on availability errors, fall back to a
//! bit-matched secondary (e.g. Fireworks serverless LoRA). Backend-level
//! errors (rejected request, missing adapter) surface directly — only
//! availability errors trigger failover.

use async_trait::async_trait;
use bytes::Bytes;

use crate::common::{
    AdapterId, ChatCompletionRequest, ChatCompletionResponse, InferenceError, NaomiId,
};
use crate::embedder::{EmbedRequest, EmbedResponse, Embedder};
use crate::planner::Planner;

pub struct WithFallback<P, S> {
    pub primary: P,
    pub secondary: S,
}

impl<P, S> WithFallback<P, S> {
    pub fn new(primary: P, secondary: S) -> Self {
        Self { primary, secondary }
    }
}

fn is_availability(err: &InferenceError) -> bool {
    matches!(err, InferenceError::Unavailable | InferenceError::Timeout)
}

#[async_trait]
impl<P, S> Planner for WithFallback<P, S>
where
    P: Planner,
    S: Planner,
{
    async fn propose(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, InferenceError> {
        match self.primary.propose(req.clone()).await {
            Ok(resp) => Ok(resp),
            Err(err) if is_availability(&err) => self.secondary.propose(req).await,
            Err(err) => Err(err),
        }
    }

    /// Adapter pushes go to both hosts so the secondary can serve when the
    /// primary is unreachable. Secondary failures are surfaced — losing the
    /// secondary is not fatal at upload time, but the caller decides whether
    /// to ignore.
    async fn upload_adapter(
        &self,
        naomi_id: NaomiId,
        name: AdapterId,
        bytes: Bytes,
    ) -> Result<(), InferenceError> {
        self.primary
            .upload_adapter(naomi_id, name.clone(), bytes.clone())
            .await?;
        self.secondary.upload_adapter(naomi_id, name, bytes).await
    }

    async fn list_adapters(&self, naomi_id: NaomiId) -> Result<Vec<AdapterId>, InferenceError> {
        match self.primary.list_adapters(naomi_id).await {
            Ok(v) => Ok(v),
            Err(err) if is_availability(&err) => self.secondary.list_adapters(naomi_id).await,
            Err(err) => Err(err),
        }
    }
}

#[async_trait]
impl<P, S> Embedder for WithFallback<P, S>
where
    P: Embedder,
    S: Embedder,
{
    async fn embed(&self, req: EmbedRequest) -> Result<EmbedResponse, InferenceError> {
        match self.primary.embed(req.clone()).await {
            Ok(resp) => Ok(resp),
            Err(err) if is_availability(&err) => self.secondary.embed(req).await,
            Err(err) => Err(err),
        }
    }
}
