//! Sleep-time reflection judge.
//!
//! Default backend is the same Planner instance used at wake time (same
//! weights, slower invocation, with hindsight in the prompt). The optional
//! cloud judge — Claude with prompt caching — slots in here. Distinct trait
//! from [`crate::Planner`] because invocation site, prompt template, and
//! trust model differ; reflection is *never* on the wake hot path.

use async_trait::async_trait;

use crate::common::{ChatCompletionRequest, ChatCompletionResponse, InferenceError};

#[async_trait]
pub trait ReflectionJudge: Send + Sync {
    async fn judge(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, InferenceError>;
}
