//! Sleep-time reflection judge.
//!
//! Default backend is the same Planner instance used at wake time (same
//! weights, slower invocation, with hindsight in the prompt). The optional
//! cloud judge — Claude with prompt caching — slots in here. Distinct trait
//! from [`crate::Planner`] because invocation site, prompt template, and
//! trust model differ; reflection is *never* on the wake hot path.

use async_trait::async_trait;

use crate::common::{ChatCompletionRequest, ChatCompletionResponse, InferenceError};
use crate::planner::Planner;

#[async_trait]
pub trait ReflectionJudge: Send + Sync {
    async fn judge(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, InferenceError>;
}

/// Default backend: route reflection through the same `Planner` used at
/// wake time. Same weights, different prompt template, slower invocation.
/// Cloud judges (e.g. Claude with prompt caching) implement
/// `ReflectionJudge` directly and replace this wrapper at construction.
pub struct PlannerAsJudge<'a, P: ?Sized>(pub &'a P);

#[async_trait]
impl<P> ReflectionJudge for PlannerAsJudge<'_, P>
where
    P: Planner + ?Sized,
{
    async fn judge(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, InferenceError> {
        self.0.propose(req).await
    }
}
