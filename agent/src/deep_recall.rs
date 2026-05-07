//! `deep_recall`: planner-callable hippocampus retrieval with larger K.
//!
//! Baseline retrieval runs every cycle automatically (top-K against the
//! observation embedding). Deep recall is the planner's escape hatch when
//! it wants more / deeper grounding — explicit query, larger K, optional
//! semantic chaining once the entity graph populates.
//!
//! Dispatch shape: this tool is registered in the registry so the planner
//! prompt advertises its name + schema and the parser routes calls by
//! name, but `execute` is never called via the registry. The cycle
//! short-circuits before `tools.dispatch` and runs the retrieval inline
//! using its own `embedder` + `hippo` refs (`run_deep_recall` below). That
//! avoids wrapping the entire hippo in an `Arc<Mutex>` just for this one
//! read-only path.

use async_trait::async_trait;
use serde_json::{Value, json};

use naomi_inference::{EmbedRequest, Embedder, NaomiId};

use crate::executor::{Tool, ToolError, ToolKind};
use crate::hippocampus::Hippocampus;

pub const DEEP_RECALL_TOOL_NAME: &str = "deep_recall";

/// Default K when the planner doesn't specify. Larger than baseline (5);
/// smaller than the in-memory store so latency stays reasonable.
const DEFAULT_TOP_K: usize = 20;
/// Hard cap to prevent runaway prompts.
const MAX_TOP_K: usize = 100;

pub struct DeepRecallTool;

#[async_trait]
impl Tool for DeepRecallTool {
    fn name(&self) -> &str {
        DEEP_RECALL_TOOL_NAME
    }
    fn description(&self) -> &str {
        "Retrieve a larger set of related episodes from the hippocampus for \
         a specific query. Use when you want grounding beyond the baseline \
         retrieval that already runs every cycle — e.g. \"have I solved \
         this before?\", \"when did the user last mention X?\". Args: query \
         (string, required), top_k (int, default 20, max 100). Returns a \
         list of episodes with summary + score."
    }
    fn kind(&self) -> ToolKind {
        ToolKind::Internal
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string" },
                "top_k": { "type": "integer", "minimum": 1, "maximum": MAX_TOP_K }
            },
            "required": ["query"],
            "additionalProperties": false
        })
    }
    async fn execute(&self, _args: Value) -> Result<Value, ToolError> {
        // Registry dispatch never reaches here; the cycle short-circuits
        // deep_recall to call `run_deep_recall` with cycle-scope refs.
        // If we *do* get here, something has misrouted.
        Err(ToolError::Failed(
            "deep_recall must be dispatched in-cycle; registry execute() should not be called"
                .into(),
        ))
    }
}

/// In-cycle dispatch. Embeds the query, runs hippo retrieval, returns a
/// JSON value shaped like the registry path's `ExecutorResult.output`.
pub async fn run_deep_recall<E, H>(
    embedder: &E,
    hippo: &H,
    naomi_id: NaomiId,
    args: &Value,
) -> Result<Value, ToolError>
where
    E: Embedder + ?Sized,
    H: Hippocampus + ?Sized,
{
    let query = args.get("query").and_then(|v| v.as_str()).ok_or_else(|| {
        ToolError::InvalidArgs {
            tool: DEEP_RECALL_TOOL_NAME.into(),
            message: "missing string field 'query'".into(),
        }
    })?;
    let top_k = args
        .get("top_k")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(DEFAULT_TOP_K)
        .min(MAX_TOP_K)
        .max(1);

    let embed = embedder
        .embed(EmbedRequest {
            naomi_id,
            texts: vec![query.to_string()],
        })
        .await
        .map_err(|e| ToolError::Failed(format!("embedder failed: {e}")))?;
    let qvec = embed.vectors.into_iter().next().ok_or_else(|| {
        ToolError::Failed("embedder returned no vectors".into())
    })?;

    let hits = hippo
        .retrieve(&qvec, top_k)
        .await
        .map_err(|e| ToolError::Failed(format!("hippo retrieve failed: {e}")))?;

    let episodes: Vec<Value> = hits
        .into_iter()
        .map(|h| {
            json!({
                "episode_id": h.episode_id.to_string(),
                "score": h.score,
                "summary": h.summary,
            })
        })
        .collect();

    Ok(json!({
        "query": query,
        "count": episodes.len(),
        "episodes": episodes,
    }))
}
