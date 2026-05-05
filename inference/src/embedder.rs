//! Single-vector embedder for the hippocampus index.
//!
//! Bit-locked to bge-m3 (or its committed successor). Different model =
//! different vector space = corrupt index, so cloud-vendor embeddings are
//! *not* valid `Embedder` backends.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::common::{InferenceError, NaomiId};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmbedRequest {
    pub naomi_id: NaomiId,
    pub texts: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmbedResponse {
    pub vectors: Vec<Vec<f32>>,
    /// Dimensionality of every returned vector. Lets the index assert it
    /// matches the configured dim before insertion.
    pub dim: u32,
}

#[async_trait]
pub trait Embedder: Send + Sync {
    async fn embed(&self, req: EmbedRequest) -> Result<EmbedResponse, InferenceError>;
}
