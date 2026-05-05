//! Episodic store + retrieval.
//!
//! Trait-backed so the storage choice (in-memory, sqlite-vec, hnswlib) can
//! evolve without touching the cycle. v1 ships an in-memory `Vec` with
//! cosine similarity — fits laptop trace volumes for years and is one
//! screen of code; promote when persistence-across-restart matters.

use std::collections::HashMap;

use async_trait::async_trait;

use naomi_trace::{EpisodeId, ThreadId};

#[derive(Clone, Debug)]
pub struct HippoEpisode {
    pub episode_id: EpisodeId,
    pub summary_text: String,
    pub embedding: Vec<f32>,
    pub tags: Vec<String>,
    pub thread_id: Option<ThreadId>,
    pub replay_priority: f32,
}

#[derive(Clone, Debug)]
pub struct HippoHit {
    pub episode_id: EpisodeId,
    pub score: f32,
    pub summary: String,
}

#[async_trait]
pub trait Hippocampus: Send + Sync {
    /// Insert one episode. Caller is responsible for the embedding (the
    /// embedder is an inference-layer concern).
    async fn write(&mut self, episode: HippoEpisode) -> Result<(), HippoError>;

    /// Top-K cosine retrieval against a pre-computed query embedding.
    async fn retrieve(
        &self,
        query: &[f32],
        top_k: usize,
    ) -> Result<Vec<HippoHit>, HippoError>;

    /// Total episodes resident; primarily for tests and observability.
    async fn len(&self) -> usize;

    /// Apply SHY salience decay: multiply every episode's
    /// `replay_priority` by `decay`, then add per-episode reinforcement
    /// bumps. Returns the number of episodes touched.
    ///
    /// SHY decays salience, not content — episodes whose priority falls
    /// to zero are still in the store, just harder to surface.
    async fn apply_shy_decay(
        &mut self,
        decay: f32,
        reinforce: &HashMap<EpisodeId, f32>,
    ) -> Result<usize, HippoError>;
}

#[derive(Debug, thiserror::Error)]
pub enum HippoError {
    #[error("dimension mismatch: index expects {expected}, got {got}")]
    DimMismatch { expected: u32, got: u32 },
    #[error("storage error: {0}")]
    Storage(String),
}

pub struct InMemoryHippocampus {
    dim: u32,
    episodes: Vec<HippoEpisode>,
}

impl InMemoryHippocampus {
    pub fn new(dim: u32) -> Self {
        Self {
            dim,
            episodes: Vec::new(),
        }
    }
}

#[async_trait]
impl Hippocampus for InMemoryHippocampus {
    async fn write(&mut self, episode: HippoEpisode) -> Result<(), HippoError> {
        if episode.embedding.len() as u32 != self.dim {
            return Err(HippoError::DimMismatch {
                expected: self.dim,
                got: episode.embedding.len() as u32,
            });
        }
        self.episodes.push(episode);
        Ok(())
    }

    async fn retrieve(
        &self,
        query: &[f32],
        top_k: usize,
    ) -> Result<Vec<HippoHit>, HippoError> {
        if query.len() as u32 != self.dim {
            return Err(HippoError::DimMismatch {
                expected: self.dim,
                got: query.len() as u32,
            });
        }
        let mut scored: Vec<(f32, &HippoEpisode)> = self
            .episodes
            .iter()
            .map(|ep| (cosine(query, &ep.embedding), ep))
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        Ok(scored
            .into_iter()
            .take(top_k)
            .map(|(score, ep)| HippoHit {
                episode_id: ep.episode_id,
                score,
                summary: ep.summary_text.clone(),
            })
            .collect())
    }

    async fn len(&self) -> usize {
        self.episodes.len()
    }

    async fn apply_shy_decay(
        &mut self,
        decay: f32,
        reinforce: &HashMap<EpisodeId, f32>,
    ) -> Result<usize, HippoError> {
        for ep in self.episodes.iter_mut() {
            ep.replay_priority *= decay;
            if let Some(bump) = reinforce.get(&ep.episode_id) {
                ep.replay_priority += *bump;
            }
        }
        Ok(self.episodes.len())
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    dot / denom
}
