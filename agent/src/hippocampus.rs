//! Episodic store + retrieval.
//!
//! Trait-backed so the storage choice (in-memory, sqlite-vec, hnswlib) can
//! evolve without touching the cycle. v1 ships an in-memory `Vec` with
//! cosine similarity — fits laptop trace volumes for years and is one
//! screen of code; promote when persistence-across-restart matters.
//!
//! Two retrieval channels in v1:
//! - **Vector**: cosine similarity over the embedding index.
//! - **Graph**: bounded Personalized PageRank over an entity/episode
//!   bipartite graph populated by nap consolidation.
//!
//! `retrieve_fused` runs both and combines them via Reciprocal Rank
//! Fusion. The graph channel returns nothing until consolidation has
//! populated entity edges, so callers can use it from day one without
//! special-casing the empty-graph case.

use std::collections::{HashMap, HashSet};

use async_trait::async_trait;

use naomi_trace::{EntityRef, EpisodeId, EventId, RelationRef, ThreadId};

#[derive(Clone, Debug)]
pub struct HippoEpisode {
    pub episode_id: EpisodeId,
    pub summary_text: String,
    pub embedding: Vec<f32>,
    pub tags: Vec<String>,
    pub thread_id: Option<ThreadId>,
    pub replay_priority: f32,
    /// Entities mentioned in this episode. Populated by nap
    /// consolidation; empty at the initial wake-time write.
    pub entities: Vec<EntityRef>,
    /// Inter-entity relations within this episode.
    pub relations: Vec<RelationRef>,
    /// Trace event id of the original `HippoWrite` that durably recorded
    /// this episode. Used as `parent_id` for back-fill annotations
    /// (`HippoConsolidation`, `HippoRetrievalAnnotation`) so they
    /// link cleanly to the source write in the trace.
    pub original_hippo_write_id: Option<EventId>,
}

impl HippoEpisode {
    /// Convenience for callers that don't carry entities at write time
    /// (cycle.rs's wake-time write goes through this; consolidation
    /// fills them in later via `update_summary_and_tags`).
    pub fn without_entities(
        episode_id: EpisodeId,
        summary_text: String,
        embedding: Vec<f32>,
        tags: Vec<String>,
        thread_id: Option<ThreadId>,
        replay_priority: f32,
    ) -> Self {
        Self {
            episode_id,
            summary_text,
            embedding,
            tags,
            thread_id,
            replay_priority,
            entities: Vec::new(),
            relations: Vec::new(),
            original_hippo_write_id: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HippoHit {
    pub episode_id: EpisodeId,
    pub score: f32,
    pub summary: String,
}

/// Configuration for the fused retrieve path. Kept separate from the
/// agent's `Tunables` so the trait stays standalone-testable.
#[derive(Copy, Clone, Debug)]
pub struct FusedRetrievalConfig {
    pub vector_top_k: usize,
    pub graph_top_k: usize,
    pub final_top_k: usize,
    pub ppr_damping: f32,
    pub ppr_hops: u32,
    pub rrf_k: u32,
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

    /// Two-channel retrieval: vector similarity + graph PPR seeded on
    /// `query_entities`, fused by RRF. Falls back to vector-only when
    /// the graph is empty (which is the case until nap consolidation
    /// has populated entity edges).
    async fn retrieve_fused(
        &self,
        query: &[f32],
        query_entities: &[String],
        cfg: FusedRetrievalConfig,
    ) -> Result<Vec<HippoHit>, HippoError>;

    /// Most-recent episodes for a given thread, newest last. Bounded by
    /// `n` and used by the nap consolidation pass to pull the
    /// just-completed task's episodes for re-summarization.
    async fn recent_for_thread(
        &self,
        thread_id: Option<ThreadId>,
        n: usize,
    ) -> Result<Vec<HippoEpisode>, HippoError>;

    /// Refine an episode's summary/tags/entities in place. Used by nap
    /// consolidation; the original `HippoWrite` event in the trace is
    /// the durable record, this updates the in-memory index that
    /// retrieval reads.
    async fn update_summary_and_tags(
        &mut self,
        episode_id: EpisodeId,
        summary: String,
        tags: Vec<String>,
        entities: Vec<EntityRef>,
        relations: Vec<RelationRef>,
    ) -> Result<bool, HippoError>;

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
    /// entity_id → set of episodes that mention it. Populated by writes
    /// and by `update_summary_and_tags` (which is what nap consolidation
    /// calls).
    entity_index: HashMap<String, HashSet<EpisodeId>>,
    /// `α` in the salience bias `1 + α · tanh(|replay_priority|)` applied
    /// post-cosine and post-RRF. `0.0` disables the bias (the previous
    /// behavior). Bounded multiplier so high-salience episodes lift but
    /// can't drown out semantically-relevant retrieval. The `abs` makes
    /// the bias symmetric in valence: strongly-negative episodes lift the
    /// same as strongly-positive ones (salience = magnitude, not polarity).
    salience_weight: f32,
}

impl InMemoryHippocampus {
    pub fn new(dim: u32) -> Self {
        Self {
            dim,
            episodes: Vec::new(),
            entity_index: HashMap::new(),
            salience_weight: 0.0,
        }
    }

    /// Builder: set the salience-bias `α`. See `salience_weight` field.
    pub fn with_salience_weight(mut self, alpha: f32) -> Self {
        self.salience_weight = alpha;
        self
    }

    fn salience_multiplier(&self, priority: f32) -> f32 {
        1.0 + self.salience_weight * priority.abs().tanh()
    }

    fn priority_for(&self, episode_id: EpisodeId) -> f32 {
        self.episodes
            .iter()
            .find(|ep| ep.episode_id == episode_id)
            .map(|ep| ep.replay_priority)
            .unwrap_or(0.0)
    }

    fn rebuild_entity_index_for(&mut self, episode_id: EpisodeId) {
        // Cheap: drop this episode from every entity bucket and re-add
        // it under its current entities. Linear in number of buckets;
        // fine at v1 scale.
        for bucket in self.entity_index.values_mut() {
            bucket.remove(&episode_id);
        }
        let entities: Vec<String> = self
            .episodes
            .iter()
            .find(|ep| ep.episode_id == episode_id)
            .map(|ep| ep.entities.iter().map(|e| e.id.clone()).collect())
            .unwrap_or_default();
        for eid in entities {
            self.entity_index
                .entry(eid)
                .or_default()
                .insert(episode_id);
        }
    }

    /// Bounded Personalized PageRank seeded on `seed_entities`. Returns a
    /// map from `EpisodeId` to PPR mass. Implementation: BFS from
    /// seed entities up to `hops` steps, with each step contributing
    /// `damping^step` mass. Crude vs. true PPR but cheap, deterministic,
    /// and good enough to test fusion behavior. Swap for a proper
    /// power-iteration PPR once the graph grows beyond toy size.
    fn ppr(
        &self,
        seed_entities: &[String],
        damping: f32,
        hops: u32,
    ) -> HashMap<EpisodeId, f32> {
        let mut episode_mass: HashMap<EpisodeId, f32> = HashMap::new();
        let mut entity_visited: HashSet<String> = HashSet::new();
        let mut frontier: Vec<String> = seed_entities
            .iter()
            .filter(|e| self.entity_index.contains_key(*e))
            .cloned()
            .collect();
        let mut step_mass = 1.0_f32;
        for _ in 0..=hops {
            if frontier.is_empty() {
                break;
            }
            let mut next_frontier: HashSet<String> = HashSet::new();
            for entity in frontier.drain(..) {
                if !entity_visited.insert(entity.clone()) {
                    continue;
                }
                let Some(eps) = self.entity_index.get(&entity) else {
                    continue;
                };
                for &ep in eps {
                    *episode_mass.entry(ep).or_insert(0.0) += step_mass;
                    // Neighbors: every entity co-mentioned in `ep`.
                    if let Some(episode) = self.episodes.iter().find(|e| e.episode_id == ep) {
                        for co in &episode.entities {
                            if !entity_visited.contains(&co.id) {
                                next_frontier.insert(co.id.clone());
                            }
                        }
                    }
                }
            }
            frontier = next_frontier.into_iter().collect();
            step_mass *= damping;
        }
        episode_mass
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
        let ep_id = episode.episode_id;
        for entity in &episode.entities {
            self.entity_index
                .entry(entity.id.clone())
                .or_default()
                .insert(ep_id);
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
            .map(|ep| {
                let raw = cosine(query, &ep.embedding);
                (raw * self.salience_multiplier(ep.replay_priority), ep)
            })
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

    async fn retrieve_fused(
        &self,
        query: &[f32],
        query_entities: &[String],
        cfg: FusedRetrievalConfig,
    ) -> Result<Vec<HippoHit>, HippoError> {
        let vector_hits = self.retrieve(query, cfg.vector_top_k).await?;

        // Graph channel — empty until consolidation has populated edges.
        let graph_hits: Vec<HippoHit> = if self.entity_index.is_empty() || query_entities.is_empty()
        {
            Vec::new()
        } else {
            let mass = self.ppr(query_entities, cfg.ppr_damping, cfg.ppr_hops);
            let mut scored: Vec<(EpisodeId, f32)> = mass.into_iter().collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            scored
                .into_iter()
                .take(cfg.graph_top_k)
                .filter_map(|(ep_id, score)| {
                    self.episodes.iter().find(|e| e.episode_id == ep_id).map(|ep| HippoHit {
                        episode_id: ep_id,
                        score,
                        summary: ep.summary_text.clone(),
                    })
                })
                .collect()
        };

        // RRF fusion: each list contributes `1 / (rrf_k + rank)` to each
        // episode's combined score.
        let mut combined: HashMap<EpisodeId, (f32, String)> = HashMap::new();
        let k = cfg.rrf_k as f32;
        for (rank, hit) in vector_hits.iter().enumerate() {
            let entry = combined
                .entry(hit.episode_id)
                .or_insert((0.0, hit.summary.clone()));
            entry.0 += 1.0 / (k + (rank as f32 + 1.0));
        }
        for (rank, hit) in graph_hits.iter().enumerate() {
            let entry = combined
                .entry(hit.episode_id)
                .or_insert((0.0, hit.summary.clone()));
            entry.0 += 1.0 / (k + (rank as f32 + 1.0));
        }

        let mut fused: Vec<HippoHit> = combined
            .into_iter()
            .map(|(episode_id, (score, summary))| {
                let priority = self.priority_for(episode_id);
                HippoHit {
                    episode_id,
                    score: score * self.salience_multiplier(priority),
                    summary,
                }
            })
            .collect();
        fused.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        fused.truncate(cfg.final_top_k);
        Ok(fused)
    }

    async fn recent_for_thread(
        &self,
        thread_id: Option<ThreadId>,
        n: usize,
    ) -> Result<Vec<HippoEpisode>, HippoError> {
        let mut matches: Vec<HippoEpisode> = self
            .episodes
            .iter()
            .rev()
            .filter(|ep| ep.thread_id == thread_id)
            .take(n)
            .cloned()
            .collect();
        matches.reverse();
        Ok(matches)
    }

    async fn update_summary_and_tags(
        &mut self,
        episode_id: EpisodeId,
        summary: String,
        tags: Vec<String>,
        entities: Vec<EntityRef>,
        relations: Vec<RelationRef>,
    ) -> Result<bool, HippoError> {
        let updated = if let Some(ep) = self.episodes.iter_mut().find(|e| e.episode_id == episode_id)
        {
            ep.summary_text = summary;
            ep.tags = tags;
            ep.entities = entities;
            ep.relations = relations;
            true
        } else {
            false
        };
        if updated {
            self.rebuild_entity_index_for(episode_id);
        }
        Ok(updated)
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

#[cfg(test)]
mod tests {
    use super::*;
    use naomi_trace::EpisodeId;

    fn episode(id: EpisodeId, embedding: Vec<f32>, entities: Vec<&str>) -> HippoEpisode {
        HippoEpisode {
            episode_id: id,
            summary_text: format!("ep-{id}"),
            embedding,
            tags: Vec::new(),
            thread_id: None,
            replay_priority: 1.0,
            entities: entities
                .into_iter()
                .map(|e| EntityRef {
                    id: e.to_string(),
                    kind: "x".into(),
                    surface: e.to_string(),
                })
                .collect(),
            relations: Vec::new(),
            original_hippo_write_id: None,
        }
    }

    #[tokio::test]
    async fn fused_retrieval_falls_back_to_vector_when_graph_empty() {
        let mut hippo = InMemoryHippocampus::new(2);
        let a = EpisodeId::new();
        let b = EpisodeId::new();
        hippo.write(episode(a, vec![1.0, 0.0], vec![])).await.unwrap();
        hippo.write(episode(b, vec![0.0, 1.0], vec![])).await.unwrap();

        let cfg = FusedRetrievalConfig {
            vector_top_k: 5,
            graph_top_k: 5,
            final_top_k: 5,
            ppr_damping: 0.85,
            ppr_hops: 2,
            rrf_k: 60,
        };
        let hits = hippo
            .retrieve_fused(&[1.0, 0.0], &["nonexistent".into()], cfg)
            .await
            .unwrap();
        assert!(!hits.is_empty(), "vector channel should still produce hits");
        assert_eq!(hits[0].episode_id, a);
    }

    #[tokio::test]
    async fn fused_retrieval_uses_graph_when_entities_match() {
        let mut hippo = InMemoryHippocampus::new(2);
        let a = EpisodeId::new();
        let b = EpisodeId::new();
        // a is far from query in vector space but tagged with the query
        // entity; b is close in vector space but no entity match.
        hippo.write(episode(a, vec![0.0, 1.0], vec!["loren"])).await.unwrap();
        hippo.write(episode(b, vec![1.0, 0.0], vec![])).await.unwrap();

        let cfg = FusedRetrievalConfig {
            vector_top_k: 5,
            graph_top_k: 5,
            final_top_k: 5,
            ppr_damping: 0.85,
            ppr_hops: 2,
            rrf_k: 60,
        };
        let hits = hippo
            .retrieve_fused(&[1.0, 0.0], &["loren".into()], cfg)
            .await
            .unwrap();
        let ids: Vec<EpisodeId> = hits.iter().map(|h| h.episode_id).collect();
        assert!(ids.contains(&a), "graph channel should surface the entity-tagged episode");
        assert!(ids.contains(&b), "vector channel should still surface the close-vector episode");
    }

    #[tokio::test]
    async fn update_summary_and_tags_repopulates_entity_index() {
        let mut hippo = InMemoryHippocampus::new(2);
        let a = EpisodeId::new();
        hippo.write(episode(a, vec![1.0, 0.0], vec![])).await.unwrap();

        let updated = hippo
            .update_summary_and_tags(
                a,
                "refined".into(),
                vec!["t1".into()],
                vec![EntityRef {
                    id: "loren".into(),
                    kind: "person".into(),
                    surface: "Loren".into(),
                }],
                vec![],
            )
            .await
            .unwrap();
        assert!(updated);
        assert!(hippo.entity_index.get("loren").unwrap().contains(&a));
    }

    #[tokio::test]
    async fn salience_weight_lifts_high_priority_over_closer_vector_match() {
        // Two episodes: `near` is a closer cosine match but low priority;
        // `salient` is slightly worse on cosine but high priority. With
        // `salience_weight = 0` `near` wins; with a strong weight the
        // bounded multiplier flips the order.
        let near = EpisodeId::new();
        let salient = EpisodeId::new();
        let build = |alpha: f32| async move {
            let mut hippo = InMemoryHippocampus::new(2).with_salience_weight(alpha);
            let mut ep_near = episode(near, vec![1.0, 0.0], vec![]);
            ep_near.replay_priority = 0.0;
            let mut ep_salient = episode(salient, vec![0.95, 0.31], vec![]);
            ep_salient.replay_priority = 2.0;
            hippo.write(ep_near).await.unwrap();
            hippo.write(ep_salient).await.unwrap();
            hippo
        };

        let neutral = build(0.0).await;
        let hits = neutral.retrieve(&[1.0, 0.0], 2).await.unwrap();
        assert_eq!(hits[0].episode_id, near, "α=0: cosine wins");

        let weighted = build(0.5).await;
        let hits = weighted.retrieve(&[1.0, 0.0], 2).await.unwrap();
        assert_eq!(
            hits[0].episode_id, salient,
            "α=0.5: salience bias lifts high-priority episode"
        );
    }

    #[tokio::test]
    async fn salience_bias_is_symmetric_in_sign() {
        // Negative priority shouldn't demote below baseline — abs() makes
        // the bias treat magnitude, not polarity.
        let mut hippo = InMemoryHippocampus::new(2).with_salience_weight(0.5);
        let neg = EpisodeId::new();
        let zero = EpisodeId::new();
        let mut ep_neg = episode(neg, vec![1.0, 0.0], vec![]);
        ep_neg.replay_priority = -1.0;
        let mut ep_zero = episode(zero, vec![1.0, 0.0], vec![]);
        ep_zero.replay_priority = 0.0;
        hippo.write(ep_neg).await.unwrap();
        hippo.write(ep_zero).await.unwrap();

        let hits = hippo.retrieve(&[1.0, 0.0], 2).await.unwrap();
        let neg_score = hits.iter().find(|h| h.episode_id == neg).unwrap().score;
        let zero_score = hits.iter().find(|h| h.episode_id == zero).unwrap().score;
        assert!(
            neg_score >= zero_score,
            "negative priority should not demote: neg={neg_score} zero={zero_score}"
        );
    }

    #[tokio::test]
    async fn recent_for_thread_returns_newest_last() {
        use naomi_trace::ThreadId;
        let mut hippo = InMemoryHippocampus::new(2);
        let t = ThreadId::new();
        let mut ids = Vec::new();
        for _ in 0..5 {
            let id = EpisodeId::new();
            ids.push(id);
            let mut ep = episode(id, vec![1.0, 0.0], vec![]);
            ep.thread_id = Some(t);
            hippo.write(ep).await.unwrap();
        }
        let recent = hippo.recent_for_thread(Some(t), 3).await.unwrap();
        assert_eq!(recent.len(), 3);
        assert_eq!(recent[2].episode_id, ids[4]);
    }
}
