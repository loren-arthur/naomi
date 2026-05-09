//! Retrieval over the corpus.
//!
//! The shape:
//! 1. Cosine-rank every embedding by similarity to the query vector.
//!    (Linear scan; fine at expected scale of low thousands of nodes.
//!    Replace with HNSW / sqlite-vss when rows climb past ~50k.)
//! 2. Among the top similarity hits that are *memories*, seed personalized
//!    PageRank — propagate authority along the typed-link graph so connected
//!    memories ride along with the seeds.
//! 3. Blend: final score = sim + `pr_weight` × normalized PR. Trace and
//!    inbox chunks get sim only (no graph structure). Memories get both.
//!
//! This is the layer the planner's retrieval surface calls into. Embeddings
//! are pre-computed by the caller (the inference embedder is async; corpus
//! stays sync) and persisted via `Corpus::set_embedding`.

use rusqlite::{OptionalExtension, params};

use crate::corpus::{Corpus, CorpusError};

/// One result from a retrieval query.
#[derive(Clone, Debug)]
pub struct ScoredNode {
    pub node_id: String,
    pub kind: NodeKind,
    pub path: String,
    pub score: f32,
    /// Raw cosine similarity, kept for debugging / re-ranking experiments.
    pub similarity: f32,
    /// Normalized personalized-PageRank score (0 for non-memory nodes).
    pub pagerank: f32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Memory,
    Trace,
    Inbox,
}

impl NodeKind {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "memory" => Some(Self::Memory),
            "trace" => Some(Self::Trace),
            "inbox" => Some(Self::Inbox),
            _ => None,
        }
    }
}

/// Options that shape ranking. Defaults are reasonable starting points; let
/// the planner's RL eventually push these around.
#[derive(Clone, Debug)]
pub struct RetrievalOpts {
    pub limit: usize,
    /// How many top similarity hits feed into the PageRank seed set.
    pub seed_count: usize,
    /// Weight on the (normalized) PageRank contribution to the final score.
    pub pr_weight: f32,
    /// PageRank damping.
    pub pr_alpha: f64,
    /// Power-iteration count.
    pub pr_iters: u32,
}

impl Default for RetrievalOpts {
    fn default() -> Self {
        Self {
            limit: 20,
            seed_count: 8,
            pr_weight: 0.3,
            pr_alpha: 0.85,
            pr_iters: 30,
        }
    }
}

impl Corpus {
    /// Persist a vector for `node_id`. Caller is responsible for embedding
    /// off-stage (the inference Embedder is async; corpus is sync).
    pub fn set_embedding(
        &mut self,
        node_id: &str,
        vector: &[f32],
    ) -> Result<(), CorpusError> {
        let bytes = vec_to_bytes(vector);
        self.db().conn().execute(
            "INSERT INTO embeddings (node_id, dim, vector) VALUES (?1, ?2, ?3)
             ON CONFLICT(node_id) DO UPDATE SET dim = excluded.dim, vector = excluded.vector",
            params![node_id, vector.len() as i64, bytes],
        )?;
        Ok(())
    }

    /// Read a stored vector. Returns `None` if no embedding has been set.
    pub fn get_embedding(&self, node_id: &str) -> Result<Option<Vec<f32>>, CorpusError> {
        let row: Option<(i64, Vec<u8>)> = self
            .db()
            .conn()
            .query_row(
                "SELECT dim, vector FROM embeddings WHERE node_id = ?1",
                [node_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        Ok(row.map(|(_, bytes)| bytes_to_vec(&bytes)))
    }

    /// Run a query against the corpus.
    pub fn retrieve(
        &self,
        query: &[f32],
        opts: &RetrievalOpts,
    ) -> Result<Vec<ScoredNode>, CorpusError> {
        // 1. Cosine over every embedding. Walk SQLite once.
        let mut hits: Vec<(String, NodeKind, String, f32)> = Vec::new();
        let mut stmt = self.db().conn().prepare(
            "SELECT n.id, n.kind, n.path, e.dim, e.vector
             FROM embeddings e JOIN nodes n ON e.node_id = n.id",
        )?;
        let mut rows = stmt.query([])?;
        let q_norm = norm(query);
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let kind_str: String = row.get(1)?;
            let path: String = row.get(2)?;
            let dim: i64 = row.get(3)?;
            let bytes: Vec<u8> = row.get(4)?;
            if dim as usize != query.len() {
                // Different vector space; skip rather than corrupt the ranking.
                continue;
            }
            let v = bytes_to_vec(&bytes);
            let sim = cosine_pre(query, q_norm, &v);
            let kind = NodeKind::parse(&kind_str).unwrap_or(NodeKind::Trace);
            hits.push((id, kind, path, sim));
        }

        if hits.is_empty() {
            return Ok(Vec::new());
        }

        // 2. PR seeds = top `seed_count` memory hits by similarity.
        let mut by_sim: Vec<usize> = (0..hits.len()).collect();
        by_sim.sort_by(|&a, &b| {
            hits[b]
                .3
                .partial_cmp(&hits[a].3)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let seed_ids: Vec<&str> = by_sim
            .iter()
            .filter_map(|&i| {
                if hits[i].1 == NodeKind::Memory {
                    Some(hits[i].0.as_str())
                } else {
                    None
                }
            })
            .take(opts.seed_count)
            .collect();

        // 3. Personalized PR over the in-memory link graph.
        let pr_scores: std::collections::HashMap<String, f64> = if seed_ids.is_empty() {
            std::collections::HashMap::new()
        } else {
            self.graph()
                .personalized_pagerank(&seed_ids, opts.pr_alpha, opts.pr_iters)
                .into_iter()
                .collect()
        };
        let pr_max = pr_scores
            .values()
            .copied()
            .fold(0.0_f64, f64::max)
            .max(f64::EPSILON);

        // 4. Blend.
        let mut scored: Vec<ScoredNode> = hits
            .into_iter()
            .map(|(id, kind, path, sim)| {
                let pr = match kind {
                    NodeKind::Memory => {
                        (pr_scores.get(&id).copied().unwrap_or(0.0) / pr_max) as f32
                    }
                    _ => 0.0,
                };
                let score = sim + opts.pr_weight * pr;
                ScoredNode {
                    node_id: id,
                    kind,
                    path,
                    score,
                    similarity: sim,
                    pagerank: pr,
                }
            })
            .collect();
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(opts.limit);
        Ok(scored)
    }
}

fn vec_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt().max(f32::EPSILON)
}

fn cosine_pre(q: &[f32], q_norm: f32, v: &[f32]) -> f32 {
    let dot: f32 = q.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
    let v_norm = norm(v);
    dot / (q_norm * v_norm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Frontmatter, Link, Memory};

    fn fresh() -> (tempfile::TempDir, Corpus) {
        let tmp = tempfile::tempdir().unwrap();
        let corpus = Corpus::open(tmp.path()).unwrap();
        (tmp, corpus)
    }

    fn write_memory(corpus: &mut Corpus, name: &str, links: Vec<&str>) {
        let m = Memory {
            path: corpus.memory_path(name),
            frontmatter: Frontmatter {
                title: Some(name.into()),
                links: links
                    .into_iter()
                    .map(|to| Link {
                        to: to.into(),
                        relation: None,
                    })
                    .collect(),
                ..Default::default()
            },
            body: format!("# {name}\n"),
        };
        corpus.write_memory(&m).unwrap();
    }

    #[test]
    fn round_trip_embedding() {
        let (_tmp, mut corpus) = fresh();
        write_memory(&mut corpus, "a.md", vec![]);
        let v = vec![0.1_f32, 0.2, 0.3, 0.4];
        corpus.set_embedding("a.md", &v).unwrap();
        let got = corpus.get_embedding("a.md").unwrap().unwrap();
        for (a, b) in v.iter().zip(got.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn retrieve_ranks_close_vectors_higher() {
        let (_tmp, mut corpus) = fresh();
        write_memory(&mut corpus, "a.md", vec![]);
        write_memory(&mut corpus, "b.md", vec![]);
        write_memory(&mut corpus, "c.md", vec![]);
        corpus.set_embedding("a.md", &[1.0, 0.0, 0.0]).unwrap();
        corpus.set_embedding("b.md", &[0.0, 1.0, 0.0]).unwrap();
        corpus.set_embedding("c.md", &[0.0, 0.0, 1.0]).unwrap();

        let opts = RetrievalOpts {
            seed_count: 0,    // disable PR for this test
            pr_weight: 0.0,
            ..Default::default()
        };
        let results = corpus.retrieve(&[1.0, 0.1, 0.0], &opts).unwrap();
        assert_eq!(results[0].node_id, "a.md");
    }

    #[test]
    fn pagerank_pulls_in_linked_neighbors() {
        let (_tmp, mut corpus) = fresh();
        // a.md links to b.md. Query is closest to a.md. Without PR, b would
        // rank below a unrelated c.md (which has its own embedding). With PR,
        // b should rise because a is its in-edge under personalized PR seeded
        // by the top similarity hit (a.md).
        write_memory(&mut corpus, "a.md", vec!["b.md"]);
        write_memory(&mut corpus, "b.md", vec![]);
        write_memory(&mut corpus, "c.md", vec![]);
        corpus.set_embedding("a.md", &[1.0, 0.0]).unwrap();
        corpus.set_embedding("b.md", &[-0.7, 0.7]).unwrap();
        corpus.set_embedding("c.md", &[-0.6, 0.8]).unwrap();

        let baseline = corpus
            .retrieve(
                &[1.0, 0.0],
                &RetrievalOpts {
                    pr_weight: 0.0,
                    ..Default::default()
                },
            )
            .unwrap();
        // Without PR, c.md beats b.md because it's slightly closer to the query.
        let baseline_b = baseline.iter().position(|r| r.node_id == "b.md").unwrap();
        let baseline_c = baseline.iter().position(|r| r.node_id == "c.md").unwrap();
        assert!(baseline_c < baseline_b);

        let with_pr = corpus
            .retrieve(
                &[1.0, 0.0],
                &RetrievalOpts {
                    pr_weight: 1.0,
                    seed_count: 4,
                    ..Default::default()
                },
            )
            .unwrap();
        // With PR weight high enough, b.md (linked from the seed a.md) should
        // overtake c.md.
        let with_pr_b = with_pr.iter().position(|r| r.node_id == "b.md").unwrap();
        let with_pr_c = with_pr.iter().position(|r| r.node_id == "c.md").unwrap();
        assert!(with_pr_b < with_pr_c);
    }

    #[test]
    fn dim_mismatch_skipped() {
        let (_tmp, mut corpus) = fresh();
        write_memory(&mut corpus, "a.md", vec![]);
        write_memory(&mut corpus, "b.md", vec![]);
        corpus.set_embedding("a.md", &[1.0, 0.0]).unwrap();
        corpus.set_embedding("b.md", &[1.0, 0.0, 0.0]).unwrap();
        let results = corpus
            .retrieve(&[1.0, 0.0], &RetrievalOpts::default())
            .unwrap();
        // Only a.md matches dim=2; b.md (dim=3) is silently skipped.
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].node_id, "a.md");
    }
}
