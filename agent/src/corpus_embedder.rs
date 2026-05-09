//! Bridge between the async `naomi_inference::Embedder` and the sync
//! `naomi_corpus::Corpus`.
//!
//! The Embedder runs off-stage (HTTP / GPU / batched) and the corpus is a
//! sync SQLite-backed store guarded by a tokio mutex. This bridge does the
//! one thing that touches both: call `embed`, then under the corpus lock
//! call `set_embedding`. It does not own either party — the embedder is a
//! shared `Arc<dyn Embedder>` and the corpus mutex is shared with the rest
//! of the agent.
//!
//! The wiring is intentionally not done here: pump/cycle/main decide when
//! to invoke the bridge. This module just exposes a callable surface.

use std::sync::Arc;

use thiserror::Error;
use tokio::sync::Mutex as TokioMutex;

use naomi_corpus::{Corpus, CorpusError};
use naomi_inference::common::{InferenceError, NaomiId};
use naomi_inference::embedder::{EmbedRequest, Embedder};

/// Errors surfaced when bridging an embedder call into the corpus.
#[derive(Debug, Error)]
pub enum CorpusEmbedError {
    #[error("embedder failed: {0}")]
    Embedder(#[from] InferenceError),
    #[error("corpus rejected write: {0}")]
    Corpus(#[from] CorpusError),
    /// The embedder returned, but with fewer vectors than the caller asked
    /// for (or zero on a single-text call). Treated as a backend bug rather
    /// than something to retry transparently.
    #[error("embedder returned {got} vectors, expected {expected}")]
    EmptyResponse { expected: usize, got: usize },
}

/// Glue between the async embedder and the sync corpus.
///
/// `embedder` is a trait object so any backend (HTTP, fallback, stub) plugs
/// in; the bridge does not care which. `corpus` is shared with the rest of
/// the agent — this struct only holds it long enough to write embeddings.
pub struct CorpusEmbedder {
    embedder: Arc<dyn Embedder>,
    corpus: Arc<TokioMutex<Corpus>>,
    naomi_id: NaomiId,
}

impl CorpusEmbedder {
    pub fn new(
        embedder: Arc<dyn Embedder>,
        corpus: Arc<TokioMutex<Corpus>>,
        naomi_id: NaomiId,
    ) -> Self {
        Self {
            embedder,
            corpus,
            naomi_id,
        }
    }

    /// Embed a single text and persist it under `node_id`.
    ///
    /// Locks the corpus only after the embedder call returns, so the lock
    /// is held for one quick SQLite write and nothing else.
    pub async fn embed_memory(
        &self,
        node_id: &str,
        text: &str,
    ) -> Result<(), CorpusEmbedError> {
        let resp = self
            .embedder
            .embed(EmbedRequest {
                naomi_id: self.naomi_id,
                texts: vec![text.to_string()],
            })
            .await?;

        let vector = resp.vectors.into_iter().next().ok_or(
            CorpusEmbedError::EmptyResponse {
                expected: 1,
                got: 0,
            },
        )?;

        let mut corpus = self.corpus.lock().await;
        corpus.set_embedding(node_id, &vector)?;
        Ok(())
    }

    /// Embed N texts in one embedder call, then take the corpus lock once
    /// and write all the resulting vectors. Saves N-1 embedder round-trips
    /// AND N-1 lock cycles relative to looping `embed_memory`.
    ///
    /// `batch` is `&[(node_id, text)]`. The order of vectors returned by
    /// the embedder is assumed to match the order of `texts` sent — that's
    /// the documented contract on `Embedder::embed`.
    pub async fn embed_memories(
        &self,
        batch: &[(&str, &str)],
    ) -> Result<(), CorpusEmbedError> {
        if batch.is_empty() {
            return Ok(());
        }

        let texts: Vec<String> = batch.iter().map(|(_, t)| t.to_string()).collect();
        let expected = texts.len();
        let resp = self
            .embedder
            .embed(EmbedRequest {
                naomi_id: self.naomi_id,
                texts,
            })
            .await?;

        if resp.vectors.len() != expected {
            return Err(CorpusEmbedError::EmptyResponse {
                expected,
                got: resp.vectors.len(),
            });
        }

        let mut corpus = self.corpus.lock().await;
        for ((node_id, _), vector) in batch.iter().zip(resp.vectors.iter()) {
            corpus.set_embedding(node_id, vector)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use async_trait::async_trait;
    use std::sync::Mutex as StdMutex;

    use naomi_corpus::{Frontmatter, Memory};
    use naomi_inference::embedder::EmbedResponse;

    /// Fake embedder that returns canned per-text vectors and records every
    /// request it sees. Used to assert the bridge calls the embedder exactly
    /// once per `embed_*` invocation.
    struct FakeEmbedder {
        dim: u32,
        /// Per-text canned vectors, cycled by index. If empty, returns
        /// `vec![0.0; dim]` for each text.
        canned: Vec<Vec<f32>>,
        seen: StdMutex<Vec<EmbedRequest>>,
    }

    impl FakeEmbedder {
        fn new(dim: u32, canned: Vec<Vec<f32>>) -> Self {
            Self {
                dim,
                canned,
                seen: StdMutex::new(Vec::new()),
            }
        }

        fn call_count(&self) -> usize {
            self.seen.lock().unwrap().len()
        }
    }

    #[async_trait]
    impl Embedder for FakeEmbedder {
        async fn embed(
            &self,
            req: EmbedRequest,
        ) -> Result<EmbedResponse, InferenceError> {
            let vectors: Vec<Vec<f32>> = req
                .texts
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    self.canned
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| vec![0.0_f32; self.dim as usize])
                })
                .collect();
            self.seen.lock().unwrap().push(req);
            Ok(EmbedResponse {
                vectors,
                dim: self.dim,
            })
        }
    }

    fn fresh_corpus() -> (tempfile::TempDir, Arc<TokioMutex<Corpus>>) {
        let tmp = tempfile::tempdir().unwrap();
        let corpus = Corpus::open(tmp.path()).unwrap();
        (tmp, Arc::new(TokioMutex::new(corpus)))
    }

    async fn write_memory(corpus: &Arc<TokioMutex<Corpus>>, name: &str) {
        let mut guard = corpus.lock().await;
        let path = guard.memory_path(name);
        let m = Memory {
            path,
            frontmatter: Frontmatter {
                title: Some(name.into()),
                ..Default::default()
            },
            body: format!("# {name}\n"),
        };
        guard.write_memory(&m).unwrap();
    }

    #[tokio::test]
    async fn embed_memory_writes_through_to_corpus() {
        let (_tmp, corpus) = fresh_corpus();
        write_memory(&corpus, "a.md").await;

        let canned = vec![vec![0.1_f32, 0.2, 0.3, 0.4]];
        let embedder = Arc::new(FakeEmbedder::new(4, canned.clone()));
        let bridge = CorpusEmbedder::new(
            embedder.clone() as Arc<dyn Embedder>,
            corpus.clone(),
            NaomiId::default(),
        );

        bridge.embed_memory("a.md", "hello world").await.unwrap();

        assert_eq!(embedder.call_count(), 1);
        let stored = corpus
            .lock()
            .await
            .get_embedding("a.md")
            .unwrap()
            .expect("embedding should be persisted");
        for (a, b) in canned[0].iter().zip(stored.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[tokio::test]
    async fn embed_memories_batches_one_call_for_many_writes() {
        let (_tmp, corpus) = fresh_corpus();
        write_memory(&corpus, "a.md").await;
        write_memory(&corpus, "b.md").await;
        write_memory(&corpus, "c.md").await;

        let canned = vec![
            vec![1.0_f32, 0.0, 0.0],
            vec![0.0_f32, 1.0, 0.0],
            vec![0.0_f32, 0.0, 1.0],
        ];
        let embedder = Arc::new(FakeEmbedder::new(3, canned.clone()));
        let bridge = CorpusEmbedder::new(
            embedder.clone() as Arc<dyn Embedder>,
            corpus.clone(),
            NaomiId::default(),
        );

        let batch: Vec<(&str, &str)> = vec![
            ("a.md", "alpha"),
            ("b.md", "bravo"),
            ("c.md", "charlie"),
        ];
        bridge.embed_memories(&batch).await.unwrap();

        // One embedder call for all three writes — that's the whole point.
        assert_eq!(embedder.call_count(), 1);

        let guard = corpus.lock().await;
        for (name, expected) in [("a.md", &canned[0]), ("b.md", &canned[1]), ("c.md", &canned[2])] {
            let stored = guard
                .get_embedding(name)
                .unwrap()
                .unwrap_or_else(|| panic!("missing embedding for {name}"));
            for (a, b) in expected.iter().zip(stored.iter()) {
                assert!((a - b).abs() < 1e-6, "mismatch on {name}");
            }
        }
    }

    #[tokio::test]
    async fn embed_memories_empty_batch_is_noop() {
        let (_tmp, corpus) = fresh_corpus();
        let embedder = Arc::new(FakeEmbedder::new(4, Vec::new()));
        let bridge = CorpusEmbedder::new(
            embedder.clone() as Arc<dyn Embedder>,
            corpus.clone(),
            NaomiId::default(),
        );

        bridge.embed_memories(&[]).await.unwrap();
        assert_eq!(
            embedder.call_count(),
            0,
            "empty batch must not hit the embedder"
        );
    }
}
