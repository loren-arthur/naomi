//! Knowledge-engine tools that the LLM-native file tools can't cover:
//!
//! - `link` / `unlink` — typed-edge ops on memories. Frontmatter is
//!   structured YAML; raw `edit_file` against it is fragile, so these
//!   wrap validated `corpus.link` / `corpus.unlink` instead.
//! - `delete_file` — there's no LLM-native delete tool, and the planner
//!   needs a way to retract memories. Scoped to `memories/` via the
//!   same cap-std Dir capability `write_file`/`edit_file` use; deletes
//!   the file *and* the index entry in one shot.
//!
//! All three hold a `MemoryIndexer` clone (cheap — its Dir capability
//! and corpus handle are wrapped in `Arc`). Path validation goes through
//! `MemoryIndexer::resolve_relative` so escape attempts surface as
//! `InvalidArgs` before any filesystem call. The corpus-crate writes
//! that follow are then provably confined to `memories_dir`.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::Mutex as TokioMutex;

use naomi_corpus::{Corpus, CorpusError};

use crate::executor::{Tool, ToolError, ToolKind};
use crate::write_file::MemoryIndexer;

fn corpus_failed(e: CorpusError) -> ToolError {
    ToolError::Failed(format!("corpus: {e}"))
}

fn invalid_args(tool: &str, msg: impl Into<String>) -> ToolError {
    ToolError::InvalidArgs {
        tool: tool.into(),
        message: msg.into(),
    }
}

/// Resolve a planner-supplied path to a memory `node_id` (cap-std-safe
/// relative path under `memories_dir`). Strips a redundant leading
/// `memories/` so the planner can pass either form.
fn resolve_node_id(idx: &MemoryIndexer, file_path: &str, tool: &str) -> Result<String, ToolError> {
    let rel = idx.resolve_relative(file_path, tool)?;
    Ok(rel.to_string_lossy().to_string())
}

// ---------------------------------------------------------------------------
// link
// ---------------------------------------------------------------------------

pub struct LinkTool {
    indexer: MemoryIndexer,
}

impl LinkTool {
    pub fn new(indexer: MemoryIndexer) -> Self {
        Self { indexer }
    }
}

#[async_trait]
impl Tool for LinkTool {
    fn name(&self) -> &str {
        "link"
    }
    fn description(&self) -> &str {
        "Add a typed edge from one memory to another in the link graph. \
         `source` and `target` are memory paths (e.g. 'topic.md'). Optional \
         `relation` types the edge ('extends', 'contradicts', 'example_of', \
         etc.). Idempotent — repeating the same triple is a no-op. \
         Use this instead of editing frontmatter YAML directly."
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "source": { "type": "string" },
                "target": { "type": "string" },
                "relation": { "type": "string" }
            },
            "required": ["source", "target"]
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let source = args
            .get("source")
            .and_then(|v| v.as_str())
            .ok_or_else(|| invalid_args("link", "missing 'source'"))?;
        let target = args
            .get("target")
            .and_then(|v| v.as_str())
            .ok_or_else(|| invalid_args("link", "missing 'target'"))?;
        let relation = args
            .get("relation")
            .and_then(|v| v.as_str())
            .map(str::to_owned);

        let source_id = resolve_node_id(&self.indexer, source, "link")?;
        let target_id = resolve_node_id(&self.indexer, target, "link")?;

        let mut corpus = self.indexer.corpus.lock().await;
        corpus
            .link(&source_id, &target_id, relation.as_deref())
            .map_err(corpus_failed)?;
        Ok(json!({
            "source": source_id,
            "target": target_id,
            "relation": relation,
        }))
    }
}

// ---------------------------------------------------------------------------
// unlink
// ---------------------------------------------------------------------------

pub struct UnlinkTool {
    indexer: MemoryIndexer,
}

impl UnlinkTool {
    pub fn new(indexer: MemoryIndexer) -> Self {
        Self { indexer }
    }
}

#[async_trait]
impl Tool for UnlinkTool {
    fn name(&self) -> &str {
        "unlink"
    }
    fn description(&self) -> &str {
        "Remove a typed edge between memories. If `relation` is null/omitted, \
         removes any edge from `source` to `target`; if specified, removes \
         only the edge with that relation. No-op if the edge doesn't exist."
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "source": { "type": "string" },
                "target": { "type": "string" },
                "relation": { "type": "string" }
            },
            "required": ["source", "target"]
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let source = args
            .get("source")
            .and_then(|v| v.as_str())
            .ok_or_else(|| invalid_args("unlink", "missing 'source'"))?;
        let target = args
            .get("target")
            .and_then(|v| v.as_str())
            .ok_or_else(|| invalid_args("unlink", "missing 'target'"))?;
        let relation = args
            .get("relation")
            .and_then(|v| v.as_str())
            .map(str::to_owned);

        let source_id = resolve_node_id(&self.indexer, source, "unlink")?;
        let target_id = resolve_node_id(&self.indexer, target, "unlink")?;

        let mut corpus = self.indexer.corpus.lock().await;
        corpus
            .unlink(&source_id, &target_id, relation.as_deref())
            .map_err(corpus_failed)?;
        Ok(json!({
            "source": source_id,
            "target": target_id,
            "relation": relation,
        }))
    }
}

// ---------------------------------------------------------------------------
// delete_file
// ---------------------------------------------------------------------------

pub struct DeleteFileTool {
    indexer: MemoryIndexer,
}

impl DeleteFileTool {
    pub fn new(indexer: MemoryIndexer) -> Self {
        Self { indexer }
    }
}

#[async_trait]
impl Tool for DeleteFileTool {
    fn name(&self) -> &str {
        "delete_file"
    }
    fn description(&self) -> &str {
        "Delete a memory file and remove it from the corpus index. \
         Scoped to memories/ via a cap-std capability — the kernel \
         refuses anything outside, including escapes via '..' or symlinks. \
         Cascades through the link graph: edges from this memory are \
         removed; in-edges remain dangling and can be cleaned up by \
         consolidation."
    }
    fn kind(&self) -> ToolKind {
        ToolKind::External
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string" }
            },
            "required": ["file_path"]
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let path = args
            .get("file_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| invalid_args("delete_file", "missing 'file_path'"))?;
        let rel = self.indexer.resolve_relative(path, "delete_file")?;

        // Delete via cap-std first — this fails if the path isn't a regular
        // file under memories_dir. Then drop the index entry. If cap-std
        // says no, the index stays consistent with disk.
        let removed_from_disk = self.indexer.exists(&rel);
        if removed_from_disk {
            self.indexer
                .memories_root
                .remove_file(&rel)
                .map_err(|e| ToolError::Failed(format!("remove {}: {e}", rel.display())))?;
        }

        let node_id = rel.to_string_lossy().to_string();
        let mut corpus = self.indexer.corpus.lock().await;
        // forget_memory also tries to remove the file; it's a no-op now
        // because cap-std already did. The index + graph cleanup is the
        // remaining work.
        corpus.forget_memory(&node_id).map_err(corpus_failed)?;

        Ok(json!({
            "deleted": node_id,
            "removed_from_disk": removed_from_disk,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use naomi_corpus::{Frontmatter, Link, Memory};
    use std::path::Path;

    fn fresh() -> (tempfile::TempDir, MemoryIndexer) {
        let tmp = tempfile::tempdir().unwrap();
        let corpus = Corpus::open(tmp.path()).unwrap();
        let memories_dir = corpus.layout().memories_dir();
        let idx = MemoryIndexer::open(
            Arc::new(TokioMutex::new(corpus)),
            None,
            memories_dir,
        )
        .unwrap();
        (tmp, idx)
    }

    async fn write_memory(idx: &MemoryIndexer, name: &str) {
        let mem = Memory {
            path: idx.memories_dir.join(name),
            frontmatter: Frontmatter {
                title: Some(name.into()),
                ..Default::default()
            },
            body: format!("# {name}\n"),
        };
        idx.corpus.lock().await.write_memory(&mem).unwrap();
    }

    #[tokio::test]
    async fn link_creates_edge_and_unlink_removes_it() {
        let (_tmp, idx) = fresh();
        write_memory(&idx, "a.md").await;
        write_memory(&idx, "b.md").await;

        let link = LinkTool::new(idx.clone());
        link.execute(json!({
            "source": "a.md",
            "target": "b.md",
            "relation": "extends"
        }))
        .await
        .unwrap();
        assert_eq!(idx.corpus.lock().await.graph().edge_count(), 1);

        let unlink = UnlinkTool::new(idx.clone());
        unlink
            .execute(json!({
                "source": "a.md",
                "target": "b.md",
            }))
            .await
            .unwrap();
        assert_eq!(idx.corpus.lock().await.graph().edge_count(), 0);
    }

    #[tokio::test]
    async fn link_is_idempotent() {
        let (_tmp, idx) = fresh();
        write_memory(&idx, "a.md").await;
        let link = LinkTool::new(idx.clone());
        for _ in 0..3 {
            link.execute(json!({
                "source": "a.md",
                "target": "b.md",
                "relation": "extends",
            }))
            .await
            .unwrap();
        }
        assert_eq!(idx.corpus.lock().await.graph().edge_count(), 1);
    }

    #[tokio::test]
    async fn link_rejects_paths_outside_memories() {
        let (_tmp, idx) = fresh();
        let link = LinkTool::new(idx);
        let err = link
            .execute(json!({
                "source": "../escape.md",
                "target": "b.md",
            }))
            .await
            .unwrap_err();
        match err {
            ToolError::InvalidArgs { .. } => {}
            other => panic!("expected InvalidArgs, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn delete_file_removes_file_and_index() {
        let (_tmp, idx) = fresh();
        write_memory(&idx, "a.md").await;
        let abs = idx.memories_dir.join("a.md");
        assert!(abs.exists());
        let del = DeleteFileTool::new(idx.clone());
        del.execute(json!({ "file_path": "a.md" })).await.unwrap();
        assert!(!abs.exists());
        assert!(idx.corpus.lock().await.list_memories().unwrap().is_empty());
    }

    #[tokio::test]
    async fn delete_file_rejects_outside_memories() {
        let (_tmp, idx) = fresh();
        let del = DeleteFileTool::new(idx);
        let err = del
            .execute(json!({ "file_path": "/etc/passwd" }))
            .await
            .unwrap_err();
        match err {
            ToolError::InvalidArgs { .. } => {}
            other => panic!("expected InvalidArgs, got {other:?}"),
        }
    }

    /// Concrete proof: cap-std refuses to delete a file outside memories_dir
    /// even if the in-process check is bypassed. Build a path that gets
    /// past resolve_relative (e.g. via subdirectory traversal that lex
    /// would have rejected) and confirm cap-std's remove_file blocks it.
    #[tokio::test]
    async fn cap_std_refuses_traversal_to_delete() {
        let (tmp, idx) = fresh();
        // Create a sibling file outside memories_dir that we'll try to
        // reach via .. — cap-std should refuse.
        let outside = tmp.path().join("outside.txt");
        std::fs::write(&outside, "must not be deleted").unwrap();
        // Direct call to the cap-std API with a relative path containing
        // .. — what an exploit would do if it bypassed our resolve check.
        let err = idx.memories_root.remove_file(Path::new("../outside.txt"));
        assert!(err.is_err(), "cap-std must refuse '..' in remove_file");
        assert!(outside.exists(), "outside file must remain on disk");
    }
}
