//! `write_file`: create or overwrite a whole file in one shot.
//!
//! Companion to `edit_file` (surgical replace). Schema mirrors Claude
//! Code's `Write` tool — `file_path` + `content` — so trajectories Qwen3
//! has seen during pretraining transfer cleanly. Don't change the args.
//!
//! # Path scope: cap-std capability, kernel-enforced
//!
//! Constructed with `new()` the tool is unrestricted (the legacy worker
//! still uses this shape). The orchestrator constructs it via
//! `with_corpus(...)`, which holds a `cap_std::fs::Dir` rooted at the
//! memories directory. Every write goes through that Dir handle:
//! - `..` traversal: refused at the syscall level
//! - symlinks pointing out of memories: refused
//! - absolute paths: refused (cap-std requires relative paths)
//! - races (path swap mid-operation): not exploitable; the open() is
//!   relative to the dir fd, not the path string
//!
//! The lexical normalize / starts_with hacks the prior implementation
//! used are gone. The kernel does the work now.
//!
//! After every successful write the corpus re-indexes (link graph +
//! SQLite) and best-effort re-embeds via the optional `CorpusEmbedder`.
//! Embedding failures log a warning but never fail the write.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use cap_std::ambient_authority;
use cap_std::fs::Dir as CapDir;
use serde_json::{Value, json};
use tokio::sync::Mutex as TokioMutex;

use naomi_corpus::{Corpus, CorpusError};

use crate::corpus_embedder::CorpusEmbedder;
use crate::executor::{Tool, ToolError, ToolKind};

#[derive(Clone)]
pub struct MemoryIndexer {
    pub corpus: Arc<TokioMutex<Corpus>>,
    pub embedder: Option<Arc<CorpusEmbedder>>,
    /// Capability handle rooted at the memories directory. All writes
    /// from `write_file` / `edit_file` / `delete_file` / `link` / `unlink`
    /// go through this — the kernel refuses any path that escapes.
    pub memories_root: Arc<CapDir>,
    /// Absolute path of memories_dir, kept for error messages and for
    /// resolving absolute file_paths supplied by the planner (cap-std
    /// itself only accepts relative paths).
    pub memories_dir: PathBuf,
}

impl MemoryIndexer {
    /// Open a cap-std capability rooted at `memories_dir` and pair it
    /// with the corpus + optional embedder. The dir must already exist
    /// (the corpus's `ensure_dirs` handles that on `Corpus::open`).
    pub fn open(
        corpus: Arc<TokioMutex<Corpus>>,
        embedder: Option<Arc<CorpusEmbedder>>,
        memories_dir: PathBuf,
    ) -> Result<Self, std::io::Error> {
        let dir = CapDir::open_ambient_dir(&memories_dir, ambient_authority())?;
        Ok(Self {
            corpus,
            embedder,
            memories_root: Arc::new(dir),
            memories_dir,
        })
    }

    /// Resolve a planner-supplied path to a cap-std-safe relative path.
    /// Accepts: relative paths under memories/, absolute paths inside
    /// memories_dir, or relative paths with a redundant leading
    /// `memories/` (the system prompt mentions the scope, so the planner
    /// often includes it). Rejects: anything else. cap-std enforces the
    /// actual escape check at IO time.
    pub fn resolve_relative(
        &self,
        file_path: &str,
        tool_name: &str,
    ) -> Result<PathBuf, ToolError> {
        let p = Path::new(file_path);
        let candidate = if p.is_absolute() {
            p.strip_prefix(&self.memories_dir)
                .map_err(|_| ToolError::InvalidArgs {
                    tool: tool_name.into(),
                    message: format!(
                        "absolute path {} is outside memories_dir ({})",
                        p.display(),
                        self.memories_dir.display(),
                    ),
                })?
                .to_path_buf()
        } else {
            strip_redundant_prefix(p, &self.memories_dir)
        };

        // Up-front sanity: cap-std rejects `..` itself, but a friendlier
        // error for the planner beats the cap-std default text.
        for c in candidate.components() {
            if matches!(c, Component::ParentDir) {
                return Err(ToolError::InvalidArgs {
                    tool: tool_name.into(),
                    message: format!("file_path may not contain '..': {file_path}"),
                });
            }
        }
        if candidate.as_os_str().is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: tool_name.into(),
                message: "file_path is empty after normalization".into(),
            });
        }
        Ok(candidate)
    }

    /// Write `content` to `rel` atomically: write to a sibling tempfile,
    /// then rename into place. All operations go through the cap-std Dir
    /// so a path that escapes is refused at the syscall.
    pub fn atomic_write(&self, rel: &Path, content: &[u8]) -> Result<(), ToolError> {
        let parent = rel.parent().filter(|p| !p.as_os_str().is_empty());
        if let Some(p) = parent {
            self.memories_root
                .create_dir_all(p)
                .map_err(|e| ToolError::Failed(format!("mkdir {}: {e}", p.display())))?;
        }
        let file_name = rel
            .file_name()
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "write_file".into(),
                message: format!("path has no file name: {}", rel.display()),
            })?
            .to_string_lossy()
            .to_string();
        let tmp_name = format!(".{file_name}.naomi.tmp");
        let tmp_rel = parent.map(|p| p.join(&tmp_name)).unwrap_or_else(|| PathBuf::from(&tmp_name));
        self.memories_root
            .write(&tmp_rel, content)
            .map_err(|e| ToolError::Failed(format!("write {}: {e}", tmp_rel.display())))?;
        self.memories_root
            .rename(&tmp_rel, &self.memories_root, rel)
            .map_err(|e| {
                ToolError::Failed(format!("rename {} -> {}: {e}", tmp_rel.display(), rel.display()))
            })?;
        Ok(())
    }

    pub fn exists(&self, rel: &Path) -> bool {
        self.memories_root.exists(rel)
    }

    /// Read a file under the memories root via cap-std (used by edit_file
    /// to avoid a parallel std::fs::read that would skip the capability).
    pub fn read_to_string(&self, rel: &Path) -> Result<String, ToolError> {
        self.memories_root
            .read_to_string(rel)
            .map_err(|e| ToolError::Failed(format!("read {}: {e}", rel.display())))
    }

    /// Re-index the just-written memory + best-effort embed. Node id is
    /// the relative path under memories_dir (which is what cap-std
    /// already enforces).
    pub async fn after_write(&self, rel: &Path) -> Result<(), ToolError> {
        let node_id = rel.to_string_lossy().to_string();
        let body = {
            let mut corpus = self.corpus.lock().await;
            let mem = corpus.reindex_memory(&node_id).map_err(corpus_failed)?;
            mem.body
        };
        if let Some(embedder) = &self.embedder {
            if let Err(e) = embedder.embed_memory(&node_id, &body).await {
                tracing::warn!(node_id, error = %e, "embed_memory failed");
            }
        }
        Ok(())
    }
}

pub(crate) fn corpus_failed(e: CorpusError) -> ToolError {
    ToolError::Failed(format!("corpus: {e}"))
}

/// If `candidate` starts with the basename of `root` (e.g. `memories/foo.md`
/// when `root` ends in `memories/`), strip that first component so we don't
/// produce a doubled `memories/memories/foo.md` after the join.
fn strip_redundant_prefix(candidate: &Path, root: &Path) -> PathBuf {
    let Some(root_name) = root.file_name() else {
        return candidate.to_path_buf();
    };
    let mut comps = candidate.components();
    if let Some(Component::Normal(first)) = comps.clone().next() {
        if first == root_name {
            comps.next();
            return comps.collect();
        }
    }
    candidate.to_path_buf()
}

pub struct WriteFileTool {
    indexer: Option<MemoryIndexer>,
}

impl Default for WriteFileTool {
    fn default() -> Self {
        Self::new()
    }
}

impl WriteFileTool {
    /// Unscoped — no cap-std capability, falls back to ambient std::fs.
    /// Used by the legacy worker which has its own OS-user sandbox.
    pub fn new() -> Self {
        Self { indexer: None }
    }

    /// Knowledge-engine shape: writes are restricted to memories_dir via
    /// the cap-std Dir held by `indexer`. Every write re-indexes + embeds.
    pub fn with_corpus(indexer: MemoryIndexer) -> Self {
        Self {
            indexer: Some(indexer),
        }
    }
}

#[async_trait]
impl Tool for WriteFileTool {
    fn name(&self) -> &str {
        "write_file"
    }
    fn description(&self) -> &str {
        "Write a file. Creates the file (and any missing parent directories) \
         if it doesn't exist; overwrites it in place if it does. For \
         surgical edits to an existing file, use `edit_file` instead. \
         When run by the orchestrator the file_path must be inside the \
         memories/ directory; the write is then re-indexed into the \
         corpus's link graph and similarity index automatically."
    }
    fn kind(&self) -> ToolKind {
        ToolKind::External
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string" },
                "content": {
                    "type": "string",
                    "description": "full file content; creates the file (and any missing parent directories) if absent, overwrites in place if present"
                }
            },
            "required": ["file_path", "content"]
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let path = args
            .get("file_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "write_file".into(),
                message: "missing 'file_path'".into(),
            })?;
        let content = args
            .get("content")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "write_file".into(),
                message: "missing 'content'".into(),
            })?;

        match &self.indexer {
            Some(idx) => {
                let rel = idx.resolve_relative(path, "write_file")?;
                let existed = idx.exists(&rel);
                idx.atomic_write(&rel, content.as_bytes())?;
                idx.after_write(&rel).await?;
                Ok(json!({
                    "op": if existed { "overwrote" } else { "created" },
                    "bytes_written": content.len(),
                    "path": idx.memories_dir.join(&rel).to_string_lossy(),
                }))
            }
            None => {
                let abs = PathBuf::from(path);
                let existed = tokio::fs::metadata(&abs).await.is_ok();
                if let Some(parent) = abs.parent() {
                    if !parent.as_os_str().is_empty() {
                        tokio::fs::create_dir_all(parent).await.map_err(|e| {
                            ToolError::Failed(format!("mkdir {}: {e}", parent.display()))
                        })?;
                    }
                }
                ambient_atomic_write(&abs, content.as_bytes()).await?;
                Ok(json!({
                    "op": if existed { "overwrote" } else { "created" },
                    "bytes_written": content.len(),
                    "path": abs.to_string_lossy(),
                }))
            }
        }
    }
}

/// Ambient (non-capability) atomic write for the legacy worker shape.
/// `write_file::atomic_write` is the cap-std method on `MemoryIndexer`;
/// this is the unscoped equivalent that goes through ambient `std::fs`.
pub(crate) async fn ambient_atomic_write(path: &Path, bytes: &[u8]) -> Result<(), ToolError> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .ok_or_else(|| ToolError::InvalidArgs {
            tool: "write_file".into(),
            message: format!("path has no file name: {}", path.display()),
        })?
        .to_string_lossy()
        .to_string();
    let tmp = dir.join(format!(".{file_name}.naomi.tmp"));
    tokio::fs::write(&tmp, bytes)
        .await
        .map_err(|e| ToolError::Failed(format!("write {}: {e}", tmp.display())))?;
    tokio::fs::rename(&tmp, path)
        .await
        .map_err(|e| ToolError::Failed(format!("rename {} -> {}: {e}", tmp.display(), path.display())))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn resolve_accepts_simple_relative() {
        let (_tmp, idx) = fresh();
        let r = idx.resolve_relative("foo.md", "write_file").unwrap();
        assert_eq!(r, PathBuf::from("foo.md"));
    }

    #[test]
    fn resolve_strips_redundant_prefix() {
        let (_tmp, idx) = fresh();
        let r = idx.resolve_relative("memories/foo.md", "write_file").unwrap();
        assert_eq!(r, PathBuf::from("foo.md"));
    }

    #[test]
    fn resolve_rejects_parent_dir() {
        let (_tmp, idx) = fresh();
        let err = idx.resolve_relative("../escape.md", "write_file").unwrap_err();
        match err {
            ToolError::InvalidArgs { .. } => {}
            other => panic!("expected InvalidArgs, got {other:?}"),
        }
    }

    #[test]
    fn resolve_rejects_absolute_outside() {
        let (_tmp, idx) = fresh();
        let err = idx.resolve_relative("/etc/passwd", "write_file").unwrap_err();
        match err {
            ToolError::InvalidArgs { .. } => {}
            other => panic!("expected InvalidArgs, got {other:?}"),
        }
    }

    #[test]
    fn resolve_accepts_absolute_inside() {
        let (_tmp, idx) = fresh();
        let abs = idx.memories_dir.join("nested/foo.md");
        let r = idx
            .resolve_relative(abs.to_str().unwrap(), "write_file")
            .unwrap();
        assert_eq!(r, PathBuf::from("nested/foo.md"));
    }

    #[tokio::test]
    async fn write_with_capability_indexes_after_write() {
        let (_tmp, idx) = fresh();
        let corpus_handle = idx.corpus.clone();
        let tool = WriteFileTool::with_corpus(idx);
        let body = "---\ntitle: foo\nlinks:\n  - to: bar.md\n    relation: extends\n---\nbody\n";
        tool.execute(json!({
            "file_path": "foo.md",
            "content": body,
        }))
        .await
        .unwrap();
        let corpus = corpus_handle.lock().await;
        let ids = corpus.list_memories().unwrap();
        assert!(ids.contains(&"foo.md".to_string()));
        assert!(ids.contains(&"bar.md".to_string()));
        assert_eq!(corpus.graph().edge_count(), 1);
    }

    #[tokio::test]
    async fn cap_std_refuses_traversal_at_syscall() {
        let (_tmp, idx) = fresh();
        let tool = WriteFileTool::with_corpus(idx);
        let err = tool
            .execute(json!({
                "file_path": "../escape.md",
                "content": "x",
            }))
            .await
            .unwrap_err();
        // Surfaces as InvalidArgs from our up-front check, but cap-std
        // would also refuse it at write time.
        match err {
            ToolError::InvalidArgs { .. } => {}
            other => panic!("expected InvalidArgs, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn write_unscoped_writes_anywhere() {
        let tmp = tempfile::tempdir().unwrap();
        let target = tmp.path().join("anywhere.txt");
        let tool = WriteFileTool::new();
        tool.execute(json!({
            "file_path": target.to_string_lossy(),
            "content": "hello",
        }))
        .await
        .unwrap();
        assert_eq!(tokio::fs::read_to_string(&target).await.unwrap(), "hello");
    }
}
