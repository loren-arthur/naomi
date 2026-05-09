//! `read_doc_chunk`: feed large documents (text/markdown/code/PDF) to
//! Naomi one slice at a time.
//!
//! # Cursor model
//!
//! - Stateless by default (the worker still uses this shape) — caller passes
//!   `offset`, gets `next_offset` back, threads it themselves.
//! - When constructed via `with_corpus(corpus, inbox_dir)`, files inside
//!   `inbox_dir` become **stateful**: omit `offset` to resume from
//!   `inbox.position` in SQLite, and every successful read writes the new
//!   `next_offset` back. EOF transitions the row to `status = done` —
//!   that's the trigger end-of-doc consolidation watches for.
//! - An explicit `offset` arg always wins, even on tracked files; the
//!   planner can rewind, jump, or re-read at will.
//! - Files outside `inbox_dir` are pure-stateless even when constructed
//!   with a corpus — there's no row to update, so don't fabricate one.
//!
//! Inbox files referenced for the first time auto-register a row so users
//! who drop a PDF straight into `inbox/` (no `web_fetch`) get tracked too.
//!
//! PDFs are extracted via `pdftotext` (poppler-utils) on every call;
//! caching is future work. Chunk boundaries snap backward from the hard
//! cut to the nearest paragraph break, then sentence break, then newline,
//! before hard-cutting on a UTF-8 char boundary.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use chrono::Utc;
use serde_json::{Value, json};
use tokio::process::Command;
use tokio::sync::Mutex as TokioMutex;

use naomi_corpus::{Corpus, InboxEntry, ReadStatus};

use crate::executor::{Tool, ToolError, ToolKind};
use crate::read_allowlist::ReadAllowlist;

const DEFAULT_MAX_BYTES: usize = 1500;
const MAX_MAX_BYTES: usize = 32_000;
const SNAP_WINDOW: usize = 1200;

/// Optional binding to the corpus's inbox table. When present, reads of
/// files inside `inbox_dir` resume from SQLite and write progress back.
#[derive(Clone)]
pub struct InboxBinding {
    pub corpus: Arc<TokioMutex<Corpus>>,
    pub inbox_dir: PathBuf,
}

impl InboxBinding {
    pub fn new(corpus: Arc<TokioMutex<Corpus>>, inbox_dir: PathBuf) -> Self {
        Self { corpus, inbox_dir }
    }

    /// If `path` resolves under `inbox_dir`, return the canonical key used
    /// in the `inbox` table (path relative to inbox_dir). Otherwise None.
    fn inbox_key(&self, path: &Path) -> Option<String> {
        let abs = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.inbox_dir.join(path)
        };
        let mut clean = PathBuf::new();
        for comp in abs.components() {
            match comp {
                Component::ParentDir => {
                    if !clean.pop() {
                        return None;
                    }
                }
                Component::CurDir => {}
                other => clean.push(other.as_os_str()),
            }
        }
        clean
            .strip_prefix(&self.inbox_dir)
            .ok()
            .map(|p| p.to_string_lossy().into_owned())
    }
}

pub struct ReadDocChunkTool {
    inbox: Option<InboxBinding>,
    allow: Option<ReadAllowlist>,
}

impl Default for ReadDocChunkTool {
    fn default() -> Self {
        Self::new()
    }
}

impl ReadDocChunkTool {
    /// Stateless + unscoped — no SQLite interaction, no allowlist gate.
    /// Used by the worker.
    pub fn new() -> Self {
        Self {
            inbox: None,
            allow: None,
        }
    }

    /// Stateful + unscoped — inbox tracking but no allowlist gate.
    /// Kept for tests; production should use
    /// [`Self::with_corpus_and_allowlist`].
    pub fn with_corpus(corpus: Arc<TokioMutex<Corpus>>, inbox_dir: PathBuf) -> Self {
        Self {
            inbox: Some(InboxBinding::new(corpus, inbox_dir)),
            allow: None,
        }
    }

    /// Stateful + allowlist-gated — every read goes through the
    /// allowlist's cap-std capability for path validation, and reads
    /// inside inbox_dir track progress in the corpus's inbox table.
    pub fn with_corpus_and_allowlist(
        corpus: Arc<TokioMutex<Corpus>>,
        inbox_dir: PathBuf,
        allow: ReadAllowlist,
    ) -> Self {
        Self {
            inbox: Some(InboxBinding::new(corpus, inbox_dir)),
            allow: Some(allow),
        }
    }
}

#[async_trait]
impl Tool for ReadDocChunkTool {
    fn name(&self) -> &str {
        "read_doc_chunk"
    }
    fn description(&self) -> &str {
        "Read a slice of a document (text, markdown, code, or pdf). \
         For files inside inbox/, omit `offset` to resume from where you \
         left off — the corpus tracks read progress per file. Pass an \
         explicit `offset` to override (rewind, jump, re-read). Returns \
         the slice plus next_offset; check eof to know when to stop. \
         Args: file_path (string, required), offset (int, optional), \
         max_bytes (int, default 1500, capped 32000)."
    }
    fn kind(&self) -> ToolKind {
        ToolKind::External
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string" },
                "offset": { "type": "integer", "minimum": 0 },
                "max_bytes": { "type": "integer", "minimum": 1 }
            },
            "required": ["file_path"],
            "additionalProperties": false
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let path_str = args
            .get("file_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "read_doc_chunk".into(),
                message: "missing string field 'file_path'".into(),
            })?;

        // Gate through the allowlist if present. The accept proves the
        // path resolves to a real file beneath an allowed root via cap-std
        // (refuses symlink escape, `..` traversal). We then read via
        // tokio::fs at the canonical absolute path.
        let path = match &self.allow {
            Some(allow) => {
                let resolved = allow.resolve(path_str, "read_doc_chunk")?;
                resolved.root_path.join(&resolved.rel)
            }
            None => PathBuf::from(path_str),
        };
        let explicit_offset = args.get("offset").and_then(|v| v.as_u64());
        let max_bytes = args
            .get("max_bytes")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_MAX_BYTES)
            .min(MAX_MAX_BYTES)
            .max(1);

        // Decide the effective starting offset: explicit arg wins; else
        // tracked inbox position; else zero.
        let inbox_key = self
            .inbox
            .as_ref()
            .and_then(|b| b.inbox_key(&path));
        let offset = if let Some(o) = explicit_offset {
            o as usize
        } else if let (Some(b), Some(key)) = (self.inbox.as_ref(), inbox_key.as_ref()) {
            let corpus = b.corpus.lock().await;
            corpus
                .read_inbox(key)
                .ok()
                .flatten()
                .map(|e| e.position as usize)
                .unwrap_or(0)
        } else {
            0
        };

        let (text, extractor, mut notes) = extract(&path).await?;
        let total_bytes = text.len();

        let start = align_forward(&text, offset.min(total_bytes));
        let (chunk, next_offset, snapped, at_eof) = if start >= total_bytes {
            (String::new(), total_bytes, true, true)
        } else {
            let hard_end = align_backward(&text, (start + max_bytes).min(total_bytes));
            let at_eof = hard_end == total_bytes;
            let (end_byte, snapped) = if at_eof {
                (hard_end, true)
            } else {
                snap_backward(&text, start, hard_end)
            };
            if !snapped {
                notes.push("hard-cut: no clean boundary in window".into());
            }
            let eof_after = end_byte >= total_bytes;
            (text[start..end_byte].to_string(), end_byte, snapped, eof_after)
        };

        // Update SQLite if this file is tracked. Auto-register a row for
        // inbox files that don't have one yet (manually-dropped PDFs).
        if let (Some(b), Some(key)) = (self.inbox.as_ref(), inbox_key.as_ref()) {
            let mut corpus = b.corpus.lock().await;
            let mut entry = corpus
                .read_inbox(key)
                .ok()
                .flatten()
                .unwrap_or_else(|| InboxEntry {
                    path: key.clone(),
                    fetched: Some(Utc::now()),
                    ..Default::default()
                });
            entry.position = next_offset as u32;
            entry.last_read = Some(Utc::now());
            if at_eof {
                entry.status = ReadStatus::Done;
            } else if matches!(entry.status, ReadStatus::Paused | ReadStatus::Abandoned) {
                // Resuming a paused/abandoned read flips it back to active.
                entry.status = ReadStatus::Active;
            }
            // Don't fail the tool on a SQLite hiccup — the bytes are already
            // in the planner's response. Best-effort persistence.
            if let Err(e) = corpus.upsert_inbox(&entry) {
                tracing::warn!(inbox_key = %key, error = %e, "inbox progress update failed");
            }
        }

        Ok(json!({
            "content": chunk,
            "next_offset": next_offset,
            "total_bytes": total_bytes,
            "eof": at_eof,
            "extractor": extractor,
            "notes": notes,
            "truncated_at_boundary": snapped,
            "tracked": inbox_key.is_some(),
            "resumed_from": offset,
        }))
    }
}

async fn extract(path: &Path) -> Result<(String, &'static str, Vec<String>), ToolError> {
    if !path.exists() {
        return Err(ToolError::Failed(format!(
            "file not found: {}",
            path.display()
        )));
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "pdf" => extract_pdf(path).await,
        _ => {
            let s = tokio::fs::read_to_string(path).await.map_err(|e| {
                ToolError::Failed(format!("read {}: {e}", path.display()))
            })?;
            Ok((s, "text", Vec::new()))
        }
    }
}

async fn extract_pdf(path: &Path) -> Result<(String, &'static str, Vec<String>), ToolError> {
    let out = Command::new("pdftotext")
        .arg(path)
        .arg("-")
        .output()
        .await
        .map_err(|e| {
            ToolError::Failed(format!(
                "pdftotext invocation failed (is poppler-utils installed?): {e}"
            ))
        })?;
    if !out.status.success() {
        return Err(ToolError::Failed(format!(
            "pdftotext exited {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let mut notes = Vec::new();
    if text.trim().is_empty() {
        notes.push("scanned pdf or no extractable text; ocr_required".into());
    }
    notes.push("figures and tables are not extracted".into());
    Ok((text, "pdf", notes))
}

fn align_forward(s: &str, mut i: usize) -> usize {
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn align_backward(s: &str, mut i: usize) -> usize {
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Find the rightmost clean break in `[start, hard_end)` within
/// `SNAP_WINDOW` bytes of `hard_end`. Returns the absolute byte offset
/// where the chunk should end, plus whether a boundary was found.
fn snap_backward(text: &str, start: usize, hard_end: usize) -> (usize, bool) {
    let lo = hard_end.saturating_sub(SNAP_WINDOW).max(start);
    let window = &text[lo..hard_end];
    for needle in ["\n\n", ". ", "\n"].iter() {
        if let Some(rel) = window.rfind(needle) {
            let end = lo + rel + needle.len();
            if end > start {
                return (end, true);
            }
        }
    }
    (hard_end, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;
    use tokio::io::AsyncWriteExt;

    async fn write_tmp(content: &str, ext: &str) -> NamedTempFile {
        let f = tempfile::Builder::new()
            .suffix(&format!(".{ext}"))
            .tempfile()
            .unwrap();
        let path = f.path().to_path_buf();
        let mut h = tokio::fs::File::create(&path).await.unwrap();
        h.write_all(content.as_bytes()).await.unwrap();
        h.flush().await.unwrap();
        f
    }

    #[tokio::test]
    async fn reads_short_text_in_one_call() {
        let f = write_tmp("hello world\n", "txt").await;
        let tool = ReadDocChunkTool::new();
        let out = tool
            .execute(json!({ "file_path": f.path().to_str().unwrap() }))
            .await
            .unwrap();
        assert_eq!(out["content"], "hello world\n");
        assert_eq!(out["eof"], true);
        assert_eq!(out["extractor"], "text");
        assert_eq!(out["tracked"], false);
    }

    #[tokio::test]
    async fn snaps_to_paragraph_break() {
        let body = format!(
            "{}\n\n{}\n\n{}",
            "a".repeat(500),
            "b".repeat(500),
            "c".repeat(500)
        );
        let f = write_tmp(&body, "md").await;
        let tool = ReadDocChunkTool::new();
        let out = tool
            .execute(json!({
                "file_path": f.path().to_str().unwrap(),
                "max_bytes": 800
            }))
            .await
            .unwrap();
        let content = out["content"].as_str().unwrap();
        assert!(content.ends_with("\n\n"), "should snap on paragraph break");
        assert_eq!(out["truncated_at_boundary"], true);
        assert_eq!(out["eof"], false);
    }

    #[tokio::test]
    async fn cursor_walks_to_eof() {
        let body = "abc\n\ndef\n\nghi\n\njkl\n\nmno";
        let f = write_tmp(body, "txt").await;
        let tool = ReadDocChunkTool::new();
        let mut offset = 0u64;
        let mut acc = String::new();
        loop {
            let out = tool
                .execute(json!({
                    "file_path": f.path().to_str().unwrap(),
                    "offset": offset,
                    "max_bytes": 8
                }))
                .await
                .unwrap();
            acc.push_str(out["content"].as_str().unwrap());
            if out["eof"].as_bool().unwrap() {
                break;
            }
            let next = out["next_offset"].as_u64().unwrap();
            assert!(next > offset, "cursor must advance");
            offset = next;
        }
        assert_eq!(acc, body);
    }

    #[tokio::test]
    async fn missing_file_errors() {
        let tool = ReadDocChunkTool::new();
        let err = tool
            .execute(json!({ "file_path": "/nonexistent/path.txt" }))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("file not found"));
    }

    // ----- stateful (with corpus) -----

    fn fresh_corpus() -> (tempfile::TempDir, Arc<TokioMutex<Corpus>>, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let corpus = Corpus::open(tmp.path()).unwrap();
        let inbox_dir = corpus.layout().inbox_dir();
        (tmp, Arc::new(TokioMutex::new(corpus)), inbox_dir)
    }

    async fn write_in_inbox(inbox_dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = inbox_dir.join(name);
        if let Some(p) = path.parent() {
            tokio::fs::create_dir_all(p).await.unwrap();
        }
        tokio::fs::write(&path, body).await.unwrap();
        path
    }

    #[tokio::test]
    async fn tracked_read_resumes_from_sqlite_when_offset_omitted() {
        let (_tmp, corpus, inbox_dir) = fresh_corpus();
        let body = "abcdefghij".repeat(20); // 200 bytes
        let path = write_in_inbox(&inbox_dir, "doc.txt", &body).await;
        let tool = ReadDocChunkTool::with_corpus(corpus.clone(), inbox_dir);

        // First read with no offset → starts at 0, advances.
        let out = tool
            .execute(json!({
                "file_path": path.to_str().unwrap(),
                "max_bytes": 50
            }))
            .await
            .unwrap();
        assert_eq!(out["resumed_from"], 0);
        assert_eq!(out["tracked"], true);
        let next1 = out["next_offset"].as_u64().unwrap();
        assert!(next1 > 0 && next1 < 200);

        // Second read also without offset → resumes from next1.
        let out = tool
            .execute(json!({
                "file_path": path.to_str().unwrap(),
                "max_bytes": 50
            }))
            .await
            .unwrap();
        assert_eq!(out["resumed_from"], next1);
    }

    #[tokio::test]
    async fn explicit_offset_overrides_tracked_position() {
        let (_tmp, corpus, inbox_dir) = fresh_corpus();
        let body = "abcdefghij".repeat(20);
        let path = write_in_inbox(&inbox_dir, "doc.txt", &body).await;
        let tool = ReadDocChunkTool::with_corpus(corpus.clone(), inbox_dir);

        // First advances the cursor.
        let _ = tool
            .execute(json!({ "file_path": path.to_str().unwrap(), "max_bytes": 50 }))
            .await
            .unwrap();
        // Explicit offset rewinds to 0.
        let out = tool
            .execute(json!({
                "file_path": path.to_str().unwrap(),
                "offset": 0,
                "max_bytes": 50
            }))
            .await
            .unwrap();
        assert_eq!(out["resumed_from"], 0);
    }

    #[tokio::test]
    async fn tracked_read_to_eof_marks_inbox_done() {
        let (_tmp, corpus, inbox_dir) = fresh_corpus();
        let body = "short";
        let path = write_in_inbox(&inbox_dir, "small.txt", body).await;
        let tool = ReadDocChunkTool::with_corpus(corpus.clone(), inbox_dir);

        let out = tool
            .execute(json!({ "file_path": path.to_str().unwrap() }))
            .await
            .unwrap();
        assert_eq!(out["eof"], true);

        let entry = corpus.lock().await.read_inbox("small.txt").unwrap().unwrap();
        assert_eq!(entry.status, ReadStatus::Done);
        assert_eq!(entry.position, body.len() as u32);
    }

    #[tokio::test]
    async fn untracked_path_not_persisted_even_with_corpus() {
        let (tmp, corpus, inbox_dir) = fresh_corpus();
        // File outside inbox_dir.
        let outside = tmp.path().join("outside.txt");
        tokio::fs::write(&outside, "abc").await.unwrap();
        let tool = ReadDocChunkTool::with_corpus(corpus.clone(), inbox_dir);
        let out = tool
            .execute(json!({ "file_path": outside.to_str().unwrap() }))
            .await
            .unwrap();
        assert_eq!(out["tracked"], false);
        // No inbox row created.
        let active = corpus.lock().await.active_reads().unwrap();
        assert!(active.is_empty());
    }

    #[tokio::test]
    async fn manually_dropped_inbox_file_auto_registers() {
        let (_tmp, corpus, inbox_dir) = fresh_corpus();
        // No web_fetch — file just appears in inbox with no SQLite row.
        let path = write_in_inbox(&inbox_dir, "manual.md", "hello world").await;
        let tool = ReadDocChunkTool::with_corpus(corpus.clone(), inbox_dir);
        tool.execute(json!({ "file_path": path.to_str().unwrap() }))
            .await
            .unwrap();
        let entry = corpus.lock().await.read_inbox("manual.md").unwrap();
        assert!(entry.is_some(), "auto-registration should have created a row");
    }
}
