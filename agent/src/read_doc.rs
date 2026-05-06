//! `read_doc_chunk`: feed large documents (text/markdown/code/PDF) to
//! Naomi one slice at a time. Stateless cursor — caller passes `offset`,
//! gets `next_offset` back, decides whether and when to continue.
//!
//! PDFs are extracted via `pdftotext` (poppler-utils) on every call;
//! caching is future work. Extension dispatches to the extractor; the
//! planner sees a uniform byte-offset stream regardless of source.
//!
//! Chunk boundaries snap backward from the hard cut to the nearest
//! paragraph break, then sentence break, then newline, before
//! hard-cutting on a UTF-8 char boundary.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::process::Command;

use crate::executor::{Tool, ToolError, ToolKind};

const DEFAULT_MAX_BYTES: usize = 8000;
const MAX_MAX_BYTES: usize = 32_000;
/// Backward search window for a clean boundary, in bytes.
const SNAP_WINDOW: usize = 1200;

pub struct ReadDocChunkTool;

#[async_trait]
impl Tool for ReadDocChunkTool {
    fn name(&self) -> &str {
        "read_doc_chunk"
    }
    fn description(&self) -> &str {
        "Read a slice of a document (text, markdown, code, or pdf) starting \
         at a byte offset. Returns the slice plus next_offset for the next \
         call. Args: path (string, required), offset (int, default 0), \
         max_bytes (int, default 8000, capped at 32000). Use repeatedly to \
         walk a long document; check eof in the result to know when to stop."
    }
    fn kind(&self) -> ToolKind {
        ToolKind::External
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "offset": { "type": "integer", "minimum": 0 },
                "max_bytes": { "type": "integer", "minimum": 1 }
            },
            "required": ["path"],
            "additionalProperties": false
        })
    }
    fn parse_call(
        &self,
        attrs: HashMap<String, String>,
        body: String,
    ) -> Result<Value, ToolError> {
        let path = attrs
            .get("path")
            .cloned()
            .or_else(|| {
                let trimmed = body.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            })
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "read_doc_chunk".into(),
                message: "missing 'path' attribute".into(),
            })?;
        let mut out = json!({ "path": path });
        if let Some(s) = attrs.get("offset") {
            let n: usize = s.parse().map_err(|_| ToolError::InvalidArgs {
                tool: "read_doc_chunk".into(),
                message: format!("offset must be a non-negative integer, got {s:?}"),
            })?;
            out["offset"] = json!(n);
        }
        if let Some(s) = attrs.get("max_bytes") {
            let n: usize = s.parse().map_err(|_| ToolError::InvalidArgs {
                tool: "read_doc_chunk".into(),
                message: format!("max_bytes must be a positive integer, got {s:?}"),
            })?;
            out["max_bytes"] = json!(n);
        }
        Ok(out)
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let path_str = args
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "read_doc_chunk".into(),
                message: "missing string field 'path'".into(),
            })?;
        let path = PathBuf::from(path_str);
        let offset = args
            .get("offset")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let max_bytes = args
            .get("max_bytes")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_MAX_BYTES)
            .min(MAX_MAX_BYTES)
            .max(1);

        let (text, extractor, mut notes) = extract(&path).await?;
        let total_bytes = text.len();

        let start = align_forward(&text, offset.min(total_bytes));
        if start >= total_bytes {
            return Ok(json!({
                "content": "",
                "next_offset": total_bytes,
                "total_bytes": total_bytes,
                "eof": true,
                "extractor": extractor,
                "notes": notes,
                "truncated_at_boundary": true,
            }));
        }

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

        let chunk = text[start..end_byte].to_string();
        Ok(json!({
            "content": chunk,
            "next_offset": end_byte,
            "total_bytes": total_bytes,
            "eof": end_byte >= total_bytes,
            "extractor": extractor,
            "notes": notes,
            "truncated_at_boundary": snapped,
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
        let tool = ReadDocChunkTool;
        let out = tool
            .execute(json!({ "path": f.path().to_str().unwrap() }))
            .await
            .unwrap();
        assert_eq!(out["content"], "hello world\n");
        assert_eq!(out["eof"], true);
        assert_eq!(out["extractor"], "text");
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
        let tool = ReadDocChunkTool;
        let out = tool
            .execute(json!({
                "path": f.path().to_str().unwrap(),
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
        let tool = ReadDocChunkTool;
        let mut offset = 0u64;
        let mut acc = String::new();
        loop {
            let out = tool
                .execute(json!({
                    "path": f.path().to_str().unwrap(),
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
        let tool = ReadDocChunkTool;
        let err = tool
            .execute(json!({ "path": "/nonexistent/path.txt" }))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("file not found"));
    }
}
