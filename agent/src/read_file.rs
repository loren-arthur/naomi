//! `read_file`: byte-offset windowed read of a single file. UTF-8 only;
//! non-UTF-8 paths return an error rather than silently mangling bytes.
//!
//! Companion to `read_doc_chunk` — that one snaps to paragraph/sentence
//! boundaries for prose; this one is the dumb fixed-window read for
//! source files and configs.

use std::io::SeekFrom;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::fs::File;
use tokio::io::{AsyncReadExt, AsyncSeekExt};

use crate::executor::{Tool, ToolError, ToolKind};

const DEFAULT_MAX_BYTES: u64 = 64 * 1024;
const MAX_MAX_BYTES: u64 = 1024 * 1024;

pub struct ReadFileTool;

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &str {
        "read_file"
    }
    fn description(&self) -> &str {
        "Read a UTF-8 file. Args: file_path (string, required), offset (int \
         bytes, default 0), max_bytes (int, default 65536, capped at \
         1048576). Returns content, size_bytes, bytes_read, offset, \
         truncated. If a call fails with a permission error, do not \
         retry blindly; say so to the user (free text, outside any \
         tool call) and wait."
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
        let path = args
            .get("file_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "read_file".into(),
                message: "missing 'file_path'".into(),
            })?;
        let offset = args.get("offset").and_then(|v| v.as_u64()).unwrap_or(0);
        let max_bytes = args
            .get("max_bytes")
            .and_then(|v| v.as_u64())
            .unwrap_or(DEFAULT_MAX_BYTES)
            .min(MAX_MAX_BYTES);

        let mut file = File::open(path)
            .await
            .map_err(|e| ToolError::Failed(format!("open {path}: {e}")))?;
        let size = file
            .metadata()
            .await
            .map_err(|e| ToolError::Failed(format!("stat {path}: {e}")))?
            .len();

        if offset >= size {
            return Ok(json!({
                "content": "",
                "size_bytes": size,
                "offset": offset,
                "bytes_read": 0,
                "truncated": false,
            }));
        }

        file.seek(SeekFrom::Start(offset))
            .await
            .map_err(|e| ToolError::Failed(format!("seek {path}: {e}")))?;

        let to_read = std::cmp::min(max_bytes, size - offset) as usize;
        let mut buf = vec![0u8; to_read];
        file.read_exact(&mut buf)
            .await
            .map_err(|e| ToolError::Failed(format!("read {path}: {e}")))?;

        let content = String::from_utf8(buf).map_err(|_| {
            ToolError::Failed(format!("{path}: not valid UTF-8 in window"))
        })?;
        let bytes_read = content.len() as u64;
        let truncated = offset + bytes_read < size;

        Ok(json!({
            "content": content,
            "size_bytes": size,
            "offset": offset,
            "bytes_read": bytes_read,
            "truncated": truncated,
        }))
    }
}
