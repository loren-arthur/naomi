//! `write_file`: create or overwrite a whole file in one shot.
//!
//! Companion to `edit_file` (surgical replace). Use `write_file` to
//! author a new file or replace one wholesale; use `edit_file` to make a
//! targeted change to an existing file. Schema mirrors Claude Code's
//! `Write` tool — `file_path` + `content` — so trajectories Qwen3 has
//! seen during pretraining transfer cleanly.
//!
//! Atomic-ish: writes go through a sibling tempfile that's renamed into
//! place, so a crash mid-write doesn't leave a half-written file.

use std::path::Path;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::executor::{Tool, ToolError, ToolKind};

pub struct WriteFileTool;

#[async_trait]
impl Tool for WriteFileTool {
    fn name(&self) -> &str {
        "write_file"
    }
    fn description(&self) -> &str {
        "Write a file. Creates the file (and any missing parent directories) \
         if it doesn't exist; overwrites it in place if it does. For \
         surgical edits to an existing file, use `edit_file` instead."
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

        let existed = tokio::fs::metadata(path).await.is_ok();
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                tokio::fs::create_dir_all(parent)
                    .await
                    .map_err(|e| ToolError::Failed(format!("mkdir {}: {e}", parent.display())))?;
            }
        }
        atomic_write(path.as_ref(), content.as_bytes()).await?;
        Ok(json!({
            "op": if existed { "overwrote" } else { "created" },
            "bytes_written": content.len(),
        }))
    }
}

/// Write `bytes` to `path` via a sibling tempfile + rename so a crash
/// mid-write doesn't leave a half-written file. Shared by `write_file`
/// and `edit_file` so both go through the same crash-safe path.
pub(crate) async fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), ToolError> {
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
