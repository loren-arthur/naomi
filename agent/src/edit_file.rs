//! `edit_file`: surgical exact-string replacement in an existing file.
//!
//! Args: `{ file_path, old_string, new_string }`. `old_string` must
//! occur exactly once in the file — include enough surrounding context
//! to make the match unique. Whitespace and indentation must match
//! verbatim. To create a new file or overwrite one wholesale, use
//! `write_file` instead.
//!
//! Atomic via cap-std: read through the capability, write through it,
//! all rooted at memories_dir. See `write_file` for the cap-std model.

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::executor::{Tool, ToolError, ToolKind};
use crate::write_file::{ambient_atomic_write, MemoryIndexer};

pub struct EditFileTool {
    indexer: Option<MemoryIndexer>,
}

impl Default for EditFileTool {
    fn default() -> Self {
        Self::new()
    }
}

impl EditFileTool {
    pub fn new() -> Self {
        Self { indexer: None }
    }

    pub fn with_corpus(indexer: MemoryIndexer) -> Self {
        Self {
            indexer: Some(indexer),
        }
    }
}

#[async_trait]
impl Tool for EditFileTool {
    fn name(&self) -> &str {
        "edit_file"
    }
    fn description(&self) -> &str {
        "Replace the unique occurrence of `old_string` with `new_string` in \
         an existing file. `old_string` must match exactly once — include \
         enough context to make it unique. To create a new file or overwrite \
         one wholesale, use `write_file` instead. When run by the orchestrator \
         the file_path must be inside the memories/ directory; the post-edit \
         content is then re-indexed into the corpus automatically."
    }
    fn kind(&self) -> ToolKind {
        ToolKind::External
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string" },
                "old_string": {
                    "type": "string",
                    "description": "exact text to find. MUST occur exactly once in the file — include enough surrounding context to make the match unique. Whitespace and indentation must match the file verbatim."
                },
                "new_string": {
                    "type": "string",
                    "description": "replacement text. Use the empty string to delete the matched region."
                }
            },
            "required": ["file_path", "old_string", "new_string"]
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let path = args
            .get("file_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "edit_file".into(),
                message: "missing 'file_path'".into(),
            })?;
        let old = args
            .get("old_string")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "edit_file".into(),
                message: "missing 'old_string'".into(),
            })?;
        let new = args
            .get("new_string")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "edit_file".into(),
                message: "missing 'new_string'".into(),
            })?;

        match &self.indexer {
            Some(idx) => {
                let rel = idx.resolve_relative(path, "edit_file")?;
                let original = idx.read_to_string(&rel)?;
                let count = original.matches(old).count();
                if count == 0 {
                    let prefix_match = matched_prefix_len(old, &original);
                    return Err(ToolError::Failed(format!(
                        "old_string ({old_len} bytes) not found in {p} ({file_len} bytes). \
                         Longest matching prefix of old_string in the file: {prefix_match} bytes. \
                         Re-run read_file file_path=\"{p}\" — the file may have changed since you \
                         last saw it (your own previous edit_file call may have moved or rewrote \
                         the region), or the indentation/whitespace in old_string may not match \
                         the file verbatim.",
                        p = rel.display(),
                        old_len = old.len(),
                        file_len = original.len(),
                    )));
                }
                if count > 1 {
                    return Err(ToolError::Failed(format!(
                        "old_string matches {count} times in {}; must be unique. \
                         Add more surrounding context to old_string until it appears exactly once.",
                        rel.display()
                    )));
                }
                let updated = original.replacen(old, new, 1);
                idx.atomic_write(&rel, updated.as_bytes())?;
                idx.after_write(&rel).await?;
                Ok(json!({
                    "op": "replaced",
                    "bytes_written": updated.len(),
                    "old_len": old.len(),
                    "new_len": new.len(),
                    "path": idx.memories_dir.join(&rel).to_string_lossy(),
                }))
            }
            None => {
                let abs = std::path::PathBuf::from(path);
                let original = tokio::fs::read_to_string(&abs)
                    .await
                    .map_err(|e| ToolError::Failed(format!("read {}: {e}", abs.display())))?;
                let count = original.matches(old).count();
                if count == 0 {
                    let prefix_match = matched_prefix_len(old, &original);
                    return Err(ToolError::Failed(format!(
                        "old_string ({old_len} bytes) not found in {p} ({file_len} bytes). \
                         Longest matching prefix of old_string in the file: {prefix_match} bytes.",
                        p = abs.display(),
                        old_len = old.len(),
                        file_len = original.len(),
                    )));
                }
                if count > 1 {
                    return Err(ToolError::Failed(format!(
                        "old_string matches {count} times in {}; must be unique.",
                        abs.display()
                    )));
                }
                let updated = original.replacen(old, new, 1);
                ambient_atomic_write(&abs, updated.as_bytes()).await?;
                Ok(json!({
                    "op": "replaced",
                    "bytes_written": updated.len(),
                    "old_len": old.len(),
                    "new_len": new.len(),
                    "path": abs.to_string_lossy(),
                }))
            }
        }
    }
}

/// Longest prefix of `needle` that appears anywhere in `haystack`. Used by
/// edit_file's no-match error to localize an indentation/whitespace
/// mismatch without dumping the whole file.
fn matched_prefix_len(needle: &str, haystack: &str) -> usize {
    if needle.is_empty() {
        return 0;
    }
    let mut end = needle.len();
    while end > 0 {
        if needle.is_char_boundary(end) {
            let prefix = &needle[..end];
            if haystack.contains(prefix) {
                return end;
            }
        }
        end -= 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matched_prefix_len_full_hit() {
        assert_eq!(matched_prefix_len("abc", "xyz abc def"), 3);
    }
    #[test]
    fn matched_prefix_len_partial() {
        assert_eq!(matched_prefix_len("abcdef", "xyz abcXX"), 3);
    }
    #[test]
    fn matched_prefix_len_no_overlap() {
        assert_eq!(matched_prefix_len("xyz", "abcdef"), 0);
    }
    #[test]
    fn matched_prefix_len_empty_needle() {
        assert_eq!(matched_prefix_len("", "anything"), 0);
    }
    #[test]
    fn matched_prefix_len_handles_multibyte() {
        assert_eq!(matched_prefix_len("café", "café au lait"), 5);
    }
}
