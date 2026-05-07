//! `edit_file`: surgical exact-string replacement in an existing file.
//!
//! Args: `{ file_path, old_string, new_string }`. `old_string` must
//! occur exactly once in the file — include enough surrounding context
//! to make the match unique. Whitespace and indentation must match
//! verbatim. To create a new file or overwrite one wholesale, use
//! `write_file` instead.
//!
//! Atomic-ish: writes go through `write_file::atomic_write` (a sibling
//! tempfile + rename), so a crash mid-write doesn't leave a half-written
//! file.

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::executor::{Tool, ToolError, ToolKind};
use crate::write_file::atomic_write;

pub struct EditFileTool;

#[async_trait]
impl Tool for EditFileTool {
    fn name(&self) -> &str {
        "edit_file"
    }
    fn description(&self) -> &str {
        "Replace the unique occurrence of `old_string` with `new_string` in \
         an existing file. `old_string` must match exactly once — include \
         enough context to make it unique. To create a new file or overwrite \
         one wholesale, use `write_file` instead."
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

        let original = tokio::fs::read_to_string(path)
            .await
            .map_err(|e| ToolError::Failed(format!("read {path}: {e}")))?;
        let count = original.matches(old).count();
        if count == 0 {
            // Help the caller diagnose: a no-match almost always means
            // either (a) the file changed since they last saw it (their
            // own previous edit_file call moved/rewrote the region), or
            // (b) whitespace/indentation differs from what they're
            // sending. Surface enough context to decide which without
            // making the message useless prose.
            let prefix_match = matched_prefix_len(old, &original);
            return Err(ToolError::Failed(format!(
                "old_string ({old_len} bytes) not found in {path} ({file_len} bytes). \
                 Longest matching prefix of old_string in the file: {prefix_match} bytes. \
                 Re-run read_file path=\"{path}\" — the file may have changed since you \
                 last saw it (your own previous edit_file call may have moved or rewrote \
                 the region), or the indentation/whitespace in old_string may not match \
                 the file verbatim.",
                old_len = old.len(),
                file_len = original.len(),
            )));
        }
        if count > 1 {
            return Err(ToolError::Failed(format!(
                "old_string matches {count} times in {path}; must be unique. \
                 Add more surrounding context to old_string until it appears exactly once."
            )));
        }
        let updated = original.replacen(old, new, 1);
        atomic_write(path.as_ref(), updated.as_bytes()).await?;
        Ok(json!({
            "op": "replaced",
            "bytes_written": updated.len(),
            "old_len": old.len(),
            "new_len": new.len(),
        }))
    }
}

/// Longest prefix of `needle` that appears anywhere in `haystack`. Used by
/// edit_file's no-match error to tell the caller "you got N bytes in
/// before diverging" — that's usually enough to localize an indentation
/// or trailing-whitespace mismatch without dumping the whole file.
///
/// Cheap and dumb: walks the prefix lengths from longest to shortest,
/// short-circuits at the first hit. Quadratic worst case, but bounded
/// by `needle.len()` and only runs on the error path.
fn matched_prefix_len(needle: &str, haystack: &str) -> usize {
    if needle.is_empty() {
        return 0;
    }
    // Walk down by char boundaries so we never slice mid-codepoint.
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
        // 'é' is 2 bytes; ensure we don't slice mid-codepoint.
        assert_eq!(matched_prefix_len("café", "café au lait"), 5);
    }
}
