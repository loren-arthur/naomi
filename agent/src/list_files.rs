//! `list_files`: directory listing for the planner. Companion to
//! `read_doc_chunk` — discovery before reading.
//!
//! Single-level by default; opt-in recursion. An optional glob pattern
//! (`*` and `?`) filters entries by basename. `.git` and `target` are
//! skipped during recursion to keep entry counts sane.

use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::executor::{Tool, ToolError, ToolKind};
use crate::read_allowlist::ReadAllowlist;

const DEFAULT_MAX_ENTRIES: usize = 200;
const MAX_MAX_ENTRIES: usize = 2000;
const MAX_RECURSION_DEPTH: usize = 12;
const SKIP_DIRS: &[&str] = &[".git", "target", "node_modules", "__pycache__", ".venv"];

/// Listing only exposes filenames + metadata, never file content. The
/// allowlist gates which directories the planner can list. Unlike reads,
/// we use the cap-std handle only for the *gate* (resolve), then walk
/// via std::fs from the canonical absolute path — symlinks within the
/// listing surface as `kind: symlink` entries with their target visible
/// but their contents never read.
pub struct ListFilesTool {
    allow: Option<ReadAllowlist>,
}

impl Default for ListFilesTool {
    fn default() -> Self {
        Self::new()
    }
}

impl ListFilesTool {
    pub fn new() -> Self {
        Self { allow: None }
    }

    pub fn with_allowlist(allow: ReadAllowlist) -> Self {
        Self { allow: Some(allow) }
    }
}

#[async_trait]
impl Tool for ListFilesTool {
    fn name(&self) -> &str {
        "list_files"
    }
    fn description(&self) -> &str {
        "List entries in a directory. Args: path (string, required), \
         recursive (bool, default false), pattern (string glob with * and \
         ?, optional, matched against basename), max_entries (int, default \
         200, capped at 2000). Returns entries with name, kind \
         (file/dir/symlink), size_bytes for files, and rel_path. Skips \
         .git/target/node_modules/__pycache__/.venv when recursing."
    }
    fn kind(&self) -> ToolKind {
        ToolKind::External
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "recursive": { "type": "boolean" },
                "pattern": { "type": "string" },
                "max_entries": { "type": "integer", "minimum": 1 }
            },
            "required": ["path"],
            "additionalProperties": false
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let path_str = args
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "list_files".into(),
                message: "missing string field 'path'".into(),
            })?;
        let root = match &self.allow {
            Some(allow) => {
                // Gate on the allowlist's cap-std capability. The Dir
                // accept proves the path resolves safely under an
                // allowed root; we then walk via std::fs from the
                // canonical absolute path (root_path.join(rel)).
                let resolved = allow.resolve(path_str, "list_files")?;
                resolved.root_path.join(&resolved.rel)
            }
            None => PathBuf::from(path_str),
        };
        let recursive = args
            .get("recursive")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let pattern = args
            .get("pattern")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let max_entries = args
            .get("max_entries")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_MAX_ENTRIES)
            .min(MAX_MAX_ENTRIES)
            .max(1);

        if !root.exists() {
            return Err(ToolError::Failed(format!(
                "directory not found: {}",
                root.display()
            )));
        }
        let meta = tokio::fs::metadata(&root)
            .await
            .map_err(|e| ToolError::Failed(format!("stat {}: {e}", root.display())))?;
        if !meta.is_dir() {
            return Err(ToolError::Failed(format!(
                "not a directory: {}",
                root.display()
            )));
        }

        let mut entries: Vec<Value> = Vec::new();
        let mut truncated = false;
        walk(
            &root,
            &root,
            recursive,
            pattern.as_deref(),
            max_entries,
            0,
            &mut entries,
            &mut truncated,
        )
        .await?;
        entries.sort_by(|a, b| {
            a["rel_path"]
                .as_str()
                .unwrap_or("")
                .cmp(b["rel_path"].as_str().unwrap_or(""))
        });

        Ok(json!({
            "path": root.to_string_lossy(),
            "recursive": recursive,
            "pattern": pattern,
            "entries": entries,
            "total_returned": entries.len(),
            "truncated": truncated,
        }))
    }
}

fn walk<'a>(
    root: &'a Path,
    dir: &'a Path,
    recursive: bool,
    pattern: Option<&'a str>,
    max_entries: usize,
    depth: usize,
    out: &'a mut Vec<Value>,
    truncated: &'a mut bool,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), ToolError>> + Send + 'a>> {
    Box::pin(async move {
        if *truncated {
            return Ok(());
        }
        let mut rd = tokio::fs::read_dir(dir)
            .await
            .map_err(|e| ToolError::Failed(format!("read_dir {}: {e}", dir.display())))?;
        while let Some(entry) = rd
            .next_entry()
            .await
            .map_err(|e| ToolError::Failed(format!("read_dir {}: {e}", dir.display())))?
        {
            if out.len() >= max_entries {
                *truncated = true;
                return Ok(());
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let path = entry.path();
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .into_owned();
            let ft = match entry.file_type().await {
                Ok(ft) => ft,
                Err(_) => continue,
            };
            let kind = if ft.is_symlink() {
                "symlink"
            } else if ft.is_dir() {
                "dir"
            } else {
                "file"
            };

            let matches = match pattern {
                None => true,
                Some(pat) => glob_match(pat, &name),
            };
            if matches {
                let mut item = json!({
                    "name": name,
                    "kind": kind,
                    "rel_path": rel,
                });
                if kind == "file" {
                    if let Ok(md) = entry.metadata().await {
                        item["size_bytes"] = json!(md.len());
                    }
                }
                if kind == "symlink" {
                    if let Ok(target) = tokio::fs::read_link(&path).await {
                        item["target"] = json!(target.to_string_lossy());
                    }
                }
                out.push(item);
            }

            if recursive
                && kind == "dir"
                && depth + 1 < MAX_RECURSION_DEPTH
                && !SKIP_DIRS.contains(&entry.file_name().to_string_lossy().as_ref())
            {
                walk(
                    root,
                    &path,
                    recursive,
                    pattern,
                    max_entries,
                    depth + 1,
                    out,
                    truncated,
                )
                .await?;
                if *truncated {
                    return Ok(());
                }
            }
        }
        Ok(())
    })
}

/// Backtracking glob matcher: `*` matches any run, `?` matches one char.
fn glob_match(pattern: &str, name: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let n: Vec<char> = name.chars().collect();
    fn rec(p: &[char], n: &[char]) -> bool {
        match (p.first(), n.first()) {
            (None, None) => true,
            (None, Some(_)) => false,
            (Some('*'), _) => {
                if rec(&p[1..], n) {
                    return true;
                }
                if !n.is_empty() {
                    return rec(p, &n[1..]);
                }
                false
            }
            (Some('?'), Some(_)) => rec(&p[1..], &n[1..]),
            (Some(pc), Some(nc)) if pc == nc => rec(&p[1..], &n[1..]),
            _ => false,
        }
    }
    rec(&p, &n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn glob_basics() {
        assert!(glob_match("*.pdf", "paper.pdf"));
        assert!(glob_match("*.pdf", ".pdf"));
        assert!(!glob_match("*.pdf", "paper.txt"));
        assert!(glob_match("note?.md", "note1.md"));
        assert!(!glob_match("note?.md", "note10.md"));
        assert!(glob_match("*", "anything"));
        assert!(glob_match("*", ""));
        assert!(glob_match("a*b*c", "a__b__c"));
        assert!(!glob_match("a*b*c", "a__b"));
    }

    #[tokio::test]
    async fn lists_single_level() {
        let dir = tempdir().unwrap();
        tokio::fs::write(dir.path().join("a.txt"), "x").await.unwrap();
        tokio::fs::write(dir.path().join("b.pdf"), "y").await.unwrap();
        tokio::fs::create_dir(dir.path().join("sub")).await.unwrap();
        tokio::fs::write(dir.path().join("sub/c.txt"), "z")
            .await
            .unwrap();

        let tool = ListFilesTool::new();
        let out = tool
            .execute(json!({ "path": dir.path().to_str().unwrap() }))
            .await
            .unwrap();
        let entries = out["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 3);
        let names: Vec<&str> = entries.iter().map(|e| e["name"].as_str().unwrap()).collect();
        assert_eq!(names, vec!["a.txt", "b.pdf", "sub"]);
        assert_eq!(out["truncated"], false);
    }

    #[tokio::test]
    async fn pattern_filters_by_basename() {
        let dir = tempdir().unwrap();
        tokio::fs::write(dir.path().join("a.txt"), "x").await.unwrap();
        tokio::fs::write(dir.path().join("b.pdf"), "y").await.unwrap();
        tokio::fs::write(dir.path().join("c.pdf"), "z").await.unwrap();

        let tool = ListFilesTool::new();
        let out = tool
            .execute(json!({
                "path": dir.path().to_str().unwrap(),
                "pattern": "*.pdf"
            }))
            .await
            .unwrap();
        let names: Vec<&str> = out["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, vec!["b.pdf", "c.pdf"]);
    }

    #[tokio::test]
    async fn recursive_walks_subdirs() {
        let dir = tempdir().unwrap();
        tokio::fs::create_dir(dir.path().join("a")).await.unwrap();
        tokio::fs::create_dir(dir.path().join("a/b")).await.unwrap();
        tokio::fs::write(dir.path().join("top.md"), "x").await.unwrap();
        tokio::fs::write(dir.path().join("a/mid.md"), "y")
            .await
            .unwrap();
        tokio::fs::write(dir.path().join("a/b/deep.md"), "z")
            .await
            .unwrap();

        let tool = ListFilesTool::new();
        let out = tool
            .execute(json!({
                "path": dir.path().to_str().unwrap(),
                "recursive": true,
                "pattern": "*.md"
            }))
            .await
            .unwrap();
        let rels: Vec<&str> = out["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["rel_path"].as_str().unwrap())
            .collect();
        assert!(rels.contains(&"top.md"));
        assert!(rels.contains(&"a/mid.md"));
        assert!(rels.contains(&"a/b/deep.md"));
    }

    #[tokio::test]
    async fn skips_dot_git_when_recursive() {
        let dir = tempdir().unwrap();
        tokio::fs::create_dir(dir.path().join(".git")).await.unwrap();
        tokio::fs::write(dir.path().join(".git/HEAD"), "x")
            .await
            .unwrap();
        tokio::fs::write(dir.path().join("README.md"), "y")
            .await
            .unwrap();

        let tool = ListFilesTool::new();
        let out = tool
            .execute(json!({
                "path": dir.path().to_str().unwrap(),
                "recursive": true
            }))
            .await
            .unwrap();
        let rels: Vec<&str> = out["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["rel_path"].as_str().unwrap())
            .collect();
        // `.git` itself is listed (it's an entry of root) but not descended.
        assert!(rels.contains(&".git"));
        assert!(rels.contains(&"README.md"));
        assert!(!rels.iter().any(|r| r.starts_with(".git/")));
    }

    #[tokio::test]
    async fn truncates_at_max_entries() {
        let dir = tempdir().unwrap();
        for i in 0..10 {
            tokio::fs::write(dir.path().join(format!("f{i}.txt")), "x")
                .await
                .unwrap();
        }
        let tool = ListFilesTool::new();
        let out = tool
            .execute(json!({
                "path": dir.path().to_str().unwrap(),
                "max_entries": 5
            }))
            .await
            .unwrap();
        assert_eq!(out["entries"].as_array().unwrap().len(), 5);
        assert_eq!(out["truncated"], true);
    }

    #[tokio::test]
    async fn missing_dir_errors() {
        let tool = ListFilesTool::new();
        let err = tool
            .execute(json!({ "path": "/nonexistent/dir" }))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("directory not found"));
    }
}
