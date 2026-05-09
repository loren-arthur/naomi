//! Read-only access to the workspace's `memories/` directory.
//!
//! `GET /api/memories`        → list of `{ name, title, description, type, mtime, size }`
//! `GET /api/memories/{name}` → `{ name, body, frontmatter }`
//!
//! Path traversal is blocked: requested names must be relative,
//! contain no `..` components, and resolve under the configured root.

use std::path::{Component, Path, PathBuf};

use axum::{
    extract::{Path as AxumPath, State},
    http::StatusCode,
    response::{IntoResponse, Json, Response},
};
use serde::Serialize;
use serde_json::Value;
use walkdir::WalkDir;

use crate::AppState;

#[derive(Serialize)]
pub struct MemoryEntry {
    pub name: String,
    pub title: Option<String>,
    pub description: Option<String>,
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub size: u64,
    pub mtime: Option<i64>,
}

#[derive(Serialize)]
pub struct MemoryDoc {
    pub name: String,
    pub body: String,
    pub frontmatter: Value,
}

pub async fn list_memories(State(state): State<AppState>) -> Response {
    let root: PathBuf = (*state.memories_dir).clone();
    if !root.exists() {
        return Json::<Vec<MemoryEntry>>(Vec::new()).into_response();
    }
    let entries = tokio::task::spawn_blocking(move || collect_entries(&root))
        .await
        .unwrap_or_default();
    Json(entries).into_response()
}

fn collect_entries(root: &Path) -> Vec<MemoryEntry> {
    let mut out = Vec::new();
    for entry in WalkDir::new(root).follow_links(false).into_iter().flatten() {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("md") {
            continue;
        }
        let rel = match path.strip_prefix(root) {
            Ok(r) => r.to_string_lossy().to_string(),
            Err(_) => continue,
        };
        let meta = entry.metadata().ok();
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let mtime = meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64);
        let (fm, _) = std::fs::read_to_string(path)
            .ok()
            .map(|s| split_frontmatter(&s))
            .unwrap_or_else(|| (Value::Null, String::new()));
        let title = fm
            .get("name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let description = fm
            .get("description")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let kind = fm.get("type").and_then(|v| v.as_str()).map(|s| s.to_string());
        out.push(MemoryEntry {
            name: rel,
            title,
            description,
            kind,
            size,
            mtime,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub async fn read_memory(
    State(state): State<AppState>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let root: PathBuf = (*state.memories_dir).clone();
    let safe = match safe_join(&root, &name) {
        Some(p) => p,
        None => return (StatusCode::BAD_REQUEST, "invalid path").into_response(),
    };
    let body = match tokio::fs::read_to_string(&safe).await {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return (StatusCode::NOT_FOUND, "not found").into_response();
        }
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    let (frontmatter, body_only) = split_frontmatter(&body);
    Json(MemoryDoc {
        name,
        body: body_only,
        frontmatter,
    })
    .into_response()
}

/// Split a YAML frontmatter block from a markdown document. Returns
/// `(parsed_frontmatter_or_null, body)`. If no frontmatter is present
/// the whole input is the body and frontmatter is `null`.
fn split_frontmatter(s: &str) -> (Value, String) {
    let trimmed = s.trim_start_matches('\u{feff}');
    if !trimmed.starts_with("---") {
        return (Value::Null, s.to_string());
    }
    let after_open = &trimmed[3..];
    let after_open = after_open.strip_prefix('\n').unwrap_or(after_open);
    let end = match after_open.find("\n---") {
        Some(i) => i,
        None => return (Value::Null, s.to_string()),
    };
    let yaml = &after_open[..end];
    let rest = &after_open[end + 4..];
    let rest = rest.strip_prefix('\n').unwrap_or(rest);
    let parsed: Value = serde_yaml::from_str(yaml).unwrap_or(Value::Null);
    (parsed, rest.to_string())
}

fn safe_join(root: &Path, name: &str) -> Option<PathBuf> {
    let rel = Path::new(name);
    if rel.is_absolute() {
        return None;
    }
    for c in rel.components() {
        match c {
            Component::Normal(_) => {}
            _ => return None,
        }
    }
    Some(root.join(rel))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_frontmatter() {
        let s = "---\nname: foo\ndescription: bar\n---\nbody here\n";
        let (fm, body) = split_frontmatter(s);
        assert_eq!(fm["name"], "foo");
        assert_eq!(body, "body here\n");
    }

    #[test]
    fn no_frontmatter() {
        let (fm, body) = split_frontmatter("just text\n");
        assert!(fm.is_null());
        assert_eq!(body, "just text\n");
    }

    #[test]
    fn safe_join_blocks_traversal() {
        let root = Path::new("/x");
        assert!(safe_join(root, "../etc/passwd").is_none());
        assert!(safe_join(root, "/etc/passwd").is_none());
        assert_eq!(safe_join(root, "a/b.md"), Some(PathBuf::from("/x/a/b.md")));
    }
}
