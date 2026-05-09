//! Memory file = YAML frontmatter + markdown body.
//!
//! On-disk format:
//! ```text
//! ---
//! title: ...
//! links:
//!   - to: foo.md
//!     relation: extends
//! ---
//! (markdown body)
//! ```
//!
//! Frontmatter is the canonical home for typed links between memories. The
//! `link` tool wraps frontmatter edits with validation; raw `Edit` into the
//! YAML by the planner is fragile and should be avoided.

use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("missing frontmatter delimiter (--- ... ---) at top of file")]
    MissingFrontmatter,
    #[error("yaml: {0}")]
    Yaml(#[from] serde_yaml::Error),
}

/// One typed edge to another memory. `to` is a path relative to the
/// `memories/` directory (e.g. `"some-memory.md"`).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Link {
    pub to: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relation: Option<String>,
}

/// Structured fields stored in a memory file's YAML frontmatter.
///
/// Untyped extra keys are preserved via `extra` so that hand-edits adding
/// new fields don't get silently dropped on round-trip.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Frontmatter {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<Link>,
    #[serde(flatten)]
    pub extra: serde_yaml::Mapping,
}

/// In-memory representation of a parsed memory file.
#[derive(Clone, Debug)]
pub struct Memory {
    pub path: PathBuf,
    pub frontmatter: Frontmatter,
    pub body: String,
}

impl Memory {
    /// Read and parse a memory file from disk.
    pub fn read(path: impl AsRef<Path>) -> Result<Self, MemoryError> {
        let path = path.as_ref().to_path_buf();
        let raw = std::fs::read_to_string(&path)?;
        let (frontmatter, body) = split_frontmatter(&raw)?;
        Ok(Self {
            path,
            frontmatter,
            body,
        })
    }

    /// Atomically write a memory file to disk. Writes to a temp sibling and
    /// renames into place so partial writes never leave a half-formed file.
    pub fn write(&self) -> Result<(), MemoryError> {
        let yaml = serde_yaml::to_string(&self.frontmatter)?;
        let mut out = String::with_capacity(yaml.len() + self.body.len() + 16);
        out.push_str("---\n");
        out.push_str(&yaml);
        if !yaml.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("---\n");
        out.push_str(&self.body);

        let dir = self
            .path
            .parent()
            .ok_or_else(|| std::io::Error::other("memory path has no parent"))?;
        std::fs::create_dir_all(dir)?;
        let tmp = dir.join(format!(
            ".{}.tmp",
            self.path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("memory")
        ));
        std::fs::write(&tmp, out)?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }

    /// Identifier used in the SQLite `nodes` table — the path relative to the
    /// memories directory (e.g. `"some-memory.md"`). Falls back to the file
    /// name when `memories_dir` isn't a parent.
    pub fn node_id(&self, memories_dir: &Path) -> String {
        self.path
            .strip_prefix(memories_dir)
            .ok()
            .and_then(|p| p.to_str())
            .map(str::to_owned)
            .unwrap_or_else(|| {
                self.path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_owned()
            })
    }
}

/// Split a raw file into (frontmatter, body). Frontmatter is required —
/// memory files without it are an error so the planner can't silently
/// produce un-indexable notes via raw `Write`.
fn split_frontmatter(raw: &str) -> Result<(Frontmatter, String), MemoryError> {
    let rest = raw
        .strip_prefix("---\n")
        .or_else(|| raw.strip_prefix("---\r\n"))
        .ok_or(MemoryError::MissingFrontmatter)?;

    // Find the closing `---` on its own line.
    let mut closing = None;
    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        let trimmed = line.trim_end_matches(['\n', '\r']);
        if trimmed == "---" {
            closing = Some((offset, offset + line.len()));
            break;
        }
        offset += line.len();
    }
    let (yaml_end, body_start) = closing.ok_or(MemoryError::MissingFrontmatter)?;
    let yaml = &rest[..yaml_end];
    let body = rest[body_start..].to_owned();
    let frontmatter: Frontmatter = if yaml.trim().is_empty() {
        Frontmatter::default()
    } else {
        serde_yaml::from_str(yaml)?
    };
    Ok((frontmatter, body))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_parse_and_write() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("foo.md");
        let mem = Memory {
            path: path.clone(),
            frontmatter: Frontmatter {
                title: Some("Foo".into()),
                links: vec![Link {
                    to: "bar.md".into(),
                    relation: Some("extends".into()),
                }],
                ..Default::default()
            },
            body: "body line\nmore body\n".into(),
        };
        mem.write().unwrap();
        let parsed = Memory::read(&path).unwrap();
        assert_eq!(parsed.frontmatter.title.as_deref(), Some("Foo"));
        assert_eq!(parsed.frontmatter.links.len(), 1);
        assert_eq!(parsed.frontmatter.links[0].to, "bar.md");
        assert_eq!(parsed.body, "body line\nmore body\n");
    }

    #[test]
    fn missing_frontmatter_errors() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("nofm.md");
        std::fs::write(&path, "no frontmatter here\n").unwrap();
        let err = Memory::read(&path).unwrap_err();
        assert!(matches!(err, MemoryError::MissingFrontmatter));
    }

    #[test]
    fn extra_frontmatter_keys_preserved() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("extra.md");
        std::fs::write(
            &path,
            "---\ntitle: t\ncustom_field: 42\n---\nbody\n",
        )
        .unwrap();
        let parsed = Memory::read(&path).unwrap();
        assert!(parsed.frontmatter.extra.contains_key("custom_field"));
        // Round trip preserves it.
        parsed.write().unwrap();
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.contains("custom_field"));
    }

    #[test]
    fn node_id_is_relative() {
        let mem = Memory {
            path: PathBuf::from("/data/memories/sub/foo.md"),
            frontmatter: Frontmatter::default(),
            body: String::new(),
        };
        assert_eq!(mem.node_id(Path::new("/data/memories")), "sub/foo.md");
    }
}
