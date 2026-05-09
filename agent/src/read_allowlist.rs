//! Read allowlist with cap-std capabilities.
//!
//! Planner reads (`read_file`, `list_files`, `read_doc_chunk`) are gated
//! against a user-configurable list of allowed root directories. Each
//! root is held as a `cap_std::fs::Dir` handle so the kernel refuses any
//! traversal out — symlinks pointing outside, `..` escapes, race-attack
//! file swaps. There's no lexical second-guessing.
//!
//! The allowlist is permissive *within* its roots: anything Naomi can
//! reach beneath `~/naomi`, `~/repo`, etc. is fair game. The
//! restriction is only on what the roots *are* — `~/.ssh`, browser
//! profiles, password managers — these don't get added unless the user
//! explicitly opts in via `naomi.toml`.
//!
//! Resolution model:
//! - Planner supplies an absolute path (the typical Claude/Qwen tool
//!   convention) or a path relative to one of the roots.
//! - We try each root in order: lexically check whether the supplied
//!   path resolves under it, and if so attempt the cap-std open with the
//!   relative form.
//! - First root whose cap-std `metadata()` succeeds wins. If every root
//!   refuses, the read is denied.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use cap_std::ambient_authority;
use cap_std::fs::Dir as CapDir;

use crate::executor::ToolError;

/// One configured read root: the absolute path it points at + the
/// cap-std handle that enforces "reads must stay beneath here."
#[derive(Clone)]
pub struct ReadRoot {
    pub path: PathBuf,
    pub dir: Arc<CapDir>,
}

#[derive(Clone, Default)]
pub struct ReadAllowlist {
    roots: Vec<ReadRoot>,
}

/// What an accepted read resolved to: the cap-std Dir that accepted it
/// and the path relative to that Dir's root.
#[derive(Clone)]
pub struct AllowedRead {
    pub root: Arc<CapDir>,
    pub root_path: PathBuf,
    pub rel: PathBuf,
}

impl std::fmt::Debug for AllowedRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AllowedRead")
            .field("root_path", &self.root_path)
            .field("rel", &self.rel)
            .finish()
    }
}

impl ReadAllowlist {
    /// Open cap-std handles for each allowed root that exists. Roots that
    /// don't exist on disk are silently skipped (e.g. user has `~/3p` in
    /// their config but hasn't created it yet — better to drop it than
    /// fail to boot). Roots that exist but can't be opened (permission
    /// denied) are an error.
    pub fn open(roots: Vec<PathBuf>) -> std::io::Result<Self> {
        let mut handles = Vec::with_capacity(roots.len());
        for path in roots {
            if !path.exists() {
                tracing::info!(
                    path = %path.display(),
                    "read_allowlist: skipping non-existent root"
                );
                continue;
            }
            // Canonicalize so allowlist comparisons handle symlinks +
            // `./` prefixes uniformly. Falls back to the original path if
            // canonicalize fails (rare — would mean the path was deleted
            // between exists() and canonicalize()).
            let canonical = std::fs::canonicalize(&path).unwrap_or(path.clone());
            let dir = CapDir::open_ambient_dir(&canonical, ambient_authority())?;
            handles.push(ReadRoot {
                path: canonical,
                dir: Arc::new(dir),
            });
        }
        Ok(Self { roots: handles })
    }

    pub fn roots(&self) -> &[ReadRoot] {
        &self.roots
    }

    /// Resolve a planner-supplied path. Tries each root in turn:
    ///   - For absolute paths: only accepted if it sits under that root's
    ///     canonical path.
    ///   - For relative paths: tried as-is against the cap-std Dir.
    /// First root that accepts wins. cap-std's metadata() is the actual
    /// gate — a path that lexically looks fine but escapes via symlink
    /// gets refused at this step.
    pub fn resolve(&self, file_path: &str, tool: &str) -> Result<AllowedRead, ToolError> {
        if self.roots.is_empty() {
            return Err(ToolError::Failed(
                "read denied: no allowed roots configured".into(),
            ));
        }
        let p = Path::new(file_path);

        for root in &self.roots {
            let rel: PathBuf = if p.is_absolute() {
                match p.strip_prefix(&root.path) {
                    Ok(r) => r.to_path_buf(),
                    Err(_) => continue,
                }
            } else {
                // Drop a leading `./`, reject `..` traversal up front
                // (cap-std would also reject it but the friendly error
                // beats the cap-std default).
                let mut clean = PathBuf::new();
                let mut bad = false;
                for c in p.components() {
                    match c {
                        Component::ParentDir => {
                            bad = true;
                            break;
                        }
                        Component::CurDir => {}
                        other => clean.push(other.as_os_str()),
                    }
                }
                if bad {
                    continue;
                }
                clean
            };

            // cap-std Dir's metadata() does the real check. If the path
            // exists and stays beneath the root (no symlink escape), this
            // succeeds.
            if rel.as_os_str().is_empty() {
                // The path *is* the root itself. Accept — the tool may
                // want to list it.
                return Ok(AllowedRead {
                    root: root.dir.clone(),
                    root_path: root.path.clone(),
                    rel: PathBuf::new(),
                });
            }
            if root.dir.metadata(&rel).is_ok() {
                return Ok(AllowedRead {
                    root: root.dir.clone(),
                    root_path: root.path.clone(),
                    rel,
                });
            }
        }

        Err(ToolError::InvalidArgs {
            tool: tool.into(),
            message: format!(
                "read denied: '{}' is not inside any allowed read root ({})",
                file_path,
                self.roots
                    .iter()
                    .map(|r| r.path.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_file(path: &Path, content: &str) {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).unwrap();
        }
        std::fs::write(path, content).unwrap();
    }

    #[test]
    fn skip_nonexistent_root() {
        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().to_path_buf();
        let fake = tmp.path().join("does-not-exist");
        let allow = ReadAllowlist::open(vec![real, fake]).unwrap();
        assert_eq!(allow.roots().len(), 1);
    }

    #[test]
    fn accept_absolute_inside_root() {
        let tmp = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(tmp.path()).unwrap();
        write_file(&root.join("foo.md"), "hi");
        let allow = ReadAllowlist::open(vec![root.clone()]).unwrap();
        let abs = root.join("foo.md");
        let r = allow
            .resolve(abs.to_str().unwrap(), "read_file")
            .expect("path inside root must resolve");
        assert_eq!(r.rel, PathBuf::from("foo.md"));
    }

    #[test]
    fn reject_absolute_outside_all_roots() {
        let tmp = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(tmp.path()).unwrap();
        let allow = ReadAllowlist::open(vec![root]).unwrap();
        let err = allow
            .resolve("/etc/passwd", "read_file")
            .expect_err("/etc/passwd must be denied");
        match err {
            ToolError::InvalidArgs { .. } => {}
            other => panic!("expected InvalidArgs, got {other:?}"),
        }
    }

    #[test]
    fn first_root_that_accepts_wins() {
        let tmp_a = tempfile::tempdir().unwrap();
        let tmp_b = tempfile::tempdir().unwrap();
        let root_a = std::fs::canonicalize(tmp_a.path()).unwrap();
        let root_b = std::fs::canonicalize(tmp_b.path()).unwrap();
        write_file(&root_b.join("bar.md"), "hi");
        let allow = ReadAllowlist::open(vec![root_a.clone(), root_b.clone()]).unwrap();
        let r = allow
            .resolve(root_b.join("bar.md").to_str().unwrap(), "read_file")
            .unwrap();
        assert_eq!(r.root_path, root_b);
        assert_eq!(r.rel, PathBuf::from("bar.md"));
    }

    #[test]
    fn cap_std_refuses_symlink_escape() {
        // Create root_a/escape -> outside_path. cap-std's metadata()
        // refuses to follow the symlink because the target is outside
        // root_a's RESOLVE_BENEATH scope. Even though lexically
        // "root_a/escape" is inside root_a, the read is denied.
        let tmp = tempfile::tempdir().unwrap();
        let outside = tmp.path().join("outside");
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(outside.join("secret.txt"), "boo").unwrap();

        let root_a = tmp.path().join("a");
        std::fs::create_dir(&root_a).unwrap();
        let root_a = std::fs::canonicalize(&root_a).unwrap();
        // escape -> ../outside
        std::os::unix::fs::symlink("../outside", root_a.join("escape")).unwrap();

        let allow = ReadAllowlist::open(vec![root_a.clone()]).unwrap();
        // The path lexically resolves under root_a, but cap-std's
        // metadata() refuses the symlink follow.
        let err = allow
            .resolve(root_a.join("escape/secret.txt").to_str().unwrap(), "read_file")
            .expect_err("symlink escape must be refused");
        match err {
            ToolError::InvalidArgs { .. } => {}
            other => panic!("expected InvalidArgs, got {other:?}"),
        }
    }

    #[test]
    fn empty_path_accepts_root_itself() {
        let tmp = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(tmp.path()).unwrap();
        let allow = ReadAllowlist::open(vec![root.clone()]).unwrap();
        let r = allow.resolve(root.to_str().unwrap(), "list_files").unwrap();
        assert_eq!(r.rel, PathBuf::new());
    }
}
