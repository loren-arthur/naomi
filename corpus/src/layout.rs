//! Directory contract for the corpus.
//!
//! Two roots:
//! - **`data_dir`** (loren-only writes): trace events, SQLite index, episodes,
//!   checkpoints, prompts. Naomi can read these but not edit/delete.
//! - **`workspace_dir`** (naomi's read+write surface): memories, inbox.
//!   The planner's `write_file` / `edit_file` / `delete_file` / `link` /
//!   `unlink` and `web_fetch` all operate beneath this root via cap-std
//!   capabilities (added in pass 2).
//!
//! `data_dir` defaults to whatever the CLI's `--data-dir` flag resolves to;
//! `workspace_dir` defaults to `~/naomi`. Both can live anywhere on disk
//! and don't need to be related to each other.

use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct CorpusLayout {
    data_dir: PathBuf,
    workspace_dir: PathBuf,
}

impl CorpusLayout {
    /// Construct with both roots explicit. Most callers should use
    /// `new_split(data_dir, workspace_dir)` instead.
    pub fn new(data_dir: impl Into<PathBuf>, workspace_dir: impl Into<PathBuf>) -> Self {
        Self {
            data_dir: data_dir.into(),
            workspace_dir: workspace_dir.into(),
        }
    }

    /// Backward-compatible single-root constructor: workspace lives under
    /// `data_dir/workspace/`. Used in tests so the temp-dir setup stays
    /// in one place.
    pub fn new_unified(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        let workspace = root.join("workspace");
        Self {
            data_dir: root,
            workspace_dir: workspace,
        }
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn workspace_dir(&self) -> &Path {
        &self.workspace_dir
    }

    pub fn memories_dir(&self) -> PathBuf {
        self.workspace_dir.join("memories")
    }

    pub fn inbox_dir(&self) -> PathBuf {
        self.workspace_dir.join("inbox")
    }

    pub fn episodes_dir(&self) -> PathBuf {
        self.data_dir.join("episodes")
    }

    pub fn state_dir(&self) -> PathBuf {
        self.data_dir.join("state")
    }

    pub fn db_path(&self) -> PathBuf {
        self.state_dir().join("index.db")
    }

    /// Create all corpus subdirectories if they don't exist. Touches both
    /// roots — workspace gets `memories/` + `inbox/`, data dir gets
    /// `episodes/` + `state/`.
    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        for d in [
            self.memories_dir(),
            self.inbox_dir(),
            self.episodes_dir(),
            self.state_dir(),
        ] {
            std::fs::create_dir_all(d)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_dirs_creates_all() {
        let tmp = tempfile::tempdir().unwrap();
        let layout = CorpusLayout::new_unified(tmp.path());
        layout.ensure_dirs().unwrap();
        assert!(layout.memories_dir().is_dir());
        assert!(layout.inbox_dir().is_dir());
        assert!(layout.episodes_dir().is_dir());
        assert!(layout.state_dir().is_dir());
    }

    #[test]
    fn split_dirs_resolve_under_correct_root() {
        let data = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let layout = CorpusLayout::new(data.path(), workspace.path());
        assert!(layout.memories_dir().starts_with(workspace.path()));
        assert!(layout.inbox_dir().starts_with(workspace.path()));
        assert!(layout.episodes_dir().starts_with(data.path()));
        assert!(layout.state_dir().starts_with(data.path()));
        assert!(layout.db_path().starts_with(data.path()));
    }

    #[test]
    fn ensure_dirs_handles_split() {
        let data = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let layout = CorpusLayout::new(data.path(), workspace.path());
        layout.ensure_dirs().unwrap();
        assert!(layout.memories_dir().is_dir());
        assert!(layout.episodes_dir().is_dir());
    }
}
