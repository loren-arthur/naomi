//! High-level corpus API.
//!
//! Owns the layout, SQLite handle, and in-memory link graph. Every write
//! goes through here so disk + SQLite + graph stay in lockstep. The planner's
//! tool wrappers (`link`, `Write`/`Edit` against `memories/`, inbox updates)
//! all reduce to method calls on `Corpus`.

use std::path::PathBuf;

use chrono::Utc;
use rusqlite::{OptionalExtension, params};
use thiserror::Error;

use crate::db::{Db, DbError};
use crate::graph::LinkGraph;
use crate::inbox::{InboxEntry, ReadStatus};
use crate::index::{IndexError, forget_memory, index_memory};
use crate::layout::CorpusLayout;
use crate::memory::{Link, Memory, MemoryError};
#[cfg(test)]
use crate::memory::Frontmatter;

#[derive(Debug, Error)]
pub enum CorpusError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("memory: {0}")]
    Memory(#[from] MemoryError),
    #[error("db: {0}")]
    Db(#[from] DbError),
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("index: {0}")]
    Index(#[from] IndexError),
    #[error("memory not found: {0}")]
    NotFound(String),
}

pub struct Corpus {
    layout: CorpusLayout,
    db: Db,
    graph: LinkGraph,
}

impl Corpus {
    /// Open a corpus with workspace co-located under `data_dir/workspace/`.
    /// Convenient for tests and for legacy callers that don't yet split the
    /// loren-only state from naomi's read+write surface. Production callers
    /// should use [`Corpus::open_split`] so memories/inbox can live somewhere
    /// the planner reaches and traces/SQLite can stay loren-only.
    pub fn open(data_dir: impl Into<PathBuf>) -> Result<Self, CorpusError> {
        let layout = CorpusLayout::new_unified(data_dir);
        Self::open_with_layout(layout)
    }

    /// Open a corpus with separate roots for the loren-only state
    /// (`data_dir`: trace events, SQLite index, episodes, checkpoints) and
    /// naomi's read+write workspace (`workspace_dir`: memories, inbox).
    pub fn open_split(
        data_dir: impl Into<PathBuf>,
        workspace_dir: impl Into<PathBuf>,
    ) -> Result<Self, CorpusError> {
        let layout = CorpusLayout::new(data_dir, workspace_dir);
        Self::open_with_layout(layout)
    }

    fn open_with_layout(layout: CorpusLayout) -> Result<Self, CorpusError> {
        layout.ensure_dirs()?;
        let db = Db::open(layout.db_path())?;
        let graph = LinkGraph::load_from_db(&db)?;
        Ok(Self { layout, db, graph })
    }

    pub fn layout(&self) -> &CorpusLayout {
        &self.layout
    }

    pub fn db(&self) -> &Db {
        &self.db
    }

    pub fn graph(&self) -> &LinkGraph {
        &self.graph
    }

    // --- Memory ops ---------------------------------------------------------

    /// Resolve a `node_id` (relative path under `memories/`) to an absolute path.
    pub fn memory_path(&self, node_id: &str) -> PathBuf {
        self.layout.memories_dir().join(node_id)
    }

    /// Read a memory by node_id (relative path under `memories/`).
    pub fn read_memory(&self, node_id: &str) -> Result<Memory, CorpusError> {
        let path = self.memory_path(node_id);
        if !path.exists() {
            return Err(CorpusError::NotFound(node_id.into()));
        }
        Ok(Memory::read(path)?)
    }

    /// Write a memory file and re-index it. Atomic: file is written via
    /// temp+rename; SQLite + graph update happens in one transaction.
    pub fn write_memory(&mut self, mem: &Memory) -> Result<(), CorpusError> {
        mem.write()?;
        index_memory(&mut self.db, &mut self.graph, mem, &self.layout.memories_dir())?;
        Ok(())
    }

    /// Re-index a memory whose file content already changed on disk. Used by
    /// `write_file` / `edit_file` when the planner wrote the file directly:
    /// we don't want to write again, just sync SQLite + the link graph from
    /// the new on-disk content. Returns the parsed Memory so callers (e.g.
    /// the embedder bridge) can avoid a redundant read.
    pub fn reindex_memory(&mut self, node_id: &str) -> Result<Memory, CorpusError> {
        let mem = self.read_memory(node_id)?;
        crate::index::index_memory(
            &mut self.db,
            &mut self.graph,
            &mem,
            &self.layout.memories_dir(),
        )?;
        Ok(mem)
    }

    /// Delete a memory file and remove it from the index.
    pub fn forget_memory(&mut self, node_id: &str) -> Result<(), CorpusError> {
        let path = self.memory_path(node_id);
        if path.exists() {
            std::fs::remove_file(&path)?;
        }
        forget_memory(&mut self.db, &mut self.graph, node_id)?;
        Ok(())
    }

    /// List all memory node_ids currently indexed.
    pub fn list_memories(&self) -> Result<Vec<String>, CorpusError> {
        let mut stmt = self
            .db
            .conn()
            .prepare("SELECT id FROM nodes WHERE kind = 'memory' ORDER BY id")?;
        let rows = stmt
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    // --- Link tool ----------------------------------------------------------

    /// Add a typed edge from `source` to `target` and persist through all
    /// three layers (frontmatter, SQLite, graph). Idempotent — the same
    /// (source, target, relation) triple won't be added twice.
    pub fn link(
        &mut self,
        source_id: &str,
        target_id: &str,
        relation: Option<&str>,
    ) -> Result<(), CorpusError> {
        let mut mem = self.read_memory(source_id)?;
        let new_link = Link {
            to: target_id.to_owned(),
            relation: relation.map(str::to_owned),
        };
        if mem.frontmatter.links.contains(&new_link) {
            return Ok(());
        }
        mem.frontmatter.links.push(new_link);
        mem.frontmatter.updated = Some(Utc::now());
        self.write_memory(&mem)?;
        Ok(())
    }

    /// Remove a typed edge. If `relation` is `None`, removes any edge to
    /// `target` (any relation). If `Some(_)`, removes only the matching one.
    pub fn unlink(
        &mut self,
        source_id: &str,
        target_id: &str,
        relation: Option<&str>,
    ) -> Result<(), CorpusError> {
        let mut mem = self.read_memory(source_id)?;
        let before = mem.frontmatter.links.len();
        mem.frontmatter.links.retain(|l| {
            if l.to != target_id {
                return true;
            }
            match relation {
                None => false,
                Some(r) => l.relation.as_deref() != Some(r),
            }
        });
        if mem.frontmatter.links.len() == before {
            return Ok(());
        }
        mem.frontmatter.updated = Some(Utc::now());
        self.write_memory(&mem)?;
        Ok(())
    }

    // --- Inbox ops ----------------------------------------------------------

    /// Insert or update an inbox row. Replaces any existing row with the
    /// same path. `derived_memories` is synced via the join table.
    pub fn upsert_inbox(&mut self, entry: &InboxEntry) -> Result<(), CorpusError> {
        let conn = self.db.conn_mut();
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO inbox (path, source, fetched, position, status, last_read, notes_taken)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(path) DO UPDATE SET
                 source      = excluded.source,
                 fetched     = excluded.fetched,
                 position    = excluded.position,
                 status      = excluded.status,
                 last_read   = excluded.last_read,
                 notes_taken = excluded.notes_taken",
            params![
                entry.path,
                entry.source,
                entry.fetched.map(|t| t.to_rfc3339()),
                entry.position,
                entry.status.as_str(),
                entry.last_read.map(|t| t.to_rfc3339()),
                entry.notes_taken,
            ],
        )?;
        tx.execute(
            "DELETE FROM inbox_derived_memories WHERE inbox_path = ?1",
            [&entry.path],
        )?;
        for memory_id in &entry.derived_memories {
            tx.execute(
                "INSERT OR IGNORE INTO nodes (id, kind, path) VALUES (?1, 'memory', ?2)",
                params![memory_id, memory_id],
            )?;
            tx.execute(
                "INSERT OR IGNORE INTO inbox_derived_memories (inbox_path, memory_id) VALUES (?1, ?2)",
                params![entry.path, memory_id],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn read_inbox(&self, path: &str) -> Result<Option<InboxEntry>, CorpusError> {
        let conn = self.db.conn();
        let entry = conn
            .query_row(
                "SELECT path, source, fetched, position, status, last_read, notes_taken
                 FROM inbox WHERE path = ?1",
                [path],
                |row| {
                    Ok(InboxEntry {
                        path: row.get(0)?,
                        source: row.get(1)?,
                        fetched: parse_ts(row.get::<_, Option<String>>(2)?),
                        position: row.get::<_, i64>(3)? as u32,
                        status: ReadStatus::parse(&row.get::<_, String>(4)?)
                            .unwrap_or(ReadStatus::Active),
                        last_read: parse_ts(row.get::<_, Option<String>>(5)?),
                        notes_taken: row.get::<_, i64>(6)? as u32,
                        derived_memories: Vec::new(),
                    })
                },
            )
            .optional()?;
        let Some(mut entry) = entry else {
            return Ok(None);
        };
        let mut stmt = conn.prepare(
            "SELECT memory_id FROM inbox_derived_memories WHERE inbox_path = ?1",
        )?;
        let derived = stmt
            .query_map([path], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        entry.derived_memories = derived;
        Ok(Some(entry))
    }

    /// Active reads: rows whose status is `active`. The planner queries this
    /// at idle time to decide whether to continue an in-flight book read.
    pub fn active_reads(&self) -> Result<Vec<InboxEntry>, CorpusError> {
        self.list_inbox_by_status(ReadStatus::Active)
    }

    pub fn list_inbox_by_status(&self, status: ReadStatus) -> Result<Vec<InboxEntry>, CorpusError> {
        let conn = self.db.conn();
        let mut stmt = conn.prepare(
            "SELECT path FROM inbox WHERE status = ?1 ORDER BY last_read DESC NULLS LAST",
        )?;
        let paths: Vec<String> = stmt
            .query_map([status.as_str()], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        let mut out = Vec::with_capacity(paths.len());
        for p in paths {
            if let Some(entry) = self.read_inbox(&p)? {
                out.push(entry);
            }
        }
        Ok(out)
    }

    /// Record that a memory was derived from an inbox source. Bumps the
    /// `notes_taken` counter on the inbox row.
    pub fn mark_derived(&mut self, inbox_path: &str, memory_id: &str) -> Result<(), CorpusError> {
        let conn = self.db.conn_mut();
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT OR IGNORE INTO nodes (id, kind, path) VALUES (?1, 'memory', ?2)",
            params![memory_id, memory_id],
        )?;
        tx.execute(
            "INSERT OR IGNORE INTO inbox_derived_memories (inbox_path, memory_id) VALUES (?1, ?2)",
            params![inbox_path, memory_id],
        )?;
        tx.execute(
            "UPDATE inbox SET notes_taken = notes_taken + 1 WHERE path = ?1",
            [inbox_path],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn forget_inbox(&mut self, path: &str) -> Result<(), CorpusError> {
        let abs = self.layout.inbox_dir().join(path);
        if abs.exists() {
            std::fs::remove_file(&abs)?;
        }
        self.db
            .conn()
            .execute("DELETE FROM inbox WHERE path = ?1", [path])?;
        Ok(())
    }
}

fn parse_ts(s: Option<String>) -> Option<chrono::DateTime<chrono::Utc>> {
    s.and_then(|s| chrono::DateTime::parse_from_rfc3339(&s).ok())
        .map(|dt| dt.with_timezone(&chrono::Utc))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh() -> (tempfile::TempDir, Corpus) {
        let tmp = tempfile::tempdir().unwrap();
        let corpus = Corpus::open(tmp.path()).unwrap();
        (tmp, corpus)
    }

    fn fixture_mem(corpus: &Corpus, name: &str, links: Vec<(&str, Option<&str>)>) -> Memory {
        Memory {
            path: corpus.memory_path(name),
            frontmatter: Frontmatter {
                title: Some(name.to_string()),
                links: links
                    .into_iter()
                    .map(|(to, r)| Link {
                        to: to.into(),
                        relation: r.map(str::to_owned),
                    })
                    .collect(),
                ..Default::default()
            },
            body: format!("# {name}\n"),
        }
    }

    #[test]
    fn open_creates_dirs() {
        let (_tmp, corpus) = fresh();
        assert!(corpus.layout().memories_dir().is_dir());
        assert!(corpus.layout().db_path().exists());
    }

    #[test]
    fn write_and_read_memory() {
        let (_tmp, mut corpus) = fresh();
        let m = fixture_mem(&corpus, "a.md", vec![]);
        corpus.write_memory(&m).unwrap();
        let read = corpus.read_memory("a.md").unwrap();
        assert_eq!(read.frontmatter.title.as_deref(), Some("a.md"));
        assert_eq!(corpus.list_memories().unwrap(), vec!["a.md".to_string()]);
    }

    #[test]
    fn link_is_idempotent() {
        let (_tmp, mut corpus) = fresh();
        corpus.write_memory(&fixture_mem(&corpus, "a.md", vec![])).unwrap();
        corpus.link("a.md", "b.md", Some("extends")).unwrap();
        corpus.link("a.md", "b.md", Some("extends")).unwrap();
        let m = corpus.read_memory("a.md").unwrap();
        assert_eq!(m.frontmatter.links.len(), 1);
    }

    #[test]
    fn unlink_removes_edge() {
        let (_tmp, mut corpus) = fresh();
        corpus
            .write_memory(&fixture_mem(&corpus, "a.md", vec![("b.md", Some("extends"))]))
            .unwrap();
        corpus.unlink("a.md", "b.md", None).unwrap();
        let m = corpus.read_memory("a.md").unwrap();
        assert!(m.frontmatter.links.is_empty());
    }

    #[test]
    fn forget_memory_removes_file_and_index() {
        let (_tmp, mut corpus) = fresh();
        corpus.write_memory(&fixture_mem(&corpus, "a.md", vec![])).unwrap();
        corpus.forget_memory("a.md").unwrap();
        assert!(!corpus.memory_path("a.md").exists());
        assert!(corpus.list_memories().unwrap().is_empty());
    }

    #[test]
    fn upsert_and_read_inbox() {
        let (_tmp, mut corpus) = fresh();
        let entry = InboxEntry {
            path: "2403.12345.pdf".into(),
            source: Some("arxiv:2403.12345".into()),
            fetched: Some(Utc::now()),
            position: 5,
            status: ReadStatus::Active,
            last_read: Some(Utc::now()),
            notes_taken: 1,
            derived_memories: vec!["mem-a.md".into()],
        };
        corpus.upsert_inbox(&entry).unwrap();
        let read = corpus.read_inbox("2403.12345.pdf").unwrap().unwrap();
        assert_eq!(read.position, 5);
        assert_eq!(read.derived_memories, vec!["mem-a.md".to_string()]);
    }

    #[test]
    fn active_reads_filters_by_status() {
        let (_tmp, mut corpus) = fresh();
        for (path, status) in [
            ("a.pdf", ReadStatus::Active),
            ("b.pdf", ReadStatus::Done),
            ("c.pdf", ReadStatus::Active),
        ] {
            corpus
                .upsert_inbox(&InboxEntry {
                    path: path.into(),
                    status,
                    ..Default::default()
                })
                .unwrap();
        }
        let active = corpus.active_reads().unwrap();
        let mut paths: Vec<_> = active.iter().map(|e| e.path.clone()).collect();
        paths.sort();
        assert_eq!(paths, vec!["a.pdf".to_string(), "c.pdf".to_string()]);
    }

    #[test]
    fn mark_derived_increments_notes_taken() {
        let (_tmp, mut corpus) = fresh();
        corpus
            .upsert_inbox(&InboxEntry {
                path: "a.pdf".into(),
                ..Default::default()
            })
            .unwrap();
        corpus.mark_derived("a.pdf", "m1.md").unwrap();
        corpus.mark_derived("a.pdf", "m2.md").unwrap();
        let read = corpus.read_inbox("a.pdf").unwrap().unwrap();
        assert_eq!(read.notes_taken, 2);
        assert_eq!(read.derived_memories.len(), 2);
    }

    #[test]
    fn graph_reloads_from_disk() {
        let tmp = tempfile::tempdir().unwrap();
        {
            let mut corpus = Corpus::open(tmp.path()).unwrap();
            corpus
                .write_memory(&fixture_mem(&corpus, "a.md", vec![("b.md", Some("extends"))]))
                .unwrap();
            corpus.write_memory(&fixture_mem(&corpus, "b.md", vec![])).unwrap();
        }
        let corpus = Corpus::open(tmp.path()).unwrap();
        assert_eq!(corpus.graph().edge_count(), 1);
    }
}
