//! SQLite index over the disk-canonical corpus.
//!
//! Schema is purely an *index* — every row is rebuildable from disk. WAL mode
//! for crash safety + concurrent reads. Single file at `state/index.db`.

use std::path::Path;

use rusqlite::{Connection, OpenFlags};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DbError {
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

/// Schema bumped on every breaking change. Mismatched DBs are torched and
/// re-indexed from the canonical disk layer rather than migrated.
pub const SCHEMA_VERSION: u32 = 1;

/// Owned wrapper around the SQLite connection.
pub struct Db {
    conn: Connection,
}

impl Db {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, DbError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        // WAL gives us crash safety + concurrent readers.
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        let mut db = Self { conn };
        db.migrate()?;
        Ok(db)
    }

    /// Open an in-memory DB. Tests only.
    pub fn open_in_memory() -> Result<Self, DbError> {
        let conn = Connection::open_in_memory()?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        let mut db = Self { conn };
        db.migrate()?;
        Ok(db)
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    pub fn conn_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }

    fn migrate(&mut self) -> Result<(), DbError> {
        self.conn.execute_batch(SCHEMA_SQL)?;
        // Record the schema version so future versions can detect mismatch
        // and torch+rebuild rather than try to migrate.
        self.conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?1)",
            [SCHEMA_VERSION.to_string()],
        )?;
        Ok(())
    }

    pub fn schema_version(&self) -> Result<Option<u32>, DbError> {
        let v: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'schema_version'",
                [],
                |r| r.get(0),
            )
            .ok();
        Ok(v.and_then(|s| s.parse().ok()))
    }
}

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- One row per indexable thing: a memory, a trace chunk, an inbox chunk.
-- node_id is the canonical disk identifier (relative path for files;
-- "<jsonl_file>:<event_id>" for trace events).
CREATE TABLE IF NOT EXISTS nodes (
    id            TEXT PRIMARY KEY,
    kind          TEXT NOT NULL CHECK (kind IN ('memory','trace','inbox')),
    path          TEXT NOT NULL,
    title         TEXT,
    salience      REAL NOT NULL DEFAULT 0.0,
    last_accessed TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_nodes_kind ON nodes(kind);
CREATE INDEX IF NOT EXISTS idx_nodes_path ON nodes(path);

-- Mirror of the typed-link graph that lives in memory frontmatter.
-- Source of truth is the .md file; this table is rebuildable from a
-- corpus scan and is here for fast traversal queries.
CREATE TABLE IF NOT EXISTS links (
    source_id  TEXT NOT NULL,
    target_id  TEXT NOT NULL,
    relation   TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (source_id, target_id, relation),
    FOREIGN KEY (source_id) REFERENCES nodes(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_links_target ON links(target_id);

-- Vector embeddings for similarity search. Stored as raw little-endian f32
-- bytes plus a dim column; no sqlite-vss dependency yet.
CREATE TABLE IF NOT EXISTS embeddings (
    node_id TEXT PRIMARY KEY,
    dim     INTEGER NOT NULL,
    vector  BLOB NOT NULL,
    FOREIGN KEY (node_id) REFERENCES nodes(id) ON DELETE CASCADE
);

-- Index over the canonical episodes/YYYY-MM-DD.jsonl files. The jsonl is
-- the durable record; this table exists for fast per-session lookup.
CREATE TABLE IF NOT EXISTS episodes (
    id          TEXT PRIMARY KEY,
    session_id  TEXT,
    file_path   TEXT NOT NULL,
    line_offset INTEGER NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes(session_id);

-- Inbox metadata. Canonical home for read progress, source URL, derived
-- memories — none of this lives on disk next to the content. The raw
-- inbox file is the only on-disk artifact.
CREATE TABLE IF NOT EXISTS inbox (
    path        TEXT PRIMARY KEY,
    source      TEXT,
    fetched     TEXT,
    position    INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL DEFAULT 'active',
    last_read   TEXT,
    notes_taken INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_inbox_status ON inbox(status);

-- Many-to-many: which memories derive from which inbox source.
CREATE TABLE IF NOT EXISTS inbox_derived_memories (
    inbox_path  TEXT NOT NULL,
    memory_id   TEXT NOT NULL,
    PRIMARY KEY (inbox_path, memory_id),
    FOREIGN KEY (inbox_path) REFERENCES inbox(path) ON DELETE CASCADE,
    FOREIGN KEY (memory_id)  REFERENCES nodes(id)   ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_inbox_derived_memory ON inbox_derived_memories(memory_id);
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_in_memory_runs_migrations() {
        let db = Db::open_in_memory().unwrap();
        let v = db.schema_version().unwrap();
        assert_eq!(v, Some(SCHEMA_VERSION));
    }

    #[test]
    fn open_on_disk_creates_file() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("nested/index.db");
        let _ = Db::open(&path).unwrap();
        assert!(path.exists());
    }

    #[test]
    fn nodes_and_links_round_trip() {
        let db = Db::open_in_memory().unwrap();
        let conn = db.conn();
        conn.execute(
            "INSERT INTO nodes (id, kind, path) VALUES ('a.md','memory','memories/a.md')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO nodes (id, kind, path) VALUES ('b.md','memory','memories/b.md')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO links (source_id, target_id, relation) VALUES ('a.md','b.md','extends')",
            [],
        )
        .unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM links", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1);
    }
}
