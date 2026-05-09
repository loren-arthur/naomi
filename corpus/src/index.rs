//! File → SQLite + in-memory graph sync.
//!
//! Disk is canonical; this module keeps the SQLite index and the
//! `LinkGraph` aligned with what's on disk. Embeddings are stubbed for now
//! (column exists; population is downstream of the embedder integration).

use std::path::Path;

use rusqlite::{Transaction, params};

use crate::db::{Db, DbError};
use crate::graph::LinkGraph;
use crate::memory::Memory;

#[derive(Debug, thiserror::Error)]
pub enum IndexError {
    #[error("db: {0}")]
    Db(#[from] DbError),
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
}

/// Upsert a memory's row + replace its outgoing links. Atomic via a single
/// transaction — partial indexes can never be observed.
pub fn index_memory(
    db: &mut Db,
    graph: &mut LinkGraph,
    mem: &Memory,
    memories_dir: &Path,
) -> Result<(), IndexError> {
    let id = mem.node_id(memories_dir);
    let path_str = mem.path.to_string_lossy().to_string();
    let title = mem.frontmatter.title.clone();

    let conn = db.conn_mut();
    let tx = conn.transaction()?;

    upsert_node(&tx, &id, "memory", &path_str, title.as_deref())?;
    replace_links(&tx, &id, &mem.frontmatter.links)?;

    tx.commit()?;

    let edges: Vec<(String, Option<String>)> = mem
        .frontmatter
        .links
        .iter()
        .map(|l| (l.to.clone(), l.relation.clone()))
        .collect();
    graph.replace_outgoing(&id, &edges);

    Ok(())
}

/// Drop a memory's node + cascade its links + remove from the in-memory graph.
pub fn forget_memory(db: &mut Db, graph: &mut LinkGraph, id: &str) -> Result<(), IndexError> {
    db.conn().execute("DELETE FROM nodes WHERE id = ?1", [id])?;
    graph.remove_node(id);
    Ok(())
}

fn upsert_node(
    tx: &Transaction<'_>,
    id: &str,
    kind: &str,
    path: &str,
    title: Option<&str>,
) -> Result<(), rusqlite::Error> {
    tx.execute(
        "INSERT INTO nodes (id, kind, path, title) VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT(id) DO UPDATE SET path = excluded.path, title = excluded.title",
        params![id, kind, path, title],
    )?;
    Ok(())
}

fn replace_links(
    tx: &Transaction<'_>,
    source_id: &str,
    links: &[crate::memory::Link],
) -> Result<(), rusqlite::Error> {
    tx.execute("DELETE FROM links WHERE source_id = ?1", [source_id])?;
    if links.is_empty() {
        return Ok(());
    }
    let mut stmt = tx.prepare(
        "INSERT OR IGNORE INTO links (source_id, target_id, relation) VALUES (?1, ?2, ?3)",
    )?;
    for link in links {
        // Materialize the target node if it doesn't exist yet — its kind is
        // 'memory' and its path is best-effort (we don't know the real
        // path until that file is itself indexed). The path will be
        // overwritten when the target is indexed for real.
        tx.execute(
            "INSERT OR IGNORE INTO nodes (id, kind, path) VALUES (?1, 'memory', ?2)",
            params![link.to, link.to],
        )?;
        stmt.execute(params![source_id, link.to, link.relation])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Frontmatter, Link, Memory};
    use std::path::PathBuf;

    fn fixture_mem(memories_dir: &Path, name: &str, links: Vec<(&str, Option<&str>)>) -> Memory {
        Memory {
            path: memories_dir.join(name),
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
            body: String::new(),
        }
    }

    #[test]
    fn index_memory_inserts_node_and_links() {
        let mut db = Db::open_in_memory().unwrap();
        let mut g = LinkGraph::new();
        let memdir = PathBuf::from("/data/memories");
        let m = fixture_mem(&memdir, "a.md", vec![("b.md", Some("extends"))]);
        index_memory(&mut db, &mut g, &m, &memdir).unwrap();

        let count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM nodes", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 2); // a.md + materialized b.md
        let lcount: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM links", [], |r| r.get(0))
            .unwrap();
        assert_eq!(lcount, 1);
        assert_eq!(g.edge_count(), 1);
    }

    #[test]
    fn re_index_replaces_old_links() {
        let mut db = Db::open_in_memory().unwrap();
        let mut g = LinkGraph::new();
        let memdir = PathBuf::from("/data/memories");
        let m1 = fixture_mem(&memdir, "a.md", vec![("b.md", None), ("c.md", None)]);
        index_memory(&mut db, &mut g, &m1, &memdir).unwrap();
        let m2 = fixture_mem(&memdir, "a.md", vec![("d.md", Some("supersedes"))]);
        index_memory(&mut db, &mut g, &m2, &memdir).unwrap();

        let lcount: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM links WHERE source_id = 'a.md'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(lcount, 1);
        assert_eq!(g.edge_count(), 1);
    }

    #[test]
    fn forget_memory_cascades_links() {
        let mut db = Db::open_in_memory().unwrap();
        let mut g = LinkGraph::new();
        let memdir = PathBuf::from("/data/memories");
        let m = fixture_mem(&memdir, "a.md", vec![("b.md", None)]);
        index_memory(&mut db, &mut g, &m, &memdir).unwrap();
        forget_memory(&mut db, &mut g, "a.md").unwrap();
        let lcount: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM links", [], |r| r.get(0))
            .unwrap();
        assert_eq!(lcount, 0);
    }
}
