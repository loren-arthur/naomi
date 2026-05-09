//! In-memory link graph over memories.
//!
//! `petgraph::DiGraph` keyed on memory `node_id` (relative path under
//! `memories/`). Loaded from the SQLite `links` table at startup; updated
//! incrementally on `link` calls and on memory writes.
//!
//! PageRank and neighborhood queries run against this graph. The graph is
//! always rebuildable from SQLite (which is itself rebuildable from
//! frontmatter), so we never persist it directly.

use std::collections::HashMap;

use petgraph::Direction;
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::visit::EdgeRef;

use crate::db::{Db, DbError};

/// Edge label = the typed relation string (or empty for an untyped link).
pub type Relation = String;

pub struct LinkGraph {
    graph: DiGraph<String, Relation>,
    by_id: HashMap<String, NodeIndex>,
}

impl LinkGraph {
    pub fn new() -> Self {
        Self {
            graph: DiGraph::new(),
            by_id: HashMap::new(),
        }
    }

    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    pub fn edge_count(&self) -> usize {
        self.graph.edge_count()
    }

    /// Return the NodeIndex for `id`, inserting a fresh node if needed.
    fn ensure_node(&mut self, id: &str) -> NodeIndex {
        if let Some(&ix) = self.by_id.get(id) {
            return ix;
        }
        let ix = self.graph.add_node(id.to_owned());
        self.by_id.insert(id.to_owned(), ix);
        ix
    }

    /// Add a typed edge. Multiple edges between the same pair (with different
    /// relations) are kept distinct.
    pub fn add_link(&mut self, source: &str, target: &str, relation: Option<&str>) {
        let s = self.ensure_node(source);
        let t = self.ensure_node(target);
        self.graph
            .add_edge(s, t, relation.unwrap_or("").to_owned());
    }

    /// Replace all outgoing edges from `source` with the given set. Used when
    /// a memory file is re-indexed after an edit — the old edges are gone,
    /// the new edges are whatever's in the new frontmatter.
    pub fn replace_outgoing(&mut self, source: &str, edges: &[(String, Option<String>)]) {
        let s = self.ensure_node(source);
        let to_remove: Vec<_> = self
            .graph
            .edges_directed(s, Direction::Outgoing)
            .map(|e| e.id())
            .collect();
        for e in to_remove {
            self.graph.remove_edge(e);
        }
        for (target, relation) in edges {
            let t = self.ensure_node(target);
            self.graph
                .add_edge(s, t, relation.clone().unwrap_or_default());
        }
    }

    /// Drop a node and all of its incident edges. Used when a memory file
    /// is deleted.
    pub fn remove_node(&mut self, id: &str) {
        if let Some(ix) = self.by_id.remove(id) {
            self.graph.remove_node(ix);
        }
    }

    /// Personalized PageRank over the graph. `seeds` is the restart
    /// distribution — nodes the query landed on via similarity search.
    /// Returns `(node_id, score)` pairs sorted descending.
    ///
    /// Implementation: power iteration with damping `alpha` (default 0.85
    /// is a good baseline). Restart probability concentrated on `seeds`.
    pub fn personalized_pagerank(&self, seeds: &[&str], alpha: f64, iters: u32) -> Vec<(String, f64)> {
        let n = self.graph.node_count();
        if n == 0 {
            return Vec::new();
        }
        let mut restart = vec![0.0_f64; n];
        let seed_ixs: Vec<NodeIndex> = seeds
            .iter()
            .filter_map(|id| self.by_id.get(*id).copied())
            .collect();
        if seed_ixs.is_empty() {
            // Fall back to uniform restart.
            for r in &mut restart {
                *r = 1.0 / n as f64;
            }
        } else {
            let w = 1.0 / seed_ixs.len() as f64;
            for &ix in &seed_ixs {
                restart[ix.index()] = w;
            }
        }

        let mut rank = restart.clone();
        let mut next = vec![0.0_f64; n];
        let out_degrees: Vec<usize> = (0..n)
            .map(|i| {
                self.graph
                    .neighbors_directed(NodeIndex::new(i), Direction::Outgoing)
                    .count()
            })
            .collect();

        for _ in 0..iters {
            for v in next.iter_mut() {
                *v = 0.0;
            }
            for i in 0..n {
                let r = rank[i];
                let d = out_degrees[i];
                if d == 0 {
                    // Dangling node: distribute its mass via the restart vector.
                    for j in 0..n {
                        next[j] += r * restart[j];
                    }
                } else {
                    let share = r / d as f64;
                    for nb in self
                        .graph
                        .neighbors_directed(NodeIndex::new(i), Direction::Outgoing)
                    {
                        next[nb.index()] += share;
                    }
                }
            }
            for i in 0..n {
                rank[i] = alpha * next[i] + (1.0 - alpha) * restart[i];
            }
        }

        let mut out: Vec<(String, f64)> = (0..n)
            .map(|i| (self.graph[NodeIndex::new(i)].clone(), rank[i]))
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    /// Load the full link graph from SQLite. Called at startup.
    pub fn load_from_db(db: &Db) -> Result<Self, DbError> {
        let mut g = Self::new();
        let mut stmt = db
            .conn()
            .prepare("SELECT id FROM nodes WHERE kind = 'memory'")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            g.ensure_node(&id);
        }
        let mut stmt = db
            .conn()
            .prepare("SELECT source_id, target_id, relation FROM links")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let s: String = row.get(0)?;
            let t: String = row.get(1)?;
            let r: Option<String> = row.get(2)?;
            g.add_link(&s, &t, r.as_deref());
        }
        Ok(g)
    }
}

impl Default for LinkGraph {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_and_count() {
        let mut g = LinkGraph::new();
        g.add_link("a.md", "b.md", Some("extends"));
        g.add_link("a.md", "c.md", None);
        assert_eq!(g.node_count(), 3);
        assert_eq!(g.edge_count(), 2);
    }

    #[test]
    fn replace_outgoing_removes_old_edges() {
        let mut g = LinkGraph::new();
        g.add_link("a.md", "b.md", Some("extends"));
        g.add_link("a.md", "c.md", None);
        g.replace_outgoing("a.md", &[("d.md".into(), Some("contradicts".into()))]);
        assert_eq!(g.edge_count(), 1);
    }

    #[test]
    fn pagerank_seeds_dominate() {
        let mut g = LinkGraph::new();
        g.add_link("a.md", "b.md", None);
        g.add_link("b.md", "c.md", None);
        g.add_link("c.md", "a.md", None);
        let ranks = g.personalized_pagerank(&["a.md"], 0.85, 50);
        // The seed should be the top-ranked node under personalized PR.
        assert_eq!(ranks[0].0, "a.md");
    }
}
