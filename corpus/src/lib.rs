//! Knowledge-engine storage layer.
//!
//! Two layers, each rebuildable from the canonical one below:
//! - **Disk** (canonical, user-readable): `memories/*.md` (frontmatter + body),
//!   `inbox/*` (raw fetched content), `episodes/YYYY-MM-DD.jsonl` (append-only),
//!   `personality.txt`. The user reads, greps, and edits these directly.
//! - **SQLite** (`state/index.db`, derived) — embeddings, link mirror (built
//!   from memory frontmatter), node metadata, episode index, **inbox metadata**
//!   (read progress, source URL, derived memories — machine state nobody hand-
//!   edits). Disposable; rebuildable from disk except for read progress and
//!   source URLs, which are acceptable losses on corruption.
//!
//! Plus an in-memory `petgraph::DiGraph` loaded from the SQLite `links`
//! table at startup, used for PageRank and neighborhood expansion during
//! retrieval.

pub mod corpus;
pub mod db;
pub mod episodes;
pub mod graph;
pub mod inbox;
pub mod index;
pub mod layout;
pub mod memory;
pub mod retrieval;

pub use corpus::{Corpus, CorpusError};
pub use db::{Db, DbError};
pub use episodes::Episode;
pub use graph::LinkGraph;
pub use inbox::{InboxEntry, ReadStatus};
pub use layout::CorpusLayout;
pub use memory::{Frontmatter, Link, Memory, MemoryError};
pub use retrieval::{NodeKind, RetrievalOpts, ScoredNode};
