//! Naomi's append-only event log.
//!
//! The trace is the substrate that wake components produce into and that
//! sleep-time training jobs consume. See `docs/wake/trace.md` for the design.
//!
//! This crate defines:
//! - The [`Event`] envelope and [`Payload`] enum for every event type.
//! - Supporting structures ([`Plan`], [`Observation`], [`AmygdalaSignal`], ...).
//! - A [`TraceWriter`] that appends JSONL with cycle-boundary fsync.

pub mod event;
pub mod plan;
pub mod writer;

pub use event::*;
pub use plan::*;
pub use writer::{TraceWriter, WriteError};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Bumped on every breaking change to the event schema. Readers that
/// understand version `N` must skip events whose `schema_version` falls
/// outside their declared range.
pub const SCHEMA_VERSION: u32 = 1;

macro_rules! id_newtype {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(
            Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub Uuid);

        impl $name {
            pub fn new() -> Self {
                Self(Uuid::new_v4())
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.0.fmt(f)
            }
        }
    };
}

id_newtype!(EventId, "Identifies a single event in the trace.");
id_newtype!(CycleId, "Identifies one wake cycle.");
id_newtype!(
    ThreadId,
    "Identifies a conversation or task spanning multiple cycles."
);
id_newtype!(PlanId, "Identifies a plan committed to working memory.");
id_newtype!(EpisodeId, "Identifies a hippocampus episode.");
id_newtype!(
    JobId,
    "Identifies a managed async tool job tracked in the executor's process registry."
);

/// Sensitivity tag set at sensor time and propagated through derivative events
/// via `parent_id`. See `docs/wake/trace.md` § Privacy.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Sensitivity {
    Public,
    Personal,
    Secret,
}
