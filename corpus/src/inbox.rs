//! Inbox metadata.
//!
//! Lives in SQLite, not on disk — inbox metadata is machine state (read
//! progress, source URL, derived memories) that no one edits by hand.
//! The raw inbox content (PDF, fetched HTML-as-md, etc.) is the file on
//! disk; everything *about* it is a row in the `inbox` table.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ReadStatus {
    Active,
    Paused,
    Done,
    Abandoned,
}

impl ReadStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Paused => "paused",
            Self::Done => "done",
            Self::Abandoned => "abandoned",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "active" => Some(Self::Active),
            "paused" => Some(Self::Paused),
            "done" => Some(Self::Done),
            "abandoned" => Some(Self::Abandoned),
            _ => None,
        }
    }
}

impl Default for ReadStatus {
    fn default() -> Self {
        Self::Active
    }
}

/// One row in the `inbox` table.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct InboxEntry {
    /// Path of the content file relative to the inbox dir (e.g. `2403.12345.pdf`).
    pub path: String,
    pub source: Option<String>,
    pub fetched: Option<DateTime<Utc>>,
    pub position: u32,
    pub status: ReadStatus,
    pub last_read: Option<DateTime<Utc>>,
    pub notes_taken: u32,
    /// Memory node_ids derived from this inbox source.
    pub derived_memories: Vec<String>,
}
