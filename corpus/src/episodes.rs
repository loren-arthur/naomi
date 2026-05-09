//! Episodes — RL training tuples (state, action, outcome).
//!
//! Two-layer storage like everything else:
//! - **Disk canonical:** `episodes/YYYY-MM-DD.jsonl`, append-only. Never let
//!   SQLite be the sole holder; episodes are training data and can't be
//!   regenerated from anywhere else.
//! - **SQLite index:** `episodes(id, session_id, file_path, line_offset)`
//!   for fast lookup by session. The jsonl is the truth; SQLite is just a
//!   pointer.
//!
//! v1 writes one line per episode. Outcome backfill (consolidation observing
//! how a decision turned out sessions later) is a future addition — when it
//! comes, the convention will be to append a second line with the same `id`
//! and a `kind: "outcome"` discriminator, and the reader will merge.

use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};

use chrono::{DateTime, Utc};
use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::corpus::{Corpus, CorpusError};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Episode {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub created_at: DateTime<Utc>,
    pub state: serde_json::Value,
    pub action: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<serde_json::Value>,
}

impl Episode {
    /// Convenience for callers that don't want to mint their own UUID/ts.
    pub fn new(
        session_id: Option<String>,
        state: serde_json::Value,
        action: serde_json::Value,
    ) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            session_id,
            created_at: Utc::now(),
            state,
            action,
            outcome: None,
        }
    }
}

impl Corpus {
    /// Append an episode to today's jsonl and index it in SQLite. Atomic in
    /// the sense that if the SQLite insert fails, the jsonl line is already
    /// on disk — that's fine, it's the canonical record. SQLite gets
    /// reconstructed from jsonl if needed.
    pub fn append_episode(&mut self, episode: &Episode) -> Result<(), CorpusError> {
        let date = episode.created_at.format("%Y-%m-%d").to_string();
        let path = self.layout().episodes_dir().join(format!("{date}.jsonl"));
        std::fs::create_dir_all(path.parent().unwrap())?;

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
        let offset = file.seek(SeekFrom::End(0))?;
        let line = serde_json::to_string(episode).map_err(std::io::Error::other)?;
        writeln!(file, "{line}")?;
        file.sync_data()?;

        self.db().conn().execute(
            "INSERT INTO episodes (id, session_id, file_path, line_offset, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                episode.id,
                episode.session_id,
                path.to_string_lossy(),
                offset as i64,
                episode.created_at.to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    /// Look up an episode by id. Reads the SQLite pointer, then seeks into
    /// the jsonl and parses one line. Returns `None` if the id isn't indexed.
    pub fn read_episode(&self, id: &str) -> Result<Option<Episode>, CorpusError> {
        let row: Option<(String, i64)> = self
            .db()
            .conn()
            .query_row(
                "SELECT file_path, line_offset FROM episodes WHERE id = ?1",
                [id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((file_path, offset)) = row else {
            return Ok(None);
        };
        let mut file = std::fs::File::open(&file_path)?;
        file.seek(SeekFrom::Start(offset as u64))?;
        let mut reader = std::io::BufReader::new(file);
        let mut line = String::new();
        std::io::BufRead::read_line(&mut reader, &mut line)?;
        let episode: Episode = serde_json::from_str(line.trim_end())
            .map_err(std::io::Error::other)?;
        Ok(Some(episode))
    }

    /// List all episode ids for a session, oldest first.
    pub fn episodes_for_session(&self, session_id: &str) -> Result<Vec<String>, CorpusError> {
        let mut stmt = self.db().conn().prepare(
            "SELECT id FROM episodes WHERE session_id = ?1 ORDER BY created_at ASC",
        )?;
        let ids = stmt
            .query_map([session_id], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fresh() -> (tempfile::TempDir, Corpus) {
        let tmp = tempfile::tempdir().unwrap();
        let corpus = Corpus::open(tmp.path()).unwrap();
        (tmp, corpus)
    }

    #[test]
    fn append_and_read_round_trips() {
        let (_tmp, mut corpus) = fresh();
        let ep = Episode::new(
            Some("session-1".into()),
            json!({"observation": "hello"}),
            json!({"tool": "Write", "path": "memories/a.md"}),
        );
        let id = ep.id.clone();
        corpus.append_episode(&ep).unwrap();
        let read = corpus.read_episode(&id).unwrap().unwrap();
        assert_eq!(read.id, id);
        assert_eq!(read.session_id.as_deref(), Some("session-1"));
        assert_eq!(read.action["tool"], "Write");
    }

    #[test]
    fn many_episodes_keep_distinct_offsets() {
        let (_tmp, mut corpus) = fresh();
        let mut ids = Vec::new();
        for i in 0..5 {
            let ep = Episode::new(
                Some("s".into()),
                json!({"i": i}),
                json!({"tool": "noop"}),
            );
            ids.push(ep.id.clone());
            corpus.append_episode(&ep).unwrap();
        }
        for (i, id) in ids.iter().enumerate() {
            let read = corpus.read_episode(id).unwrap().unwrap();
            assert_eq!(read.state["i"], i as i64);
        }
    }

    #[test]
    fn episodes_for_session_filters_and_orders() {
        let (_tmp, mut corpus) = fresh();
        let mut s1 = Vec::new();
        for _ in 0..3 {
            let ep = Episode::new(Some("s1".into()), json!({}), json!({}));
            s1.push(ep.id.clone());
            corpus.append_episode(&ep).unwrap();
            // Small sleep so created_at differs; we order by created_at ASC.
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        for _ in 0..2 {
            let ep = Episode::new(Some("s2".into()), json!({}), json!({}));
            corpus.append_episode(&ep).unwrap();
        }
        let got = corpus.episodes_for_session("s1").unwrap();
        assert_eq!(got, s1);
    }

    #[test]
    fn read_unknown_episode_returns_none() {
        let (_tmp, corpus) = fresh();
        assert!(corpus.read_episode("does-not-exist").unwrap().is_none());
    }
}
