//! Append-only JSONL writer for the trace.
//!
//! The wake loop produces events on its own task; a background task owned by
//! the writer serializes and appends them to a date-rotated JSONL file. The
//! channel between them is bounded — on saturation, callers block instead of
//! dropping events. `fsync` happens at cycle boundaries via [`TraceWriter::fsync`].

use std::io;
use std::path::{Path, PathBuf};

use chrono::{DateTime, NaiveDate, Utc};
use thiserror::Error;
use tokio::fs::{self, File, OpenOptions};
use tokio::io::{AsyncWriteExt, BufWriter};
use tokio::sync::{broadcast, mpsc, oneshot};
use tokio::task::JoinHandle;

use crate::event::Event;

#[derive(Debug, Error)]
pub enum WriteError {
    #[error("trace writer is shut down")]
    Closed,
    #[error("io error: {0}")]
    Io(#[from] io::Error),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

enum Cmd {
    Write(Event),
    Fsync(oneshot::Sender<Result<(), WriteError>>),
    Shutdown(oneshot::Sender<Result<(), WriteError>>),
}

pub struct TraceWriter {
    tx: mpsc::Sender<Cmd>,
    task: Option<JoinHandle<()>>,
    /// Optional fan-out for in-process subscribers (e.g. the IPC server).
    /// Cloned on `subscribe()`; senders survive subscriber drops.
    tee: Option<broadcast::Sender<Event>>,
}

impl TraceWriter {
    /// Open a writer rooted at `dir`. JSONL files land in `dir/events/`.
    /// `capacity` is the bound on the in-flight queue; the wake loop blocks
    /// when full rather than dropping events.
    pub async fn open(dir: impl Into<PathBuf>, capacity: usize) -> Result<Self, WriteError> {
        Self::open_with_tee(dir, capacity, None).await
    }

    /// Open the writer with an optional broadcast fan-out. Every event
    /// successfully written to disk is also broadcast to subscribers.
    /// Subscribers are best-effort: the trace's durability does not
    /// depend on whether anyone is listening.
    pub async fn open_with_tee(
        dir: impl Into<PathBuf>,
        capacity: usize,
        tee: Option<broadcast::Sender<Event>>,
    ) -> Result<Self, WriteError> {
        let dir = dir.into();
        let events_dir = dir.join("events");
        fs::create_dir_all(&events_dir).await?;

        let (tx, rx) = mpsc::channel(capacity);
        let task = tokio::spawn(run(events_dir, rx, tee.clone()));
        Ok(Self {
            tx,
            task: Some(task),
            tee,
        })
    }

    /// Get a fresh subscriber to the broadcast fan-out, if one was
    /// configured at open time. Each subscriber sees only events
    /// written *after* it subscribes.
    pub fn subscribe(&self) -> Option<broadcast::Receiver<Event>> {
        self.tee.as_ref().map(|s| s.subscribe())
    }

    /// Append an event. Awaits if the queue is full (back-pressure, not drop).
    pub async fn write(&self, event: Event) -> Result<(), WriteError> {
        self.tx
            .send(Cmd::Write(event))
            .await
            .map_err(|_| WriteError::Closed)
    }

    /// Flush buffered writes and `fsync` the active file. Call at `CycleEnd`.
    pub async fn fsync(&self) -> Result<(), WriteError> {
        let (ack_tx, ack_rx) = oneshot::channel();
        self.tx
            .send(Cmd::Fsync(ack_tx))
            .await
            .map_err(|_| WriteError::Closed)?;
        ack_rx.await.map_err(|_| WriteError::Closed)?
    }

    /// Drain the queue, fsync, and stop the background task.
    pub async fn shutdown(mut self) -> Result<(), WriteError> {
        let (ack_tx, ack_rx) = oneshot::channel();
        self.tx
            .send(Cmd::Shutdown(ack_tx))
            .await
            .map_err(|_| WriteError::Closed)?;
        let result = ack_rx.await.map_err(|_| WriteError::Closed)?;
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
        result
    }
}

struct ActiveFile {
    date: NaiveDate,
    writer: BufWriter<File>,
}

async fn open_for_date(events_dir: &Path, date: NaiveDate) -> io::Result<ActiveFile> {
    let path = events_dir.join(format!("{date}.jsonl"));
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .await?;
    Ok(ActiveFile {
        date,
        writer: BufWriter::new(file),
    })
}

async fn ensure_for(
    active: &mut Option<ActiveFile>,
    events_dir: &Path,
    when: DateTime<Utc>,
) -> io::Result<()> {
    let date = when.date_naive();
    let need_open = match active {
        Some(a) if a.date == date => false,
        _ => true,
    };
    if need_open {
        if let Some(prev) = active.take() {
            // Flush the prior day before rotating; durability of those bytes
            // will land at the next fsync (or on shutdown).
            let mut prev = prev;
            let _ = prev.writer.flush().await;
        }
        *active = Some(open_for_date(events_dir, date).await?);
    }
    Ok(())
}

async fn fsync_active(active: &mut Option<ActiveFile>) -> Result<(), WriteError> {
    if let Some(a) = active.as_mut() {
        a.writer.flush().await?;
        a.writer.get_ref().sync_all().await?;
    }
    Ok(())
}

async fn handle_write(
    active: &mut Option<ActiveFile>,
    events_dir: &Path,
    event: Event,
) -> Result<(), WriteError> {
    ensure_for(active, events_dir, event.timestamp_wall).await?;
    let line = serde_json::to_string(&event)?;
    let a = active.as_mut().expect("ensure_for populates active");
    a.writer.write_all(line.as_bytes()).await?;
    a.writer.write_all(b"\n").await?;
    Ok(())
}

async fn run(
    events_dir: PathBuf,
    mut rx: mpsc::Receiver<Cmd>,
    tee: Option<broadcast::Sender<Event>>,
) {
    let mut active: Option<ActiveFile> = None;
    while let Some(cmd) = rx.recv().await {
        match cmd {
            Cmd::Write(event) => match handle_write(&mut active, &events_dir, event.clone()).await {
                Ok(()) => {
                    if let Some(tee) = &tee {
                        // `send` returns Err only if there are no
                        // subscribers; that's normal at startup and
                        // not a failure.
                        let _ = tee.send(event);
                    }
                }
                Err(err) => {
                    eprintln!("naomi-trace: write failed: {err}");
                }
            },
            Cmd::Fsync(ack) => {
                let _ = ack.send(fsync_active(&mut active).await);
            }
            Cmd::Shutdown(ack) => {
                let result = fsync_active(&mut active).await;
                let _ = ack.send(result);
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Action, AmygdalaReadout, AmygdalaReadoutKind, AmygdalaSignal, CycleEnd, CycleId, Event,
        Observation, Payload, Plan, PlanCommit, PlanId, Sensitivity, Step, TerminalStatus,
        event::Clock,
    };
    use serde_json::json;
    use tempfile::tempdir;

    fn obs(clock: &Clock, cycle: CycleId) -> Event {
        Event::new(
            clock,
            cycle,
            None,
            None,
            Payload::Observation(Observation {
                channel: "chat".into(),
                raw: json!({"text": "hello"}),
                structured: None,
                source: Some("user".into()),
                sensitivity: Sensitivity::Personal,
            }),
        )
    }

    fn plan_commit(clock: &Clock, cycle: CycleId, parent: crate::EventId) -> Event {
        Event::new(
            clock,
            cycle,
            Some(parent),
            None,
            Payload::PlanCommit(PlanCommit {
                plan: Plan {
                    plan_id: PlanId::new(),
                    steps: vec![Step {
                        action: Action {
                            tool_name: "message".into(),
                            args: json!({"text": "hi"}),
                        },
                        reason: "respond to greeting".into(),
                    }],
                    parent: None,
                },
                source_proposal_id: parent,
            }),
        )
    }

    fn cycle_end(clock: &Clock, cycle: CycleId) -> Event {
        Event::new(
            clock,
            cycle,
            None,
            None,
            Payload::CycleEnd(CycleEnd {
                terminal_status: TerminalStatus::Ok,
            }),
        )
    }

    #[tokio::test]
    async fn writes_and_fsyncs_jsonl_roundtrip() {
        let dir = tempdir().unwrap();
        let writer = TraceWriter::open(dir.path(), 64).await.unwrap();
        let clock = Clock::new();
        let cycle = CycleId::new();

        let observation = obs(&clock, cycle);
        let proposal = plan_commit(&clock, cycle, observation.event_id);
        let end = cycle_end(&clock, cycle);

        writer.write(observation.clone()).await.unwrap();
        writer.write(proposal.clone()).await.unwrap();
        writer.write(end.clone()).await.unwrap();
        writer.fsync().await.unwrap();

        let day = observation.timestamp_wall.date_naive();
        let path = dir.path().join("events").join(format!("{day}.jsonl"));
        let body = tokio::fs::read_to_string(&path).await.unwrap();

        let lines: Vec<&str> = body.lines().collect();
        assert_eq!(lines.len(), 3);

        let parsed: Vec<Event> = lines
            .iter()
            .map(|l| serde_json::from_str::<Event>(l).expect("parse"))
            .collect();
        assert_eq!(parsed[0].event_id, observation.event_id);
        assert!(matches!(parsed[1].payload, Payload::PlanCommit(_)));
        assert!(matches!(parsed[2].payload, Payload::CycleEnd(_)));

        writer.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn amygdala_readout_serializes_with_signal_inline() {
        // Sanity-check the flatten on AmygdalaReadout — the signal scalars
        // and the kind tag should sit on the readout payload directly.
        let dir = tempdir().unwrap();
        let writer = TraceWriter::open(dir.path(), 8).await.unwrap();
        let clock = Clock::new();
        let cycle = CycleId::new();
        let ev = Event::new(
            &clock,
            cycle,
            None,
            None,
            Payload::AmygdalaReadout(AmygdalaReadout {
                readout_kind: AmygdalaReadoutKind::Candidate { idx: 2 },
                signal: AmygdalaSignal {
                    valence: -0.3,
                    arousal: 0.7,
                    novelty: 0.1,
                    interrupt_strength: 0.5,
                },
                rnd_loss: 0.04,
                state_hash: "abc123".into(),
            }),
        );

        writer.write(ev.clone()).await.unwrap();
        writer.fsync().await.unwrap();

        let day = ev.timestamp_wall.date_naive();
        let path = dir.path().join("events").join(format!("{day}.jsonl"));
        let body = tokio::fs::read_to_string(&path).await.unwrap();
        assert!(body.contains("\"kind\":\"candidate\""));
        assert!(body.contains("\"idx\":2"));
        assert!(body.contains("\"interrupt_strength\":0.5"));

        let parsed: Event = serde_json::from_str(body.trim()).unwrap();
        match parsed.payload {
            Payload::AmygdalaReadout(r) => {
                assert!(matches!(
                    r.readout_kind,
                    AmygdalaReadoutKind::Candidate { idx: 2 }
                ));
                assert_eq!(r.signal.arousal, 0.7);
            }
            other => panic!("wrong variant: {other:?}"),
        }

        writer.shutdown().await.unwrap();
    }
}
