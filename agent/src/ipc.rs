//! Local-only IPC over a Unix domain socket.
//!
//! The cycle runs in this process. Clients (TUI, web UI, scripts)
//! connect to the socket and:
//!  - subscribe to the trace event firehose (`GET /events?follow=true`)
//!    via Server-Sent Events. Each event is one JSON line of
//!    `naomi_trace::Event` exactly as written to the JSONL file.
//!  - submit user input (`POST /input`) which lands in `IpcSensor`
//!    and surfaces to the cycle as a chat observation.
//!
//! Backfill: clients may pass `?backfill=N` to receive up to N of the
//! most-recent on-disk events before the live broadcast begins. The
//! server subscribes to the broadcast first, then drains the tail of
//! the JSONL trace, and finally forwards live events — skipping any
//! event_id already emitted from disk so the seam doesn't duplicate.
//!
//! Deliberately not in this module: auth (rely on UDS filesystem
//! permissions), TLS (loopback only), pluggable transports.
//!
//! The trace's durability is independent of subscribers. If a client
//! lags, broadcast falls back to per-receiver overflow handling
//! (`broadcast::error::RecvError::Lagged`); we log and skip.

use std::collections::HashSet;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use axum::{
    Router,
    extract::{Query, State},
    response::{IntoResponse, Sse, sse::Event as SseEvent},
    routing::{get, post},
};
use futures::stream::Stream;
use serde::Deserialize;
use serde_json::json;
use tokio::net::UnixListener;
use tokio::sync::Notify;
use tokio::sync::{broadcast, mpsc};
use tokio_stream::{StreamExt, wrappers::BroadcastStream};
use tracing::{info, warn};

use naomi_trace::{Event, EventId, Observation, Sensitivity};

use crate::sensor::{Sensor, SensorError};

/// Sensor that reads chat input pushed over `POST /input`. Mirrors the
/// shape of `StdinChat` so it slots into the existing pump.
pub struct IpcSensor {
    rx: mpsc::Receiver<String>,
    closed: bool,
}

impl IpcSensor {
    /// Build an IpcSensor and the producer-side `mpsc::Sender`. The HTTP
    /// `POST /input` handler that owns the sender pings `wake_notify`
    /// after every successful send so the pump can interrupt
    /// background work the moment a human posts input.
    pub fn channel(wake_notify: Arc<Notify>) -> (NotifyingInputSender, Self) {
        let (tx, rx) = mpsc::channel(64);
        (
            NotifyingInputSender {
                tx,
                wake_notify,
            },
            Self {
                rx,
                closed: false,
            },
        )
    }
}

/// Wraps the IPC input `mpsc::Sender` so every successful send also pings
/// the shared `wake_notify`. The HTTP `POST /input` handler holds one of
/// these as its `AppState.input_tx`. Same `send` signature as the bare
/// `mpsc::Sender` so it stays a drop-in.
#[derive(Clone)]
pub struct NotifyingInputSender {
    tx: mpsc::Sender<String>,
    wake_notify: Arc<Notify>,
}

impl NotifyingInputSender {
    pub async fn send(&self, text: String) -> Result<(), mpsc::error::SendError<String>> {
        self.tx.send(text).await?;
        self.wake_notify.notify_one();
        Ok(())
    }
}

#[async_trait]
impl Sensor for IpcSensor {
    fn name(&self) -> &str {
        "ipc_chat"
    }
    async fn poll(&mut self) -> Result<Option<Observation>, SensorError> {
        if self.closed {
            return Ok(None);
        }
        match self.rx.try_recv() {
            Ok(text) => Ok(Some(Observation {
                channel: "chat".into(),
                raw: json!({ "text": text }),
                structured: None,
                source: Some("ipc".into()),
                sensitivity: Sensitivity::Personal,
            })),
            Err(mpsc::error::TryRecvError::Empty) => Ok(None),
            Err(mpsc::error::TryRecvError::Disconnected) => {
                self.closed = true;
                Ok(None)
            }
        }
    }
}

#[derive(Clone)]
struct AppState {
    events: broadcast::Sender<Event>,
    input_tx: NotifyingInputSender,
    /// Directory containing the per-day `*.jsonl` trace files. Used to
    /// satisfy `?backfill=N` requests on `/events`.
    events_dir: PathBuf,
}

#[derive(Deserialize)]
struct InputBody {
    text: String,
}

#[derive(Deserialize, Default)]
struct EventsQuery {
    /// Number of historical events to replay before live streaming.
    /// `0` or absent: live-only (legacy behavior).
    #[serde(default)]
    backfill: Option<usize>,
}

/// Hard cap on backfill size to prevent a client from requesting an
/// unbounded slurp of the trace into memory.
const BACKFILL_MAX: usize = 5000;

async fn healthz() -> impl IntoResponse {
    "ok"
}

async fn submit_input(
    State(state): State<AppState>,
    axum::Json(body): axum::Json<InputBody>,
) -> impl IntoResponse {
    let text = body.text.trim().to_string();
    if text.is_empty() {
        return (axum::http::StatusCode::BAD_REQUEST, "text must be non-empty").into_response();
    }
    match state.input_tx.send(text).await {
        Ok(_) => (axum::http::StatusCode::ACCEPTED, "queued").into_response(),
        Err(_) => (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "input channel closed",
        )
            .into_response(),
    }
}

async fn stream_events(
    State(state): State<AppState>,
    Query(q): Query<EventsQuery>,
) -> Sse<impl Stream<Item = Result<SseEvent, Infallible>>> {
    // Subscribe to the live broadcast first so events that arrive while
    // we're reading the on-disk tail are buffered, not dropped.
    let rx = state.events.subscribe();

    let backfill_n = q.backfill.unwrap_or(0).min(BACKFILL_MAX);
    let backfill = if backfill_n > 0 {
        load_backfill(&state.events_dir, backfill_n).await
    } else {
        Vec::new()
    };
    // Track event_ids we emitted from disk so we can drop duplicates
    // when the live stream catches up to the seam.
    let mut seen: HashSet<EventId> = backfill.iter().map(|e| e.event_id).collect();

    let backfill_stream = futures::stream::iter(backfill.into_iter().filter_map(|event| {
        match serde_json::to_string(&event) {
            Ok(payload) => Some(Ok::<_, Infallible>(SseEvent::default().data(payload))),
            Err(err) => {
                warn!(error = %err, "ipc: serialize backfill event failed; skipping");
                None
            }
        }
    }));

    let live_stream = BroadcastStream::new(rx).filter_map(move |res| match res {
        Ok(event) => {
            // Skip duplicates seen during backfill. Once we see an id
            // that's not in the set, we've crossed the seam and can stop
            // checking — drain the dedup set to free memory.
            if !seen.is_empty() {
                if seen.remove(&event.event_id) {
                    return None;
                }
                seen.clear();
            }
            match serde_json::to_string(&event) {
                Ok(payload) => Some(Ok(SseEvent::default().data(payload))),
                Err(err) => {
                    warn!(error = %err, "ipc: serialize event failed; skipping");
                    None
                }
            }
        }
        Err(tokio_stream::wrappers::errors::BroadcastStreamRecvError::Lagged(n)) => {
            warn!(lagged = n, "ipc: subscriber fell behind, dropped events");
            None
        }
    });

    let stream = backfill_stream.chain(live_stream);
    Sse::new(stream).keep_alive(axum::response::sse::KeepAlive::default())
}

/// Read the last `n` events from the on-disk trace, oldest-first.
///
/// Walks `*.jsonl` filenames in reverse chronological order (the
/// `YYYY-MM-DD.jsonl` naming sorts lexicographically), accumulating
/// lines until we have at least `n` parsed events or files are
/// exhausted. Lines that fail to parse are logged and skipped — the
/// trace is durable, but we don't want one corrupt line to break
/// backfill for the rest.
async fn load_backfill(events_dir: &Path, n: usize) -> Vec<Event> {
    let mut entries = match tokio::fs::read_dir(events_dir).await {
        Ok(e) => e,
        Err(err) => {
            warn!(error = %err, dir = %events_dir.display(), "ipc: backfill: read_dir failed");
            return Vec::new();
        }
    };
    let mut files: Vec<PathBuf> = Vec::new();
    while let Ok(Some(entry)) = entries.next_entry().await {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            files.push(path);
        }
    }
    files.sort();
    let mut collected: Vec<Event> = Vec::with_capacity(n);
    // Walk newest file first; within a file, take the trailing lines
    // we still need.
    for path in files.iter().rev() {
        let bytes = match tokio::fs::read(path).await {
            Ok(b) => b,
            Err(err) => {
                warn!(error = %err, file = %path.display(), "ipc: backfill: read failed");
                continue;
            }
        };
        let text = match std::str::from_utf8(&bytes) {
            Ok(s) => s,
            Err(err) => {
                warn!(error = %err, file = %path.display(), "ipc: backfill: utf8 decode failed");
                continue;
            }
        };
        let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
        let need = n - collected.len();
        let start = lines.len().saturating_sub(need);
        let mut from_file: Vec<Event> = Vec::with_capacity(lines.len() - start);
        for line in &lines[start..] {
            match serde_json::from_str::<Event>(line) {
                Ok(ev) => from_file.push(ev),
                Err(err) => warn!(
                    error = %err, file = %path.display(),
                    "ipc: backfill: parse failed; skipping line"
                ),
            }
        }
        // Prepend so older events end up at the front of `collected`.
        from_file.append(&mut collected);
        collected = from_file;
        if collected.len() >= n {
            break;
        }
    }
    if collected.len() > n {
        let drop = collected.len() - n;
        collected.drain(0..drop);
    }
    collected
}

/// Resolve the default daemon socket path. Lives directly under
/// `data_dir` (not in `run/`) because `run/` is typically owned by the
/// privileged-down worker user, and the orchestrator — which binds this
/// socket — needs to write the file in a directory it owns.
pub fn default_socket_path(data_dir: &Path) -> PathBuf {
    data_dir.join("naomid.sock")
}

/// Spawn the IPC server on `socket_path`. The returned task runs until
/// dropped or the listener errors out. The caller owns the broadcast
/// sender (typically obtained from `TraceWriter::subscribe`) and the
/// input mpsc sender.
///
/// On startup the socket file is removed if it already exists — UDS
/// `bind` fails on a stale socket otherwise. The directory is created
/// if missing.
pub async fn serve(
    socket_path: PathBuf,
    events_dir: PathBuf,
    events: broadcast::Sender<Event>,
    input_tx: NotifyingInputSender,
) -> Result<tokio::task::JoinHandle<()>> {
    if let Some(parent) = socket_path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("create ipc socket dir {}", parent.display()))?;
    }
    if socket_path.exists() {
        tokio::fs::remove_file(&socket_path)
            .await
            .with_context(|| format!("remove stale socket {}", socket_path.display()))?;
    }
    let listener = UnixListener::bind(&socket_path)
        .with_context(|| format!("bind unix socket {}", socket_path.display()))?;
    // Owner-only — this socket is the daemon's local control plane.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = std::fs::Permissions::from_mode(0o600);
        std::fs::set_permissions(&socket_path, perms)?;
    }

    let app = Router::new()
        .route("/healthz", get(healthz))
        .route("/events", get(stream_events))
        .route("/input", post(submit_input))
        .with_state(AppState {
            events,
            input_tx,
            events_dir,
        });

    info!(socket = %socket_path.display(), "ipc: listening");
    let handle = tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            warn!(error = %e, "ipc: server exited");
        }
    });
    Ok(handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn ipc_sensor_passes_text_through() {
        let notify = Arc::new(Notify::new());
        let (tx, mut sensor) = IpcSensor::channel(notify);
        tx.send("hello".into()).await.unwrap();
        let obs = sensor.poll().await.unwrap().expect("got observation");
        assert_eq!(obs.channel, "chat");
        assert_eq!(obs.raw["text"], "hello");
    }

    #[tokio::test]
    async fn ipc_sensor_returns_none_when_empty() {
        let notify = Arc::new(Notify::new());
        let (_tx, mut sensor) = IpcSensor::channel(notify);
        let obs = sensor.poll().await.unwrap();
        assert!(obs.is_none());
    }

    #[tokio::test]
    async fn ipc_sender_pings_wake_notify() {
        // The pump uses this notify to interrupt long-running idle work
        // (e.g. consolidation) the moment a human posts input. If the
        // sender forgets to ping, that interruption never fires.
        let notify = Arc::new(Notify::new());
        let (tx, _sensor) = IpcSensor::channel(notify.clone());
        // notified() before any send must hang (we race against a
        // short timeout to assert that).
        let pre = tokio::time::timeout(
            std::time::Duration::from_millis(20),
            notify.notified(),
        )
        .await;
        assert!(pre.is_err(), "notify should not fire before a send");
        tx.send("hi".into()).await.unwrap();
        // After send, notified() must complete promptly.
        tokio::time::timeout(std::time::Duration::from_millis(50), notify.notified())
            .await
            .expect("notify fired after send");
    }
}
