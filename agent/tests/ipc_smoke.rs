//! End-to-end smoke for the IPC plumbing: trace writer with tee →
//! axum on a UDS → SSE event stream + POST /input → IpcSensor poll.
//!
//! No wake loop, no external services. Validates that the wire path
//! exists and round-trips the data shapes the real daemon will use.

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use serde_json::json;
use tempfile::tempdir;
use tokio::sync::Notify;
use tokio::sync::broadcast;
use tokio::time::timeout;

use naomi_orchestrator::{
    Sensor,
    ipc::{self, IpcSensor},
};
use naomi_trace::{
    CycleId, Event, Observation, Payload, Sensitivity, TraceWriter, event::Clock,
};

#[tokio::test]
async fn ipc_serves_events_and_accepts_input() -> Result<()> {
    let tmp = tempdir()?;
    let socket = tmp.path().join("naomid.sock");

    let (event_tee, _) = broadcast::channel::<Event>(64);
    let trace = TraceWriter::open_with_tee(tmp.path(), 64, Some(event_tee.clone())).await?;

    let (input_tx, mut sensor) = IpcSensor::channel(Arc::new(Notify::new()));
    let _server = ipc::serve(
        socket.clone(),
        tmp.path().join("events"),
        event_tee.clone(),
        input_tx,
    )
    .await?;

    // Give the listener a moment to be ready.
    tokio::time::sleep(Duration::from_millis(50)).await;

    // 1. /healthz
    let body = uds_get(&socket, "/healthz").await?;
    assert_eq!(body, "ok", "healthz body");

    // 2. POST /input → IpcSensor
    let resp = uds_post_json(&socket, "/input", &json!({ "text": "hello daemon" })).await?;
    assert!(
        resp.contains("queued"),
        "expected queued ack, got: {resp}"
    );
    let obs = poll_sensor_until_message(&mut sensor).await?;
    assert_eq!(obs.raw["text"], "hello daemon");
    assert_eq!(obs.channel, "chat");
    assert_eq!(obs.source.as_deref(), Some("ipc"));

    // 3. /events SSE — write an event to the trace and confirm it
    //    arrives on a streaming subscriber.
    let clock = Clock::new();
    let cycle = CycleId::new();
    let ev = Event::new(
        &clock,
        cycle,
        None,
        None,
        Payload::Observation(Observation {
            channel: "chat".into(),
            raw: json!({"text": "from trace"}),
            structured: None,
            source: Some("test".into()),
            sensitivity: Sensitivity::Personal,
        }),
    );

    // Subscribe first, then write — broadcast skips messages prior to subscribe.
    let stream_task = tokio::spawn({
        let socket = socket.clone();
        async move { uds_first_sse_data(&socket, "/events", Duration::from_secs(2)).await }
    });
    // Give the subscription handshake a beat to settle before publishing.
    tokio::time::sleep(Duration::from_millis(50)).await;

    trace.write(ev.clone()).await?;
    trace.fsync().await?;

    let payload = stream_task.await??;
    let parsed: Event = serde_json::from_str(&payload)?;
    assert_eq!(parsed.event_id, ev.event_id, "round-tripped event id");

    Ok(())
}

async fn poll_sensor_until_message(sensor: &mut IpcSensor) -> Result<Observation> {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    loop {
        if let Some(obs) = sensor.poll().await? {
            return Ok(obs);
        }
        if std::time::Instant::now() >= deadline {
            anyhow::bail!("sensor never produced an observation");
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

// ---------------------------------------------------------------------------
// UDS HTTP client helpers (hyper + tokio UnixStream). Keeping this out of
// the production crate — tests are the only consumer.
// ---------------------------------------------------------------------------

async fn uds_get(socket: &std::path::Path, path: &str) -> Result<String> {
    let mut stream = tokio::net::UnixStream::connect(socket).await?;
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    stream.write_all(req.as_bytes()).await?;
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await?;
    let text = String::from_utf8_lossy(&buf);
    let body = text
        .splitn(2, "\r\n\r\n")
        .nth(1)
        .unwrap_or("")
        .to_string();
    // Strip transfer-encoding chunk metadata if present.
    Ok(strip_chunked(&body))
}

async fn uds_post_json(
    socket: &std::path::Path,
    path: &str,
    body: &serde_json::Value,
) -> Result<String> {
    let body_str = serde_json::to_string(body)?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_str}",
        body_str.len()
    );
    let mut stream = tokio::net::UnixStream::connect(socket).await?;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    stream.write_all(req.as_bytes()).await?;
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await?;
    let text = String::from_utf8_lossy(&buf).to_string();
    let body = text
        .splitn(2, "\r\n\r\n")
        .nth(1)
        .unwrap_or("")
        .to_string();
    Ok(strip_chunked(&body))
}

/// Open `path` as SSE and return the first `data:` payload. Aborts after
/// `wait`. Reads bytes off the wire and parses just enough to find the
/// first event.
async fn uds_first_sse_data(
    socket: &std::path::Path,
    path: &str,
    wait: Duration,
) -> Result<String> {
    let mut stream = tokio::net::UnixStream::connect(socket).await?;
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: localhost\r\nAccept: text/event-stream\r\n\r\n"
    );
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    stream.write_all(req.as_bytes()).await?;

    let mut buf = Vec::new();
    let read = async {
        let mut tmp = [0u8; 4096];
        loop {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(payload) = extract_first_data_line(&buf) {
                return Ok::<String, anyhow::Error>(payload);
            }
        }
        anyhow::bail!("connection closed before first event")
    };
    timeout(wait, read).await?
}

fn extract_first_data_line(bytes: &[u8]) -> Option<String> {
    let s = std::str::from_utf8(bytes).ok()?;
    // Skip headers.
    let body = s.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or(s);
    for line in body.split('\n') {
        let line = line.trim_end_matches('\r');
        if let Some(rest) = line.strip_prefix("data:") {
            let payload = rest.trim_start();
            if !payload.is_empty() {
                return Some(payload.to_string());
            }
        }
    }
    None
}

fn strip_chunked(body: &str) -> String {
    // If chunked, every other CRLF-delimited segment is a hex size.
    // Parse defensively; non-chunked bodies pass through unchanged.
    if !body.contains("\r\n") {
        return body.to_string();
    }
    let mut out = String::new();
    let mut rest = body;
    loop {
        let Some(idx) = rest.find("\r\n") else {
            return body.to_string();
        };
        let (size_hex, after) = rest.split_at(idx);
        let after = &after[2..]; // skip CRLF
        let Ok(size) = usize::from_str_radix(size_hex.trim(), 16) else {
            // Not chunked.
            return body.to_string();
        };
        if size == 0 {
            return out;
        }
        if after.len() < size + 2 {
            return body.to_string();
        }
        out.push_str(&after[..size]);
        rest = &after[size + 2..];
    }
}

