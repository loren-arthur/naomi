//! TUI in client mode: connects to the `naomi` daemon over a Unix
//! domain socket, subscribes to its trace event stream, and POSTs user
//! input. The terminal-side bits (`UiState`, key handling, draw) are
//! reused as-is from `tui` — only the source of events and sink of
//! input change.
//!
//! Wire shape matches `agent/src/ipc.rs`:
//!  - `GET /events` SSE stream of `naomi_trace::Event` JSON.
//!  - `POST /input` with `{"text":"..."}` to push a chat line.
//!
//! Translation rule: the daemon's trace events are the single source
//! of truth. Each rendered pane is derived from an event variant, with
//! ExecutorCall + ExecutorResult paired by `parent_id` so the
//! executor row carries both the args and the output.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use crossterm::event::{self, Event as CtEvent};
use serde_json::json;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tracing::{info, warn};

use naomi_trace::{
    AmygdalaReadoutKind, EpisodeOutcome, Event, EventId, ExecutorCall, ExecutorResult, Payload,
};

use crate::tui::{
    AmygdalaEntry, EpisodeSummary, ExecutorEntry, InputAction, PlanSnapshot, TerminalGuard,
    UiState, apply_key, apply_mouse, draw,
};

/// Resolve the default socket path. Delegates to the daemon's own
/// resolver (`ipc::default_socket_path`) so the two can never drift —
/// in particular, the daemon writes the socket directly under
/// `data_dir` (not `run/`, which is owned by the privileged-down
/// worker user and not writable by the orchestrator).
pub fn default_socket_path(data_dir: &Path) -> PathBuf {
    crate::ipc::default_socket_path(data_dir)
}

/// Run the TUI client against a daemon socket. Owns the terminal for
/// the duration of the call. Returns when the user quits (Esc / Ctrl+C)
/// or the SSE stream ends.
///
/// `data_dir` is used to poll `prompts/goals.txt` for the Main tab's
/// goal pane. When `None`, the goal pane shows "(no goals)" indefinitely.
pub async fn run(socket_path: PathBuf) -> Result<()> {
    let data_dir = socket_path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("./naomi-data"));
    run_with_data_dir(socket_path, data_dir).await
}

pub async fn run_with_data_dir(socket_path: PathBuf, data_dir: PathBuf) -> Result<()> {
    // SSE → events channel. Bounded so a slow consumer applies
    // back-pressure on the parser; the parser then back-pressures the
    // network read, which is fine for a local socket.
    let (event_tx, mut event_rx) = mpsc::channel::<Event>(256);
    let socket_for_sse = socket_path.clone();
    let sse_task = tokio::spawn(async move {
        if let Err(e) = sse_loop(&socket_for_sse, event_tx).await {
            warn!(error = %e, "tui-client: sse loop ended");
        }
    });

    // Input → POST channel. Each submitted line is pushed onto the
    // daemon as a fresh request; sequencing matches input order.
    let (input_tx, mut input_rx) = mpsc::channel::<String>(64);
    let socket_for_post = socket_path.clone();
    let post_task = tokio::spawn(async move {
        while let Some(text) = input_rx.recv().await {
            if let Err(e) = post_input(&socket_for_post, &text).await {
                warn!(error = %e, "tui-client: post /input failed");
            }
        }
    });

    // Goals poller: reads prompts/goals.txt every second and pushes the
    // content into a watch channel the main loop drains alongside SSE
    // events. Cheap (file is tiny) and keeps the goal pane fresh after
    // an `edit_file` call without needing an event-based hook.
    let (goal_tx, mut goal_rx) = mpsc::channel::<String>(8);
    let goals_path = data_dir.join("prompts").join("goals.txt");
    let goal_task = tokio::spawn(async move {
        let mut last: Option<String> = None;
        let mut interval = tokio::time::interval(Duration::from_secs(1));
        loop {
            interval.tick().await;
            match tokio::fs::read_to_string(&goals_path).await {
                Ok(text) => {
                    if last.as_deref() != Some(text.as_str()) {
                        let _ = goal_tx.send(text.clone()).await;
                        last = Some(text);
                    }
                }
                Err(_) => {
                    if last.is_none() {
                        let _ = goal_tx.send(String::new()).await;
                        last = Some(String::new());
                    }
                }
            }
        }
    });

    let mut guard = TerminalGuard::new()?;
    let mut state = UiState::default();
    let mut pending_calls: HashMap<EventId, ExecutorCall> = HashMap::new();

    let res: Result<()> = loop {
        // Drain available events. Non-blocking — `try_recv` so the draw
        // loop never stalls on the network.
        loop {
            match event_rx.try_recv() {
                Ok(ev) => translate(ev, &mut state, &mut pending_calls),
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    break Err::<(), _>(anyhow::anyhow!("daemon disconnected"))?;
                }
            }
        }
        // Drain goal-text updates from the disk poller.
        loop {
            match goal_rx.try_recv() {
                Ok(text) => state.ingest_goal_text(text),
                Err(_) => break,
            }
        }

        guard.terminal_mut().draw(|f| draw(f, &state))?;

        let evt = tokio::task::spawn_blocking(|| -> io::Result<Option<CtEvent>> {
            if event::poll(Duration::from_millis(20))? {
                return Ok(Some(event::read()?));
            }
            Ok(None)
        })
        .await
        .map_err(|e| anyhow::anyhow!("tui-client: input poll join error: {e}"))??;

        match evt {
            Some(CtEvent::Key(k)) => match apply_key(&mut state, k) {
                InputAction::Quit => break Ok(()),
                InputAction::Submit => {
                    let line = std::mem::take(&mut state.input);
                    if !line.is_empty() {
                        state.ingest_chat(format!("user: {line}"));
                        if input_tx.send(line).await.is_err() {
                            break Err(anyhow::anyhow!("input channel closed"));
                        }
                    }
                }
                InputAction::None => {}
            },
            Some(CtEvent::Mouse(m)) => apply_mouse(&mut state, m),
            _ => {}
        }

        tokio::task::yield_now().await;
    };

    drop(guard);
    sse_task.abort();
    post_task.abort();
    goal_task.abort();
    res
}

/// Map a trace event into one or more `UiState.ingest_*` calls.
fn translate(
    event: Event,
    state: &mut UiState,
    pending_calls: &mut HashMap<EventId, ExecutorCall>,
) {
    let event_id = event.event_id;
    let parent_id = event.parent_id;
    match event.payload {
        Payload::Observation(obs) if obs.channel == "chat" => {
            let text = obs
                .raw
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if !text.is_empty() {
                // Avoid double-echo: when the user submits via the
                // local input row, run() already echoes "user: <text>".
                // Observation events from the IPC sensor will arrive
                // moments later — best-effort dedupe by ignoring chat
                // observations whose source is "ipc" (this client).
                if obs.source.as_deref() != Some("ipc") {
                    state.ingest_chat(format!("user: {text}"));
                }
            }
        }
        Payload::NeuromodSnapshot(snap) => {
            state.ingest_neuromod(snap);
        }
        Payload::AmygdalaReadout(r) => {
            let kind_str = match r.readout_kind {
                AmygdalaReadoutKind::Input => "input".into(),
                AmygdalaReadoutKind::Candidate { idx } => format!("candidate({idx})"),
                AmygdalaReadoutKind::Outcome => "outcome".into(),
            };
            state.ingest_amygdala(AmygdalaEntry {
                kind: kind_str,
                signal: r.signal,
                rnd_loss: r.rnd_loss,
                state_hash: r.state_hash,
            });
        }
        Payload::PlannerProposal(p) => {
            if !p.reasoning_text.is_empty() {
                state.ingest_thinking(p.reasoning_text.clone());
            }
            // Anything outside `<think>` and `<tool_call>` blocks in the
            // raw emission is what Naomi said to the user. The cycle
            // handles WM-side bookkeeping; here we just surface it in
            // the chat pane.
            let speech = crate::cycle::extract_user_facing_text(&p.reasoning_text);
            if !speech.is_empty() {
                state.ingest_chat(format!("naomi: {speech}"));
            }
        }
        Payload::PlanCommit(commit) => {
            state.ingest_plan(PlanSnapshot::from_plan(Some(&commit.plan), 0));
        }
        Payload::ExecutorCall(call) => {
            pending_calls.insert(event_id, call);
        }
        Payload::ExecutorResult(result) => {
            let call = parent_id.and_then(|pid| pending_calls.remove(&pid));
            state.ingest_executor(executor_entry_from(call.as_ref(), &result));
        }
        Payload::EpisodeWrite(ep) => {
            let outcome_kind = match &ep.outcome {
                EpisodeOutcome::Ok { .. } => "ok".to_string(),
                EpisodeOutcome::Err { error_kind, .. } => format!("err: {error_kind}"),
            };
            state.ingest_episode(EpisodeSummary {
                tool: ep.action.tool_name,
                reason: ep.reason,
                outcome_kind,
                goals_snapshot: ep.goals_snapshot,
                input: ep.input_signal,
                candidate: ep.candidate_signal,
                outcome_signal: ep.outcome_signal,
            });
        }
        _ => {}
    }
}

fn executor_entry_from(call: Option<&ExecutorCall>, result: &ExecutorResult) -> ExecutorEntry {
    ExecutorEntry {
        tool: result.tool.clone(),
        args: call.map(|c| c.args.clone()).unwrap_or(serde_json::Value::Null),
        output: result.output.clone(),
        error: result
            .error
            .as_ref()
            .map(|e| (e.kind.clone(), e.message.clone())),
        latency_ms: result.latency_ms,
    }
}

// ---------------------------------------------------------------------------
// SSE over UDS
// ---------------------------------------------------------------------------

async fn sse_loop(socket: &Path, tx: mpsc::Sender<Event>) -> Result<()> {
    let stream = UnixStream::connect(socket)
        .await
        .with_context(|| format!("connect to {}", socket.display()))?;
    let (rd, mut wr) = stream.into_split();
    let req = "GET /events HTTP/1.1\r\nHost: localhost\r\nAccept: text/event-stream\r\n\r\n";
    wr.write_all(req.as_bytes()).await?;

    let mut reader = BufReader::new(rd);
    // Skip headers up to the blank line.
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            return Err(anyhow::anyhow!("daemon closed before headers"));
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
    }
    info!("tui-client: subscribed to /events");

    // Each SSE message is a sequence of lines terminated by a blank
    // line. We only care about `data:` lines — concatenate them per
    // message, deserialize as Event.
    let mut buf = String::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            return Err(anyhow::anyhow!("daemon closed event stream"));
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            // Dispatch.
            if !buf.is_empty() {
                match serde_json::from_str::<Event>(&buf) {
                    Ok(ev) => {
                        if tx.send(ev).await.is_err() {
                            return Ok(());
                        }
                    }
                    Err(e) => {
                        warn!(error = %e, payload = %buf, "tui-client: bad event json");
                    }
                }
                buf.clear();
            }
        } else if let Some(rest) = trimmed.strip_prefix("data:") {
            buf.push_str(rest.trim_start());
        }
        // Other SSE field types (`event:`, `id:`, `retry:`) ignored.
    }
}

// ---------------------------------------------------------------------------
// POST /input
// ---------------------------------------------------------------------------

async fn post_input(socket: &Path, text: &str) -> Result<()> {
    let body = serde_json::to_string(&json!({ "text": text }))?;
    let req = format!(
        "POST /input HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut stream = UnixStream::connect(socket).await?;
    stream.write_all(req.as_bytes()).await?;
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await?;
    // Best-effort status check; the daemon's response body is small.
    let head = String::from_utf8_lossy(&resp);
    if !head.starts_with("HTTP/1.1 2") {
        return Err(anyhow::anyhow!("daemon returned: {head}"));
    }
    Ok(())
}

// Keep the import signal honest — `Arc` is used by the public surface
// of `tui::run_tui` that we're replacing; not used here directly.
#[allow(dead_code)]
fn _link_arc(_: Arc<()>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use naomi_trace::{
        AmygdalaSignal, CycleId, ErrorInfo, Event, ExecutorCallKind, Mode, NeuromodSnapshot,
        Observation, Payload, PlannerProposal, Sensitivity, event::Clock,
    };
    use serde_json::json;

    fn ev(payload: Payload, parent: Option<EventId>) -> Event {
        let clock = Clock::new();
        Event::new(&clock, CycleId::new(), parent, None, payload)
    }

    #[test]
    fn observation_from_ipc_does_not_double_echo() {
        let mut state = UiState::default();
        let mut pending = HashMap::new();
        let payload = Payload::Observation(Observation {
            channel: "chat".into(),
            raw: json!({"text": "hi"}),
            structured: None,
            source: Some("ipc".into()),
            sensitivity: Sensitivity::Personal,
        });
        translate(ev(payload, None), &mut state, &mut pending);
        // run() echoes locally; translator must not duplicate.
        assert!(state.chat.is_empty(), "chat: {:?}", state.chat);
    }

    #[test]
    fn observation_from_other_source_echoes() {
        let mut state = UiState::default();
        let mut pending = HashMap::new();
        let payload = Payload::Observation(Observation {
            channel: "chat".into(),
            raw: json!({"text": "remote-user"}),
            structured: None,
            source: Some("stdin".into()),
            sensitivity: Sensitivity::Personal,
        });
        translate(ev(payload, None), &mut state, &mut pending);
        assert!(state.chat.iter().any(|l| l.contains("remote-user")));
    }

    #[test]
    fn neuromod_snapshot_lands_in_pane() {
        let mut state = UiState::default();
        let mut pending = HashMap::new();
        let payload = Payload::NeuromodSnapshot(NeuromodSnapshot {
            arousal: 0.42,
            mode: Mode::Wake,
            context_pressure: 0.1,
        });
        translate(ev(payload, None), &mut state, &mut pending);
        assert_eq!(state.neuromod.unwrap().arousal, 0.42);
    }

    #[test]
    fn executor_pair_carries_both_args_and_output() {
        let mut state = UiState::default();
        let mut pending = HashMap::new();

        let call_payload = Payload::ExecutorCall(ExecutorCall {
            tool: "read_doc_chunk".into(),
            args: json!({"file_path": "/x.txt"}),
            kind: ExecutorCallKind::External { step_index: 0 },
        });
        let call = ev(call_payload, None);
        let call_id = call.event_id;
        translate(call, &mut state, &mut pending);
        assert_eq!(pending.len(), 1);

        let result_payload = Payload::ExecutorResult(ExecutorResult {
            tool: "read_doc_chunk".into(),
            output: json!({"next_offset": 100, "total_bytes": 200, "eof": false, "extractor": "utf8"}),
            error: None,
            latency_ms: 7,
            job_id: None,
        });
        translate(ev(result_payload, Some(call_id)), &mut state, &mut pending);

        // Pending consumed.
        assert!(pending.is_empty());
        // Executor pane has one row containing the path AND the
        // progress summary — the executor row formatter combines args+output.
        let row = state.executor.rows.last().expect("executor row");
        assert!(row.contains("/x.txt"), "row missing path: {row}");
        assert!(row.contains("100/200B"), "row missing progress: {row}");
    }

    #[test]
    fn planner_proposal_speech_echoes_to_chat() {
        let mut state = UiState::default();
        let mut pending = HashMap::new();
        let payload = Payload::PlannerProposal(PlannerProposal {
            iteration_n: 0,
            candidates: Vec::new(),
            reasoning_text: "<think>be friendly</think>\nhello back".into(),
        });
        translate(ev(payload, None), &mut state, &mut pending);

        assert!(
            state.chat.iter().any(|l| l.contains("naomi: hello back")),
            "chat: {:?}",
            state.chat
        );
    }

    #[test]
    fn planner_proposal_with_only_think_does_not_speak() {
        let mut state = UiState::default();
        let mut pending = HashMap::new();
        let payload = Payload::PlannerProposal(PlannerProposal {
            iteration_n: 0,
            candidates: Vec::new(),
            reasoning_text: "<think>nothing to say</think>".into(),
        });
        translate(ev(payload, None), &mut state, &mut pending);
        assert!(state.chat.is_empty(), "chat should be empty: {:?}", state.chat);
    }

    #[test]
    fn executor_result_with_error_renders_error_row() {
        let mut state = UiState::default();
        let mut pending = HashMap::new();
        let call_payload = Payload::ExecutorCall(ExecutorCall {
            tool: "read_doc_chunk".into(),
            args: json!({"file_path": "/missing"}),
            kind: ExecutorCallKind::External { step_index: 0 },
        });
        let call = ev(call_payload, None);
        let call_id = call.event_id;
        translate(call, &mut state, &mut pending);

        let result_payload = Payload::ExecutorResult(ExecutorResult {
            tool: "read_doc_chunk".into(),
            output: json!(null),
            error: Some(ErrorInfo {
                kind: "Failed".into(),
                message: "file not found".into(),
            }),
            latency_ms: 1,
            job_id: None,
        });
        translate(ev(result_payload, Some(call_id)), &mut state, &mut pending);

        let row = state.executor.rows.last().expect("err row");
        assert!(row.contains("ERROR"), "row: {row}");
        assert!(row.contains("file not found"), "row: {row}");
    }

    #[test]
    fn unused_signal_ref() {
        // Suppress unused import warning when feature flags shift.
        let _: AmygdalaSignal = AmygdalaSignal {
            valence: 0.0,
            arousal: 0.0,
            novelty: 0.0,
            interrupt_strength: 0.0,
        };
    }
}
