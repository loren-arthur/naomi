//! Optional terminal UI for the wake binary.
//!
//! Two tabs:
//!  - `chat` (chat / thinking / log panes + input row), gated behind `--tui`.
//!  - `debug` (neuromod / plan / executor / amygdala panes) — same hotkey.
//!
//! When the flag is off, the binary keeps using `StdinChat` + stdout
//! `println!` + stderr tracing exactly as before.
//!
//! Wiring is done from `main.rs`:
//!  - the `TuiBus` is the Arc-cloneable hub of mpsc senders.
//!  - the `TuiSensor` is registered alongside `ClockSensor` instead of
//!    `StdinChat` so the cycle picks up user lines from the input field.
//!  - the `BusUserMessageTool` wraps the existing `UserMessageTool` and
//!    pushes Naomi's words into the chat pane before delegating, so
//!    nothing in the cycle / tool plumbing needs to know the TUI exists.
//!  - the `TappedPlanner` wraps the chosen `Planner` and ships the
//!    free-form thinking prefix (everything before the first `<tool_call>`
//!    block) into the thinking pane on every `propose` call.
//!  - `tui_layer` is a `tracing_subscriber::Layer` that flattens each
//!    event into `LEVEL target msg key=val ...` and forwards it to the
//!    log pane. The fmt layer is *not* installed when `--tui` is on,
//!    because writing to stderr would corrupt the alternate screen.
//!  - the cycle pushes `NeuromodSnapshot` / `PlanSnapshot` /
//!    `ExecutorEntry` / `AmygdalaEntry` directly through `TuiBus` from
//!    `cycle.rs` when `CycleCtx.tui_bus` is `Some`. cycle.rs is
//!    otherwise oblivious to the TUI.

use std::io::{self, Stdout};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use async_trait::async_trait;
use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event as CtEvent, KeyCode, KeyEvent,
    KeyEventKind, KeyModifiers, MouseEvent, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Tabs, Wrap};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tracing::Subscriber;
use tracing_subscriber::Layer;
use tracing_subscriber::layer::Context as TracingContext;
use tracing_subscriber::registry::LookupSpan;

use naomi_inference::{ChatCompletionRequest, ChatCompletionResponse, InferenceError, Planner};
use naomi_trace::{AmygdalaSignal, NeuromodSnapshot, Observation, Plan, Sensitivity};

use crate::executor::{Tool, ToolError, ToolKind, UserMessageTool};
use crate::lifecycle::{LifecycleHandle, LifecycleSignal};
use crate::sensor::{Sensor, SensorError};

// ---------------------------------------------------------------------------
// Debug-tab message types
// ---------------------------------------------------------------------------

/// Snapshot of the current plan + cursor for the debug pane. Built in
/// the cycle module so the trace `Plan` type doesn't have to leak into
/// the TUI layer's drawing code (and vice-versa). `active` distinguishes
/// "no plan" from "empty plan".
#[derive(Clone, Debug)]
pub struct PlanSnapshot {
    /// `(action_render, reason)` per step.
    pub steps: Vec<(String, String)>,
    pub cursor: usize,
    pub active: bool,
}

impl PlanSnapshot {
    /// Build a snapshot from `(Option<&Plan>, cursor)`. When the plan is
    /// missing the snapshot reports `active=false` and an empty step list.
    pub fn from_plan(plan: Option<&Plan>, cursor: usize) -> Self {
        match plan {
            Some(p) => Self {
                steps: p
                    .steps
                    .iter()
                    .map(|s| {
                        let args = serde_json::to_string(&s.action.args)
                            .unwrap_or_else(|_| "{}".into());
                        (
                            format!("{}({})", s.action.tool_name, args),
                            s.reason.clone(),
                        )
                    })
                    .collect(),
                cursor,
                active: true,
            },
            None => Self {
                steps: Vec::new(),
                cursor: 0,
                active: false,
            },
        }
    }
}

/// One row in the executor log pane.
#[derive(Clone, Debug)]
pub struct ExecutorEntry {
    pub tool: String,
    pub args: Value,
    pub output: Value,
    pub error: Option<(String, String)>, // (kind, message)
    pub latency_ms: u64,
}

/// One row in the amygdala readout pane.
#[derive(Clone, Debug)]
pub struct AmygdalaEntry {
    /// `"input"` or `"candidate(N)"`.
    pub kind: String,
    pub signal: AmygdalaSignal,
    pub rnd_loss: f32,
    pub state_hash: String,
}

// ---------------------------------------------------------------------------
// Bus
// ---------------------------------------------------------------------------

/// Hub of mpsc channels stitching the TUI together.
///
/// All senders are `Clone`able and live behind `Arc<TuiBus>`, so individual
/// pieces (the planner wrapper, the tool wrapper, the tracing layer,
/// `cycle.rs`) just hold an `Arc<TuiBus>` and push into the relevant
/// channel without knowing about each other.
pub struct TuiBus {
    /// User-typed lines flow OUT to the sensor.
    pub user_in_tx: UnboundedSender<String>,
    user_in_rx: Mutex<Option<UnboundedReceiver<String>>>,

    /// Chat pane lines (user echo + naomi replies).
    pub chat_tx: UnboundedSender<String>,
    chat_rx: Mutex<Option<UnboundedReceiver<String>>>,

    /// Planner thinking prefixes.
    pub thinking_tx: UnboundedSender<String>,
    thinking_rx: Mutex<Option<UnboundedReceiver<String>>>,

    /// Tracing log lines.
    pub log_tx: UnboundedSender<String>,
    log_rx: Mutex<Option<UnboundedReceiver<String>>>,

    /// Latest neuromod snapshot — the debug pane only renders the most
    /// recent value, so an unbounded channel is fine; the run loop drains
    /// it and keeps the last one.
    pub neuromod_tx: UnboundedSender<NeuromodSnapshot>,
    neuromod_rx: Mutex<Option<UnboundedReceiver<NeuromodSnapshot>>>,

    /// Latest plan snapshot. Same semantics as neuromod.
    pub plan_tx: UnboundedSender<PlanSnapshot>,
    plan_rx: Mutex<Option<UnboundedReceiver<PlanSnapshot>>>,

    /// Append-only executor call log.
    pub executor_tx: UnboundedSender<ExecutorEntry>,
    executor_rx: Mutex<Option<UnboundedReceiver<ExecutorEntry>>>,

    /// Append-only amygdala readout log.
    pub amygdala_tx: UnboundedSender<AmygdalaEntry>,
    amygdala_rx: Mutex<Option<UnboundedReceiver<AmygdalaEntry>>>,
}

impl TuiBus {
    pub fn new() -> Arc<Self> {
        let (user_in_tx, user_in_rx) = mpsc::unbounded_channel();
        let (chat_tx, chat_rx) = mpsc::unbounded_channel();
        let (thinking_tx, thinking_rx) = mpsc::unbounded_channel();
        let (log_tx, log_rx) = mpsc::unbounded_channel();
        let (neuromod_tx, neuromod_rx) = mpsc::unbounded_channel();
        let (plan_tx, plan_rx) = mpsc::unbounded_channel();
        let (executor_tx, executor_rx) = mpsc::unbounded_channel();
        let (amygdala_tx, amygdala_rx) = mpsc::unbounded_channel();
        Arc::new(Self {
            user_in_tx,
            user_in_rx: Mutex::new(Some(user_in_rx)),
            chat_tx,
            chat_rx: Mutex::new(Some(chat_rx)),
            thinking_tx,
            thinking_rx: Mutex::new(Some(thinking_rx)),
            log_tx,
            log_rx: Mutex::new(Some(log_rx)),
            neuromod_tx,
            neuromod_rx: Mutex::new(Some(neuromod_rx)),
            plan_tx,
            plan_rx: Mutex::new(Some(plan_rx)),
            executor_tx,
            executor_rx: Mutex::new(Some(executor_rx)),
            amygdala_tx,
            amygdala_rx: Mutex::new(Some(amygdala_rx)),
        })
    }

    /// Take the user-input receiver. Used once, by `TuiSensor`.
    pub async fn take_user_in_rx(&self) -> Option<UnboundedReceiver<String>> {
        self.user_in_rx.lock().await.take()
    }
    /// Take the chat receiver. Used once, by the run loop.
    pub async fn take_chat_rx(&self) -> Option<UnboundedReceiver<String>> {
        self.chat_rx.lock().await.take()
    }
    /// Take the thinking receiver. Used once, by the run loop.
    pub async fn take_thinking_rx(&self) -> Option<UnboundedReceiver<String>> {
        self.thinking_rx.lock().await.take()
    }
    /// Take the log receiver. Used once, by the run loop.
    pub async fn take_log_rx(&self) -> Option<UnboundedReceiver<String>> {
        self.log_rx.lock().await.take()
    }
    pub async fn take_neuromod_rx(&self) -> Option<UnboundedReceiver<NeuromodSnapshot>> {
        self.neuromod_rx.lock().await.take()
    }
    pub async fn take_plan_rx(&self) -> Option<UnboundedReceiver<PlanSnapshot>> {
        self.plan_rx.lock().await.take()
    }
    pub async fn take_executor_rx(&self) -> Option<UnboundedReceiver<ExecutorEntry>> {
        self.executor_rx.lock().await.take()
    }
    pub async fn take_amygdala_rx(&self) -> Option<UnboundedReceiver<AmygdalaEntry>> {
        self.amygdala_rx.lock().await.take()
    }

    /// Convenience: best-effort push of a neuromod snapshot.
    pub fn push_neuromod(&self, snap: NeuromodSnapshot) {
        let _ = self.neuromod_tx.send(snap);
    }
    /// Convenience: best-effort push of a plan snapshot.
    pub fn push_plan(&self, plan: PlanSnapshot) {
        let _ = self.plan_tx.send(plan);
    }
    /// Convenience: best-effort push of an executor entry.
    pub fn push_executor(&self, entry: ExecutorEntry) {
        let _ = self.executor_tx.send(entry);
    }
    /// Convenience: best-effort push of an amygdala entry.
    pub fn push_amygdala(&self, entry: AmygdalaEntry) {
        let _ = self.amygdala_tx.send(entry);
    }
}

// ---------------------------------------------------------------------------
// Sensor
// ---------------------------------------------------------------------------

/// Sensor backed by the TUI's user-input channel. Mirrors `StdinChat`'s
/// `Observation` shape exactly so the cycle can't tell them apart.
pub struct TuiSensor {
    rx: UnboundedReceiver<String>,
    closed: bool,
}

impl TuiSensor {
    pub fn new(rx: UnboundedReceiver<String>) -> Self {
        Self {
            rx,
            closed: false,
        }
    }
}

#[async_trait]
impl Sensor for TuiSensor {
    fn name(&self) -> &str {
        "tui_chat"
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
                source: Some("tui".into()),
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

// ---------------------------------------------------------------------------
// User-message tool wrapper
// ---------------------------------------------------------------------------

/// Drop-in replacement for `UserMessageTool` that also sends the message
/// into the TUI's chat channel. Tool name is unchanged so the parser /
/// registry are oblivious.
pub struct BusUserMessageTool {
    inner: UserMessageTool,
    chat_tx: UnboundedSender<String>,
}

impl BusUserMessageTool {
    pub fn new(bus: Arc<TuiBus>) -> Self {
        Self {
            inner: UserMessageTool::new(),
            chat_tx: bus.chat_tx.clone(),
        }
    }

    /// Exposed for tests so callers can assert on the inner tool's
    /// `last_message` slot without going through the registry.
    pub fn last_message(&self) -> Arc<Mutex<Option<String>>> {
        self.inner.last_message.clone()
    }
}

#[async_trait]
impl Tool for BusUserMessageTool {
    fn name(&self) -> &str {
        "user_message"
    }
    fn description(&self) -> &str {
        self.inner.description()
    }
    fn kind(&self) -> ToolKind {
        self.inner.kind()
    }
    fn args_schema(&self) -> Value {
        self.inner.args_schema()
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        // Push to the chat pane first so the user sees the line even if
        // the inner execute path fails downstream.
        if let Some(text) = args.get("text").and_then(|v| v.as_str()) {
            // Best-effort: ignore send errors (TUI may have shut down).
            let _ = self.chat_tx.send(format!("naomi: {text}"));
            // Also store on the inner tool's slot so `last_message` works.
            *self.inner.last_message.lock().await = Some(text.to_string());
            return Ok(json!({ "delivered": true }));
        }
        // Fall through to the inner tool for the missing-field error path.
        // Note: the inner tool would also `println!` to stdout, which would
        // corrupt the TUI. We only reach this branch when args are
        // malformed; the InvalidArgs error happens before any printing.
        Err(ToolError::InvalidArgs {
            tool: "user_message".into(),
            message: "missing string field 'text'".into(),
        })
    }
}

// ---------------------------------------------------------------------------
// Planner wrapper
// ---------------------------------------------------------------------------

/// Wraps a `Planner` and pushes the free-form thinking prefix (everything
/// before the first `<tool_call>` block) of each response into the TUI
/// thinking pane. Delegates the actual call.
pub struct TappedPlanner<P: Planner + ?Sized> {
    inner: Box<P>,
    thinking_tx: UnboundedSender<String>,
}

impl<P: Planner + ?Sized> TappedPlanner<P> {
    pub fn new(inner: Box<P>, bus: Arc<TuiBus>) -> Self {
        Self {
            inner,
            thinking_tx: bus.thinking_tx.clone(),
        }
    }
}

#[async_trait]
impl<P: Planner + ?Sized> Planner for TappedPlanner<P> {
    async fn propose(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, InferenceError> {
        let resp = self.inner.propose(req).await?;
        let thinking = extract_thinking(&resp.text);
        if !thinking.is_empty() {
            let _ = self.thinking_tx.send(thinking);
        }
        Ok(resp)
    }

    async fn upload_adapter(
        &self,
        naomi_id: naomi_inference::NaomiId,
        name: naomi_inference::AdapterId,
        bytes: bytes::Bytes,
    ) -> Result<(), InferenceError> {
        self.inner.upload_adapter(naomi_id, name, bytes).await
    }

    async fn list_adapters(
        &self,
        naomi_id: naomi_inference::NaomiId,
    ) -> Result<Vec<naomi_inference::AdapterId>, InferenceError> {
        self.inner.list_adapters(naomi_id).await
    }
}

/// Pull out everything before the first `<tool_call>` block, trimmed. If
/// there is no `<tool_call>` marker the whole text is treated as thinking
/// — the planner emitted pure prose (idle tick) and the user should still
/// see what it said.
pub fn extract_thinking(raw: &str) -> String {
    match raw.find("<tool_call>") {
        Some(idx) => raw[..idx].trim().to_string(),
        None => raw.trim().to_string(),
    }
}

// ---------------------------------------------------------------------------
// Tracing layer
// ---------------------------------------------------------------------------

/// Returns a tracing layer that flattens each event into one line of the
/// form `LEVEL target message key=value ...` and pushes it into the
/// TUI's log channel.
pub fn tui_layer<S>(bus: Arc<TuiBus>) -> TuiTracingLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    TuiTracingLayer { bus }
}

pub struct TuiTracingLayer {
    bus: Arc<TuiBus>,
}

impl<S> Layer<S> for TuiTracingLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_event(&self, event: &tracing::Event<'_>, _ctx: TracingContext<'_, S>) {
        let meta = event.metadata();
        let mut visitor = FieldFlattener::default();
        event.record(&mut visitor);
        let message = visitor.message.unwrap_or_default();
        let kvs = if visitor.kvs.is_empty() {
            String::new()
        } else {
            format!(" {}", visitor.kvs.join(" "))
        };
        let line = format!(
            "{level:<5} {target} {msg}{kvs}",
            level = meta.level(),
            target = meta.target(),
            msg = message,
            kvs = kvs,
        );
        let _ = self.bus.log_tx.send(line);
    }
}

#[derive(Default)]
struct FieldFlattener {
    message: Option<String>,
    kvs: Vec<String>,
}

impl tracing::field::Visit for FieldFlattener {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        let formatted = format!("{value:?}");
        if field.name() == "message" {
            self.message = Some(strip_quotes(&formatted));
        } else {
            self.kvs.push(format!("{}={}", field.name(), formatted));
        }
    }
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(value.to_string());
        } else {
            self.kvs.push(format!("{}={}", field.name(), value));
        }
    }
}

fn strip_quotes(s: &str) -> String {
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

// ---------------------------------------------------------------------------
// Run loop — terminal RAII guard
// ---------------------------------------------------------------------------

/// Terminal RAII guard: restores the TTY on drop, including on panic.
/// Pairs `EnableMouseCapture` with `DisableMouseCapture` so wheel events
/// stop being eaten when the TUI exits.
pub struct TerminalGuard {
    terminal: Option<Terminal<CrosstermBackend<Stdout>>>,
}

impl TerminalGuard {
    pub fn new() -> Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;
        Ok(Self {
            terminal: Some(terminal),
        })
    }

    pub fn terminal_mut(&mut self) -> &mut Terminal<CrosstermBackend<Stdout>> {
        self.terminal.as_mut().expect("terminal taken")
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let mut stdout = io::stdout();
        let _ = execute!(stdout, DisableMouseCapture, LeaveAlternateScreen);
        if let Some(mut term) = self.terminal.take() {
            let _ = term.show_cursor();
        }
    }
}

// ---------------------------------------------------------------------------
// Scroll state
// ---------------------------------------------------------------------------

/// One pane's scroll state. `offset` is the number of rows scrolled away
/// from the bottom, in *content* rows (after wrapping is left to ratatui;
/// we approximate with line count). `stuck_to_bottom` snaps to the tail
/// when new content arrives.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScrollState {
    pub offset: usize,
    pub stuck_to_bottom: bool,
}

impl ScrollState {
    pub fn new_stuck() -> Self {
        Self {
            offset: 0,
            stuck_to_bottom: true,
        }
    }

    /// Called when the underlying buffer grew. If we were stuck, stay
    /// stuck (offset stays 0). If we were detached, the offset is in
    /// "rows from bottom" so it preserves what the user is looking at —
    /// no clamp needed unless overshooting.
    pub fn on_content_change(&mut self, total: usize, viewport: usize) {
        if self.stuck_to_bottom {
            self.offset = 0;
            return;
        }
        // Clamp: max scrollback is `total - 1` (don't scroll past the top).
        let max = total.saturating_sub(viewport.max(1));
        if self.offset > max {
            self.offset = max;
        }
    }

    /// Move up by `n` rows. Detaches from bottom.
    pub fn scroll_up(&mut self, n: usize, total: usize, viewport: usize) {
        let max = total.saturating_sub(viewport.max(1));
        self.offset = (self.offset + n).min(max);
        self.stuck_to_bottom = false;
        // Re-attach if we somehow ended up at the bottom (e.g. tiny content).
        if self.offset == 0 {
            self.stuck_to_bottom = true;
        }
    }

    /// Move down by `n` rows. Re-attaches to bottom on hitting 0.
    pub fn scroll_down(&mut self, n: usize) {
        if n >= self.offset {
            self.offset = 0;
            self.stuck_to_bottom = true;
        } else {
            self.offset -= n;
        }
    }

    /// Page up by viewport-minus-one rows.
    pub fn page_up(&mut self, total: usize, viewport: usize) {
        self.scroll_up(viewport.saturating_sub(1).max(1), total, viewport);
    }

    pub fn page_down(&mut self, viewport: usize) {
        self.scroll_down(viewport.saturating_sub(1).max(1));
    }

    /// Snap to the bottom.
    pub fn end(&mut self) {
        self.offset = 0;
        self.stuck_to_bottom = true;
    }
}

/// Compute the (start, end) row indices of the visible window, where
/// `end` is exclusive and `start..end` indexes the content buffer.
pub fn visible_window(total: usize, viewport: usize, offset: usize) -> (usize, usize) {
    if total == 0 || viewport == 0 {
        return (0, 0);
    }
    let viewport = viewport.max(1);
    let max_offset = total.saturating_sub(viewport);
    let off = offset.min(max_offset);
    let end = total.saturating_sub(off);
    let start = end.saturating_sub(viewport);
    (start, end)
}

// ---------------------------------------------------------------------------
// UI state
// ---------------------------------------------------------------------------

/// Which top-level tab is active. `Thinking` is reachable via Ctrl-T
/// only — it is not part of the normal Tab-key cycle.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Tab {
    Main,
    Debug,
    Thinking,
}

/// Which pane within the active tab has focus. Keys + mouse-wheel target
/// the focused pane.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PaneFocus {
    // Main tab.
    Chat,
    Goal,
    ActiveTasks,
    // Debug tab.
    Neuromod,
    Plan,
    Executor,
    Amygdala,
    LastEpisode,
    // Thinking tab.
    Thinking,
}

impl PaneFocus {
    /// Cycle within a tab. Forward order:
    /// main:  Chat -> ActiveTasks -> Goal -> Chat
    /// debug: Neuromod -> Plan -> Executor -> Amygdala -> LastEpisode -> Neuromod
    /// thinking: just Thinking
    fn next(self, tab: Tab, reverse: bool) -> Self {
        match tab {
            Tab::Main => {
                let order = [Self::Chat, Self::ActiveTasks, Self::Goal];
                cycle_through(self, &order, reverse)
            }
            Tab::Debug => {
                let order = [
                    Self::Neuromod,
                    Self::Plan,
                    Self::Executor,
                    Self::Amygdala,
                    Self::LastEpisode,
                ];
                cycle_through(self, &order, reverse)
            }
            Tab::Thinking => Self::Thinking,
        }
    }
}

fn cycle_through(cur: PaneFocus, order: &[PaneFocus], reverse: bool) -> PaneFocus {
    let idx = order.iter().position(|p| *p == cur).unwrap_or(0);
    let len = order.len();
    let new_idx = if reverse {
        (idx + len - 1) % len
    } else {
        (idx + 1) % len
    };
    order[new_idx]
}

const MAX_LINES: usize = 2000;
const MAX_LOG_ROWS: usize = 200;

fn push_capped(buf: &mut Vec<String>, line: String, cap: usize) {
    buf.push(line);
    if buf.len() > cap {
        let drop = buf.len() - cap;
        buf.drain(0..drop);
    }
}

/// Append-only buffer for the executor / amygdala panes, backed by
/// pre-formatted `String` rows. Wrapped in a struct so the run loop and
/// tests share the cap+push behavior.
#[derive(Default, Clone, Debug)]
pub struct LogBuf {
    pub rows: Vec<String>,
    pub cap: usize,
}

impl LogBuf {
    pub fn with_cap(cap: usize) -> Self {
        Self {
            rows: Vec::new(),
            cap,
        }
    }
    pub fn push(&mut self, row: String) {
        push_capped(&mut self.rows, row, self.cap);
    }
}

/// One Episode rendered into the Debug tab's "last episode" pane.
#[derive(Clone, Debug)]
pub struct EpisodeSummary {
    pub tool: String,
    pub reason: String,
    pub outcome_kind: String,
    pub goals_snapshot: String,
    pub input: AmygdalaSignal,
    pub candidate: AmygdalaSignal,
    pub outcome_signal: AmygdalaSignal,
}

/// All visible state for the UI. Lives entirely outside the terminal so
/// it's testable without a tty.
pub struct UiState {
    // Main tab buffers.
    pub chat: Vec<String>,
    /// Latest goals.txt content. Polled from disk by the TUI client; if
    /// the file is unreadable this stays empty and the pane shows an
    /// "(no goals)" placeholder.
    pub goal_text: String,
    // Thinking tab buffer.
    pub thinking: Vec<String>,
    // Debug tab buffers.
    pub neuromod: Option<NeuromodSnapshot>,
    pub plan: Option<PlanSnapshot>,
    pub executor: LogBuf,
    pub amygdala: LogBuf,
    /// Most-recent finalized Episode rendered on the Debug tab.
    pub last_episode: Option<EpisodeSummary>,
    // Per-pane scroll state.
    pub scroll_chat: ScrollState,
    pub scroll_goal: ScrollState,
    pub scroll_active_tasks: ScrollState,
    pub scroll_thinking: ScrollState,
    pub scroll_neuromod: ScrollState,
    pub scroll_plan: ScrollState,
    pub scroll_executor: ScrollState,
    pub scroll_amygdala: ScrollState,
    pub scroll_last_episode: ScrollState,
    // Tab + focus.
    pub tab: Tab,
    pub focus: PaneFocus,
    /// Tab to return to when leaving the Thinking screen via Esc. Set
    /// when entering Thinking so Esc takes you back to where you were.
    pub thinking_return_tab: Tab,
    // Input row.
    pub input: String,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            chat: Vec::new(),
            goal_text: String::new(),
            thinking: Vec::new(),
            neuromod: None,
            plan: None,
            executor: LogBuf::with_cap(MAX_LOG_ROWS),
            amygdala: LogBuf::with_cap(MAX_LOG_ROWS),
            last_episode: None,
            scroll_chat: ScrollState::new_stuck(),
            scroll_goal: ScrollState::new_stuck(),
            scroll_active_tasks: ScrollState::new_stuck(),
            scroll_thinking: ScrollState::new_stuck(),
            scroll_neuromod: ScrollState::new_stuck(),
            scroll_plan: ScrollState::new_stuck(),
            scroll_executor: ScrollState::new_stuck(),
            scroll_amygdala: ScrollState::new_stuck(),
            scroll_last_episode: ScrollState::new_stuck(),
            tab: Tab::Main,
            focus: PaneFocus::Chat,
            thinking_return_tab: Tab::Main,
            input: String::new(),
        }
    }
}

impl UiState {
    /// Switch to the named tab. Resets focus to that tab's first pane.
    /// When jumping to Thinking, remembers where to come back to.
    pub fn set_tab(&mut self, tab: Tab) {
        if matches!(tab, Tab::Thinking) && self.tab != Tab::Thinking {
            self.thinking_return_tab = self.tab;
        }
        self.tab = tab;
        self.focus = match tab {
            Tab::Main => PaneFocus::Chat,
            Tab::Debug => PaneFocus::Neuromod,
            Tab::Thinking => PaneFocus::Thinking,
        };
    }

    /// Cycle focus within the active tab. Reverse=true for Shift+Tab.
    pub fn cycle_focus(&mut self, reverse: bool) {
        self.focus = self.focus.next(self.tab, reverse);
    }

    /// Get a `&mut ScrollState` for the focused pane. Used by key/mouse
    /// handlers to move the right pane's offset.
    pub fn focused_scroll_mut(&mut self) -> &mut ScrollState {
        match self.focus {
            PaneFocus::Chat => &mut self.scroll_chat,
            PaneFocus::Goal => &mut self.scroll_goal,
            PaneFocus::ActiveTasks => &mut self.scroll_active_tasks,
            PaneFocus::Thinking => &mut self.scroll_thinking,
            PaneFocus::Neuromod => &mut self.scroll_neuromod,
            PaneFocus::Plan => &mut self.scroll_plan,
            PaneFocus::Executor => &mut self.scroll_executor,
            PaneFocus::Amygdala => &mut self.scroll_amygdala,
            PaneFocus::LastEpisode => &mut self.scroll_last_episode,
        }
    }

    /// Total row count for the focused pane's content. Used to clamp.
    pub fn focused_total(&self) -> usize {
        match self.focus {
            PaneFocus::Chat => self.chat.len(),
            PaneFocus::Goal => self.goal_text.lines().count().max(1),
            PaneFocus::ActiveTasks => self.active_tasks_row_count(),
            PaneFocus::Thinking => self.thinking.len(),
            PaneFocus::Neuromod => 4, // four-row table; never scrolls usefully
            PaneFocus::Plan => self.plan_row_count(),
            PaneFocus::Executor => self.executor.rows.len(),
            PaneFocus::Amygdala => self.amygdala.rows.len(),
            PaneFocus::LastEpisode => self
                .last_episode
                .as_ref()
                .map(|_| 8) // tool / reason / outcome / goals / 3 readouts / divider
                .unwrap_or(1),
        }
    }

    fn active_tasks_row_count(&self) -> usize {
        match &self.plan {
            Some(p) if p.active => p.steps.len().max(1),
            _ => 1,
        }
    }

    fn plan_row_count(&self) -> usize {
        match &self.plan {
            None => 1,
            Some(p) if !p.active => 1,
            Some(p) => 1 + p.steps.len() * 2,
        }
    }

    // -- ingest -------------------------------------------------------

    pub fn ingest_chat(&mut self, line: String) {
        push_capped(&mut self.chat, line, MAX_LINES);
        if self.scroll_chat.stuck_to_bottom {
            self.scroll_chat.offset = 0;
        }
    }
    pub fn ingest_thinking(&mut self, line: String) {
        push_capped(&mut self.thinking, line, MAX_LINES);
        if self.scroll_thinking.stuck_to_bottom {
            self.scroll_thinking.offset = 0;
        }
    }
    pub fn ingest_log(&mut self, _line: String) {
        // Log pane was retired in favor of dedicated Debug-tab panes; keep
        // the method as a no-op so existing callers in the run-loop /
        // tests don't have to change shape.
    }
    pub fn ingest_neuromod(&mut self, snap: NeuromodSnapshot) {
        self.neuromod = Some(snap);
    }
    /// Update the cached goals.txt content. The TUI client polls disk
    /// on a timer and feeds this; if the file is missing we leave the
    /// previous value in place rather than blank the pane on a transient
    /// read failure.
    pub fn ingest_goal_text(&mut self, text: String) {
        self.goal_text = text;
    }
    /// Replace the most-recent-Episode summary shown on the Debug tab.
    pub fn ingest_episode(&mut self, summary: EpisodeSummary) {
        self.last_episode = Some(summary);
    }
    pub fn ingest_plan(&mut self, plan: PlanSnapshot) {
        self.plan = Some(plan);
        if self.scroll_plan.stuck_to_bottom {
            self.scroll_plan.offset = 0;
        }
    }
    pub fn ingest_executor(&mut self, entry: ExecutorEntry) {
        self.executor.push(format_executor_row(&entry));
        if self.scroll_executor.stuck_to_bottom {
            self.scroll_executor.offset = 0;
        }
    }
    pub fn ingest_amygdala(&mut self, entry: AmygdalaEntry) {
        self.amygdala.push(format_amygdala_row(&entry));
        if self.scroll_amygdala.stuck_to_bottom {
            self.scroll_amygdala.offset = 0;
        }
    }
}

/// Strip control characters that ratatui's wrap can't lay out. Anything
/// in the C0 range except `\t` becomes a space; everything else is kept.
/// Used on user-controlled fields (file paths, queries) before they
/// land in a Line.
fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c == '\t' || (c as u32) < 0x20 || c == '\u{7f}' {
                ' '
            } else {
                c
            }
        })
        .collect()
}

/// Hard cap on any sanitized snippet we put into a row; the trace has
/// the full payload, the pane is just an at-a-glance log.
const SNIPPET_MAX: usize = 80;

fn snippet(s: &str) -> String {
    let clean = sanitize(s);
    if clean.chars().count() <= SNIPPET_MAX {
        clean
    } else {
        let mut head: String = clean.chars().take(SNIPPET_MAX).collect();
        head.push('…');
        head
    }
}

fn format_executor_row(e: &ExecutorEntry) -> String {
    let ts = short_timestamp();
    let lat = e.latency_ms;
    if let Some((kind, msg)) = &e.error {
        return format!(
            "{ts} {tool} ERROR: {kind}: {msg} ({lat}ms)",
            tool = e.tool,
            msg = snippet(msg),
        );
    }
    let summary = summarize_tool_call(&e.tool, &e.args, &e.output);
    format!("{ts} {tool} · {summary} ({lat}ms)", tool = e.tool)
}

/// Per-tool one-liner. Pulls just the few fields a human cares about at
/// a glance; full args/output stay in the trace. Falls back to a
/// generic `ok` when the tool isn't specially handled.
fn summarize_tool_call(tool: &str, args: &Value, output: &Value) -> String {
    match tool {
        "read_doc_chunk" => {
            let path = args.get("file_path").and_then(|v| v.as_str()).unwrap_or("?");
            let next = output.get("next_offset").and_then(|v| v.as_u64()).unwrap_or(0);
            let total = output.get("total_bytes").and_then(|v| v.as_u64()).unwrap_or(0);
            let eof = output.get("eof").and_then(|v| v.as_bool()).unwrap_or(false);
            let extractor = output
                .get("extractor")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let eof_tag = if eof { " eof" } else { "" };
            let ext_tag = if extractor.is_empty() {
                String::new()
            } else {
                format!(" [{extractor}]")
            };
            format!(
                "{path} → {next}/{total}B{eof_tag}{ext_tag}",
                path = snippet(path)
            )
        }
        "list_files" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("?");
            let recursive = args
                .get("recursive")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let pattern = args.get("pattern").and_then(|v| v.as_str());
            let count = output
                .get("total_returned")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let truncated = output
                .get("truncated")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let trunc_tag = if truncated { " (truncated)" } else { "" };
            let rec_tag = if recursive { " *" } else { "" };
            let pat_tag = pattern.map(|p| format!(" [{p}]")).unwrap_or_default();
            format!(
                "{path}{rec_tag}{pat_tag} → {count} entries{trunc_tag}",
                path = snippet(path)
            )
        }
        "deep_recall" => {
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let count = output.get("count").and_then(|v| v.as_u64()).unwrap_or(0);
            format!("\"{q}\" → {count} hits", q = snippet(query))
        }
        "user_message" => {
            let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
            format!("to user: \"{}\"", snippet(text))
        }
        "take_nap" | "start_sleep" => {
            let reason = output
                .get("reason")
                .or_else(|| args.get("reason"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if reason.is_empty() {
                "scheduled".into()
            } else {
                format!("scheduled · {}", snippet(reason))
            }
        }
        _ => match output {
            Value::Object(_) => "ok".into(),
            other => snippet(&other.to_string()),
        },
    }
}

fn format_amygdala_row(e: &AmygdalaEntry) -> String {
    let ts = short_timestamp();
    let hash_prefix = e.state_hash.chars().take(8).collect::<String>();
    format!(
        "{ts} kind={kind} valence={v:+.2} arousal={a:.2} nov={n:.2} irq={i:.2} rnd={r:.4} hash={h}",
        kind = e.kind,
        v = e.signal.valence,
        a = e.signal.arousal,
        n = e.signal.novelty,
        i = e.signal.interrupt_strength,
        r = e.rnd_loss,
        h = hash_prefix,
    )
}

fn short_timestamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs() % 86_400;
    let h = secs / 3600;
    let m = (secs / 60) % 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

// ---------------------------------------------------------------------------
// Key + mouse handling
// ---------------------------------------------------------------------------

/// What happened on this iteration of the input loop. The run loop reacts
/// to `Quit` by exiting; tests use `apply_key` directly to exercise state
/// transitions without a tty.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InputAction {
    /// No state change visible to the run loop.
    None,
    /// User pressed Enter; consume `state.input` and send it.
    Submit,
    /// Esc / Ctrl+C; tear down.
    Quit,
}

/// Apply a single key press to the state. Returns what the run loop
/// should do with the side-effect (submit / quit / nothing).
pub fn apply_key(state: &mut UiState, k: KeyEvent) -> InputAction {
    if k.kind != KeyEventKind::Press {
        return InputAction::None;
    }

    // Vim-style scroll keys fire on read-only panes (everything except
    // the chat pane on Main, which owns the input row). Centralized here
    // so the match arms below stay readable.
    let typing_into_input = state.tab == Tab::Main && state.focus == PaneFocus::Chat;

    match (k.code, k.modifiers) {
        // Ctrl-C always quits. Esc on Thinking returns to the prior tab
        // rather than quitting; Esc elsewhere also quits (existing
        // behavior).
        (KeyCode::Char('c'), KeyModifiers::CONTROL) => InputAction::Quit,
        (KeyCode::Esc, _) => {
            if state.tab == Tab::Thinking {
                state.set_tab(state.thinking_return_tab);
                InputAction::None
            } else {
                InputAction::Quit
            }
        }
        // Ctrl-T jumps to the Thinking tab from anywhere.
        (KeyCode::Char('t'), KeyModifiers::CONTROL) => {
            state.set_tab(Tab::Thinking);
            InputAction::None
        }
        // Ctrl-D toggles Main↔Debug. Preserved from the prior layout —
        // some terminals don't pass Ctrl+digit cleanly, so this is the
        // reliable two-tab toggle.
        (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
            let target = match state.tab {
                Tab::Main => Tab::Debug,
                Tab::Debug => Tab::Main,
                Tab::Thinking => Tab::Main,
            };
            state.set_tab(target);
            InputAction::None
        }
        // 1 / 2 / 3 direct nav. Only fire when not typing into the input.
        (KeyCode::Char('1'), _) if !typing_into_input => {
            state.set_tab(Tab::Main);
            InputAction::None
        }
        (KeyCode::Char('2'), _) if !typing_into_input => {
            state.set_tab(Tab::Debug);
            InputAction::None
        }
        (KeyCode::Char('3'), _) if !typing_into_input => {
            state.set_tab(Tab::Thinking);
            InputAction::None
        }
        (KeyCode::Tab, m) if m.contains(KeyModifiers::SHIFT) => {
            state.cycle_focus(true);
            InputAction::None
        }
        (KeyCode::BackTab, _) => {
            state.cycle_focus(true);
            InputAction::None
        }
        (KeyCode::Tab, _) => {
            state.cycle_focus(false);
            InputAction::None
        }
        // Arrow keys scroll the focused pane regardless of context —
        // they don't conflict with text input.
        (KeyCode::Up, _) => {
            let total = state.focused_total();
            state.focused_scroll_mut().scroll_up(1, total, 10);
            InputAction::None
        }
        (KeyCode::Down, _) => {
            state.focused_scroll_mut().scroll_down(1);
            InputAction::None
        }
        // Vim keys: only fire when focus is on a read-only pane so they
        // don't swallow text on the chat pane. j/k = single line,
        // Ctrl-d/Ctrl-u = half-page, gg/G = top/bottom (Home/End),
        // h/l = horizontal alias for prev/next pane (Tab/BackTab).
        (KeyCode::Char('k'), m)
            if !typing_into_input && !m.contains(KeyModifiers::CONTROL) =>
        {
            let total = state.focused_total();
            state.focused_scroll_mut().scroll_up(1, total, 10);
            InputAction::None
        }
        (KeyCode::Char('j'), m)
            if !typing_into_input && !m.contains(KeyModifiers::CONTROL) =>
        {
            state.focused_scroll_mut().scroll_down(1);
            InputAction::None
        }
        (KeyCode::Char('h'), m)
            if !typing_into_input && !m.contains(KeyModifiers::CONTROL) =>
        {
            state.cycle_focus(true);
            InputAction::None
        }
        (KeyCode::Char('l'), m)
            if !typing_into_input && !m.contains(KeyModifiers::CONTROL) =>
        {
            state.cycle_focus(false);
            InputAction::None
        }
        (KeyCode::Char('G'), m) if !typing_into_input && !m.contains(KeyModifiers::CONTROL) => {
            state.focused_scroll_mut().end();
            InputAction::None
        }
        (KeyCode::Char('g'), m) if !typing_into_input && !m.contains(KeyModifiers::CONTROL) => {
            // Single 'g' jumps to top — `gg` would need a small key-sequence
            // tracker; keeping it as one-keystroke for simplicity.
            let total = state.focused_total();
            let s = state.focused_scroll_mut();
            s.scroll_up(total, total, 1);
            InputAction::None
        }
        (KeyCode::PageUp, _) => {
            let total = state.focused_total();
            let s = state.focused_scroll_mut();
            s.page_up(total, 10);
            InputAction::None
        }
        (KeyCode::PageDown, _) => {
            let s = state.focused_scroll_mut();
            s.page_down(10);
            InputAction::None
        }
        (KeyCode::End, _) => {
            state.focused_scroll_mut().end();
            InputAction::None
        }
        (KeyCode::Home, _) => {
            let total = state.focused_total();
            let s = state.focused_scroll_mut();
            s.scroll_up(total, total, 1);
            InputAction::None
        }
        // Enter submits when the chat pane has focus on Main; on
        // read-only panes Enter is a no-op (pressing Enter to "interact"
        // with a result row could be a future enhancement).
        (KeyCode::Enter, _) if typing_into_input => InputAction::Submit,
        (KeyCode::Backspace, _) if typing_into_input => {
            state.input.pop();
            InputAction::None
        }
        // Catch-all: only typed characters land in the input box, and
        // only when the chat pane has focus on Main. On any other pane
        // typed characters are silently dropped (they'd have already
        // been intercepted above if they were navigation keys).
        (KeyCode::Char(c), m)
            if typing_into_input && !m.contains(KeyModifiers::CONTROL) =>
        {
            state.input.push(c);
            InputAction::None
        }
        _ => InputAction::None,
    }
}

/// Apply a mouse event. Mouse wheel scrolls the focused pane.
pub fn apply_mouse(state: &mut UiState, m: MouseEvent) {
    match m.kind {
        MouseEventKind::ScrollUp => {
            let total = state.focused_total();
            state.focused_scroll_mut().scroll_up(3, total, 10);
        }
        MouseEventKind::ScrollDown => {
            state.focused_scroll_mut().scroll_down(3);
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Run loop
// ---------------------------------------------------------------------------

/// Owns the terminal, draws on each tick, polls keyboard, drains inbound
/// channels, sends user input out, and signals shutdown via the
/// `LifecycleHandle` on Ctrl+C / Esc.
pub async fn run_tui(bus: Arc<TuiBus>, lifecycle: LifecycleHandle) -> Result<()> {
    let mut chat_rx = bus.take_chat_rx().await.expect("chat rx already taken");
    let mut thinking_rx = bus
        .take_thinking_rx()
        .await
        .expect("thinking rx already taken");
    let mut log_rx = bus.take_log_rx().await.expect("log rx already taken");
    let mut neuromod_rx = bus
        .take_neuromod_rx()
        .await
        .expect("neuromod rx already taken");
    let mut plan_rx = bus.take_plan_rx().await.expect("plan rx already taken");
    let mut executor_rx = bus
        .take_executor_rx()
        .await
        .expect("executor rx already taken");
    let mut amygdala_rx = bus
        .take_amygdala_rx()
        .await
        .expect("amygdala rx already taken");

    let mut guard = TerminalGuard::new()?;
    let mut state = UiState::default();

    loop {
        // Drain inbound channels non-blocking.
        while let Ok(line) = chat_rx.try_recv() {
            state.ingest_chat(line);
        }
        while let Ok(line) = thinking_rx.try_recv() {
            state.ingest_thinking(line);
        }
        while let Ok(line) = log_rx.try_recv() {
            state.ingest_log(line);
        }
        while let Ok(snap) = neuromod_rx.try_recv() {
            state.ingest_neuromod(snap);
        }
        while let Ok(plan) = plan_rx.try_recv() {
            state.ingest_plan(plan);
        }
        while let Ok(entry) = executor_rx.try_recv() {
            state.ingest_executor(entry);
        }
        while let Ok(entry) = amygdala_rx.try_recv() {
            state.ingest_amygdala(entry);
        }

        // Draw.
        guard.terminal_mut().draw(|f| draw(f, &state))?;

        // Poll input with a small timeout. crossterm's poll is blocking on
        // the OS thread; spawn_blocking keeps tokio cooperative.
        let evt = tokio::task::spawn_blocking(|| -> io::Result<Option<CtEvent>> {
            if event::poll(Duration::from_millis(20))? {
                return Ok(Some(event::read()?));
            }
            Ok(None)
        })
        .await
        .map_err(|e| anyhow::anyhow!("tui input poll join error: {e}"))??;

        match evt {
            Some(CtEvent::Key(k)) => match apply_key(&mut state, k) {
                InputAction::Quit => {
                    lifecycle.request(LifecycleSignal::Shutdown);
                    return Ok(());
                }
                InputAction::Submit => {
                    let line = std::mem::take(&mut state.input);
                    if !line.is_empty() {
                        state.ingest_chat(format!("user: {line}"));
                        let _ = bus.user_in_tx.send(line);
                    }
                }
                InputAction::None => {}
            },
            Some(CtEvent::Mouse(m)) => apply_mouse(&mut state, m),
            _ => {}
        }

        // Yield so the pump and other tasks make progress.
        tokio::task::yield_now().await;
    }
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

pub fn draw(f: &mut ratatui::Frame, state: &UiState) {
    let size = f.area();

    // Outer split: tab strip | body | input row. Thinking tab hides the
    // input row since it's a read-only inspect surface.
    let show_input = state.tab != Tab::Thinking;
    let constraints: Vec<Constraint> = if show_input {
        vec![Constraint::Length(3), Constraint::Min(5), Constraint::Length(3)]
    } else {
        vec![Constraint::Length(3), Constraint::Min(5)]
    };
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(size);

    draw_tabs(f, outer[0], state);

    match state.tab {
        Tab::Main => draw_main_tab(f, outer[1], state),
        Tab::Debug => draw_debug_tab(f, outer[1], state),
        Tab::Thinking => draw_thinking_tab(f, outer[1], state),
    }

    if show_input {
        render_input(f, outer[2], &state.input);
    }
}

fn draw_tabs(f: &mut ratatui::Frame, area: Rect, state: &UiState) {
    // Split the strip into tabs (left) + status (right). Status carries
    // mode + arousal + context_pressure so it's always visible regardless
    // of which tab is active.
    let split = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(20), Constraint::Length(40)])
        .split(area);

    // Thinking is reachable via Ctrl-T but doesn't appear in the strip —
    // it's a peek surface, not a workflow tab. Highlight Main when
    // Thinking is active so the user has a visual anchor.
    let titles = vec![Line::from("main"), Line::from("debug")];
    let selected = match state.tab {
        Tab::Main | Tab::Thinking => 0,
        Tab::Debug => 1,
    };
    let title = match state.tab {
        Tab::Thinking => "naomi (Ctrl-T: thinking)",
        _ => "naomi",
    };
    let tabs = Tabs::new(titles)
        .block(Block::default().borders(Borders::ALL).title(title))
        .select(selected)
        .highlight_style(
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        );
    f.render_widget(tabs, split[0]);

    // Status block on the right.
    let status_text = format_status_line(state);
    let status_para = Paragraph::new(status_text)
        .alignment(Alignment::Right)
        .block(Block::default().borders(Borders::ALL).title("status"));
    f.render_widget(status_para, split[1]);
}

fn format_status_line(state: &UiState) -> String {
    let snap = state.neuromod.as_ref();
    let mode = snap
        .map(|s| match s.mode {
            naomi_trace::Mode::Wake => "wake",
            naomi_trace::Mode::Nap => "nap",
            naomi_trace::Mode::Sleep => "sleep",
        })
        .unwrap_or("?");
    let arousal = snap.map(|s| s.arousal).unwrap_or(0.0);
    let pressure = snap.map(|s| s.context_pressure).unwrap_or(0.0);
    format!("mode: {mode} | arousal: {arousal:.2} | pressure: {pressure:.2}")
}

fn draw_main_tab(f: &mut ratatui::Frame, area: Rect, state: &UiState) {
    // Left ~70% = chat; right ~30% split vertically: goal (top 1/3) +
    // active tasks (bottom 2/3). The chat pane is the focus of the
    // Main view; goal / active tasks are passive context.
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(70), Constraint::Percentage(30)])
        .split(area);

    render_chat_pane(
        f,
        cols[0],
        &state.chat,
        &state.scroll_chat,
        state.focus == PaneFocus::Chat,
    );

    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(6), Constraint::Min(5)])
        .split(cols[1]);

    render_goal_pane(f, right[0], state, state.focus == PaneFocus::Goal);
    render_active_tasks_pane(
        f,
        right[1],
        state,
        state.focus == PaneFocus::ActiveTasks,
    );
}

fn draw_thinking_tab(f: &mut ratatui::Frame, area: Rect, state: &UiState) {
    render_lines_pane(
        f,
        area,
        "thinking (Esc: back)",
        &state.thinking,
        &state.scroll_thinking,
        true,
    );
}

fn draw_debug_tab(f: &mut ratatui::Frame, area: Rect, state: &UiState) {
    // 2x3 grid: top row neuromod | plan | last_episode; bottom row
    // executor | amygdala | (empty filler).
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(area);
    let top = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(33),
            Constraint::Percentage(33),
            Constraint::Percentage(34),
        ])
        .split(rows[0]);
    let bot = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[1]);

    render_neuromod_pane(f, top[0], state, state.focus == PaneFocus::Neuromod);
    render_plan_pane(f, top[1], state, state.focus == PaneFocus::Plan);
    render_last_episode_pane(
        f,
        top[2],
        state,
        state.focus == PaneFocus::LastEpisode,
    );
    render_lines_pane(
        f,
        bot[0],
        "executor",
        &state.executor.rows,
        &state.scroll_executor,
        state.focus == PaneFocus::Executor,
    );
    render_lines_pane(
        f,
        bot[1],
        "amygdala",
        &state.amygdala.rows,
        &state.scroll_amygdala,
        state.focus == PaneFocus::Amygdala,
    );
}

/// Chat pane: same scroll mechanics as `render_lines_pane`, but colors
/// the role prefix and inserts a blank line between turns so the eye
/// can pick out who said what.
fn render_chat_pane(
    f: &mut ratatui::Frame,
    area: Rect,
    lines: &[String],
    scroll: &ScrollState,
    focused: bool,
) {
    let block = focused_block("chat", focused);
    let inner_h = area.height.saturating_sub(2) as usize;
    let total = lines.len();
    let (start, end) = visible_window(total, inner_h.max(1), scroll.offset);
    let suffix = if scroll.stuck_to_bottom { "" } else { " [scroll]" };
    let block = block.title(format!("chat{suffix}"));

    let mut visible: Vec<Line> = Vec::with_capacity((end - start) * 2);
    let mut last_role: Option<&str> = None;
    for raw in lines[start..end].iter() {
        let (role, body) = if let Some(rest) = raw.strip_prefix("user: ") {
            (Some("user"), rest)
        } else if let Some(rest) = raw.strip_prefix("naomi: ") {
            (Some("naomi"), rest)
        } else {
            (None, raw.as_str())
        };
        // Blank line between turns (after the first one).
        if last_role.is_some() && role != last_role {
            visible.push(Line::from(""));
        }
        last_role = role;

        match role {
            Some("user") => {
                let prefix = Span::styled(
                    "you ▏ ",
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                );
                visible.push(Line::from(vec![prefix, Span::raw(body.to_string())]));
            }
            Some("naomi") => {
                let prefix = Span::styled(
                    "naomi ▏ ",
                    Style::default()
                        .fg(Color::LightGreen)
                        .add_modifier(Modifier::BOLD),
                );
                visible.push(Line::from(vec![prefix, Span::raw(body.to_string())]));
            }
            _ => visible.push(Line::from(raw.as_str())),
        }
    }

    let p = Paragraph::new(visible).block(block).wrap(Wrap { trim: false });
    f.render_widget(p, area);
}

fn render_lines_pane(
    f: &mut ratatui::Frame,
    area: Rect,
    title: &str,
    lines: &[String],
    scroll: &ScrollState,
    focused: bool,
) {
    let block = focused_block(title, focused);
    let inner_h = area.height.saturating_sub(2) as usize;
    let total = lines.len();
    let (start, end) = visible_window(total, inner_h.max(1), scroll.offset);
    let suffix = if scroll.stuck_to_bottom { "" } else { " [scroll]" };
    let title_full = format!("{title}{suffix}");
    let block = block.title(title_full);
    let visible: Vec<Line> = lines[start..end]
        .iter()
        .map(|s| Line::from(s.as_str()))
        .collect();
    let p = Paragraph::new(visible).block(block).wrap(Wrap { trim: false });
    f.render_widget(p, area);
}

fn render_neuromod_pane(f: &mut ratatui::Frame, area: Rect, state: &UiState, focused: bool) {
    let block = focused_block("neuromod", focused);
    let lines: Vec<Line> = match &state.neuromod {
        None => vec![Line::from("(no snapshot yet)")],
        Some(s) => {
            let mode = match s.mode {
                naomi_trace::Mode::Wake => "wake",
                naomi_trace::Mode::Nap => "nap",
                naomi_trace::Mode::Sleep => "sleep",
            };
            vec![
                Line::from(format!("arousal:          {:.2}", s.arousal)),
                Line::from(format!("mode:             {mode}")),
                Line::from(format!("context_pressure: {:.2}", s.context_pressure)),
            ]
        }
    };
    let p = Paragraph::new(lines).block(block).wrap(Wrap { trim: false });
    f.render_widget(p, area);
}

fn render_plan_pane(f: &mut ratatui::Frame, area: Rect, state: &UiState, focused: bool) {
    let block = focused_block("plan", focused);
    let mut lines: Vec<Line> = Vec::new();
    match &state.plan {
        None => lines.push(Line::from("(no active plan)")),
        Some(p) if !p.active => lines.push(Line::from("(no active plan)")),
        Some(p) => {
            for (i, (action, reason)) in p.steps.iter().enumerate() {
                let marker = if i == p.cursor { "[->]" } else { "    " };
                lines.push(Line::from(format!("{marker} {i}: {action}")));
                lines.push(Line::from(format!("     reason: {reason}")));
            }
        }
    }
    let inner_h = area.height.saturating_sub(2) as usize;
    let (start, end) = visible_window(lines.len(), inner_h.max(1), state.scroll_plan.offset);
    let visible = lines[start..end].to_vec();
    let p = Paragraph::new(visible).block(block).wrap(Wrap { trim: false });
    f.render_widget(p, area);
}

fn render_goal_pane(f: &mut ratatui::Frame, area: Rect, state: &UiState, focused: bool) {
    let block = focused_block("goal", focused);
    let lines: Vec<Line> = if state.goal_text.trim().is_empty() {
        vec![Line::from("(no goals)")]
    } else {
        state
            .goal_text
            .lines()
            .map(|s| Line::from(s.to_string()))
            .collect()
    };
    let inner_h = area.height.saturating_sub(2) as usize;
    let (start, end) = visible_window(lines.len(), inner_h.max(1), state.scroll_goal.offset);
    let visible = lines[start..end].to_vec();
    let p = Paragraph::new(visible).block(block).wrap(Wrap { trim: false });
    f.render_widget(p, area);
}

fn render_active_tasks_pane(
    f: &mut ratatui::Frame,
    area: Rect,
    state: &UiState,
    focused: bool,
) {
    let block = focused_block("active tasks", focused);
    let mut lines: Vec<Line> = Vec::new();
    match &state.plan {
        Some(p) if p.active && !p.steps.is_empty() => {
            for (i, (action, _reason)) in p.steps.iter().enumerate() {
                let marker = if i < p.cursor {
                    "✓"
                } else if i == p.cursor {
                    "→"
                } else {
                    "·"
                };
                lines.push(Line::from(format!("{marker} {action}")));
            }
        }
        _ => lines.push(Line::from("(idle)")),
    }
    let inner_h = area.height.saturating_sub(2) as usize;
    let (start, end) = visible_window(
        lines.len(),
        inner_h.max(1),
        state.scroll_active_tasks.offset,
    );
    let visible = lines[start..end].to_vec();
    let p = Paragraph::new(visible).block(block).wrap(Wrap { trim: false });
    f.render_widget(p, area);
}

fn render_last_episode_pane(
    f: &mut ratatui::Frame,
    area: Rect,
    state: &UiState,
    focused: bool,
) {
    let block = focused_block("last episode", focused);
    let lines: Vec<Line> = match &state.last_episode {
        None => vec![Line::from("(no episodes yet)")],
        Some(ep) => {
            let fmt_sig = |s: &AmygdalaSignal| {
                format!(
                    "v={:+.2} a={:+.2} n={:+.2} i={:+.2}",
                    s.valence, s.arousal, s.novelty, s.interrupt_strength
                )
            };
            let mut v = vec![
                Line::from(format!("tool:    {}", ep.tool)),
                Line::from(format!("reason:  {}", truncate(&ep.reason, 80))),
                Line::from(format!("outcome: {}", ep.outcome_kind)),
                Line::from(format!("goals:   {}", truncate(&ep.goals_snapshot, 80))),
                Line::from(""),
                Line::from(format!("input:     {}", fmt_sig(&ep.input))),
                Line::from(format!("candidate: {}", fmt_sig(&ep.candidate))),
                Line::from(format!("outcome:   {}", fmt_sig(&ep.outcome_signal))),
            ];
            // Pad to fixed row count for predictable scrolling.
            while v.len() < 8 {
                v.push(Line::from(""));
            }
            v
        }
    };
    let inner_h = area.height.saturating_sub(2) as usize;
    let (start, end) = visible_window(
        lines.len(),
        inner_h.max(1),
        state.scroll_last_episode.offset,
    );
    let visible = lines[start..end].to_vec();
    let p = Paragraph::new(visible).block(block).wrap(Wrap { trim: false });
    f.render_widget(p, area);
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let head: String = s.chars().take(max).collect();
        format!("{head}…")
    }
}

fn focused_block(title: &str, focused: bool) -> Block<'_> {
    let mut b = Block::default().borders(Borders::ALL).title(title);
    if focused {
        b = b.border_style(
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        );
    }
    b
}

fn render_input(f: &mut ratatui::Frame, area: Rect, input: &str) {
    let block = Block::default().borders(Borders::ALL);
    let span = Span::styled(
        format!("> {input}"),
        Style::default().add_modifier(Modifier::BOLD),
    );
    let p = Paragraph::new(Line::from(span)).block(block);
    f.render_widget(p, area);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseEvent};
    use naomi_inference::{
        ChatCompletionRequest, ChatCompletionResponse, InferenceError, NaomiId, Planner, Usage,
    };
    use naomi_trace::{Action, Mode, PlanId, Plan as TracePlan, Step};
    use serde_json::json;

    fn key_press(code: KeyCode, mods: KeyModifiers) -> KeyEvent {
        let mut k = KeyEvent::new(code, mods);
        k.kind = KeyEventKind::Press;
        k
    }

    fn mouse(kind: MouseEventKind) -> MouseEvent {
        MouseEvent {
            kind,
            column: 0,
            row: 0,
            modifiers: KeyModifiers::empty(),
        }
    }

    #[tokio::test]
    async fn bus_user_message_tool_pushes_to_chat_and_stores_last_message() {
        let bus = TuiBus::new();
        let tool = BusUserMessageTool::new(bus.clone());
        let last = tool.last_message();

        let result = tool
            .execute(json!({ "text": "hello world" }))
            .await
            .expect("execute ok");
        assert_eq!(result, json!({ "delivered": true }));

        // last_message slot stores the text.
        assert_eq!(last.lock().await.clone(), Some("hello world".to_string()));

        // Chat channel received the prefixed line.
        let mut chat_rx = bus.take_chat_rx().await.expect("chat rx");
        let line = chat_rx.try_recv().expect("chat line present");
        assert_eq!(line, "naomi: hello world");
    }

    #[tokio::test]
    async fn bus_user_message_tool_rejects_missing_text() {
        let bus = TuiBus::new();
        let tool = BusUserMessageTool::new(bus.clone());
        let err = tool.execute(json!({})).await.unwrap_err();
        match err {
            ToolError::InvalidArgs { tool, .. } => assert_eq!(tool, "user_message"),
            other => panic!("expected InvalidArgs, got {other:?}"),
        }
    }

    struct FixedPlanner {
        text: String,
    }

    #[async_trait]
    impl Planner for FixedPlanner {
        async fn propose(
            &self,
            _req: ChatCompletionRequest,
        ) -> Result<ChatCompletionResponse, InferenceError> {
            Ok(ChatCompletionResponse {
                text: self.text.clone(),
                structured: None,
                tool_calls: Vec::new(),
                usage: Usage::default(),
            })
        }
    }

    #[tokio::test]
    async fn tapped_planner_extracts_thinking_prefix() {
        let bus = TuiBus::new();
        let planner: Box<dyn Planner> = Box::new(FixedPlanner {
            text: "I think about X.\n\n<tool_call>{\"name\":\"x\",\"arguments\":{}}</tool_call>"
                .into(),
        });
        let tapped = TappedPlanner::new(planner, bus.clone());

        let req = ChatCompletionRequest {
            naomi_id: NaomiId::new(),
            adapter_id: None,
            system: String::new(),
            messages: Vec::new(),
            response_schema: None,
            tools: Vec::new(),
            sampling: Default::default(),
        };
        let _ = tapped.propose(req).await.unwrap();

        let mut thinking_rx = bus.take_thinking_rx().await.expect("thinking rx");
        let line = thinking_rx.try_recv().expect("thinking line present");
        assert_eq!(line, "I think about X.");
    }

    #[test]
    fn extract_thinking_handles_no_tool_call_tag() {
        let raw = "the model emitted pure prose this tick";
        assert_eq!(extract_thinking(raw), "the model emitted pure prose this tick");
    }

    #[test]
    fn extract_thinking_trims_whitespace() {
        let raw = "  thoughts here  \n\n<tool_call>{\"name\":\"x\",\"arguments\":{}}</tool_call>";
        assert_eq!(extract_thinking(raw), "thoughts here");
    }

    #[tokio::test]
    async fn tui_sensor_wraps_received_string_as_chat_observation() {
        let bus = TuiBus::new();
        let rx = bus.take_user_in_rx().await.expect("user rx");
        let mut sensor = TuiSensor::new(rx);

        // Empty: poll returns None.
        assert!(sensor.poll().await.unwrap().is_none());

        // Push a line through the bus.
        bus.user_in_tx.send("hi naomi".to_string()).unwrap();
        let obs = sensor.poll().await.unwrap().expect("observation");
        assert_eq!(obs.channel, "chat");
        assert_eq!(
            obs.raw.get("text").and_then(|v| v.as_str()),
            Some("hi naomi")
        );
        assert_eq!(obs.source.as_deref(), Some("tui"));
    }

    // --- new tests --------------------------------------------------------

    #[test]
    fn visible_window_returns_tail_when_offset_zero() {
        let (s, e) = visible_window(10, 3, 0);
        assert_eq!((s, e), (7, 10));
    }

    #[test]
    fn visible_window_clamps_offset() {
        let (s, e) = visible_window(5, 3, 999);
        assert_eq!((s, e), (0, 3));
    }

    #[test]
    fn visible_window_handles_empty() {
        assert_eq!(visible_window(0, 5, 0), (0, 0));
        assert_eq!(visible_window(5, 0, 0), (0, 0));
    }

    #[test]
    fn scroll_state_scroll_up_detaches_from_bottom() {
        let mut s = ScrollState::new_stuck();
        s.scroll_up(3, 100, 10);
        assert_eq!(s.offset, 3);
        assert!(!s.stuck_to_bottom);
    }

    #[test]
    fn scroll_state_scroll_down_to_zero_re_attaches() {
        let mut s = ScrollState {
            offset: 5,
            stuck_to_bottom: false,
        };
        s.scroll_down(5);
        assert_eq!(s.offset, 0);
        assert!(s.stuck_to_bottom);
    }

    #[test]
    fn scroll_state_clamps_offset_to_max() {
        let mut s = ScrollState::new_stuck();
        s.scroll_up(1000, 20, 10);
        // max_offset = total - viewport = 20 - 10 = 10.
        assert_eq!(s.offset, 10);
    }

    #[test]
    fn scroll_state_on_content_change_stuck_resets_offset() {
        let mut s = ScrollState {
            offset: 0,
            stuck_to_bottom: true,
        };
        s.on_content_change(50, 10);
        assert_eq!(s.offset, 0);
    }

    #[test]
    fn scroll_state_on_content_change_detached_clamps() {
        let mut s = ScrollState {
            offset: 100,
            stuck_to_bottom: false,
        };
        s.on_content_change(20, 10);
        assert_eq!(s.offset, 10); // 20-10
    }

    #[test]
    fn scroll_state_end_re_attaches() {
        let mut s = ScrollState {
            offset: 7,
            stuck_to_bottom: false,
        };
        s.end();
        assert_eq!(s.offset, 0);
        assert!(s.stuck_to_bottom);
    }

    #[test]
    fn ingest_chat_keeps_offset_zero_when_stuck() {
        let mut state = UiState::default();
        for i in 0..50 {
            state.ingest_chat(format!("line {i}"));
        }
        assert_eq!(state.scroll_chat.offset, 0);
        assert!(state.scroll_chat.stuck_to_bottom);
    }

    #[test]
    fn ctrl_d_toggles_between_main_and_debug() {
        let mut state = UiState::default();
        assert_eq!(state.tab, Tab::Main);
        assert_eq!(state.focus, PaneFocus::Chat);
        let _ = apply_key(&mut state, key_press(KeyCode::Char('d'), KeyModifiers::CONTROL));
        assert_eq!(state.tab, Tab::Debug);
        assert_eq!(state.focus, PaneFocus::Neuromod);
        let _ = apply_key(&mut state, key_press(KeyCode::Char('d'), KeyModifiers::CONTROL));
        assert_eq!(state.tab, Tab::Main);
        assert_eq!(state.focus, PaneFocus::Chat);
    }

    #[test]
    fn tab_cycles_focus_within_active_tab() {
        let mut state = UiState::default();
        // main tab order: Chat -> ActiveTasks -> Goal -> Chat
        let _ = apply_key(&mut state, key_press(KeyCode::Tab, KeyModifiers::empty()));
        assert_eq!(state.focus, PaneFocus::ActiveTasks);
        let _ = apply_key(&mut state, key_press(KeyCode::Tab, KeyModifiers::empty()));
        assert_eq!(state.focus, PaneFocus::Goal);
        let _ = apply_key(&mut state, key_press(KeyCode::Tab, KeyModifiers::empty()));
        assert_eq!(state.focus, PaneFocus::Chat);
        // shift+tab walks backward.
        let _ = apply_key(&mut state, key_press(KeyCode::BackTab, KeyModifiers::empty()));
        assert_eq!(state.focus, PaneFocus::Goal);
    }

    #[test]
    fn ctrl_t_jumps_to_thinking_and_esc_returns() {
        let mut state = UiState::default();
        assert_eq!(state.tab, Tab::Main);
        let _ = apply_key(&mut state, key_press(KeyCode::Char('t'), KeyModifiers::CONTROL));
        assert_eq!(state.tab, Tab::Thinking);
        // Esc on Thinking returns to the prior tab, doesn't quit.
        let action = apply_key(&mut state, key_press(KeyCode::Esc, KeyModifiers::empty()));
        assert_eq!(action, InputAction::None);
        assert_eq!(state.tab, Tab::Main);
    }

    #[test]
    fn vim_keys_scroll_when_focus_is_not_on_chat() {
        let mut state = UiState::default();
        let _ = apply_key(&mut state, key_press(KeyCode::Char('d'), KeyModifiers::CONTROL));
        // Push enough rows that the default 10-line viewport leaves room
        // to scroll up.
        for i in 0..50 {
            state.executor.push(format!("row {i}"));
        }
        // Focus executor (3rd in cycle: Neuromod -> Plan -> Executor)
        let _ = apply_key(&mut state, key_press(KeyCode::Tab, KeyModifiers::empty()));
        let _ = apply_key(&mut state, key_press(KeyCode::Tab, KeyModifiers::empty()));
        assert_eq!(state.focus, PaneFocus::Executor);
        let _ = apply_key(&mut state, key_press(KeyCode::Char('k'), KeyModifiers::empty()));
        assert!(state.scroll_executor.offset > 0);
    }

    #[test]
    fn arrow_keys_scroll_focused_pane_on_either_tab() {
        let mut state = UiState::default();
        for i in 0..50 {
            state.ingest_chat(format!("line {i}"));
        }
        // Chat tab: arrow Up scrolls the chat pane.
        let _ = apply_key(&mut state, key_press(KeyCode::Up, KeyModifiers::empty()));
        assert!(state.scroll_chat.offset > 0);
        let _ = apply_key(&mut state, key_press(KeyCode::Down, KeyModifiers::empty()));
        assert_eq!(state.scroll_chat.offset, 0);
    }

    #[test]
    fn jk_routes_to_input_on_chat_and_to_scroll_on_debug() {
        let mut state = UiState::default();

        // On Chat tab, 'j' / 'k' fall through to the input typing path.
        let _ = apply_key(&mut state, key_press(KeyCode::Char('k'), KeyModifiers::empty()));
        let _ = apply_key(&mut state, key_press(KeyCode::Char('j'), KeyModifiers::empty()));
        assert_eq!(state.input, "kj");
        state.input.clear();

        // On Debug tab they don't reach the input — they're scroll keys.
        // (Whether the focused pane has scrollable content is a separate
        // concern; the routing is the contract here.)
        let _ = apply_key(&mut state, key_press(KeyCode::Char('d'), KeyModifiers::CONTROL));
        let _ = apply_key(&mut state, key_press(KeyCode::Char('k'), KeyModifiers::empty()));
        let _ = apply_key(&mut state, key_press(KeyCode::Char('j'), KeyModifiers::empty()));
        assert_eq!(state.input, "");
    }

    #[test]
    fn enter_returns_submit_action() {
        let mut state = UiState::default();
        state.input.push_str("hello");
        let act = apply_key(&mut state, key_press(KeyCode::Enter, KeyModifiers::empty()));
        assert_eq!(act, InputAction::Submit);
    }

    #[test]
    fn esc_returns_quit_action() {
        let mut state = UiState::default();
        let act = apply_key(&mut state, key_press(KeyCode::Esc, KeyModifiers::empty()));
        assert_eq!(act, InputAction::Quit);
    }

    #[test]
    fn typing_appends_to_input() {
        let mut state = UiState::default();
        let _ = apply_key(&mut state, key_press(KeyCode::Char('a'), KeyModifiers::empty()));
        let _ = apply_key(&mut state, key_press(KeyCode::Char('b'), KeyModifiers::empty()));
        let _ = apply_key(&mut state, key_press(KeyCode::Backspace, KeyModifiers::empty()));
        assert_eq!(state.input, "a");
    }

    #[test]
    fn mouse_wheel_scrolls_focused_pane() {
        let mut state = UiState::default();
        for i in 0..50 {
            state.ingest_chat(format!("line {i}"));
        }
        // Focus is Chat by default. ScrollUp should detach.
        apply_mouse(&mut state, mouse(MouseEventKind::ScrollUp));
        assert!(!state.scroll_chat.stuck_to_bottom);
        assert!(state.scroll_chat.offset > 0);
        // Scrolling all the way down re-attaches.
        for _ in 0..20 {
            apply_mouse(&mut state, mouse(MouseEventKind::ScrollDown));
        }
        assert!(state.scroll_chat.stuck_to_bottom);
        assert_eq!(state.scroll_chat.offset, 0);
    }

    #[test]
    fn ingest_neuromod_replaces_in_place() {
        let mut state = UiState::default();
        assert!(state.neuromod.is_none());
        state.ingest_neuromod(NeuromodSnapshot {
            arousal: 0.1,
            mode: Mode::Wake,
            context_pressure: 0.5,
        });
        state.ingest_neuromod(NeuromodSnapshot {
            arousal: 0.9,
            mode: Mode::Wake,
            context_pressure: 0.5,
        });
        assert_eq!(state.neuromod.as_ref().unwrap().arousal, 0.9);
    }

    #[test]
    fn plan_snapshot_from_plan_renders_tool_call_and_reason() {
        let plan = TracePlan {
            plan_id: PlanId::new(),
            steps: vec![Step {
                action: Action {
                    tool_name: "user_message".into(),
                    args: json!({ "text": "hi" }),
                },
                reason: "greet user".into(),
            }],
            parent: None,
        };
        let snap = PlanSnapshot::from_plan(Some(&plan), 0);
        assert!(snap.active);
        assert_eq!(snap.cursor, 0);
        assert_eq!(snap.steps.len(), 1);
        assert!(snap.steps[0].0.starts_with("user_message("));
        assert_eq!(snap.steps[0].1, "greet user");
    }

    #[test]
    fn plan_snapshot_from_none_is_inactive() {
        let snap = PlanSnapshot::from_plan(None, 0);
        assert!(!snap.active);
        assert!(snap.steps.is_empty());
    }

    #[test]
    fn ingest_executor_caps_at_max_log_rows() {
        let mut state = UiState::default();
        for i in 0..(MAX_LOG_ROWS + 50) {
            state.ingest_executor(ExecutorEntry {
                tool: "wait".into(),
                args: json!({}),
                output: json!(i),
                error: None,
                latency_ms: 1,
            });
        }
        assert_eq!(state.executor.rows.len(), MAX_LOG_ROWS);
    }

    #[test]
    fn read_doc_summary_omits_payload_and_keeps_path_and_progress() {
        // 200 KB of fake content — must not appear in the summary.
        let payload = "x".repeat(200_000);
        let row = format_executor_row(&ExecutorEntry {
            tool: "read_doc_chunk".into(),
            args: json!({ "file_path": "/some/big/file.txt", "offset": 0 }),
            output: json!({
                "content": payload,
                "next_offset": 4096,
                "total_bytes": 200_000,
                "eof": false,
                "extractor": "utf8",
                "notes": [],
                "truncated_at_boundary": true,
            }),
            error: None,
            latency_ms: 7,
        });
        assert!(row.contains("/some/big/file.txt"), "row: {row}");
        assert!(row.contains("4096/200000B"), "row: {row}");
        assert!(row.contains("[utf8]"), "row: {row}");
        assert!(!row.contains("xxxx"), "raw payload leaked: {row}");
        // The row stays bounded regardless of payload size.
        assert!(row.len() < 500, "row not bounded: len={}", row.len());
    }

    #[test]
    fn unknown_tool_summary_is_just_ok_for_object_output() {
        let row = format_executor_row(&ExecutorEntry {
            tool: "some_future_tool".into(),
            args: json!({}),
            output: json!({ "huge": "x".repeat(100_000) }),
            error: None,
            latency_ms: 1,
        });
        assert!(row.contains("some_future_tool · ok"), "row: {row}");
        assert!(!row.contains("xxxx"), "raw payload leaked: {row}");
    }

    #[test]
    fn ingest_amygdala_formats_signal_row() {
        let mut state = UiState::default();
        state.ingest_amygdala(AmygdalaEntry {
            kind: "input".into(),
            signal: AmygdalaSignal {
                valence: 0.07,
                arousal: 0.51,
                novelty: 0.50,
                interrupt_strength: 0.37,
            },
            rnd_loss: 0.0046,
            state_hash: "abcdef0123456789".into(),
        });
        let row = state.amygdala.rows.last().unwrap();
        assert!(row.contains("kind=input"));
        assert!(row.contains("valence=+0.07"));
        assert!(row.contains("arousal=0.51"));
        assert!(row.contains("nov=0.50"));
        assert!(row.contains("irq=0.37"));
        assert!(row.contains("rnd=0.0046"));
        assert!(row.contains("hash=abcdef01"));
    }

    #[test]
    fn focused_total_changes_with_focus() {
        let mut state = UiState::default();
        state.ingest_chat("a".into());
        state.ingest_chat("b".into());
        assert_eq!(state.focused_total(), 2); // chat focus
        state.set_tab(Tab::Debug); // focus -> neuromod
        assert_eq!(state.focused_total(), 4);
    }

    #[test]
    fn debug_tab_focus_cycles_through_five_panes() {
        let mut state = UiState::default();
        state.set_tab(Tab::Debug);
        let order = [
            PaneFocus::Neuromod,
            PaneFocus::Plan,
            PaneFocus::Executor,
            PaneFocus::Amygdala,
            PaneFocus::LastEpisode,
            PaneFocus::Neuromod,
        ];
        assert_eq!(state.focus, order[0]);
        for f in &order[1..] {
            let _ = apply_key(&mut state, key_press(KeyCode::Tab, KeyModifiers::empty()));
            assert_eq!(state.focus, *f);
        }
    }
}
