//! Sensor pipeline.
//!
//! A `Sensor` produces `Observation` events into the cycle driver. The
//! pump polls every sensor non-blocking on each tick. Sensors that have
//! nothing to say return `Ok(None)`.
//!
//! - `StdinChat` — wraps stdin via a background reader task pumping into
//!   an mpsc channel; `poll` is a `try_recv`.
//! - `ClockSensor` — heartbeat. Always emits a tick observation when at
//!   least `interval` has elapsed since its last emission. This is the
//!   always-on signal that lets the planner act in idle.
//!
//! Note: `context_pressure` and the rest of the neuromod bus are NOT
//! sensors. The planner sees them every cycle through the neuromod
//! section of its prompt and decides for itself when pressure is high
//! enough to warrant a nap. Hardcoded thresholds bake decisions the
//! planner should be making.

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::json;
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::mpsc;
use tokio::sync::Mutex;

use naomi_trace::{Observation, Sensitivity};

use crate::job_registry::{JobCompletion, JobRegistry};

#[derive(Debug, Error)]
pub enum SensorError {
    #[error("sensor closed")]
    Closed,
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Non-blocking sensor: returns `Ok(None)` when there's nothing to emit
/// this tick. Implementations must NOT block — the pump expects `poll`
/// to return promptly so the cycle interval is honored.
#[async_trait]
pub trait Sensor: Send {
    fn name(&self) -> &str;
    async fn poll(&mut self) -> Result<Option<Observation>, SensorError>;
}

/// Reads lines from stdin via a background task and surfaces them through
/// an mpsc channel. `poll` is a non-blocking `try_recv`.
pub struct StdinChat {
    rx: mpsc::Receiver<String>,
    closed: bool,
}

impl StdinChat {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel::<String>(64);
        tokio::spawn(async move {
            let mut reader = BufReader::new(tokio::io::stdin());
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line).await {
                    Ok(0) => break,
                    Ok(_) => {
                        let trimmed = line.trim_end_matches('\n').to_string();
                        if tx.send(trimmed).await.is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        Self { rx, closed: false }
    }
}

impl Default for StdinChat {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Sensor for StdinChat {
    fn name(&self) -> &str {
        "stdin_chat"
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
                source: Some("stdin".into()),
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

/// Always-on heartbeat. Emits a `tick` observation when at least `interval`
/// has elapsed. Carries time-since-last-cycle and time-since-last-sleep so
/// the planner can decide it's time to nap or sleep on its own.
pub struct ClockSensor {
    interval: Duration,
    last_emit: Option<Instant>,
    started_at: Instant,
    last_sleep: Arc<Mutex<Option<Instant>>>,
}

impl ClockSensor {
    pub fn new(interval: Duration, last_sleep: Arc<Mutex<Option<Instant>>>) -> Self {
        Self {
            interval,
            last_emit: None,
            started_at: Instant::now(),
            last_sleep,
        }
    }
}

#[async_trait]
impl Sensor for ClockSensor {
    fn name(&self) -> &str {
        "clock"
    }
    async fn poll(&mut self) -> Result<Option<Observation>, SensorError> {
        let now = Instant::now();
        if let Some(last) = self.last_emit
            && now.duration_since(last) < self.interval
        {
            return Ok(None);
        }
        self.last_emit = Some(now);
        let secs_since_start = now.duration_since(self.started_at).as_secs();
        let secs_since_sleep = match *self.last_sleep.lock().await {
            Some(t) => now.saturating_duration_since(t).as_secs(),
            None => secs_since_start,
        };
        Ok(Some(Observation {
            channel: "clock".into(),
            raw: json!({
                "kind": "tick",
                "uptime_s": secs_since_start,
                "since_last_sleep_s": secs_since_sleep,
            }),
            structured: None,
            source: Some("clock".into()),
            sensitivity: Sensitivity::Public,
        }))
    }
}

/// Drains async job completions from the `JobRegistry` mpsc and emits
/// one `tool_result` Observation per completion. The cycle runs the
/// observation through the standard pipeline so `WorkingMemory`'s
/// channel handler marks the matching `Pending(JobId)` step `Done` and
/// the amygdala consumes the result for valence — no async-specific
/// branch in the cycle driver. Sensitivity tracks the originating
/// tool's privacy posture; for now we conservatively tag `Personal`
/// since async tools today are user-facing skills.
pub struct ToolResultSensor {
    rx: mpsc::Receiver<JobCompletion>,
}

impl ToolResultSensor {
    pub fn new(rx: mpsc::Receiver<JobCompletion>) -> Self {
        Self { rx }
    }
}

#[async_trait]
impl Sensor for ToolResultSensor {
    fn name(&self) -> &str {
        "tool_result"
    }
    async fn poll(&mut self) -> Result<Option<Observation>, SensorError> {
        match self.rx.try_recv() {
            Ok(c) => {
                let outcome_text = match &c.result.error {
                    Some(err) => {
                        format!("{} failed: {} - {}", c.result.tool, err.kind, err.message)
                    }
                    None => format!("{} ok: {}", c.result.tool, c.result.output),
                };
                let raw = json!({
                    "job_id": c.job_id.to_string(),
                    "tool": c.result.tool,
                    "output": c.result.output,
                    "error": c.result.error.as_ref().map(|e| json!({
                        "kind": e.kind,
                        "message": e.message,
                    })),
                    "latency_ms": c.result.latency_ms,
                    "step_index": c.step_ref.step_index,
                    "outcome_text": outcome_text,
                });
                Ok(Some(Observation {
                    channel: "tool_result".into(),
                    raw,
                    structured: None,
                    source: Some("job_registry".into()),
                    sensitivity: Sensitivity::Personal,
                }))
            }
            Err(mpsc::error::TryRecvError::Empty) => Ok(None),
            Err(mpsc::error::TryRecvError::Disconnected) => Ok(None),
        }
    }
}

/// Periodic snapshot of in-flight async jobs. Emits a single
/// `process_status` Observation listing live jobs with runtime AND the
/// deterministic stdout/stderr log paths so Naomi can `read_file` them
/// mid-run as a "what's it doing right now?" check before deciding to
/// kill. Skips emission when no jobs are running so absence is its own
/// signal.
pub struct ProcessStatusSensor {
    registry: Arc<JobRegistry>,
    interval: Duration,
    last_emit: Option<Instant>,
    /// Root for python job logs (`<root>/<job_id>/{stdout,stderr}.txt`).
    /// Paths are computed on the fly from the live snapshot so the
    /// sensor doesn't need to talk to the worker to learn them.
    python_jobs_root: std::path::PathBuf,
}

impl ProcessStatusSensor {
    pub fn new(
        registry: Arc<JobRegistry>,
        interval: Duration,
        python_jobs_root: std::path::PathBuf,
    ) -> Self {
        Self {
            registry,
            interval,
            last_emit: None,
            python_jobs_root,
        }
    }
}

#[async_trait]
impl Sensor for ProcessStatusSensor {
    fn name(&self) -> &str {
        "process_status"
    }
    async fn poll(&mut self) -> Result<Option<Observation>, SensorError> {
        let now = Instant::now();
        if let Some(last) = self.last_emit
            && now.duration_since(last) < self.interval
        {
            return Ok(None);
        }
        let snap = self.registry.snapshot().await;
        if snap.is_empty() {
            return Ok(None);
        }
        self.last_emit = Some(now);
        let jobs: Vec<_> = snap
            .iter()
            .map(|j| {
                let job_dir = self.python_jobs_root.join(j.job_id.to_string());
                let stdout_path = job_dir.join("stdout.txt");
                let stderr_path = job_dir.join("stderr.txt");
                json!({
                    "job_id": j.job_id.to_string(),
                    "tool": j.tool,
                    "runtime_s": now.saturating_duration_since(j.started_at).as_secs(),
                    "step_index": j.step_ref.step_index,
                    "stdout_path": stdout_path.to_string_lossy(),
                    "stderr_path": stderr_path.to_string_lossy(),
                })
            })
            .collect();
        Ok(Some(Observation {
            channel: "process_status".into(),
            raw: json!({
                "kind": "snapshot",
                "jobs": jobs,
            }),
            structured: None,
            source: Some("job_registry".into()),
            sensitivity: Sensitivity::Public,
        }))
    }
}

