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

