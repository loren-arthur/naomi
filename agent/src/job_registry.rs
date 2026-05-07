//! Managed async tool jobs.
//!
//! `JobRegistry` is the runtime tracker for `ToolKind::Async` dispatches.
//! `spawn` returns a `JobId` immediately and runs the tool body in a
//! `tokio::spawn`'d task. When the task finishes (normally or via
//! cancellation), it sends a `JobCompletion` over an mpsc channel that
//! `ToolResultSensor` drains and surfaces to the cycle as an Observation.
//!
//! Cancellation is via `Notify`. When `kill` is called, the running
//! task's `tokio::select!` resolves on the cancel branch, which drops
//! the in-flight tool future. For tools whose body holds a `Child` with
//! `kill_on_drop(true)` (e.g. `PythonTool`), that drop kills the
//! subprocess; for purely in-process tools, the drop is enough on its
//! own. The completion that lands records the cancellation as an error.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;
use tokio::sync::{Mutex, Notify, mpsc};

use naomi_trace::{CycleId, ErrorInfo, ExecutorResult, JobId};

use crate::executor::{Tool, ToolError};

/// The plan step a job was spawned against. Carried on completion so
/// the WM can mark the matching `Pending(JobId)` slot `Done` even after
/// the cursor has moved past it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StepRef {
    pub cycle_id: CycleId,
    pub step_index: u32,
}

/// Read-only view of an in-flight job, returned by `snapshot` for the
/// `process_status` sensor.
#[derive(Clone, Debug)]
pub struct JobSnapshot {
    pub job_id: JobId,
    pub tool: String,
    pub started_at: Instant,
    pub step_ref: StepRef,
}

/// Pushed to the registry's mpsc when a job finishes. Drained by
/// `ToolResultSensor`.
#[derive(Debug)]
pub struct JobCompletion {
    pub job_id: JobId,
    pub step_ref: StepRef,
    pub result: ExecutorResult,
}

struct JobEntry {
    tool: String,
    started_at: Instant,
    step_ref: StepRef,
    cancel: Arc<Notify>,
}

pub struct JobRegistry {
    jobs: Mutex<HashMap<JobId, JobEntry>>,
    completions_tx: mpsc::Sender<JobCompletion>,
}

impl JobRegistry {
    pub fn new() -> (Arc<Self>, mpsc::Receiver<JobCompletion>) {
        let (tx, rx) = mpsc::channel(64);
        let me = Arc::new(Self {
            jobs: Mutex::new(HashMap::new()),
            completions_tx: tx,
        });
        (me, rx)
    }

    /// Spawn `tool.execute(args)` in a tracked tokio task. Returns the
    /// `JobId` immediately. The completion lands on the mpsc later.
    pub async fn spawn(
        self: &Arc<Self>,
        tool: Arc<dyn Tool>,
        args: Value,
        step_ref: StepRef,
    ) -> JobId {
        let job_id = JobId::new();
        let cancel = Arc::new(Notify::new());
        let started_at = Instant::now();
        let tool_name = tool.name().to_string();

        {
            let mut jobs = self.jobs.lock().await;
            jobs.insert(
                job_id,
                JobEntry {
                    tool: tool_name.clone(),
                    started_at,
                    step_ref,
                    cancel: cancel.clone(),
                },
            );
        }

        let registry = Arc::clone(self);
        tokio::spawn(async move {
            let started = Instant::now();
            let outcome = tokio::select! {
                r = tool.execute_with_job_id(args, job_id) => r,
                _ = cancel.notified() => Err(ToolError::Failed("cancelled".into())),
            };
            let result = match outcome {
                Ok(output) => ExecutorResult {
                    tool: tool_name.clone(),
                    output,
                    error: None,
                    latency_ms: started.elapsed().as_millis() as u64,
                    job_id: Some(job_id),
                },
                Err(e) => ExecutorResult {
                    tool: tool_name.clone(),
                    output: Value::Null,
                    error: Some(ErrorInfo {
                        kind: "tool_failed".into(),
                        message: e.to_string(),
                    }),
                    latency_ms: started.elapsed().as_millis() as u64,
                    job_id: Some(job_id),
                },
            };
            registry.jobs.lock().await.remove(&job_id);
            let _ = registry
                .completions_tx
                .send(JobCompletion {
                    job_id,
                    step_ref,
                    result,
                })
                .await;
        });

        job_id
    }

    /// Best-effort cancellation. Returns `true` if a job by that id was
    /// in-flight and the cancel signal was sent. The completion still
    /// lands on the mpsc with an error result.
    pub async fn kill(&self, job_id: JobId) -> bool {
        let jobs = self.jobs.lock().await;
        if let Some(entry) = jobs.get(&job_id) {
            entry.cancel.notify_one();
            true
        } else {
            false
        }
    }

    /// Snapshot of currently in-flight jobs. Cheap; locks briefly.
    pub async fn snapshot(&self) -> Vec<JobSnapshot> {
        let jobs = self.jobs.lock().await;
        jobs.iter()
            .map(|(id, e)| JobSnapshot {
                job_id: *id,
                tool: e.tool.clone(),
                started_at: e.started_at,
                step_ref: e.step_ref,
            })
            .collect()
    }

    pub async fn is_empty(&self) -> bool {
        self.jobs.lock().await.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use serde_json::json;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use crate::executor::{Tool, ToolError, ToolKind};

    /// Tool that resolves after `wait_ms` with `{ "ok": true }`. Sets
    /// `cancelled` if its future is dropped before completion.
    struct SleepyTool {
        wait: Duration,
        cancelled: Arc<AtomicBool>,
    }

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl Tool for SleepyTool {
        fn name(&self) -> &str {
            "sleepy"
        }
        fn description(&self) -> &str {
            "test tool"
        }
        fn kind(&self) -> ToolKind {
            ToolKind::Async
        }
        fn args_schema(&self) -> Value {
            json!({"type": "object"})
        }
        async fn execute(&self, _args: Value) -> Result<Value, ToolError> {
            let _flag = DropFlag(self.cancelled.clone());
            tokio::time::sleep(self.wait).await;
            // If we get here, we weren't cancelled — neutralize the drop
            // flag by leaking it (simplest way to avoid setting `cancelled`
            // on a normal completion).
            std::mem::forget(_flag);
            Ok(json!({"ok": true}))
        }
    }

    fn step_ref() -> StepRef {
        StepRef {
            cycle_id: CycleId::new(),
            step_index: 0,
        }
    }

    #[tokio::test]
    async fn spawn_returns_immediately_then_completes() {
        let (registry, mut completions) = JobRegistry::new();
        let cancelled = Arc::new(AtomicBool::new(false));
        let tool = Arc::new(SleepyTool {
            wait: Duration::from_millis(20),
            cancelled: cancelled.clone(),
        }) as Arc<dyn Tool>;

        let job_id = registry.spawn(tool, json!({}), step_ref()).await;
        assert!(!registry.is_empty().await);

        let completion = completions.recv().await.expect("completion");
        assert_eq!(completion.job_id, job_id);
        assert!(completion.result.error.is_none());
        assert!(registry.is_empty().await);
        assert!(!cancelled.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn kill_cancels_in_flight_job() {
        let (registry, mut completions) = JobRegistry::new();
        let cancelled = Arc::new(AtomicBool::new(false));
        let tool = Arc::new(SleepyTool {
            wait: Duration::from_secs(60),
            cancelled: cancelled.clone(),
        }) as Arc<dyn Tool>;

        let job_id = registry.spawn(tool, json!({}), step_ref()).await;
        // Give the spawned task a moment to enter the select.
        tokio::time::sleep(Duration::from_millis(5)).await;
        assert!(registry.kill(job_id).await);

        let completion = completions.recv().await.expect("completion");
        assert_eq!(completion.job_id, job_id);
        assert!(completion.result.error.is_some());
        assert!(cancelled.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn snapshot_lists_active_jobs() {
        let (registry, _completions) = JobRegistry::new();
        let cancelled = Arc::new(AtomicBool::new(false));
        let tool = Arc::new(SleepyTool {
            wait: Duration::from_secs(60),
            cancelled,
        }) as Arc<dyn Tool>;

        let job_id = registry.spawn(tool, json!({}), step_ref()).await;
        let snap = registry.snapshot().await;
        assert_eq!(snap.len(), 1);
        assert_eq!(snap[0].job_id, job_id);
        assert_eq!(snap[0].tool, "sleepy");
        registry.kill(job_id).await;
    }

    #[tokio::test]
    async fn end_to_end_pipeline_through_sensor_into_wm() {
        // Spawn → sensor surfaces tool_result Observation → WM transitions
        // Pending(JobId) → Done. This is the contract that makes the
        // async path "just work" through the standard cycle observation
        // pipeline with no async-specific shim.
        use crate::sensor::{Sensor, ToolResultSensor};
        use crate::working_memory::{StepState, WorkingMemory};
        use naomi_trace::{Action, Plan, PlanId, Step};

        let (registry, completions) = JobRegistry::new();
        let cancelled = Arc::new(AtomicBool::new(false));
        let tool = Arc::new(SleepyTool {
            wait: Duration::from_millis(10),
            cancelled,
        }) as Arc<dyn Tool>;

        let mut wm = WorkingMemory::default();
        wm.apply_plan_commit(Plan {
            plan_id: PlanId::new(),
            steps: vec![Step {
                action: Action {
                    tool_name: "sleepy".into(),
                    args: json!({}),
                },
                reason: "go".into(),
            }],
            parent: None,
        });

        let job_id = registry.spawn(tool, json!({}), step_ref()).await;
        wm.mark_step_pending(0, job_id);
        assert!(matches!(wm.step_states[0], StepState::Pending(j) if j == job_id));

        let mut sensor = ToolResultSensor::new(completions);
        // Wait for completion with a soft timeout — tokio test runtime
        // is fast so this is generous.
        let obs = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if let Some(obs) = sensor.poll().await.unwrap() {
                    return obs;
                }
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await
        .expect("completion observation arrives");

        assert_eq!(obs.channel, "tool_result");
        assert_eq!(
            obs.raw.get("job_id").and_then(|v| v.as_str()).unwrap(),
            job_id.to_string()
        );

        wm.apply_observation(&obs);
        assert_eq!(wm.step_states[0], StepState::Done);
        assert!(wm.plan_exhausted());
    }
}
