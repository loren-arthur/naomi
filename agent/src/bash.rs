//! `bash`: run a shell command via `sh -c` with a hard 10s timeout.
//!
//! Sandboxing is the worker process's user (the orchestrator runs as the
//! invoking user; the worker as the `naomi` user), so this tool deliberately
//! has no allowlist / denylist — the OS is the boundary.
//!
//! cwd is the data dir, matching `python`. Streams are tee'd to disk while
//! the subprocess runs:
//!
//!   <data_dir>/bash_jobs/<uuid>/stdout.txt
//!   <data_dir>/bash_jobs/<uuid>/stderr.txt
//!
//! The result returns *tails* (last `TAIL_CAP_BYTES` per stream) plus the
//! file paths, so a verbose command can't blow up the planner prompt and
//! Naomi can `read_file` the full output if the tail isn't enough.
//!
//! Sync, in-cycle dispatch — bash is for short shell ops (rm, mv, find,
//! git, grep, sed). Anything that might take longer than 10s should be
//! expressed in `python` instead, which has the async-managed lifecycle.
//!
//! On timeout the entire process group is signalled (SIGTERM, then SIGKILL
//! after a 1s grace) so that `cmd | other_cmd` chains don't leave orphaned
//! children behind.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::process::Command;
use uuid::Uuid;

use crate::executor::{Tool, ToolError, ToolKind};
use crate::python_tool::{TAIL_CAP_BYTES, stream_to_file_with_tail};

const BASH_TIMEOUT: Duration = Duration::from_secs(10);
/// Grace period between SIGTERM and SIGKILL on the timed-out process group.
const SIGTERM_GRACE: Duration = Duration::from_secs(1);

pub struct BashTool {
    cwd: PathBuf,
}

impl BashTool {
    pub fn new(cwd: PathBuf) -> Self {
        Self { cwd }
    }
}

#[async_trait]
impl Tool for BashTool {
    fn name(&self) -> &str {
        "bash"
    }
    fn description(&self) -> &str {
        "Run a shell command via `sh -c`. Hard 10s timeout — for anything \
         that might take longer, use `python` instead. stdin is closed; \
         stdout and stderr are tee'd to disk and surfaced as bounded \
         `stdout_tail` / `stderr_tail` (last 4KB each) plus paths so you can \
         `read_file` for the full streams. Useful for one-shot filesystem \
         ops (rm, mv, cp, mkdir, find), ad-hoc text munging (grep, sed, \
         awk), git, and similar CLI work."
    }
    fn kind(&self) -> ToolKind {
        ToolKind::External
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "shell command to run via `sh -c`. Pipes, redirects, and `&&`/`||` chains are fine. Hard 10s timeout."
                }
            },
            "required": ["command"]
        })
    }

    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let command = args
            .get("command")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "bash".into(),
                message: "missing 'command'".into(),
            })?;

        // Per-invocation log directory. uuid::simple keeps it short and
        // filesystem-friendly.
        let id = Uuid::new_v4().simple().to_string();
        let job_dir = self.cwd.join("bash_jobs").join(&id);
        tokio::fs::create_dir_all(&job_dir)
            .await
            .map_err(|e| ToolError::Failed(format!("mkdir {}: {e}", job_dir.display())))?;
        let stdout_path = job_dir.join("stdout.txt");
        let stderr_path = job_dir.join("stderr.txt");

        let started = Instant::now();
        let mut cmd = Command::new("sh");
        cmd.arg("-c")
            .arg(command)
            .current_dir(&self.cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // Fresh process group so a timeout can signal the entire tree
            // (sh + any pipeline children), not just the direct sh child.
            .process_group(0)
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .map_err(|e| ToolError::Failed(format!("spawn sh: {e}")))?;

        // tokio assigns the process group leader's pid to `id()`; with
        // `process_group(0)` that pid is also the pgid we'll signal on
        // timeout.
        let pgid = child.id().map(|id| id as i32);

        let stdout = child.stdout.take().expect("stdout piped");
        let stderr = child.stderr.take().expect("stderr piped");

        let stdout_task = tokio::spawn(stream_to_file_with_tail(
            stdout,
            stdout_path.clone(),
            TAIL_CAP_BYTES,
        ));
        let stderr_task = tokio::spawn(stream_to_file_with_tail(
            stderr,
            stderr_path.clone(),
            TAIL_CAP_BYTES,
        ));

        let (status_opt, timed_out) = match tokio::time::timeout(BASH_TIMEOUT, child.wait()).await {
            Ok(Ok(s)) => (Some(s), false),
            Ok(Err(e)) => return Err(ToolError::Failed(format!("bash wait: {e}"))),
            Err(_) => {
                // SIGTERM the process group, give it a beat, then SIGKILL.
                // Negative pid = process group target; 15 = SIGTERM, 9 = SIGKILL.
                if let Some(pgid) = pgid {
                    // SAFETY: signal-sending is process-global; no Rust
                    // invariants are violated. ESRCH (already exited) is
                    // fine — we'll catch the exit via the next wait.
                    let _ = unsafe { kill(-pgid, 15) };
                }
                let _ = tokio::time::timeout(SIGTERM_GRACE, child.wait()).await;
                if let Some(pgid) = pgid {
                    let _ = unsafe { kill(-pgid, 9) };
                }
                let _ = child.wait().await;
                (None, true)
            }
        };

        let stdout_tail = stdout_task.await.unwrap_or_default();
        let stderr_tail = stderr_task.await.unwrap_or_default();
        let exit_code = status_opt.and_then(|s| s.code()).unwrap_or(-1);
        let elapsed_ms = started.elapsed().as_millis() as u64;
        let op = if timed_out {
            "timeout"
        } else if exit_code == 0 {
            "ok"
        } else {
            "error"
        };

        Ok(json!({
            "op": op,
            "exit_code": exit_code,
            "elapsed_ms": elapsed_ms,
            "stdout_tail": stdout_tail.tail,
            "stderr_tail": stderr_tail.tail,
            "stdout_path": stdout_path.to_string_lossy(),
            "stderr_path": stderr_path.to_string_lossy(),
            "stdout_bytes": stdout_tail.total_bytes,
            "stderr_bytes": stderr_tail.total_bytes,
            "tail_cap_bytes": TAIL_CAP_BYTES,
        }))
    }
}

// `libc::kill` via a thin extern (matches `supervisor.rs`). A negative
// `pid` targets the process group with that absolute value as its pgid,
// which is what we want after `process_group(0)`.
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn tool() -> (BashTool, TempDir) {
        let tmp = TempDir::new().unwrap();
        let bash = BashTool::new(tmp.path().to_path_buf());
        (bash, tmp)
    }

    #[tokio::test]
    async fn bash_runs_simple_command_and_captures_stdout() {
        let (bash, _tmp) = tool();
        let out = bash
            .execute(json!({"command": "echo hello"}))
            .await
            .unwrap();
        assert_eq!(out["op"], "ok");
        assert_eq!(out["exit_code"], 0);
        assert!(
            out["stdout_tail"].as_str().unwrap().contains("hello"),
            "stdout_tail should contain echoed output, got {:?}",
            out["stdout_tail"]
        );
    }

    #[tokio::test]
    async fn bash_propagates_nonzero_exit() {
        let (bash, _tmp) = tool();
        let out = bash
            .execute(json!({"command": "exit 7"}))
            .await
            .unwrap();
        assert_eq!(out["op"], "error");
        assert_eq!(out["exit_code"], 7);
    }

    #[tokio::test]
    async fn bash_captures_stderr_separately() {
        let (bash, _tmp) = tool();
        let out = bash
            .execute(json!({"command": "echo to_err 1>&2"}))
            .await
            .unwrap();
        assert_eq!(out["op"], "ok");
        assert!(out["stderr_tail"].as_str().unwrap().contains("to_err"));
        assert!(!out["stdout_tail"].as_str().unwrap().contains("to_err"));
    }

    #[tokio::test]
    async fn bash_writes_full_output_to_disk() {
        let (bash, tmp) = tool();
        let out = bash
            .execute(json!({"command": "printf 'line1\\nline2\\n'"}))
            .await
            .unwrap();
        let stdout_path = out["stdout_path"].as_str().unwrap();
        assert!(stdout_path.starts_with(tmp.path().to_str().unwrap()));
        let on_disk = tokio::fs::read_to_string(stdout_path).await.unwrap();
        assert_eq!(on_disk, "line1\nline2\n");
    }

    #[tokio::test]
    async fn bash_runs_in_data_dir_cwd() {
        let (bash, tmp) = tool();
        // Make a sentinel file in the cwd; `ls` should see it.
        tokio::fs::write(tmp.path().join("sentinel"), b"x").await.unwrap();
        let out = bash
            .execute(json!({"command": "ls"}))
            .await
            .unwrap();
        assert!(out["stdout_tail"].as_str().unwrap().contains("sentinel"));
    }

    #[tokio::test]
    async fn bash_kills_pipeline_on_timeout() {
        let (bash, _tmp) = tool();
        // `sleep 30` would outrun the 10s timeout; we expect the timeout
        // path to fire and tear it (and any pipeline siblings) down.
        // Note: this test takes ~10s.
        let started = std::time::Instant::now();
        let out = bash
            .execute(json!({"command": "sleep 30"}))
            .await
            .unwrap();
        let elapsed = started.elapsed();
        assert_eq!(out["op"], "timeout");
        assert!(
            elapsed < Duration::from_secs(15),
            "timeout path should kill within ~11s, took {:?}",
            elapsed
        );
    }

    #[tokio::test]
    async fn bash_rejects_missing_command() {
        let (bash, _tmp) = tool();
        let err = bash.execute(json!({})).await.unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }
}
