//! `pip_install`: install Python packages into Naomi's venv.
//!
//! Sync tool — runs `<data_dir>/venv/bin/python -m pip install …` and
//! returns when pip exits. Sync (not async) on purpose: installs are
//! deliberate planning steps, the planner has already decided to
//! commit to one, and the resulting state change (new packages on
//! disk) is the kind of thing the next cycle's amygdala readout
//! should react to directly. Per the project's "python is the only
//! async tool" rule, pip is sync.
//!
//! Output mirrors `python`: stdout_tail / stderr_tail (last 4KB each)
//! plus on-disk paths Naomi can `read_file` for the full transcript.
//! Each invocation gets its own log dir under
//! `<data_dir>/pip_logs/<uuid>/` so successive installs don't trample
//! each other.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::process::Command;
use uuid::Uuid;

use crate::executor::{Tool, ToolError, ToolKind};
use crate::python_tool::{TAIL_CAP_BYTES, stream_to_file_with_tail};

const DEFAULT_TIMEOUT_SECS: u64 = 300;
const MAX_TIMEOUT_SECS: u64 = 1800;

pub struct PipInstallTool {
    cwd: PathBuf,
    python_bin: PathBuf,
    default_timeout: Duration,
}

impl PipInstallTool {
    pub fn new(cwd: PathBuf, python_bin: PathBuf) -> Self {
        Self {
            cwd,
            python_bin,
            default_timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
        }
    }
}

#[async_trait]
impl Tool for PipInstallTool {
    fn name(&self) -> &str {
        "pip_install"
    }
    fn description(&self) -> &str {
        "Install Python packages into your venv at <data_dir>/venv. \
         Args: packages (string, required) — whitespace-separated pip \
         specs (e.g. \"requests\", \"requests==2.31.0 beautifulsoup4\", \
         or a VCS URL). Optional timeout_secs (default 300, max 1800). \
         Sync: returns when pip exits. After a successful install the \
         packages are immediately importable from any subsequent \
         `python` call — no activation step. Returns exit_code, \
         stdout_tail, stderr_tail (last 4KB each), and stdout_path / \
         stderr_path under <data_dir>/pip_logs/<id>/ for the full \
         transcript. Use this when a script you want to run depends on \
         a package that isn't already installed; if you're not sure \
         what's installed, run `python -m pip list` via the python \
         tool."
    }
    fn kind(&self) -> ToolKind {
        ToolKind::External
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "packages": {
                    "type": "string",
                    "description": "whitespace-separated pip specs"
                },
                "timeout_secs": { "type": "integer", "minimum": 1 }
            },
            "required": ["packages"],
            "additionalProperties": false
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let packages = args
            .get("packages")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "pip_install".into(),
                message: "packages must be a string".into(),
            })?;
        let pkg_list: Vec<&str> = packages.split_whitespace().collect();
        if pkg_list.is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: "pip_install".into(),
                message: "packages must contain at least one spec".into(),
            });
        }

        let timeout = args
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .map(|s| s.min(MAX_TIMEOUT_SECS))
            .map(Duration::from_secs)
            .unwrap_or(self.default_timeout);

        let log_id = Uuid::new_v4();
        let log_dir = self.cwd.join("pip_logs").join(log_id.to_string());
        tokio::fs::create_dir_all(&log_dir)
            .await
            .map_err(|e| ToolError::Failed(format!("mkdir {}: {e}", log_dir.display())))?;
        let stdout_path = log_dir.join("stdout.txt");
        let stderr_path = log_dir.join("stderr.txt");

        let mut cmd = Command::new(&self.python_bin);
        cmd.current_dir(&self.cwd);
        cmd.arg("-m").arg("pip").arg("install");
        for spec in &pkg_list {
            cmd.arg(spec);
        }
        // Disable user-site so installs always land in the venv even if
        // PYTHONUSERBASE is set in the host env.
        cmd.env("PYTHONNOUSERSITE", "1");
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .map_err(|e| ToolError::Failed(format!("spawn pip: {e}")))?;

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

        let (status_opt, timed_out) = match tokio::time::timeout(timeout, child.wait()).await {
            Ok(Ok(s)) => (Some(s), false),
            Ok(Err(e)) => return Err(ToolError::Failed(format!("pip wait: {e}"))),
            Err(_) => {
                let _ = child.start_kill();
                let _ = child.wait().await;
                (None, true)
            }
        };
        let stdout_tail = stdout_task.await.unwrap_or_default();
        let stderr_tail = stderr_task.await.unwrap_or_default();
        let exit_code = status_opt.and_then(|s| s.code()).unwrap_or(-1);

        Ok(json!({
            "packages": pkg_list,
            "exit_code": exit_code,
            "timed_out": timed_out,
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
