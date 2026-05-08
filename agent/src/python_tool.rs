//! `python`: run Python in three shapes — inline, module, or script —
//! with the body of the tool tag as either the code or stdin.
//!
//! ```text
//! <python>print(2 + 2)</python>                   inline `-c`
//! <python module="json.tool">{"x": 1}</python>    `-m json.tool`, body is stdin
//! <python script="skills/foo.py">hello</python>   run a file, body is stdin
//! ```
//!
//! cwd is the data dir, so relative `script` paths resolve against
//! `<data_dir>/skills/foo.py` naturally. Streams are tee'd to disk
//! while the subprocess runs:
//!
//!   <jobs_root>/<job_id>/stdout.txt
//!   <jobs_root>/<job_id>/stderr.txt
//!
//! The result returns *tails* (last N bytes per stream) plus the file
//! paths, so a runaway loop can't blow up the planner prompt and Naomi
//! can `read_file` the full output if the tail isn't enough. A timeout
//! kills the subprocess to keep a runaway loop from freezing the worker;
//! `kill_on_drop` reaps it on cancellation.
//!
//! The `Tool::execute` impl is a wiring-error guard — python is the
//! one async tool, so all real dispatches go through `execute_managed`.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::fs::OpenOptions;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;

use naomi_trace::JobId;

use crate::executor::{Tool, ToolError, ToolKind};

const DEFAULT_TIMEOUT_SECS: u64 = 60;
const MAX_TIMEOUT_SECS: u64 = 600;
/// Bytes of last-N stdout/stderr surfaced inline in the tool result.
/// The full streams are always written to disk; this is just the slice
/// the planner sees in `recent_outcomes`.
pub(crate) const TAIL_CAP_BYTES: usize = 4096;
pub(crate) const READ_CHUNK_BYTES: usize = 8192;

pub struct PythonTool {
    cwd: PathBuf,
    /// Path to the venv's python binary. Every script runs under this
    /// interpreter so packages installed via `pip_install` are visible
    /// without any extra activation step.
    python_bin: PathBuf,
    default_timeout: Duration,
}

impl PythonTool {
    pub fn new(cwd: PathBuf, python_bin: PathBuf) -> Self {
        Self {
            cwd,
            python_bin,
            default_timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
        }
    }

    /// Managed execution. Used by the worker's `SpawnPython` handler
    /// (the parent never reaches this directly — it goes through the
    /// worker socket). Pre-creates the per-job log directory and
    /// streams stdout/stderr to disk while keeping a tail in memory.
    /// On error or timeout, the partial tail and on-disk content are
    /// preserved.
    pub async fn execute_managed(
        &self,
        args: Value,
        job_id: JobId,
        jobs_root: &Path,
    ) -> Result<Value, ToolError> {
        let code = args.get("code").and_then(|v| v.as_str());
        let module = args.get("module").and_then(|v| v.as_str());
        let script = args.get("script").and_then(|v| v.as_str());
        let stdin = args.get("stdin").and_then(|v| v.as_str()).unwrap_or("");
        let timeout = args
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .map(|s| s.min(MAX_TIMEOUT_SECS))
            .map(Duration::from_secs)
            .unwrap_or(self.default_timeout);

        // Per-job log directory — pre-created so `read_file` works at
        // runtime_s=0 without waiting for the first byte to land.
        let job_dir = jobs_root.join(job_id.to_string());
        tokio::fs::create_dir_all(&job_dir)
            .await
            .map_err(|e| ToolError::Failed(format!("mkdir {}: {e}", job_dir.display())))?;
        let stdout_path = job_dir.join("stdout.txt");
        let stderr_path = job_dir.join("stderr.txt");

        let mut cmd = Command::new(&self.python_bin);
        cmd.current_dir(&self.cwd);
        // Make the venv act like it's been activated for the child:
        //   - VIRTUAL_ENV / PATH so subprocess shells (and any `pip`,
        //     `python` lookups inside the script) resolve to the venv.
        //   - PYTHONNOUSERSITE so `~/.local` site-packages can't shadow
        //     the venv's own packages — we want a closed, reproducible
        //     environment owned by Naomi's data dir.
        if let Some(venv_root) = self.python_bin.parent().and_then(|p| p.parent()) {
            let venv_bin = venv_root.join("bin");
            cmd.env("VIRTUAL_ENV", venv_root);
            let new_path = match std::env::var_os("PATH") {
                Some(existing) => {
                    let mut parts = vec![venv_bin.clone().into_os_string()];
                    parts.push(existing);
                    std::env::join_paths(parts.iter().map(std::ffi::OsString::as_os_str))
                        .unwrap_or_else(|_| venv_bin.clone().into_os_string())
                }
                None => venv_bin.clone().into_os_string(),
            };
            cmd.env("PATH", new_path);
            cmd.env("PYTHONNOUSERSITE", "1");
        }
        match (code, module, script) {
            (Some(c), None, None) => {
                cmd.arg("-c").arg(c);
            }
            (None, Some(m), None) => {
                cmd.arg("-m").arg(m);
            }
            (None, None, Some(s)) => {
                cmd.arg(s);
            }
            _ => {
                return Err(ToolError::InvalidArgs {
                    tool: "python".into(),
                    message: "exactly one of code/module/script must be set".into(),
                });
            }
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .map_err(|e| ToolError::Failed(format!("spawn python: {e}")))?;

        // stdin is fed in a separate task so we don't deadlock if the
        // subprocess blocks on its first write to stdout/stderr.
        if let Some(mut s) = child.stdin.take() {
            let data = stdin.as_bytes().to_vec();
            tokio::spawn(async move {
                let _ = s.write_all(&data).await;
            });
        }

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
            Ok(Err(e)) => return Err(ToolError::Failed(format!("python wait: {e}"))),
            Err(_) => {
                let _ = child.start_kill();
                let _ = child.wait().await;
                (None, true)
            }
        };

        let stdout_tail = stdout_task.await.unwrap_or_else(|_| TailResult::default());
        let stderr_tail = stderr_task.await.unwrap_or_else(|_| TailResult::default());
        let exit_code = status_opt.and_then(|s| s.code()).unwrap_or(-1);

        Ok(json!({
            "stdout_tail": stdout_tail.tail,
            "stderr_tail": stderr_tail.tail,
            "stdout_path": stdout_path.to_string_lossy(),
            "stderr_path": stderr_path.to_string_lossy(),
            "stdout_bytes": stdout_tail.total_bytes,
            "stderr_bytes": stderr_tail.total_bytes,
            "tail_cap_bytes": TAIL_CAP_BYTES,
            "exit_code": exit_code,
            "timed_out": timed_out,
        }))
    }
}

#[async_trait]
impl Tool for PythonTool {
    fn name(&self) -> &str {
        "python"
    }
    fn description(&self) -> &str {
        "Run Python in your own venv at <data_dir>/venv. Exactly one of \
         `code` (inline `-c`), `module` (`-m <mod>`), or `script` (path \
         to a .py) — the body of the tag is that code, or stdin when \
         module/script is set. Default timeout 60s, max 600s via \
         timeout_secs. \n\n\
         Use this to write skills, explore data, prototype tools, and \
         iterate on your own behavior — anything you can express in \
         Python. New scripts go in skills/ (relative paths resolve \
         there). To use a third-party package, call `pip_install` first; \
         once installed, the import works in every subsequent python \
         call without ceremony. \n\n\
         Dispatch is async/managed: the call returns immediately and the \
         result lands as a tool_result on a later cycle. Output: \
         stdout_tail and stderr_tail (last 4KB of each) plus \
         stdout_path / stderr_path — the full streams are tee'd to \
         those files and persist until the next nap. Use read_file on \
         the paths if the tail isn't enough; for output that should \
         outlive nap, write to scratch/ from inside the script. Use \
         kill_job to cancel a runaway. If a call fails with a \
         permission or access error, do not retry blindly — say so \
         to the user (free text, outside any tool call) and wait."
    }
    fn kind(&self) -> ToolKind {
        // The python tool is the one async tool. Dispatch goes through
        // SpawnPython on the worker protocol; `execute` below is a
        // guard against accidental sync-path wiring.
        ToolKind::Async
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "code": { "type": "string", "description": "inline code; mutually exclusive with module/script" },
                "module": { "type": "string", "description": "python -m <module>; body is stdin" },
                "script": { "type": "string", "description": "path to .py; body is stdin" },
                "stdin": { "type": "string" },
                "timeout_secs": { "type": "integer", "minimum": 1 }
            },
            "additionalProperties": false
        })
    }
    async fn execute(&self, _args: Value) -> Result<Value, ToolError> {
        // python is async-managed; sync dispatch is a wiring bug.
        Err(ToolError::Failed(
            "python is async-managed; use SpawnPython (worker) / execute_managed".into(),
        ))
    }
}

#[derive(Default)]
pub(crate) struct TailResult {
    pub tail: String,
    pub total_bytes: u64,
}

/// Read the pipe in chunks: write each chunk through to the file
/// immediately AND update the in-memory ring buffer of the last
/// `tail_cap` bytes. On any IO error we keep what we have and return —
/// the worker still gets a usable Completion.
pub(crate) async fn stream_to_file_with_tail<R>(
    mut pipe: R,
    path: PathBuf,
    tail_cap: usize,
) -> TailResult
where
    R: tokio::io::AsyncRead + Unpin + Send,
{
    let mut tail = TailRing::new(tail_cap);
    let mut file = match OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&path)
        .await
    {
        Ok(f) => Some(f),
        Err(_) => None,
    };
    let mut buf = [0u8; READ_CHUNK_BYTES];
    loop {
        match pipe.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                if let Some(f) = file.as_mut() {
                    let _ = f.write_all(&buf[..n]).await;
                }
                tail.append(&buf[..n]);
            }
            Err(_) => break,
        }
    }
    if let Some(mut f) = file {
        let _ = f.flush().await;
    }
    let total_bytes = tail.total;
    TailResult {
        tail: tail.into_string(),
        total_bytes,
    }
}

/// Bounded last-N-bytes buffer. Append is amortized O(n in chunk):
/// drains at most when the chunk pushes past `cap`, and when a single
/// chunk exceeds `cap` the prior contents are discarded outright.
struct TailRing {
    buf: Vec<u8>,
    cap: usize,
    total: u64,
}

impl TailRing {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap.min(64 * 1024)),
            cap,
            total: 0,
        }
    }
    fn append(&mut self, data: &[u8]) {
        self.total += data.len() as u64;
        if self.cap == 0 {
            return;
        }
        if data.len() >= self.cap {
            self.buf.clear();
            self.buf.extend_from_slice(&data[data.len() - self.cap..]);
            return;
        }
        self.buf.extend_from_slice(data);
        if self.buf.len() > self.cap {
            let drop_count = self.buf.len() - self.cap;
            self.buf.drain(..drop_count);
        }
    }
    fn into_string(self) -> String {
        String::from_utf8_lossy(&self.buf).to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_ring_keeps_last_n_bytes() {
        let mut t = TailRing::new(4);
        t.append(b"abc");
        assert_eq!(t.total, 3);
        assert_eq!(t.buf, b"abc");

        t.append(b"de");
        assert_eq!(t.total, 5);
        assert_eq!(t.buf, b"bcde", "should keep last 4 bytes");
    }

    #[test]
    fn tail_ring_handles_oversized_single_append() {
        let mut t = TailRing::new(4);
        t.append(b"prefix");
        t.append(b"abcdefghij");
        assert_eq!(t.total, 16);
        assert_eq!(t.buf, b"ghij");
    }

    #[test]
    fn tail_ring_zero_cap_is_total_only() {
        let mut t = TailRing::new(0);
        t.append(b"hello");
        assert_eq!(t.total, 5);
        assert!(t.buf.is_empty());
    }
}
