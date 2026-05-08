//! Child-process supervisor.
//!
//! The orchestrator owns the lifecycle of the planner and amygdala
//! servers as child processes — replaces the manual `serve-*.sh`
//! scripts. The point is memory management: at sleep, the planner is
//! the heavy VRAM tenant (Qwen3-14B Q4_K_M ≈ 10 GB), the trainer wants
//! that VRAM (Qwen3-14B NF4 + LoRA ≈ 13 GB), so they cannot co-resident
//! on a 16 GB GPU. The supervisor stops the planner before the
//! training phase and brings it back afterwards.
//!
//! Amygdala is ~1 GB and co-resides fine with both wake and training,
//! so it stays up across sleep.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use thiserror::Error;
use tokio::process::{Child, Command};
use tokio::time::{Instant, sleep};
use tracing::{info, warn};

#[derive(Debug, Error)]
pub enum SupervisorError {
    #[error("io error spawning {name}: {err}")]
    Spawn { name: String, err: std::io::Error },
    #[error("{name} did not become healthy within {secs}s (last error: {last})")]
    StartTimeout {
        name: String,
        secs: u64,
        last: String,
    },
    #[error("{name} did not exit within {secs}s after SIGTERM")]
    StopTimeout { name: String, secs: u64 },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Specification for a managed child process.
#[derive(Clone, Debug)]
pub struct ChildSpec {
    pub name: String,
    pub command: PathBuf,
    pub args: Vec<String>,
    pub env: HashMap<String, String>,
    /// Working directory. `None` keeps the parent's cwd.
    pub cwd: Option<PathBuf>,
    /// HTTP URL polled until it returns 2xx.
    pub health_url: String,
    /// Per-attempt timeout for the health check itself.
    pub health_timeout: Duration,
    /// Outer deadline for "process is up + healthy."
    pub start_timeout: Duration,
    /// Time to wait after SIGTERM before SIGKILL.
    pub stop_timeout: Duration,
}

impl ChildSpec {
    pub fn planner_default() -> Self {
        // Defaults mirror scripts/serve-planner.sh. Override via env:
        // NAOMI_PLANNER_VENV / NAOMI_PLANNER_MODEL_PATH / NAOMI_PLANNER_PORT.
        let venv =
            std::env::var("NAOMI_PLANNER_VENV").unwrap_or_else(|_| home(".naomi/vllm-venv"));
        let python = PathBuf::from(&venv).join("bin/python");
        let model_dir = std::env::var("NAOMI_PLANNER_MODEL_DIR")
            .unwrap_or_else(|_| home(".naomi/models"));
        let model_file = std::env::var("NAOMI_PLANNER_MODEL_FILE")
            .unwrap_or_else(|_| "Qwen3-14B-Q4_K_M.gguf".to_string());
        let model_path = std::env::var("NAOMI_PLANNER_MODEL_PATH")
            .unwrap_or_else(|_| format!("{model_dir}/{model_file}"));
        let port = std::env::var("NAOMI_PLANNER_PORT").unwrap_or_else(|_| "8000".into());
        let host = std::env::var("NAOMI_PLANNER_HOST").unwrap_or_else(|_| "127.0.0.1".into());
        // Planner context window. Hard wall on prompt + output. 16K is
        // a comfortable middle ground for a 4090 16GB co-resident with
        // amygdala + embedder; raise via `[planner] n_ctx` in
        // naomi.toml or `NAOMI_PLANNER_N_CTX`.
        let n_ctx = std::env::var("NAOMI_PLANNER_N_CTX").unwrap_or_else(|_| "16384".into());
        let n_gpu_layers =
            std::env::var("NAOMI_PLANNER_N_GPU_LAYERS").unwrap_or_else(|_| "-1".into());
        // No `--chat_format` — llama_cpp.server falls back to the GGUF's
        // bundled Jinja chat template (Llama() picks this up when
        // chat_format is None, see llama_cpp/llama.py). That's the only
        // template that renders `<tool_call>` and `<tool_response>` in the
        // format Qwen3 was trained on; named formats like chatml silently
        // drop the structured `tool_calls` field and mis-render
        // `role: "tool"` messages, so the planner stops seeing its own
        // tool results.

        let mut args = vec![
            "-m".into(),
            "llama_cpp.server".into(),
            "--model".into(),
            model_path,
            "--host".into(),
            host.clone(),
            "--port".into(),
            port.clone(),
            "--n_ctx".into(),
            n_ctx,
            "--n_gpu_layers".into(),
            n_gpu_layers,
        ];
        // KV cache element type — opt-in only. `llama_cpp.server`'s
        // `--type_k` / `--type_v` take integer GGML type codes, not
        // string names. We accept friendly names ("fp16", "q8_0",
        // "q4_0", …) and translate.
        //
        // Quantized KV cache requires Flash Attention; without it
        // llama.cpp returns a generic "Failed to create llama_context".
        // We turn it on automatically here so that's not a separate
        // foot-gun for the user.
        if let Ok(quant) = std::env::var("NAOMI_PLANNER_KV_QUANT") {
            if let Some(code) = ggml_type_code(&quant) {
                args.push("--type_k".into());
                args.push(code.to_string());
                args.push("--type_v".into());
                args.push(code.to_string());
                if code != 0 && code != 1 {
                    args.push("--flash_attn".into());
                    args.push("true".into());
                }
            } else {
                warn!(
                    quant = %quant,
                    "NAOMI_PLANNER_KV_QUANT not a known type name; ignoring"
                );
            }
        }

        Self {
            name: "planner".into(),
            command: python,
            args,
            env: HashMap::new(),
            cwd: None,
            health_url: format!("http://{host}:{port}/v1/models"),
            health_timeout: Duration::from_secs(2),
            // Q4_K_M load can take ~30s cold; allow plenty of margin.
            start_timeout: Duration::from_secs(180),
            stop_timeout: Duration::from_secs(20),
        }
    }

    pub fn embedder_default() -> Self {
        // Defaults: llama.cpp's OpenAI-compatible server in `--embedding`
        // mode against a GGUF embedding model. Mirrors the planner shape
        // so a single venv (vllm-venv, which already has llama_cpp) hosts
        // both.
        let venv =
            std::env::var("NAOMI_EMBEDDER_VENV").unwrap_or_else(|_| home(".naomi/vllm-venv"));
        let python = PathBuf::from(&venv).join("bin/python");
        let model_dir = std::env::var("NAOMI_EMBEDDER_MODEL_DIR")
            .unwrap_or_else(|_| home(".naomi/models"));
        let model_file = std::env::var("NAOMI_EMBEDDER_MODEL_FILE")
            .unwrap_or_else(|_| "bge-m3-Q8_0.gguf".to_string());
        let model_path = std::env::var("NAOMI_EMBEDDER_MODEL_PATH")
            .unwrap_or_else(|_| format!("{model_dir}/{model_file}"));
        let port = std::env::var("NAOMI_EMBEDDER_PORT").unwrap_or_else(|_| "8002".into());
        let host = std::env::var("NAOMI_EMBEDDER_HOST").unwrap_or_else(|_| "127.0.0.1".into());
        let n_ctx = std::env::var("NAOMI_EMBEDDER_N_CTX").unwrap_or_else(|_| "8192".into());
        let n_gpu_layers =
            std::env::var("NAOMI_EMBEDDER_N_GPU_LAYERS").unwrap_or_else(|_| "-1".into());

        Self {
            name: "embedder".into(),
            command: python,
            args: vec![
                "-m".into(),
                "llama_cpp.server".into(),
                "--model".into(),
                model_path,
                "--host".into(),
                host.clone(),
                "--port".into(),
                port.clone(),
                "--n_ctx".into(),
                n_ctx,
                "--n_gpu_layers".into(),
                n_gpu_layers,
                "--embedding".into(),
                "true".into(),
            ],
            env: HashMap::new(),
            cwd: None,
            health_url: format!("http://{host}:{port}/v1/models"),
            health_timeout: Duration::from_secs(2),
            // Embedding models are smaller than the planner (~1 GB for
            // bge-m3 Q8_0) but still need a cold-load margin.
            start_timeout: Duration::from_secs(120),
            stop_timeout: Duration::from_secs(10),
        }
    }

    pub fn amygdala_default() -> Self {
        let cwd =
            PathBuf::from(std::env::var("NAOMI_AMYG_CWD").unwrap_or_else(|_| {
                "/home/loren/repo/naomi/services/amygdala".into()
            }));
        let venv_bin = cwd.join(".venv/bin");
        let port = std::env::var("NAOMI_AMYG_PORT").unwrap_or_else(|_| "8081".into());
        let host = std::env::var("NAOMI_AMYG_HOST").unwrap_or_else(|_| "127.0.0.1".into());
        let device = std::env::var("NAOMI_AMYG_DEVICE").unwrap_or_else(|_| "cuda".into());
        let mut args = vec![
            "--device".into(),
            device,
            "--port".into(),
            port.clone(),
            "--host".into(),
            host.clone(),
        ];
        if std::env::var("NAOMI_AMYG_MOCK_TRUNK")
            .map(|v| v != "0")
            .unwrap_or(false)
        {
            args.push("--use-mock-trunk".into());
        }

        Self {
            name: "amygdala".into(),
            command: venv_bin.join("naomi-amygdala"),
            args,
            env: HashMap::new(),
            cwd: Some(cwd),
            health_url: format!("http://{host}:{port}/healthz"),
            health_timeout: Duration::from_secs(2),
            start_timeout: Duration::from_secs(120),
            stop_timeout: Duration::from_secs(10),
        }
    }
}

fn home(rel: &str) -> String {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".into());
    format!("{home}/{rel}")
}

/// Open `<log_path>` for append, write a spawn-banner, return two
/// `Stdio` handles (one each for stdout and stderr) backed by the same
/// file. Errors propagate so the caller can fall back to null.
fn open_child_log(log_path: &Path, name: &str) -> std::io::Result<(Stdio, Stdio)> {
    if let Some(parent) = log_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)?;
    use std::io::Write;
    let _ = writeln!(
        f,
        "\n=== {} spawn at {} ===",
        name,
        chrono::Utc::now().to_rfc3339()
    );
    let dup = f.try_clone()?;
    Ok((Stdio::from(f), Stdio::from(dup)))
}

/// Map a user-facing KV cache element type name to the GGML type code
/// that `llama_cpp.server`'s `--type_k` / `--type_v` expect. The codes
/// are the integer values of the `ggml_type` enum in llama.cpp.
/// Returns `None` for unknown names so the caller can warn rather
/// than spawn a child that argparse will reject.
pub fn ggml_type_code(name: &str) -> Option<i32> {
    Some(match name.to_ascii_lowercase().as_str() {
        "fp32" | "f32" => 0,
        "fp16" | "f16" => 1,
        "q4_0" => 2,
        "q4_1" => 3,
        "q5_0" => 6,
        "q5_1" => 7,
        "q8_0" => 8,
        "q8_1" => 9,
        _ => return None,
    })
}

/// Single managed child. Holds the running `tokio::process::Child` (if
/// any) and the spec used to (re)spawn it.
pub struct ChildHandle {
    spec: ChildSpec,
    child: Option<Child>,
    http: reqwest::Client,
    /// Where the child's stdout+stderr land. `None` = nulled (default).
    /// Set via `with_log_dir` so a crashed planner / amygdala /
    /// embedder leaves a forensic trail instead of disappearing
    /// silently.
    log_dir: Option<PathBuf>,
}

impl ChildHandle {
    pub fn new(spec: ChildSpec) -> Self {
        let http = reqwest::Client::builder()
            .timeout(spec.health_timeout)
            .build()
            .expect("reqwest client builds with default config");
        Self {
            spec,
            child: None,
            http,
            log_dir: None,
        }
    }

    /// Route this child's stdout+stderr to `<log_dir>/<name>.log`.
    /// Files are append-mode, so successive spawns accumulate history
    /// (each spawn prefixes a banner so you can tell them apart).
    pub fn with_log_dir(mut self, log_dir: PathBuf) -> Self {
        self.log_dir = Some(log_dir);
        self
    }

    pub fn name(&self) -> &str {
        &self.spec.name
    }

    /// Replace the value following the named CLI flag (e.g. `--model`)
    /// in this child's spec. Effective on the next `start()`. Returns
    /// true when a substitution happened.
    pub fn set_arg_after(&mut self, flag: &str, value: &str) -> bool {
        if let Some(i) = self.spec.args.iter().position(|a| a == flag) {
            if let Some(slot) = self.spec.args.get_mut(i + 1) {
                *slot = value.to_string();
                return true;
            }
        }
        false
    }

    pub fn is_running(&mut self) -> bool {
        match &mut self.child {
            Some(c) => match c.try_wait() {
                Ok(None) => true,
                _ => false,
            },
            None => false,
        }
    }

    /// Spawn (if not already running) and block until the health URL
    /// returns 2xx or `start_timeout` elapses.
    pub async fn start(&mut self) -> Result<(), SupervisorError> {
        if self.is_running() {
            // Already up. Re-check health to confirm it's serving.
            return self.wait_healthy().await;
        }

        info!(
            name = self.spec.name,
            cmd = %self.spec.command.display(),
            "supervisor: spawning"
        );
        let mut cmd = Command::new(&self.spec.command);
        cmd.args(&self.spec.args)
            .stdin(Stdio::null())
            .kill_on_drop(true);
        // Parent-death signal: ask the kernel to SIGTERM us when the
        // orchestrator dies, no matter how (panic, SIGKILL, OOM-kill).
        // Without this, a hard parent-crash leaves children orphaned
        // holding GPU memory; the next `naomi` run then OOMs at model
        // load. `kill_on_drop` only fires when `Drop` runs, which
        // doesn't happen on a panic-aborted parent.
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `prctl` is async-signal-safe and touches only the
            // calling process — no Rust invariants involved. The
            // closure runs in the child between fork and exec.
            unsafe {
                cmd.pre_exec(|| {
                    // PR_SET_PDEATHSIG=1, SIGTERM=15.
                    let rc = prctl(1, 15, 0, 0, 0);
                    if rc != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        // Capture stdout/stderr if a log dir was set. Failure to open
        // the log file falls back to null rather than aborting the spawn.
        let stdio_pair: (Stdio, Stdio) = if let Some(dir) = &self.log_dir {
            let log_path = dir.join(format!("{}.log", self.spec.name));
            open_child_log(&log_path, &self.spec.name).unwrap_or_else(|e| {
                warn!(
                    error = %e,
                    path = %log_path.display(),
                    name = %self.spec.name,
                    "supervisor: open child log failed; nulling stdio",
                );
                (Stdio::null(), Stdio::null())
            })
        } else {
            (Stdio::null(), Stdio::null())
        };
        cmd.stdout(stdio_pair.0).stderr(stdio_pair.1);
        for (k, v) in &self.spec.env {
            cmd.env(k, v);
        }
        if let Some(dir) = &self.spec.cwd {
            cmd.current_dir(dir);
        }
        let child = cmd.spawn().map_err(|err| SupervisorError::Spawn {
            name: self.spec.name.clone(),
            err,
        })?;
        self.child = Some(child);
        self.wait_healthy().await
    }

    pub async fn wait_healthy(&self) -> Result<(), SupervisorError> {
        let deadline = Instant::now() + self.spec.start_timeout;
        let mut last_err = String::from("not yet polled");
        while Instant::now() < deadline {
            match self.http.get(&self.spec.health_url).send().await {
                Ok(resp) if resp.status().is_success() => {
                    info!(name = self.spec.name, "supervisor: healthy");
                    return Ok(());
                }
                Ok(resp) => {
                    last_err = format!("status {}", resp.status());
                }
                Err(e) => {
                    last_err = e.to_string();
                }
            }
            sleep(Duration::from_millis(500)).await;
        }
        Err(SupervisorError::StartTimeout {
            name: self.spec.name.clone(),
            secs: self.spec.start_timeout.as_secs(),
            last: last_err,
        })
    }

    /// SIGTERM the child, wait up to `stop_timeout`, then SIGKILL on
    /// timeout. Idempotent: if no child is running, returns Ok.
    pub async fn stop(&mut self) -> Result<(), SupervisorError> {
        let Some(mut child) = self.child.take() else {
            return Ok(());
        };
        let pid = child.id();
        info!(name = self.spec.name, pid = ?pid, "supervisor: stopping");

        // Best-effort SIGTERM first.
        if let Some(pid) = pid {
            // SAFETY: signal-sending is process-global; no Rust
            // invariants are violated. Failure (ESRCH if the child
            // already exited) is fine — we'll observe via try_wait.
            let _ = unsafe { kill(pid as i32, 15) };
        }

        let deadline = Instant::now() + self.spec.stop_timeout;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    info!(
                        name = self.spec.name,
                        status = ?status,
                        "supervisor: stopped"
                    );
                    return Ok(());
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        warn!(
                            name = self.spec.name,
                            "supervisor: stop_timeout — escalating to SIGKILL"
                        );
                        let _ = child.kill().await;
                        let _ = child.wait().await;
                        return Err(SupervisorError::StopTimeout {
                            name: self.spec.name.clone(),
                            secs: self.spec.stop_timeout.as_secs(),
                        });
                    }
                    sleep(Duration::from_millis(200)).await;
                }
                Err(e) => return Err(SupervisorError::Io(e)),
            }
        }
    }
}

// `libc::kill` via a thin extern. Avoids pulling in the libc crate
// just for this one call. `prctl` is Linux-only and is called with
// `PR_SET_PDEATHSIG` to wire up parent-death cleanup; the other args
// are required positional and ignored by that op.
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn prctl(option: i32, arg2: u64, arg3: u64, arg4: u64, arg5: u64) -> i32;
}

/// Top-level supervisor: holds whichever child handles the user opted
/// into (planner, embedder, amygdala). Use `pause_for_training` /
/// `resume_after_training` around the training phase — planner and
/// embedder are paused (their VRAM goes to the trainer); amygdala
/// stays up.
pub struct Supervisor {
    pub planner: Option<ChildHandle>,
    pub amygdala: Option<ChildHandle>,
    pub embedder: Option<ChildHandle>,
}

impl Supervisor {
    pub fn new() -> Self {
        Self {
            planner: None,
            amygdala: None,
            embedder: None,
        }
    }

    pub fn with_planner(mut self, spec: ChildSpec) -> Self {
        self.planner = Some(ChildHandle::new(spec));
        self
    }

    pub fn with_amygdala(mut self, spec: ChildSpec) -> Self {
        self.amygdala = Some(ChildHandle::new(spec));
        self
    }

    pub fn with_embedder(mut self, spec: ChildSpec) -> Self {
        self.embedder = Some(ChildHandle::new(spec));
        self
    }

    /// Route every managed child's stdout+stderr to
    /// `<log_dir>/<name>.log`. Idempotent. Call once after building
    /// the supervisor and before `start_all`.
    pub fn with_log_dir(mut self, log_dir: PathBuf) -> Self {
        if let Some(p) = self.planner.take() {
            self.planner = Some(p.with_log_dir(log_dir.clone()));
        }
        if let Some(a) = self.amygdala.take() {
            self.amygdala = Some(a.with_log_dir(log_dir.clone()));
        }
        if let Some(e) = self.embedder.take() {
            self.embedder = Some(e.with_log_dir(log_dir));
        }
        self
    }

    /// Bring up everything that's configured. Idempotent.
    pub async fn start_all(&mut self) -> Result<(), SupervisorError> {
        if let Some(p) = self.planner.as_mut() {
            p.start().await?;
        }
        if let Some(a) = self.amygdala.as_mut() {
            a.start().await?;
        }
        if let Some(e) = self.embedder.as_mut() {
            e.start().await?;
        }
        Ok(())
    }

    /// Stop everything. Best-effort; logs but does not fail on
    /// individual stop errors so shutdown stays robust.
    pub async fn stop_all(&mut self) {
        if let Some(p) = self.planner.as_mut() {
            if let Err(e) = p.stop().await {
                warn!("supervisor: planner stop: {e}");
            }
        }
        if let Some(a) = self.amygdala.as_mut() {
            if let Err(e) = a.stop().await {
                warn!("supervisor: amygdala stop: {e}");
            }
        }
        if let Some(e) = self.embedder.as_mut() {
            if let Err(err) = e.stop().await {
                warn!("supervisor: embedder stop: {err}");
            }
        }
    }

    /// Stop the planner and the embedder so the training phase can claim
    /// their VRAM. Amygdala stays up — it's small enough to coexist with
    /// the amygdala_heads trainer (which POSTs to it). For the
    /// planner_dpo trainer (Unsloth NF4 QLoRA on Qwen3-14B), the
    /// amygdala must additionally be paused via `pause_amygdala` because
    /// the QLoRA fine-tune saturates the 16 GB 4090 with the amygdala's
    /// 2 GB resident state still in VRAM.
    pub async fn pause_for_training(&mut self) -> Result<(), SupervisorError> {
        if let Some(p) = self.planner.as_mut() {
            p.stop().await?;
        }
        if let Some(e) = self.embedder.as_mut() {
            e.stop().await?;
        }
        Ok(())
    }

    /// Bring the planner and embedder back. Returns when both are
    /// serving traffic again.
    pub async fn resume_after_training(&mut self) -> Result<(), SupervisorError> {
        if let Some(p) = self.planner.as_mut() {
            p.start().await?;
        }
        if let Some(e) = self.embedder.as_mut() {
            e.start().await?;
        }
        Ok(())
    }

    /// Stop the amygdala child for the duration of a planner-side
    /// training subprocess. Required for `planner_dpo` (Unsloth NF4 QLoRA
    /// on Qwen3-14B), which fully saturates the 16 GB 4090. amygdala
    /// state is persisted to `~/.naomi/amygdala/checkpoints/trunk_state.pt`
    /// independently, so a stop/start round-trip is non-destructive.
    /// No-op when the supervisor isn't managing the amygdala.
    pub async fn pause_amygdala(&mut self) -> Result<(), SupervisorError> {
        if let Some(a) = self.amygdala.as_mut() {
            a.stop().await?;
        }
        Ok(())
    }

    /// Bring the amygdala back after a `pause_amygdala` round-trip.
    /// Returns once the service is serving traffic again.
    pub async fn resume_amygdala(&mut self) -> Result<(), SupervisorError> {
        if let Some(a) = self.amygdala.as_mut() {
            a.start().await?;
        }
        Ok(())
    }

    /// Update the planner's `--model` argument to a freshly-merged GGUF.
    /// Idempotent: a no-op if no planner is configured or no `--model`
    /// flag is present (the planner_default spec always sets one).
    /// Effective on the next `start()` — typically
    /// `resume_after_training` immediately after.
    pub fn set_planner_model_path(&mut self, path: &std::path::Path) -> bool {
        let Some(p) = self.planner.as_mut() else {
            return false;
        };
        p.set_arg_after("--model", &path.to_string_lossy())
    }
}

impl Default for Supervisor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fake_spec() -> ChildSpec {
        ChildSpec {
            name: "test".into(),
            command: PathBuf::from("/bin/true"),
            args: vec![
                "--host".into(),
                "127.0.0.1".into(),
                "--model".into(),
                "/old/path.gguf".into(),
                "--port".into(),
                "9000".into(),
            ],
            env: HashMap::new(),
            cwd: None,
            health_url: "http://x".into(),
            health_timeout: Duration::from_millis(1),
            start_timeout: Duration::from_millis(1),
            stop_timeout: Duration::from_millis(1),
        }
    }

    #[test]
    fn set_planner_model_path_swaps_the_arg_after_model() {
        let mut sup = Supervisor::new().with_planner(fake_spec());
        let new = PathBuf::from("/new/path.gguf");
        assert!(sup.set_planner_model_path(&new));
        let args = &sup.planner.as_ref().unwrap().spec.args;
        // `--model` followed by the new path; surrounding args unchanged.
        let i = args.iter().position(|a| a == "--model").unwrap();
        assert_eq!(args[i + 1], "/new/path.gguf");
        assert_eq!(args[0], "--host");
        assert_eq!(args[i + 2], "--port");
    }

    #[test]
    fn set_planner_model_path_no_planner_returns_false() {
        let mut sup = Supervisor::new();
        assert!(!sup.set_planner_model_path(std::path::Path::new("/x.gguf")));
    }
}
