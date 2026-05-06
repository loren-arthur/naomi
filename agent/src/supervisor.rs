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
use std::path::PathBuf;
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
        let n_ctx = std::env::var("NAOMI_PLANNER_N_CTX").unwrap_or_else(|_| "8192".into());
        let n_gpu_layers =
            std::env::var("NAOMI_PLANNER_N_GPU_LAYERS").unwrap_or_else(|_| "-1".into());
        let chat_format =
            std::env::var("NAOMI_PLANNER_CHAT_FORMAT").unwrap_or_else(|_| "chatml".into());

        Self {
            name: "planner".into(),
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
                "--chat_format".into(),
                chat_format,
            ],
            env: HashMap::new(),
            cwd: None,
            health_url: format!("http://{host}:{port}/v1/models"),
            health_timeout: Duration::from_secs(2),
            // Q4_K_M load can take ~30s cold; allow plenty of margin.
            start_timeout: Duration::from_secs(180),
            stop_timeout: Duration::from_secs(20),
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

/// Single managed child. Holds the running `tokio::process::Child` (if
/// any) and the spec used to (re)spawn it.
pub struct ChildHandle {
    spec: ChildSpec,
    child: Option<Child>,
    http: reqwest::Client,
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
        }
    }

    pub fn name(&self) -> &str {
        &self.spec.name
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
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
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

/// `libc::kill` via a thin extern. Avoids pulling in the libc crate
/// just for this one call.
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

/// Top-level supervisor: holds whichever child handles the user opted
/// into (planner, amygdala, or both). Use `pause_for_training` /
/// `resume_after_training` around the training phase.
pub struct Supervisor {
    pub planner: Option<ChildHandle>,
    pub amygdala: Option<ChildHandle>,
}

impl Supervisor {
    pub fn new() -> Self {
        Self {
            planner: None,
            amygdala: None,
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

    /// Bring up everything that's configured. Idempotent.
    pub async fn start_all(&mut self) -> Result<(), SupervisorError> {
        if let Some(p) = self.planner.as_mut() {
            p.start().await?;
        }
        if let Some(a) = self.amygdala.as_mut() {
            a.start().await?;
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
    }

    /// Stop the planner so the training phase can claim its VRAM.
    /// Amygdala stays up — it's small enough to coexist with the
    /// trainer.
    pub async fn pause_for_training(&mut self) -> Result<(), SupervisorError> {
        if let Some(p) = self.planner.as_mut() {
            p.stop().await?;
        }
        Ok(())
    }

    /// Bring the planner back. Returns when it's serving traffic again.
    pub async fn resume_after_training(&mut self) -> Result<(), SupervisorError> {
        if let Some(p) = self.planner.as_mut() {
            p.start().await?;
        }
        Ok(())
    }
}

impl Default for Supervisor {
    fn default() -> Self {
        Self::new()
    }
}
