//! `naomi.toml` — the single config file that drives the wake binary.
//!
//! Lives at `<data_dir>/naomi.toml`. Loaded at startup; missing file =
//! sane defaults (everything stubbed, no managed children, no trainer).
//! All knobs that used to be CLI flags live here so the binary's
//! command line stays a one-liner: `naomi [--data-dir DIR]`.
//!
//! The shape mirrors the runtime structs in `crate::config::Config`,
//! `crate::supervisor`, and `crate::sleep::training`, but is decoupled
//! so the on-disk format can evolve independently of the in-memory
//! types.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::info;

use crate::sleep::training::TrainingMode;
use crate::supervisor::{ChildSpec, Supervisor, ggml_type_code};

/// Replace the value following `flag` in `args`, if present. Used to
/// override a default child-spec arg from naomi.toml without rebuilding
/// the whole spec.
fn set_arg_after(args: &mut [String], flag: &str, value: &str) {
    if let Some(i) = args.iter().position(|a| a == flag) {
        if let Some(slot) = args.get_mut(i + 1) {
            *slot = value.to_string();
        }
    }
}

#[derive(Debug, Error)]
pub enum CfgError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("parse error: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("serialize error: {0}")]
    Serialize(#[from] toml::ser::Error),
}

/// Top-level shape of `naomi.toml`. All fields are optional; missing
/// sections fall back to defaults that keep the wake loop runnable
/// against in-process stubs (no servers required).
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct NaomiCfg {
    pub planner: PlannerCfg,
    pub embedder: EmbedderCfg,
    pub amygdala: AmygdalaCfg,
    pub trainer: TrainerCfg,
    pub ui: UiCfg,
    pub worker: WorkerCfg,
    pub paths: PathsCfg,
    pub reads: ReadsCfg,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct PathsCfg {
    /// Where naomi's read+write workspace lives — memories/ and inbox/
    /// hang off this. Separate from `data_dir` (the loren-only state:
    /// trace, SQLite, episodes, checkpoints, prompts) so the planner's
    /// edit surface can be locked to this dir while traces stay outside
    /// her writable scope. `~` is expanded against `$HOME`.
    pub workspace: String,
}

impl Default for PathsCfg {
    fn default() -> Self {
        Self {
            workspace: "~/naomi".to_string(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct ReadsCfg {
    /// Additional roots the planner is allowed to read from beyond the
    /// always-implicit workspace and data_dir. `~` is expanded against
    /// `$HOME`. Pass 3 of the cap-std refactor will gate read_file /
    /// list_files / read_doc_chunk against this list.
    pub allow: Vec<String>,
}

impl Default for ReadsCfg {
    fn default() -> Self {
        Self {
            allow: vec!["~/repo".into(), "~/3p".into()],
        }
    }
}

/// Expand a `~` prefix against `$HOME`. Leaves other paths unchanged.
/// Returns the original string as a PathBuf if `$HOME` isn't set (very
/// unusual on Unix; main.rs would have failed long before this anyway).
pub fn expand_tilde(s: &str) -> PathBuf {
    if let Some(rest) = s.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    if s == "~" {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home);
        }
    }
    PathBuf::from(s)
}

impl PathsCfg {
    pub fn resolved_workspace(&self) -> PathBuf {
        expand_tilde(&self.workspace)
    }
}

impl ReadsCfg {
    pub fn resolved_allow(&self) -> Vec<PathBuf> {
        self.allow.iter().map(|s| expand_tilde(s)).collect()
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct PlannerCfg {
    /// `false` (default): in-process stub, no server.
    /// `true`: connect to `url` (and optionally manage the child).
    pub enabled: bool,
    /// HTTP base URL of an OpenAI-compatible server. Defaults to the
    /// supervisor's `host:port` when `manage = true` and unset otherwise.
    pub url: Option<String>,
    pub model: Option<String>,
    pub bearer_token: Option<String>,
    /// `true`: spawn the planner as a managed subprocess. Required when
    /// you want sleep-time VRAM management (planner stopped during
    /// training, restarted after).
    pub manage: bool,
    /// Server-side context window the planner is launched with. Sets
    /// `--n_ctx` on llama.cpp's server. Hard wall on
    /// `prompt_tokens + generated_tokens`. KV cache scales linearly —
    /// 16K is a comfortable middle ground for a 4090 16GB with
    /// planner + amygdala + embedder co-resident at wake.
    pub n_ctx: Option<u32>,
    /// KV cache element type: `"fp16"` (default), `"q8_0"`, `"q4_0"`.
    /// Trades small quality loss for big VRAM savings — `q8_0` roughly
    /// halves KV memory and lets a 4090 16GB host 64K context. Maps to
    /// `--type_k` / `--type_v` on llama.cpp's server.
    pub kv_quant: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct EmbedderCfg {
    pub enabled: bool,
    pub url: Option<String>,
    pub model: Option<String>,
    /// Embedding dimension. Must match whatever the embedder produces.
    /// Default 1024 matches bge-m3 and the stub embedder.
    pub dim: Option<u32>,
    /// `true`: spawn the embedder as a managed subprocess (mirrors the
    /// planner). Stopped during sleep-time training so its VRAM is
    /// available to the trainer; brought back afterwards.
    pub manage: bool,
    /// Server-side context window for the embedder. Sets `--n_ctx`.
    /// bge-m3's max input is 8192 — no benefit to going higher.
    pub n_ctx: Option<u32>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct AmygdalaCfg {
    pub enabled: bool,
    pub url: Option<String>,
    pub manage: bool,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct TrainerCfg {
    /// Path to the `naomi-trainer` binary (typically
    /// `services/trainer/.venv/bin/naomi-trainer`). Unset → sleep
    /// emits trace markers only, no real training.
    pub binary: Option<PathBuf>,
    /// `mock` or `unsloth`. Defaults to `mock` when `binary` is set.
    pub mode: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct UiCfg {
    pub tui: bool,
}

impl Default for UiCfg {
    fn default() -> Self {
        Self { tui: true }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct WorkerCfg {
    /// Whether to spawn the tool worker subprocess at all. The worker
    /// existed to host bash / python / pip_install / edit_file /
    /// write_file / read_file / list_files behind a kernel-enforced FS
    /// sandbox. The knowledge-engine tool surface registers all of these
    /// in-process (path-scoped where it matters), so the worker is now
    /// vestigial — defaults to `false`. Set true if you still want the
    /// worker spawned (e.g. for legacy python tooling).
    pub enabled: bool,
    /// Unix user the tool worker subprocess runs as when spawned. When
    /// set, naomi invokes `sudo -n -u <user>` to drop privileges before
    /// exec'ing the worker. Requires a `NOPASSWD` sudoers entry. Unset =
    /// same-user spawn. Has no effect when `enabled = false`.
    ///
    /// Overridable at runtime by the `NAOMI_WORKER_AS` environment
    /// variable, which takes precedence.
    pub run_as: Option<String>,
}

impl Default for WorkerCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            run_as: None,
        }
    }
}

impl NaomiCfg {
    /// Read `<data_dir>/naomi.toml`. Missing file is fine — returns
    /// `Default::default()`. Any parse error is surfaced.
    pub fn load(data_dir: &Path) -> Result<Self, CfgError> {
        let path = data_dir.join("naomi.toml");
        if !path.exists() {
            return Ok(Self::default());
        }
        let body = std::fs::read_to_string(&path)?;
        let cfg: Self = toml::from_str(&body)?;
        info!(path = %path.display(), "loaded naomi.toml");
        Ok(cfg)
    }

    /// Write a starter `naomi.toml` if one doesn't exist yet. Helps
    /// discoverability — the user opens the data dir and finds an
    /// annotated template instead of guessing field names.
    pub fn write_starter_if_missing(data_dir: &Path) -> Result<(), CfgError> {
        let path = data_dir.join("naomi.toml");
        if path.exists() {
            return Ok(());
        }
        std::fs::write(&path, STARTER_TOML)?;
        info!(path = %path.display(), "wrote starter naomi.toml");
        Ok(())
    }

    /// Translate `[trainer]` into the runtime `TrainingMode`. Defaults
    /// to `Marker` (trace markers only) when no binary is configured.
    pub fn training_mode(&self) -> TrainingMode {
        match &self.trainer.binary {
            Some(path) => TrainingMode::Subprocess {
                binary: path.clone(),
                mode: self
                    .trainer
                    .mode
                    .clone()
                    .unwrap_or_else(|| "mock".into()),
            },
            None => TrainingMode::Marker,
        }
    }

    /// Build a `Supervisor` matching `manage = true` flags. Returns
    /// `None` if nothing is managed.
    pub fn build_supervisor(&self) -> Option<Supervisor> {
        if !(self.planner.manage || self.amygdala.manage || self.embedder.manage) {
            return None;
        }
        let mut sup = Supervisor::new();
        if self.planner.manage {
            let mut spec = ChildSpec::planner_default();
            if let Some(n_ctx) = self.planner.n_ctx {
                set_arg_after(&mut spec.args, "--n_ctx", &n_ctx.to_string());
            }
            if let Some(quant) = &self.planner.kv_quant {
                // `llama_cpp.server`'s `--type_k` / `--type_v` take
                // integer GGML type codes; we accept friendly names
                // and translate. Unknown names log a warning at
                // build_supervisor time and otherwise leave the
                // default (fp16) untouched.
                match ggml_type_code(quant) {
                    Some(code) => {
                        spec.args.push("--type_k".into());
                        spec.args.push(code.to_string());
                        spec.args.push("--type_v".into());
                        spec.args.push(code.to_string());
                        // Quantized KV cache requires Flash Attention
                        // (codes other than fp32=0 / fp16=1); enable
                        // it automatically so the user doesn't hit the
                        // generic "Failed to create llama_context".
                        if code != 0 && code != 1 {
                            spec.args.push("--flash_attn".into());
                            spec.args.push("true".into());
                        }
                    }
                    None => {
                        info!(
                            quant = %quant,
                            "[planner] kv_quant not a known type name; ignoring (default fp16 stays in effect)"
                        );
                    }
                }
            }
            sup = sup.with_planner(spec);
        }
        if self.amygdala.manage {
            sup = sup.with_amygdala(ChildSpec::amygdala_default());
        }
        if self.embedder.manage {
            let mut spec = ChildSpec::embedder_default();
            if let Some(n_ctx) = self.embedder.n_ctx {
                set_arg_after(&mut spec.args, "--n_ctx", &n_ctx.to_string());
            }
            sup = sup.with_embedder(spec);
        }
        Some(sup)
    }

    /// Resolved planner URL. `manage = true` and no explicit `url` →
    /// derive from `NAOMI_PLANNER_HOST`/`PORT` so the user doesn't
    /// repeat themselves.
    pub fn planner_url(&self) -> Option<String> {
        if let Some(url) = &self.planner.url {
            return Some(url.clone());
        }
        if self.planner.manage {
            let host = std::env::var("NAOMI_PLANNER_HOST").unwrap_or_else(|_| "127.0.0.1".into());
            let port = std::env::var("NAOMI_PLANNER_PORT").unwrap_or_else(|_| "8000".into());
            return Some(format!("http://{host}:{port}"));
        }
        None
    }

    pub fn embedder_url(&self) -> Option<String> {
        if let Some(url) = &self.embedder.url {
            return Some(url.clone());
        }
        if self.embedder.manage {
            let host = std::env::var("NAOMI_EMBEDDER_HOST").unwrap_or_else(|_| "127.0.0.1".into());
            let port = std::env::var("NAOMI_EMBEDDER_PORT").unwrap_or_else(|_| "8002".into());
            return Some(format!("http://{host}:{port}"));
        }
        None
    }

    pub fn amygdala_url(&self) -> Option<String> {
        if let Some(url) = &self.amygdala.url {
            return Some(url.clone());
        }
        if self.amygdala.manage {
            let host = std::env::var("NAOMI_AMYG_HOST").unwrap_or_else(|_| "127.0.0.1".into());
            let port = std::env::var("NAOMI_AMYG_PORT").unwrap_or_else(|_| "8081".into());
            return Some(format!("http://{host}:{port}"));
        }
        None
    }
}

const STARTER_TOML: &str = r#"# naomi.toml — single config for the wake binary.
# Sections you don't need can stay omitted; defaults are stubs (no
# servers required).

[planner]
# enabled = true → talk to a real planner over HTTP.
# manage  = true → naomi spawns the planner as a child process and
#                  stops/restarts it around sleep-time training so
#                  Qwen3-14B + LoRA can claim the VRAM. Defaults read
#                  NAOMI_PLANNER_* env vars (see scripts/serve-planner.sh).
enabled = false
manage  = false
# url      = "http://127.0.0.1:8000"
# model    = "/home/<you>/.naomi/models/Qwen3-14B-Q4_K_M.gguf"
# n_ctx    = 16384  # KV cache wall: prompt + output.
# kv_quant = "q8_0" # halves KV memory; pair with bigger n_ctx (e.g. 65536).

[embedder]
# enabled = true → real embedder over HTTP.
# manage  = true → naomi spawns the embedder as a child process and
#                  stops/restarts it around sleep-time training so the
#                  trainer can claim its VRAM. Defaults read
#                  NAOMI_EMBEDDER_* env vars.
enabled = false
manage  = false
# url   = "http://127.0.0.1:8002"
# model = "BAAI/bge-m3"
# dim   = 1024
# n_ctx = 8192

[amygdala]
enabled = false
manage  = false
# url = "http://127.0.0.1:8081"

[trainer]
# Set `binary` to enable sleep-time training. Mode `mock` writes
# placeholder checkpoint dirs (fast, GPU-free); `unsloth` runs the
# real NF4 QLoRA fine-tune.
# binary = "services/trainer/.venv/bin/naomi-trainer"
# mode   = "mock"

[ui]
# TUI on by default; pass `--headless` on the CLI to force a plain
# stdin/stdout chat (useful for tests and piping).
tui = true

[worker]
# Unix user the tool worker (python, edit_file, read_file, ...) runs
# as. With `run_as` set, naomi spawns the worker via `sudo -n -u <user>`
# so the kernel — not the orchestrator — enforces what the worker can
# touch. Trace, memory, and weights stay owned by the orchestrator's
# UID and are physically out of reach for skill subprocesses.
#
# Setup (one time):
#   sudo useradd --system --shell /usr/sbin/nologin naomi
#   sudo usermod -aG naomi $USER     # so you can read skill output
#   setfacl -m u:naomi:x ~           # let naomi traverse to data dir
#   mkdir -p <data_dir>/{skills,scratch,run,python_jobs,pip_logs,venv}
#   sudo chown -R naomi:naomi <data_dir>/{skills,scratch,run,python_jobs,pip_logs,venv}
#   sudo chmod 0750 <data_dir>/{skills,scratch,run,python_jobs,pip_logs,venv}
#   # /etc/sudoers.d/naomi-worker (visudo):
#   <you> ALL=(naomi) NOPASSWD: /path/to/naomi --mode worker *
#
# Leave commented for a same-user spawn (no privilege split).
# run_as = "naomi"
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_file_is_default() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = NaomiCfg::load(dir.path()).unwrap();
        assert!(!cfg.planner.enabled);
        assert!(!cfg.planner.manage);
        assert!(cfg.trainer.binary.is_none());
    }

    #[test]
    fn parses_a_real_toml() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("naomi.toml"),
            r#"
[planner]
enabled = true
manage  = true
url     = "http://127.0.0.1:8000"
model   = "/x/y.gguf"

[trainer]
binary = "/path/to/naomi-trainer"
mode   = "unsloth"

[ui]
tui = true
"#,
        )
        .unwrap();
        let cfg = NaomiCfg::load(dir.path()).unwrap();
        assert!(cfg.planner.enabled && cfg.planner.manage);
        assert_eq!(cfg.planner.url.as_deref(), Some("http://127.0.0.1:8000"));
        assert!(cfg.ui.tui);
        assert_eq!(
            cfg.trainer.binary,
            Some(PathBuf::from("/path/to/naomi-trainer"))
        );
        assert_eq!(cfg.trainer.mode.as_deref(), Some("unsloth"));
    }

    #[test]
    fn starter_toml_round_trips() {
        let parsed: NaomiCfg = toml::from_str(STARTER_TOML).expect("starter parses");
        assert!(!parsed.planner.enabled);
    }
}
