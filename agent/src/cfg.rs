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
use crate::supervisor::{ChildSpec, Supervisor};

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

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct UiCfg {
    pub tui: bool,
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
        if !(self.planner.manage || self.amygdala.manage) {
            return None;
        }
        let mut sup = Supervisor::new();
        if self.planner.manage {
            sup = sup.with_planner(ChildSpec::planner_default());
        }
        if self.amygdala.manage {
            sup = sup.with_amygdala(ChildSpec::amygdala_default());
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
# url   = "http://127.0.0.1:8000"
# model = "/home/<you>/.naomi/models/Qwen3-14B-Q4_K_M.gguf"

[embedder]
enabled = false
# url   = "http://127.0.0.1:8001"
# model = "BAAI/bge-m3"
# dim   = 1024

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
tui = false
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
