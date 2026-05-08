//! Training-job dispatcher.
//!
//! Real training is out-of-process Python (`services/trainer/`,
//! Unsloth NF4 QLoRA). This module:
//!
//! 1. Decides whether each head has enough labels to train.
//! 2. Spawns the trainer as a subprocess (`naomi-trainer train …`).
//! 3. Parses the trainer's JSON stdout and stamps the resulting
//!    checkpoint path into the `TrainingRun.checkpoint_after` field.
//!
//! Modes:
//! - [`TrainingMode::Disabled`]: emit no `TrainingRun` events. For
//!   tests of the rest of the sleep pipeline.
//! - [`TrainingMode::Marker`]: emit `TrainingRun` events with empty
//!   checkpoint refs. Old behaviour — useful when the trainer venv
//!   isn't installed yet.
//! - [`TrainingMode::Subprocess { binary, mode }`]: invoke
//!   `naomi-trainer train --mode {mock,unsloth} …` and parse the
//!   resulting checkpoint dir. `mode = "mock"` is fast and
//!   GPU-free; `mode = "unsloth"` runs the real fine-tune.

use std::path::PathBuf;
use std::process::Stdio;

use naomi_inference::NaomiId;
use naomi_trace::{
    CycleId, Event, Payload, SleepPhase as SleepPhaseEvent, SleepPhaseStatus,
    SleepProgress as SleepProgressEvent, ThreadId, TrainingRun, TrunkSwap, TraceWriter,
    event::Clock,
};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tracing::{info, warn};

use crate::sleep::reflection::ReflectionStats;
use crate::supervisor::Supervisor;

#[derive(Debug, Error)]
pub enum TrainingError {
    #[error("trace error: {0}")]
    Trace(#[from] naomi_trace::WriteError),
    #[error("trainer subprocess failed: {0}")]
    Subprocess(String),
    #[error("trainer output was not parseable JSON: {0}")]
    Parse(String),
    #[error("merge subprocess failed: {0}")]
    Merge(String),
}

/// What `training::run` should do for each enabled head.
#[derive(Clone, Debug)]
pub enum TrainingMode {
    /// Skip the phase entirely.
    Disabled,
    /// Emit `TrainingRun` events with empty refs (no subprocess).
    Marker,
    /// Spawn `naomi-trainer train …` and stamp the produced checkpoint.
    Subprocess {
        /// Path to the `naomi-trainer` executable. Typically
        /// `services/trainer/.venv/bin/naomi-trainer`.
        binary: PathBuf,
        /// `"mock"` for plumbing tests, `"unsloth"` for real training.
        mode: String,
    },
}

impl Default for TrainingMode {
    fn default() -> Self {
        Self::Marker
    }
}

#[derive(Clone, Debug)]
pub struct TrainingConfig {
    pub mode: TrainingMode,
    /// Minimum preference pairs collected this cycle before planner
    /// DPO runs. Below this, the planner head is skipped.
    pub planner_dpo_min_pairs: usize,
    /// Minimum outcome labels before amygdala-heads training runs.
    pub amygdala_min_labels: usize,
    /// Optional post-training merge of the new planner LoRA into a
    /// fresh Q4_K_M GGUF. The bridge between Unsloth NF4 training and
    /// llama.cpp Q4_K_M serving on a 16GB laptop where vLLM doesn't
    /// fit. Disabled by default so the rest of the pipeline runs in
    /// environments without llama.cpp tooling installed.
    pub merge: MergeMode,
}

/// Where to find `naomi-merge` and how to drive it. `Disabled` is the
/// default — sleep produces a PEFT adapter and stops there.
#[derive(Clone, Debug)]
pub enum MergeMode {
    Disabled,
    Enabled {
        /// Path to the `naomi-merge` executable (typically
        /// `services/trainer/.venv/bin/naomi-merge`).
        binary: PathBuf,
        /// Base model id passed through to the merge subprocess
        /// (must match the GGUF base served by llama.cpp).
        base_model: String,
        /// Directory to write the post-merge Q4_K_M GGUFs to. Each
        /// sleep produces one file named `<sleep_cycle_id>.gguf`.
        output_dir: PathBuf,
        /// Optional override for `NAOMI_LLAMA_CPP_DIR` (passed via env
        /// to the merge subprocess so it can find `convert_hf_to_gguf.py`
        /// and `llama-quantize`).
        llama_cpp_dir: Option<PathBuf>,
        /// Keep this many most-recent GGUFs under `output_dir`. Older
        /// files get unlinked after a successful merge.
        gc_keep: usize,
    },
}

impl Default for MergeMode {
    fn default() -> Self {
        Self::Disabled
    }
}

impl MergeMode {
    /// Build a MergeMode from env. Default: Enabled — the merge is the
    /// only path that gets a freshly-trained planner LoRA into the
    /// served Q4_K_M GGUF on this stack, so disabling it severs the
    /// loop. Explicit opt-out via `NAOMI_MERGE_ENABLE=0` for cases
    /// where the merge tools aren't installed (CI, dev environments
    /// that only exercise mock-mode training).
    pub fn from_env() -> Self {
        let disabled = std::env::var("NAOMI_MERGE_ENABLE")
            .ok()
            .map(|v| matches!(v.trim(), "0" | "false" | "no" | "off"))
            .unwrap_or(false);
        if disabled {
            return Self::Disabled;
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| "/root".into());
        let binary = PathBuf::from(
            std::env::var("NAOMI_MERGE_BINARY").unwrap_or_else(|_| {
                format!("{home}/repo/naomi/services/trainer/.venv/bin/naomi-merge")
            }),
        );
        let base_model = std::env::var("NAOMI_MERGE_BASE_MODEL")
            .unwrap_or_else(|_| "Qwen/Qwen3-14B".into());
        let output_dir = PathBuf::from(
            std::env::var("NAOMI_MERGE_OUTPUT_DIR")
                .unwrap_or_else(|_| format!("{home}/.naomi/models")),
        );
        let llama_cpp_dir = std::env::var("NAOMI_LLAMA_CPP_DIR")
            .ok()
            .map(PathBuf::from);
        let gc_keep = std::env::var("NAOMI_MERGE_GC_KEEP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3usize);
        Self::Enabled {
            binary,
            base_model,
            output_dir,
            llama_cpp_dir,
            gc_keep,
        }
    }
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            mode: TrainingMode::default(),
            planner_dpo_min_pairs: 1,
            amygdala_min_labels: 1,
            merge: MergeMode::default(),
        }
    }
}

#[derive(Debug, Default)]
pub struct TrainingStats {
    pub jobs_dispatched: usize,
    pub jobs_succeeded: usize,
    /// Set when the post-DPO merge produced a fresh Q4_K_M GGUF; the
    /// caller (sleep mod) hands this to the supervisor so the planner
    /// restart picks it up.
    pub planner_gguf: Option<PathBuf>,
}

/// Bundles the sleep-cycle's tracing context so we can stream
/// `SleepPhase` and `SleepProgress` events from inside subprocess
/// wrappers without threading four arguments everywhere.
struct ProgressCtx<'a> {
    trace: &'a TraceWriter,
    clock: &'a Clock,
    cycle_id: CycleId,
    thread_id: Option<ThreadId>,
}

impl ProgressCtx<'_> {
    async fn emit_phase(
        &self,
        phase: &str,
        head: Option<&str>,
        status: SleepPhaseStatus,
        note: Option<String>,
    ) {
        let ev = Event::new(
            self.clock,
            self.cycle_id,
            None,
            self.thread_id,
            Payload::SleepPhase(SleepPhaseEvent {
                phase: phase.to_string(),
                head: head.map(str::to_string),
                status,
                note,
            }),
        );
        if let Err(e) = self.trace.write(ev).await {
            warn!(error = %e, phase = phase, "training: SleepPhase write failed");
        }
    }

    async fn emit_progress(&self, p: SleepProgressEvent) {
        let ev = Event::new(
            self.clock,
            self.cycle_id,
            None,
            self.thread_id,
            Payload::SleepProgress(p),
        );
        if let Err(e) = self.trace.write(ev).await {
            warn!(error = %e, "training: SleepProgress write failed");
        }
    }
}

pub async fn run(
    trace: &TraceWriter,
    clock: &Clock,
    naomi_id: NaomiId,
    data_dir: &std::path::Path,
    cycle_id: CycleId,
    thread_id: Option<ThreadId>,
    reflection: &ReflectionStats,
    cfg: &TrainingConfig,
    supervisor: Option<&mut Supervisor>,
) -> Result<TrainingStats, TrainingError> {
    let mut stats = TrainingStats::default();
    if matches!(cfg.mode, TrainingMode::Disabled) {
        return Ok(stats);
    }

    let pctx = ProgressCtx {
        trace,
        clock,
        cycle_id,
        thread_id,
    };

    let planner_eligible = reflection.preferences >= cfg.planner_dpo_min_pairs;
    let amygdala_eligible = reflection.outcome_labels >= cfg.amygdala_min_labels;

    // Reborrow the supervisor through the planner_dpo and amygdala_heads
    // phases. Each phase needs `&mut` for its own pause/resume calls.
    let mut supervisor = supervisor;

    if planner_eligible {
        // planner_dpo (Unsloth NF4 QLoRA on Qwen3-14B) saturates the 4090
        // 16 GB; the amygdala's ~2 GB resident state must be evicted for
        // training to fit. Stop it before invoking the trainer; restart
        // unconditionally afterwards (even on trainer failure) so the
        // amygdala_heads phase below — and any subsequent wake — has a
        // live service to talk to.
        let amygdala_paused = if matches!(cfg.mode, TrainingMode::Subprocess { .. }) {
            if let Some(sup) = supervisor.as_deref_mut() {
                if let Err(e) = sup.pause_amygdala().await {
                    warn!(error = %e, "supervisor: failed to pause amygdala for planner_dpo");
                    false
                } else {
                    true
                }
            } else {
                false
            }
        } else {
            false
        };

        let after = run_one(cfg, "planner_dpo", data_dir, naomi_id, cycle_id, &pctx).await;

        if amygdala_paused {
            if let Some(sup) = supervisor.as_deref_mut() {
                if let Err(e) = sup.resume_amygdala().await {
                    warn!(error = %e, "supervisor: failed to resume amygdala after planner_dpo");
                }
            }
        }
        let after_path = after.as_ref().map(|r| r.checkpoint_dir.clone());
        emit_training_run(trace, clock, cycle_id, thread_id, "planner_dpo", &after_path).await?;
        stats.jobs_dispatched += 1;
        if after.is_some() {
            stats.jobs_succeeded += 1;
        }

        // Post-DPO merge: convert the PEFT adapter into a fresh
        // Q4_K_M GGUF that the supervisor will restart the planner
        // against. Only runs when both the adapter dir is real (i.e.
        // an actual fine-tune happened, not a marker-mode cycle) and
        // the merge mode is explicitly enabled.
        if let (Some(adapter_dir), MergeMode::Enabled { .. }) = (&after_path, &cfg.merge) {
            pctx.emit_phase("merge", Some("planner_dpo"), SleepPhaseStatus::Start, None)
                .await;
            match invoke_merge(&cfg.merge, naomi_id, cycle_id, adapter_dir, &pctx).await {
                Ok(Some(gguf_path)) => {
                    info!(
                        gguf = %gguf_path.display(),
                        "merge produced new planner GGUF",
                    );
                    pctx.emit_phase(
                        "merge",
                        Some("planner_dpo"),
                        SleepPhaseStatus::EndOk,
                        Some(format!("gguf={}", gguf_path.display())),
                    )
                    .await;
                    stats.planner_gguf = Some(gguf_path);
                }
                Ok(None) => {
                    // merge disabled — unreachable here but cheap
                    pctx.emit_phase("merge", Some("planner_dpo"), SleepPhaseStatus::EndOk, None)
                        .await;
                }
                Err(err) => {
                    warn!(
                        error = %err,
                        "post-DPO merge failed; planner will continue serving prior GGUF",
                    );
                    pctx.emit_phase(
                        "merge",
                        Some("planner_dpo"),
                        SleepPhaseStatus::EndErr,
                        Some(err.to_string()),
                    )
                    .await;
                }
            }
        }
    }

    if amygdala_eligible {
        let after = run_one(cfg, "amygdala_heads", data_dir, naomi_id, cycle_id, &pctx).await;
        emit_training_run(
            trace,
            clock,
            cycle_id,
            thread_id,
            "amygdala_heads",
            &after.as_ref().map(|r| r.checkpoint_dir.clone()),
        )
        .await?;
        stats.jobs_dispatched += 1;
        if let Some(result) = &after {
            stats.jobs_succeeded += 1;
            // Trunk swap → TrunkSwap event so the next wake's planner-
            // as-reflector can correlate behavior changes with the
            // substrate move. Emitted only when the service actually
            // updated trunk weights (false on heads-only paths or
            // when amygdala training was a no-op).
            if result.trunk_swapped {
                emit_trunk_swap(
                    trace,
                    clock,
                    cycle_id,
                    thread_id,
                    &result.checkpoint_dir,
                    result.shrink_perturb_fired,
                    result.rnd_predictors_reset,
                )
                .await?;
            }
        }
    }

    Ok(stats)
}

/// Result of a successful trainer subprocess run, threaded back through
/// `run_one` so the amygdala_heads call site can emit a `TrunkSwap`
/// event with the right metadata when the trunk's weights actually
/// changed this cycle.
#[derive(Clone, Debug)]
pub struct TrainerResult {
    pub checkpoint_dir: String,
    pub trunk_swapped: bool,
    pub shrink_perturb_fired: bool,
    pub rnd_predictors_reset: u32,
}

async fn run_one(
    cfg: &TrainingConfig,
    component: &str,
    data_dir: &std::path::Path,
    naomi_id: NaomiId,
    cycle_id: CycleId,
    pctx: &ProgressCtx<'_>,
) -> Option<TrainerResult> {
    match &cfg.mode {
        TrainingMode::Disabled | TrainingMode::Marker => None,
        TrainingMode::Subprocess { binary, mode } => {
            pctx.emit_phase("training", Some(component), SleepPhaseStatus::Start, None)
                .await;
            match invoke_trainer(binary, mode, component, data_dir, naomi_id, cycle_id, pctx).await
            {
                Ok(result) => {
                    pctx.emit_phase(
                        "training",
                        Some(component),
                        SleepPhaseStatus::EndOk,
                        Some(format!("ckpt={}", result.checkpoint_dir)),
                    )
                    .await;
                    Some(result)
                }
                Err(err) => {
                    warn!(
                        component = component,
                        error = %err,
                        "trainer subprocess failed; emitting TrainingRun without checkpoint",
                    );
                    pctx.emit_phase(
                        "training",
                        Some(component),
                        SleepPhaseStatus::EndErr,
                        Some(err.to_string()),
                    )
                    .await;
                    None
                }
            }
        }
    }
}

async fn invoke_trainer(
    binary: &std::path::Path,
    mode: &str,
    component: &str,
    data_dir: &std::path::Path,
    naomi_id: NaomiId,
    cycle_id: CycleId,
    pctx: &ProgressCtx<'_>,
) -> Result<TrainerResult, TrainingError> {
    info!(
        binary = %binary.display(),
        component = component,
        mode = mode,
        "spawning trainer",
    );
    let mut child = Command::new(binary)
        .arg("train")
        .arg("--component")
        .arg(component)
        .arg("--trace-dir")
        .arg(data_dir)
        .arg("--naomi-id")
        .arg(naomi_id.to_string())
        .arg("--sleep-cycle-id")
        .arg(cycle_id.to_string())
        .arg("--mode")
        .arg(mode)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| TrainingError::Subprocess(e.to_string()))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| TrainingError::Subprocess("no stdout pipe".into()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| TrainingError::Subprocess("no stderr pipe".into()))?;

    // Stream stderr to our own stderr so subprocess crashes still
    // surface in the daemon's logs. We don't parse it.
    tokio::spawn(async move {
        let mut reader = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = reader.next_line().await {
            warn!(target: "naomi-trainer", "{line}");
        }
    });

    let mut reader = BufReader::new(stdout).lines();
    let mut last_json: Option<serde_json::Value> = None;
    while let Some(line) = reader
        .next_line()
        .await
        .map_err(|e| TrainingError::Subprocess(e.to_string()))?
    {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let value: serde_json::Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => {
                // Not JSON — could be a stray print. Log and skip.
                tracing::debug!(target: "naomi-trainer", "{trimmed}");
                continue;
            }
        };
        if let Some(progress) = parse_progress(&value, "training", Some(component)) {
            pctx.emit_progress(progress).await;
            continue;
        }
        // Treat any non-progress JSON as a candidate result line. The
        // last one wins so "checkpoint_dir" arriving after streaming
        // events is what we return.
        last_json = Some(value);
    }

    let status = child
        .wait()
        .await
        .map_err(|e| TrainingError::Subprocess(e.to_string()))?;
    if !status.success() {
        return Err(TrainingError::Subprocess(format!("exit={status}")));
    }

    let value = last_json.ok_or_else(|| TrainingError::Parse("trainer wrote no JSON".into()))?;
    let path = value
        .get("checkpoint_dir")
        .and_then(|v| v.as_str())
        .ok_or_else(|| TrainingError::Parse(format!("no checkpoint_dir in: {value}")))?;
    Ok(TrainerResult {
        checkpoint_dir: path.to_string(),
        trunk_swapped: value
            .get("trunk_swapped")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        shrink_perturb_fired: value
            .get("shrink_perturb_fired")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        rnd_predictors_reset: value
            .get("rnd_predictors_reset")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32,
    })
}

/// Translate a JSONL line from a trainer/merge subprocess into a
/// `SleepProgress` event. Returns `None` for lines that aren't progress
/// records (e.g. the final result line, or lines from older trainers
/// that don't emit progress yet).
fn parse_progress(
    value: &serde_json::Value,
    default_phase: &str,
    default_head: Option<&str>,
) -> Option<SleepProgressEvent> {
    let kind = value.get("kind").and_then(|v| v.as_str())?;
    if kind != "step" && kind != "progress" {
        return None;
    }
    let phase = value
        .get("phase")
        .and_then(|v| v.as_str())
        .unwrap_or(default_phase)
        .to_string();
    let head = value
        .get("head")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| default_head.map(str::to_string));
    let step = value.get("step").and_then(|v| v.as_u64()).map(|n| n as u32);
    let total = value
        .get("total")
        .and_then(|v| v.as_u64())
        .map(|n| n as u32);
    let mut metrics = std::collections::BTreeMap::new();
    if let Some(obj) = value.get("metrics").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(f) = v.as_f64() {
                metrics.insert(k.clone(), f as f32);
            }
        }
    }
    let message = value
        .get("message")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    Some(SleepProgressEvent {
        phase,
        head,
        step,
        total,
        metrics,
        message,
    })
}

/// Spawn `naomi-merge` to fold the PEFT adapter into a fresh Q4_K_M
/// GGUF, GC older outputs in the same directory, and return the new
/// GGUF path. Returns `Ok(None)` only when merge is disabled (which is
/// already filtered upstream); errors propagate so the caller can warn.
async fn invoke_merge(
    mode: &MergeMode,
    naomi_id: NaomiId,
    cycle_id: CycleId,
    adapter_dir: &str,
    pctx: &ProgressCtx<'_>,
) -> Result<Option<PathBuf>, TrainingError> {
    let MergeMode::Enabled {
        binary,
        base_model,
        output_dir,
        llama_cpp_dir,
        gc_keep,
    } = mode
    else {
        return Ok(None);
    };

    let naomi_output_dir = output_dir.join(naomi_id.to_string());
    if let Err(e) = tokio::fs::create_dir_all(&naomi_output_dir).await {
        return Err(TrainingError::Merge(format!(
            "create {}: {}",
            naomi_output_dir.display(),
            e
        )));
    }
    let output_gguf = naomi_output_dir.join(format!("{cycle_id}.gguf"));

    info!(
        binary = %binary.display(),
        base_model = %base_model,
        adapter = %adapter_dir,
        output = %output_gguf.display(),
        "spawning naomi-merge",
    );
    let mut cmd = Command::new(binary);
    cmd.arg("--base-model")
        .arg(base_model)
        .arg("--adapter-dir")
        .arg(adapter_dir)
        .arg("--output-gguf")
        .arg(&output_gguf);
    if let Some(dir) = llama_cpp_dir {
        cmd.arg("--llama-cpp-dir").arg(dir);
        cmd.env("NAOMI_LLAMA_CPP_DIR", dir);
    }
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| TrainingError::Merge(e.to_string()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| TrainingError::Merge("no stdout pipe".into()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| TrainingError::Merge("no stderr pipe".into()))?;

    // Mirror stderr to our logs but also keep a tail for the error message.
    let stderr_tail: std::sync::Arc<tokio::sync::Mutex<std::collections::VecDeque<String>>> =
        std::sync::Arc::new(tokio::sync::Mutex::new(std::collections::VecDeque::new()));
    let tail_clone = stderr_tail.clone();
    tokio::spawn(async move {
        let mut reader = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = reader.next_line().await {
            warn!(target: "naomi-merge", "{line}");
            let mut tail = tail_clone.lock().await;
            if tail.len() >= 20 {
                tail.pop_front();
            }
            tail.push_back(line);
        }
    });

    let mut reader = BufReader::new(stdout).lines();
    while let Some(line) = reader
        .next_line()
        .await
        .map_err(|e| TrainingError::Merge(e.to_string()))?
    {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let value: serde_json::Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => {
                tracing::debug!(target: "naomi-merge", "{trimmed}");
                continue;
            }
        };
        if let Some(progress) = parse_progress(&value, "merge", Some("planner_dpo")) {
            pctx.emit_progress(progress).await;
        }
        // Non-progress JSON (e.g. final result) is ignored — the
        // merge result is identified by the GGUF being on disk.
    }

    let status = child
        .wait()
        .await
        .map_err(|e| TrainingError::Merge(e.to_string()))?;
    if !status.success() {
        let tail = stderr_tail.lock().await;
        let tail_str: Vec<&str> = tail.iter().map(String::as_str).collect();
        return Err(TrainingError::Merge(format!(
            "exit={} stderr_tail={}",
            status,
            tail_str.join(" | ")
        )));
    }

    if let Err(e) = gc_old_ggufs(&naomi_output_dir, *gc_keep).await {
        warn!(error = %e, "merge GC failed (non-fatal)");
    }

    Ok(Some(output_gguf))
}

/// Keep the `keep` newest `*.gguf` files under `dir`; unlink the rest.
async fn gc_old_ggufs(dir: &std::path::Path, keep: usize) -> std::io::Result<()> {
    if keep == 0 {
        return Ok(());
    }
    let mut entries = Vec::new();
    let mut rd = tokio::fs::read_dir(dir).await?;
    while let Some(entry) = rd.next_entry().await? {
        if entry
            .path()
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s == "gguf")
            .unwrap_or(false)
        {
            let meta = entry.metadata().await?;
            let mtime = meta.modified().ok();
            entries.push((entry.path(), mtime));
        }
    }
    entries.sort_by_key(|(_, mtime)| std::cmp::Reverse(*mtime));
    for (path, _) in entries.into_iter().skip(keep) {
        if let Err(e) = tokio::fs::remove_file(&path).await {
            warn!(path = %path.display(), error = %e, "merge GC: rm failed");
        }
    }
    Ok(())
}

async fn emit_training_run(
    trace: &TraceWriter,
    clock: &Clock,
    cycle_id: CycleId,
    thread_id: Option<ThreadId>,
    component: &str,
    checkpoint_after: &Option<String>,
) -> Result<(), TrainingError> {
    let ev = Event::new(
        clock,
        cycle_id,
        None,
        thread_id,
        Payload::TrainingRun(TrainingRun {
            component: component.to_string(),
            checkpoint_before: String::new(),
            checkpoint_after: checkpoint_after.clone().unwrap_or_default(),
        }),
    );
    trace.write(ev).await?;
    Ok(())
}

async fn emit_trunk_swap(
    trace: &TraceWriter,
    clock: &Clock,
    cycle_id: CycleId,
    thread_id: Option<ThreadId>,
    checkpoint_after: &str,
    shrink_perturb_fired: bool,
    rnd_predictors_reset: u32,
) -> Result<(), TrainingError> {
    let ev = Event::new(
        clock,
        cycle_id,
        None,
        thread_id,
        Payload::TrunkSwap(TrunkSwap {
            checkpoint_after: checkpoint_after.to_string(),
            shrink_perturb_fired,
            rnd_predictors_reset,
        }),
    );
    trace.write(ev).await?;
    Ok(())
}
