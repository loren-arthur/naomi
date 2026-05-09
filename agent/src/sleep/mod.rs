//! Sleep cycle — offline mode.
//!
//! See `docs/sleep/overview.md`. The phases:
//!
//! 1. SleepCycleStart — trace marker (caller already wrote it).
//! 2. Reflection — planner-as-reflector reads the trace with hindsight,
//!    emits `Reflection` + `OutcomeLabel` + `PlannerPreference` events.
//! 3. Training — placeholder `TrainingRun` events per head; real
//!    training is out-of-process Python.
//! 4. SHY — global salience decay over the hippocampus, with
//!    reinforcement bumps for cycles labeled high-impact.
//! 5. SleepCycleEnd — trace marker (caller writes it).
//!
//! The orchestrator function [`run`] glues them together. The pump's
//! `run_sleep` calls into this and brackets it with the start/end
//! markers and the `last_sleep` clock update. The offline
//! `naomi-sleep` binary calls the per-phase helpers directly so a
//! single trace can be processed in steps (planner up for reflection,
//! planner down for training) without re-running upstream phases.

pub mod reflection;
pub mod replay;
pub mod shy;
pub mod training;

use std::path::Path;

use naomi_inference::{NaomiId, ReflectionJudge};
use naomi_trace::{
    CycleId, Event, Payload, SleepPhase as SleepPhaseEvent,
    SleepPhaseStatus, ThreadId, TraceWriter, event::Clock,
};

use crate::config::Tunables;
use crate::hippocampus::Hippocampus;
use crate::sleep::training::TrainingMode;
use crate::supervisor::Supervisor;

/// Emit a `SleepPhase` event under the parent sleep cycle. Best-effort:
/// we log on failure but don't propagate, since dropping a TUI marker
/// must never abort the underlying sleep work.
pub(crate) async fn emit_phase(
    trace: &TraceWriter,
    clock: &Clock,
    cycle_id: CycleId,
    thread_id: Option<ThreadId>,
    phase: &str,
    head: Option<&str>,
    status: SleepPhaseStatus,
    note: Option<String>,
) {
    let ev = Event::new(
        clock,
        cycle_id,
        None,
        thread_id,
        Payload::SleepPhase(SleepPhaseEvent {
            phase: phase.to_string(),
            head: head.map(str::to_string),
            status,
            note,
        }),
    );
    if let Err(e) = trace.write(ev).await {
        tracing::warn!(error = %e, phase = phase, "sleep: failed to write SleepPhase event");
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SleepError {
    #[error("replay error: {0}")]
    Replay(#[from] replay::ReplayError),
    #[error("reflection error: {0}")]
    Reflection(#[from] reflection::ReflectionError),
    #[error("training error: {0}")]
    Training(#[from] training::TrainingError),
    #[error("shy/hippo error: {0}")]
    Shy(#[from] crate::hippocampus::HippoError),
    #[error("trace error: {0}")]
    Trace(#[from] naomi_trace::WriteError),
    #[error("supervisor error: {0}")]
    Supervisor(String),
}

#[derive(Debug, Default)]
pub struct SleepStats {
    pub batches: usize,
    pub outcome_labels: usize,
    pub preferences: usize,
    pub training_jobs: usize,
    pub training_succeeded: usize,
    pub episodes_decayed: usize,
    pub episodes_reinforced: usize,
    /// Revision #5 — fraction of `outcome_labels` that cleared the
    /// training-eligibility floor. `None` when no labels were emitted.
    pub training_eligibility_ratio: Option<f32>,
    /// Revision #3 — count of `JudgmentDivergence` events emitted this
    /// cycle. Useful for tests and observability.
    pub judgment_divergences: usize,
    /// Revision #3 — mean absolute `JudgmentDivergence.divergence`
    /// across this cycle's reflection cross-checks. `None` when no
    /// divergence events were emitted.
    pub mean_abs_judgment_divergence: Option<f32>,
}

pub struct SleepCtx<'a, J: ?Sized, H> {
    pub naomi_id: NaomiId,
    pub data_dir: &'a Path,
    pub clock: &'a Clock,
    pub trace: &'a TraceWriter,
    pub judge: &'a J,
    pub hippo: &'a mut H,
    pub tunables: &'a Tunables,
    pub training_mode: TrainingMode,
    /// Optional process supervisor. When present, the training phase
    /// stops the planner before invoking the trainer and brings it
    /// back when training is done — VRAM management for the case
    /// where planner + trainer can't co-resident.
    pub supervisor: Option<&'a mut Supervisor>,
    pub thread_id: Option<ThreadId>,
    /// Cycle id for the sleep run; the caller already emitted the
    /// `SleepCycleStart` event under this id and will emit the matching
    /// `SleepCycleEnd` after we return.
    pub cycle_id: CycleId,
    /// Naomi's personality, threaded into the reflection system prompt
    /// so hindsight labels carry her stance. `""` skips the prepend.
    pub personality: &'a str,
}

/// Run the full sleep pipeline (reflection → training → SHY) end-to-end.
pub async fn run<J, H>(ctx: &mut SleepCtx<'_, J, H>) -> Result<SleepStats, SleepError>
where
    J: ReflectionJudge + ?Sized,
    H: Hippocampus,
{
    let mut stats = SleepStats::default();
    let r_stats = run_reflection_phase(ctx).await?;
    stats.batches = r_stats.batches;
    stats.outcome_labels = r_stats.outcome_labels;
    stats.preferences = r_stats.preferences;
    stats.training_eligibility_ratio = r_stats.eligibility_ratio();
    stats.judgment_divergences = r_stats.judgment_divergences;
    stats.mean_abs_judgment_divergence = r_stats.mean_abs_divergence();

    let t_stats = run_training_phase(ctx, &r_stats).await?;
    stats.training_jobs = t_stats.jobs_dispatched;
    stats.training_succeeded = t_stats.jobs_succeeded;

    let s_stats = run_shy_phase(ctx).await?;
    stats.episodes_decayed = s_stats.episodes_decayed;
    stats.episodes_reinforced = s_stats.episodes_reinforced;

    Ok(stats)
}

/// Reflection phase only — load the trace, build batches, ask the
/// judge, write `Reflection`/`OutcomeLabel`/`PlannerPreference` events
/// back. Returns the reflection counters; an offline driver feeds
/// these into `run_training_phase` next, or runs that on a fresh
/// invocation against the same trace.
pub async fn run_reflection_phase<J, H>(
    ctx: &mut SleepCtx<'_, J, H>,
) -> Result<reflection::ReflectionStats, SleepError>
where
    J: ReflectionJudge + ?Sized,
    H: Hippocampus,
{
    emit_phase(
        ctx.trace,
        ctx.clock,
        ctx.cycle_id,
        ctx.thread_id,
        "reflection",
        None,
        SleepPhaseStatus::Start,
        None,
    )
    .await;
    let result = run_reflection_phase_inner(ctx).await;
    let (status, note) = match &result {
        Ok(s) => (
            SleepPhaseStatus::EndOk,
            Some(format!(
                "batches={} labels={} prefs={}",
                s.batches, s.outcome_labels, s.preferences
            )),
        ),
        Err(e) => (SleepPhaseStatus::EndErr, Some(e.to_string())),
    };
    emit_phase(
        ctx.trace,
        ctx.clock,
        ctx.cycle_id,
        ctx.thread_id,
        "reflection",
        None,
        status,
        note,
    )
    .await;
    result
}

async fn run_reflection_phase_inner<J, H>(
    ctx: &mut SleepCtx<'_, J, H>,
) -> Result<reflection::ReflectionStats, SleepError>
where
    J: ReflectionJudge + ?Sized,
    H: Hippocampus,
{
    // Sleep's reflection is the catch-up sweep: idle reflection labels
    // cycles incrementally as they age into hindsight, and sleep just
    // fills any holes idle missed (process restart, idle interrupted by
    // input mid-batch, brand-new install). The filter is shared between
    // the two so a cycle is reflected on once.
    let stats = run_reflection_pass(
        ReflectionPassCtx {
            naomi_id: ctx.naomi_id,
            data_dir: ctx.data_dir,
            clock: ctx.clock,
            trace: ctx.trace,
            judge: ctx.judge,
            tunables: ctx.tunables,
            thread_id: ctx.thread_id,
            personality: ctx.personality,
            parent_cycle_id: ctx.cycle_id,
        },
        None,
    )
    .await?;
    // Flush so downstream phases (training, SHY) see what we wrote.
    ctx.trace.fsync().await?;
    Ok(stats)
}

/// Inputs to the unified reflection pass. Same handful of fields the
/// `Reflector` needs, plus the bracket cycle id so per-batch
/// `SleepProgress` markers group correctly under either a sleep cycle
/// or an idle bracket.
pub struct ReflectionPassCtx<'a, J: ?Sized> {
    pub naomi_id: NaomiId,
    pub data_dir: &'a Path,
    pub clock: &'a Clock,
    pub trace: &'a TraceWriter,
    pub judge: &'a J,
    pub tunables: &'a Tunables,
    pub thread_id: Option<ThreadId>,
    pub personality: &'a str,
    /// Parent cycle id for per-batch progress markers. Sleep passes its
    /// `SleepCycleStart`'s cycle id; idle passes the `NapStart` bracket
    /// id from `pump::run_idle_consolidation`.
    pub parent_cycle_id: CycleId,
}

/// Shared reflection pass used by both sleep (catch-up sweep) and the
/// pump's idle path (incremental labeling). Loads the trace from disk,
/// builds episodes, filters out cycles that are too fresh to have full
/// hindsight or already labeled, samples batches, and runs the
/// reflector. When `interrupt` is provided, the reflector is raced
/// against `interrupt.notified()` so a chat input pings can drop the
/// in-flight LLM call — used by idle reflection so the user never
/// waits on background labeling.
///
/// On interrupt, returns whatever stats the reflector accumulated up
/// to the cancellation point. The trace is append-only so partially-
/// written labels are safe to leave; the next pass will pick up the
/// remainder.
pub async fn run_reflection_pass<J>(
    ctx: ReflectionPassCtx<'_, J>,
    interrupt: Option<&tokio::sync::Notify>,
) -> Result<reflection::ReflectionStats, SleepError>
where
    J: ReflectionJudge + ?Sized,
{
    let events = replay::load_events(ctx.data_dir).await?;
    let labeled = replay::cycles_labeled_for_reflection(&events);
    let episodes_all = replay::build_episodes(events);
    let horizon = ctx.tunables.hindsight_horizon;
    let episodes = replay::eligibility_filter(episodes_all, horizon, &labeled);
    if episodes.is_empty() {
        return Ok(reflection::ReflectionStats::default());
    }

    let mut cfg = replay::SamplerConfig::from_tunables(ctx.tunables);
    // Sweep mode: no per-pass cap on batches. Cycles are labeled at
    // most once across the lifetime of the trace, so there's no
    // pathological case where lifting the cap explodes work — once a
    // cycle ages in and gets labeled, it never re-enters the queue.
    cfg.batch_cap = usize::MAX;
    let batches = replay::sample(episodes, cfg);

    let reflector = reflection::Reflector {
        naomi_id: ctx.naomi_id,
        clock: ctx.clock,
        trace: ctx.trace,
        judge: ctx.judge,
        thread_id: ctx.thread_id,
        rpe_train_floor: ctx.tunables.rpe_train_floor,
        valence_train_floor: ctx.tunables.valence_train_floor,
        budget: reflection::BudgetPolicy {
            token_budget: ctx.tunables.batch_token_budget,
            truncation_chars: ctx.tunables.event_truncation_chars,
            truncation_min_chars: ctx.tunables.event_truncation_min_chars,
        },
        personality: ctx.personality,
        sleep_cycle_id: ctx.parent_cycle_id,
    };

    let stats = match interrupt {
        None => reflector.run(batches).await?,
        Some(notify) => {
            // Race the per-batch loop against the notify. `Reflector::run`
            // is internally per-batch resilient — but it's a single
            // future, so to actually cancel mid-batch we drop it here.
            let run = reflector.run(batches);
            tokio::pin!(run);
            tokio::select! {
                biased;
                _ = notify.notified() => reflection::ReflectionStats::default(),
                res = &mut run => res?,
            }
        }
    };
    Ok(stats)
}

/// Training phase only. If `reflection_stats` is `None`, we don't
/// know what reflection produced this run — count `OutcomeLabel` and
/// `PlannerPreference` events on disk to make the gating decisions.
/// This lets the offline driver do reflection in one process and
/// training in another.
///
/// When a supervisor is present and the training mode would actually
/// spawn the trainer, the planner is paused first (frees VRAM) and
/// resumed after — even on training failure.
pub async fn run_training_phase<J, H>(
    ctx: &mut SleepCtx<'_, J, H>,
    reflection_stats: &reflection::ReflectionStats,
) -> Result<training::TrainingStats, SleepError>
where
    J: ?Sized,
    H: Hippocampus,
{
    emit_phase(
        ctx.trace,
        ctx.clock,
        ctx.cycle_id,
        ctx.thread_id,
        "training",
        None,
        SleepPhaseStatus::Start,
        None,
    )
    .await;
    let result = run_training_phase_inner(ctx, reflection_stats).await;
    let (status, note) = match &result {
        Ok(s) => (
            SleepPhaseStatus::EndOk,
            Some(format!(
                "dispatched={} succeeded={}",
                s.jobs_dispatched, s.jobs_succeeded
            )),
        ),
        Err(e) => (SleepPhaseStatus::EndErr, Some(e.to_string())),
    };
    emit_phase(
        ctx.trace,
        ctx.clock,
        ctx.cycle_id,
        ctx.thread_id,
        "training",
        None,
        status,
        note,
    )
    .await;
    result
}

async fn run_training_phase_inner<J, H>(
    ctx: &mut SleepCtx<'_, J, H>,
    reflection_stats: &reflection::ReflectionStats,
) -> Result<training::TrainingStats, SleepError>
where
    J: ?Sized,
    H: Hippocampus,
{
    let t_cfg = training::TrainingConfig {
        mode: ctx.training_mode.clone(),
        merge: training::MergeMode::from_env(),
        ..training::TrainingConfig::default()
    };

    let needs_planner_pause =
        matches!(ctx.training_mode, TrainingMode::Subprocess { .. }) && ctx.supervisor.is_some();
    if needs_planner_pause {
        if let Some(sup) = ctx.supervisor.as_deref_mut() {
            sup.pause_for_training()
                .await
                .map_err(|e| SleepError::Supervisor(e.to_string()))?;
        }
    }

    let result = training::run(
        ctx.trace,
        ctx.clock,
        ctx.naomi_id,
        ctx.data_dir,
        ctx.cycle_id,
        ctx.thread_id,
        reflection_stats,
        &t_cfg,
        ctx.supervisor.as_deref_mut(),
    )
    .await;

    if needs_planner_pause {
        if let Some(sup) = ctx.supervisor.as_deref_mut() {
            // If the merge produced a fresh GGUF, point the planner at
            // it before restart so wake-time inference uses the newly
            // trained weights. The merge itself is opt-in (MergeMode::
            // Enabled); when disabled, planner_gguf is None and we just
            // restart against the same GGUF.
            if let Ok(s) = result.as_ref() {
                if let Some(path) = &s.planner_gguf {
                    let swapped = sup.set_planner_model_path(path);
                    tracing::info!(
                        path = %path.display(),
                        swapped = swapped,
                        "supervisor: planner model path updated to merged GGUF",
                    );
                }
            }
            // Always try to bring the planner back, even if training
            // errored — leaving wake-side without a planner is worse
            // than the original training failure.
            if let Err(e) = sup.resume_after_training().await {
                tracing::warn!(error = %e, "supervisor: failed to resume planner after training");
            }
        }
    }

    let stats = result?;
    ctx.trace.fsync().await?;
    Ok(stats)
}

/// Training phase, gated on what's actually in the trace on disk
/// rather than what the current process saw reflection produce. Used
/// by the offline driver when reflection ran in a previous invocation.
pub async fn run_training_phase_from_disk<J, H>(
    ctx: &mut SleepCtx<'_, J, H>,
) -> Result<training::TrainingStats, SleepError>
where
    J: ?Sized,
    H: Hippocampus,
{
    let stats_on_disk = count_reflection_in_trace(ctx.data_dir).await?;
    run_training_phase(ctx, &stats_on_disk).await
}

/// SHY decay phase only. Reads the latest trace from disk so any
/// reflection-emitted labels are visible for the reinforcement bump.
pub async fn run_shy_phase<J, H>(
    ctx: &mut SleepCtx<'_, J, H>,
) -> Result<shy::ShyStats, SleepError>
where
    J: ?Sized,
    H: Hippocampus,
{
    emit_phase(
        ctx.trace,
        ctx.clock,
        ctx.cycle_id,
        ctx.thread_id,
        "shy",
        None,
        SleepPhaseStatus::Start,
        None,
    )
    .await;
    let result = run_shy_phase_inner(ctx).await;
    let (status, note) = match &result {
        Ok(s) => (
            SleepPhaseStatus::EndOk,
            Some(format!(
                "decayed={} reinforced={}",
                s.episodes_decayed, s.episodes_reinforced
            )),
        ),
        Err(e) => (SleepPhaseStatus::EndErr, Some(e.to_string())),
    };
    emit_phase(
        ctx.trace,
        ctx.clock,
        ctx.cycle_id,
        ctx.thread_id,
        "shy",
        None,
        status,
        note,
    )
    .await;
    result
}

async fn run_shy_phase_inner<J, H>(
    ctx: &mut SleepCtx<'_, J, H>,
) -> Result<shy::ShyStats, SleepError>
where
    J: ?Sized,
    H: Hippocampus,
{
    ctx.trace.fsync().await?;
    let corpus = replay::load_events(ctx.data_dir).await?;
    let shy_cfg = shy::ShyConfig::from_tunables(ctx.tunables);
    let stats = shy::run(ctx.hippo, &corpus, shy_cfg).await?;
    Ok(stats)
}

async fn count_reflection_in_trace(
    data_dir: &Path,
) -> Result<reflection::ReflectionStats, SleepError> {
    let mut stats = reflection::ReflectionStats::default();
    let events = replay::load_events(data_dir).await?;
    for ev in events {
        match ev.payload {
            naomi_trace::Payload::Reflection(_) => stats.batches += 1,
            naomi_trace::Payload::OutcomeLabel(_) => stats.outcome_labels += 1,
            naomi_trace::Payload::PlannerPreference(_) => stats.preferences += 1,
            _ => {}
        }
    }
    Ok(stats)
}
