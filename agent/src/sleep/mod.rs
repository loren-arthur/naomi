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
//! markers and the `last_sleep` clock update.

pub mod reflection;
pub mod replay;
pub mod shy;
pub mod training;

use std::path::Path;

use naomi_inference::{NaomiId, ReflectionJudge};
use naomi_trace::{CycleId, ThreadId, TraceWriter, event::Clock};

use crate::config::Tunables;
use crate::hippocampus::Hippocampus;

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
}

#[derive(Debug, Default)]
pub struct SleepStats {
    pub batches: usize,
    pub outcome_labels: usize,
    pub preferences: usize,
    pub training_jobs: usize,
    pub episodes_decayed: usize,
    pub episodes_reinforced: usize,
}

pub struct SleepCtx<'a, J: ?Sized, H> {
    pub naomi_id: NaomiId,
    pub data_dir: &'a Path,
    pub clock: &'a Clock,
    pub trace: &'a TraceWriter,
    pub judge: &'a J,
    pub hippo: &'a mut H,
    pub tunables: &'a Tunables,
    pub thread_id: Option<ThreadId>,
    /// Cycle id for the sleep run; the caller already emitted the
    /// `SleepCycleStart` event under this id and will emit the matching
    /// `SleepCycleEnd` after we return.
    pub cycle_id: CycleId,
}

pub async fn run<J, H>(ctx: &mut SleepCtx<'_, J, H>) -> Result<SleepStats, SleepError>
where
    J: ReflectionJudge + ?Sized,
    H: Hippocampus + ?Sized,
{
    let mut stats = SleepStats::default();

    // 1. Replay sampling — load events, group, build batches.
    let events = replay::load_events(ctx.data_dir).await?;
    let episodes = replay::build_episodes(events.clone());
    let cfg = replay::SamplerConfig::from_tunables(ctx.tunables);
    let batches = replay::sample(episodes, cfg);

    // 2. Reflection.
    let reflector = reflection::Reflector {
        naomi_id: ctx.naomi_id,
        clock: ctx.clock,
        trace: ctx.trace,
        judge: ctx.judge,
        thread_id: ctx.thread_id,
    };
    let r_stats = reflector.run(batches).await?;
    stats.batches = r_stats.batches;
    stats.outcome_labels = r_stats.outcome_labels;
    stats.preferences = r_stats.preferences;

    // Flush so SHY's re-read of the corpus picks up the just-written
    // OutcomeLabels. Without this, the in-flight queue may still hold
    // them and the corpus on disk is missing them.
    ctx.trace.fsync().await?;

    // 3. Training-job dispatch (placeholder; emits `TrainingRun` markers).
    let t_cfg = training::TrainingConfig::default();
    let t_stats = training::run(
        ctx.trace,
        ctx.clock,
        ctx.cycle_id,
        ctx.thread_id,
        &r_stats,
        &t_cfg,
    )
    .await?;
    stats.training_jobs = t_stats.jobs_dispatched;

    // 4. SHY decay. Re-read the corpus so the freshly written outcome
    //    labels are visible to the reinforcement-bump computation.
    ctx.trace.fsync().await?;
    let corpus = replay::load_events(ctx.data_dir).await?;
    let shy_cfg = shy::ShyConfig::from_tunables(ctx.tunables);
    let shy_stats = shy::run(ctx.hippo, &corpus, shy_cfg).await?;
    stats.episodes_decayed = shy_stats.episodes_decayed;
    stats.episodes_reinforced = shy_stats.episodes_reinforced;

    Ok(stats)
}
