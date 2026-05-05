//! Continuous wake pump.
//!
//! The pump owns the wake loop: poll all sensors → run a cycle per
//! emitted observation → check the lifecycle handle → maybe nap, sleep,
//! or shut down → loop. Cadence is *paced by planner inference* when
//! there's work; only when every sensor returned `None` does the pump
//! sleep `idle_poll_interval_ms` to avoid busy-waiting. Idle "thinking"
//! cadence is set by the `ClockSensor`'s own interval, not the pump.
//!
//! The pump owns the lifecycle bracket: it emits `NapStart`/`NapEnd`
//! and `SleepCycleStart`/`SleepCycleEnd`, clears the appropriate
//! state, and stamps `last_sleep`. Body work — nap summarization and
//! the sleep pipeline (reflection → training-stub → SHY decay) —
//! lives in `pump::run_nap` and [`crate::sleep`] respectively.

use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::Mutex as TokioMutex;

use naomi_inference::{
    AdapterId, AmygdalaTrunk, ChatCompletionRequest, ChatMessage, ChatRole, Embedder, Planner,
    PlannerAsJudge, SamplingConfig, SessionId,
};
use naomi_trace::{
    AmygdalaStateCheckpoint, CycleId, Event, NapEnd, NapStart, Payload, SleepCycleEnd,
    SleepCycleStart, SleepStatus, ThreadId, TraceWriter, event::Clock,
};
use tracing::{info, warn};

use crate::sleep;

use crate::config::{Config, OrchestratorError};
use crate::cycle::{CycleCtx, run_cycle};
use crate::executor::ToolRegistry;
use crate::hippocampus::Hippocampus;
use crate::lifecycle::{LifecycleHandle, LifecycleSignal};
use crate::neuromod::NeuromodBus;
use crate::sensor::Sensor;
use crate::tui::TuiBus;
use crate::working_memory::{Message, Role, WorkingMemory};

pub struct PumpCtx<'a, P: ?Sized, E: ?Sized, A: ?Sized, H> {
    pub config: &'a Config,
    pub clock: &'a Clock,
    pub trace: &'a TraceWriter,
    pub planner: &'a P,
    pub embedder: &'a E,
    pub amygdala: &'a A,
    pub session: SessionId,
    pub wm: &'a mut WorkingMemory,
    pub bus: &'a mut NeuromodBus,
    pub hippo: &'a mut H,
    pub tools: &'a ToolRegistry,
    pub thread_id: Option<ThreadId>,
    pub adapter_id: Option<AdapterId>,
    pub sensors: &'a mut Vec<Box<dyn Sensor>>,
    pub lifecycle: LifecycleHandle,
    /// Wall-clock-ish stamp of the most recent sleep. Read by the
    /// `ClockSensor` so the planner sees `since_last_sleep_s`. The pump
    /// updates this when `run_sleep` finishes; nap doesn't touch it
    /// (nap is short-term reset, not consolidation).
    pub last_sleep: Arc<TokioMutex<Option<Instant>>>,
    /// Optional sink for TUI debug-pane events. `None` outside `--tui`.
    pub tui_bus: Option<Arc<TuiBus>>,
}

pub async fn run_pump<P, E, A, H>(ctx: &mut PumpCtx<'_, P, E, A, H>) -> Result<(), OrchestratorError>
where
    P: Planner + ?Sized,
    E: Embedder + ?Sized,
    A: AmygdalaTrunk + ?Sized,
    H: Hippocampus,
{
    let idle_poll = Duration::from_millis(ctx.config.tunables.idle_poll_interval_ms);
    loop {
        // 1) Poll all sensors non-blocking.
        let mut observations = Vec::new();
        for sensor in ctx.sensors.iter_mut() {
            if let Some(obs) = sensor.poll().await? {
                observations.push(obs);
            }
        }

        // If no sensor fired, sleep just long enough to avoid a busy
        // spin and try again. The clock sensor's own interval controls
        // idle-thought cadence; the pump's job is only to not busy-wait.
        if observations.is_empty() {
            tokio::time::sleep(idle_poll).await;
            continue;
        }

        // 2) Run one cycle per observation. Cycles are paced by planner
        //    inference time; we never sleep between back-to-back cycles
        //    when there is real work to do.
        for obs in observations {
            let mut cycle_ctx = CycleCtx {
                config: ctx.config,
                clock: ctx.clock,
                trace: ctx.trace,
                planner: ctx.planner,
                embedder: ctx.embedder,
                amygdala: ctx.amygdala,
                session: ctx.session,
                wm: ctx.wm,
                bus: ctx.bus,
                hippo: ctx.hippo,
                tools: ctx.tools,
                thread_id: ctx.thread_id,
                adapter_id: ctx.adapter_id.clone(),
                tui_bus: ctx.tui_bus.clone(),
            };
            run_cycle(&mut cycle_ctx, obs).await?;

            // 3) Check lifecycle after each cycle so naps / sleep / shutdown
            //    take effect at the earliest safe point.
            match ctx.lifecycle.take() {
                LifecycleSignal::Continue => {}
                LifecycleSignal::RequestNap => run_nap(ctx).await?,
                LifecycleSignal::RequestSleep => run_sleep(ctx).await?,
                LifecycleSignal::Shutdown => return Ok(()),
            }
        }
    }
}

/// Nap: emit `NapStart`, ask the planner to summarize what's currently in
/// working memory, emit `NapEnd` carrying that summary, clear WM +
/// neuromod baseline, then re-seed the post-nap WM with a system-role
/// turn containing the summary so Naomi doesn't wake up fully blank.
///
/// Continuity is best-effort: if the planner call fails the nap still
/// completes, just with an empty summary and no re-seed turn.
pub(crate) async fn run_nap<P, E, A, H>(
    ctx: &mut PumpCtx<'_, P, E, A, H>,
) -> Result<(), OrchestratorError>
where
    P: Planner + ?Sized,
    E: ?Sized,
    A: AmygdalaTrunk + ?Sized,
{
    let cycle_id = CycleId::new();
    let start = Event::new(
        ctx.clock,
        cycle_id,
        None,
        ctx.thread_id,
        Payload::NapStart(NapStart {
            trigger_reason: "planner_decision".into(),
        }),
    );
    ctx.trace.write(start).await?;

    // Ask the planner to summarize current WM into prose. This runs
    // before we clear, so the planner sees the live state.
    let system = ctx
        .config
        .prompts
        .get_or(
            "nap_summary",
            "You are Naomi, taking a nap. Summarize your working memory below as one compact paragraph capturing what matters for resuming. Plain prose only.",
        )
        .to_string();
    let user = ctx.wm.render_for_planner();
    let req = ChatCompletionRequest {
        naomi_id: ctx.config.naomi_id,
        adapter_id: None,
        system,
        messages: vec![ChatMessage {
            role: ChatRole::User,
            content: user,
        }],
        response_schema: None,
        sampling: SamplingConfig::default(),
    };
    let summary_text = match ctx.planner.propose(req).await {
        Ok(resp) => resp.text.trim().to_string(),
        Err(err) => {
            warn!(
                error = %err,
                "nap summarization failed; continuing with empty summary",
            );
            String::new()
        }
    };

    let end = Event::new(
        ctx.clock,
        cycle_id,
        None,
        ctx.thread_id,
        Payload::NapEnd(NapEnd {
            summary_text: summary_text.clone(),
        }),
    );
    ctx.trace.write(end).await?;
    ctx.trace.fsync().await?;

    ctx.wm.nap_clear();
    ctx.bus.reset_to_baseline();

    // Re-seed: drop a system-role turn into the freshly cleared
    // conversation so the next cycle's planner sees continuity.
    if !summary_text.is_empty() {
        ctx.wm.push_turn(Message {
            role: Role::System,
            text: format!("(nap summary) {summary_text}"),
        });
    }

    persist_checkpoint(ctx, cycle_id).await;

    Ok(())
}

/// Sleep cycle: emit `SleepCycleStart`, run the offline pipeline
/// (reflection → training stub → SHY decay), emit `SleepCycleEnd`,
/// stamp `last_sleep`. The pipeline body lives in [`crate::sleep`];
/// this function is just the lifecycle bracket.
async fn run_sleep<P, E, A, H>(ctx: &mut PumpCtx<'_, P, E, A, H>) -> Result<(), OrchestratorError>
where
    P: Planner + ?Sized,
    E: ?Sized,
    A: AmygdalaTrunk + ?Sized,
    H: Hippocampus,
{
    let cycle_id = CycleId::new();
    let start = Event::new(
        ctx.clock,
        cycle_id,
        None,
        ctx.thread_id,
        Payload::SleepCycleStart(SleepCycleStart {
            trigger_reason: "planner_decision".into(),
            checkpoint_ref: String::new(),
        }),
    );
    ctx.trace.write(start).await?;
    ctx.trace.fsync().await?;

    // The cycle's transition: from this point on neuromod state can be
    // wiped. Doing it before the offline pipeline keeps the sleep run
    // from competing with stale wake state.
    ctx.wm.nap_clear();
    ctx.bus.reset_to_baseline();

    let judge = PlannerAsJudge(ctx.planner);
    let mut sleep_ctx = sleep::SleepCtx {
        naomi_id: ctx.config.naomi_id,
        data_dir: &ctx.config.data_dir,
        clock: ctx.clock,
        trace: ctx.trace,
        judge: &judge,
        hippo: ctx.hippo,
        tunables: &ctx.config.tunables,
        thread_id: ctx.thread_id,
        cycle_id,
    };

    let status = match sleep::run(&mut sleep_ctx).await {
        Ok(stats) => {
            info!(
                batches = stats.batches,
                outcome_labels = stats.outcome_labels,
                preferences = stats.preferences,
                training_jobs = stats.training_jobs,
                episodes_decayed = stats.episodes_decayed,
                episodes_reinforced = stats.episodes_reinforced,
                "sleep cycle complete",
            );
            SleepStatus::Ok
        }
        Err(err) => {
            warn!(error = %err, "sleep cycle failed; emitting Crashed status");
            SleepStatus::Crashed
        }
    };

    let end = Event::new(
        ctx.clock,
        cycle_id,
        None,
        ctx.thread_id,
        Payload::SleepCycleEnd(SleepCycleEnd {
            status,
            checkpoint_ref: String::new(),
        }),
    );
    ctx.trace.write(end).await?;
    ctx.trace.fsync().await?;

    persist_checkpoint(ctx, cycle_id).await;

    *ctx.last_sleep.lock().await = Some(Instant::now());

    Ok(())
}

/// Snapshot the amygdala trunk's hidden state to disk and emit an
/// `AmygdalaStateCheckpoint` event pointing at it. Best-effort: a failure
/// to checkpoint must not fail the surrounding nap or sleep — the next
/// nap/sleep will try again. Restart-recovery picks the latest
/// checkpoint blob the trace successfully recorded.
async fn persist_checkpoint<P, E, A, H>(ctx: &PumpCtx<'_, P, E, A, H>, cycle_id: CycleId)
where
    P: ?Sized,
    E: ?Sized,
    A: AmygdalaTrunk + ?Sized,
{
    let blob = match ctx.amygdala.checkpoint(ctx.config.naomi_id, ctx.session).await {
        Ok(b) => b,
        Err(e) => {
            warn!(error = %e, "amygdala checkpoint failed; continuing without snapshot");
            return;
        }
    };

    let dir = ctx.config.data_dir.join("checkpoints");
    if let Err(e) = tokio::fs::create_dir_all(&dir).await {
        warn!(error = %e, dir = %dir.display(), "checkpoint dir create failed; skipping");
        return;
    }
    let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%S");
    let path = dir.join(format!("{stamp}-{}.bin", ctx.session));

    if let Err(e) = tokio::fs::write(&path, &blob).await {
        warn!(error = %e, path = %path.display(), "checkpoint write failed; skipping");
        return;
    }

    let ev = Event::new(
        ctx.clock,
        cycle_id,
        None,
        ctx.thread_id,
        Payload::AmygdalaStateCheckpoint(AmygdalaStateCheckpoint {
            state_blob_ref: path.display().to_string(),
        }),
    );
    if let Err(e) = ctx.trace.write(ev).await {
        warn!(error = %e, "checkpoint trace write failed; checkpoint blob is on disk but unrecorded");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev_stubs::{StubAmygdala, StubEmbedder, StubPlanner};
    use crate::executor::ToolRegistry;
    use crate::hippocampus::InMemoryHippocampus;
    use crate::prompts::Prompts;
    use crate::working_memory::Message;
    use naomi_inference::{NaomiId, SessionId};
    use naomi_trace::TraceWriter;
    use std::path::PathBuf;

    fn temp_dir(label: &str) -> PathBuf {
        let mut d = std::env::temp_dir();
        d.push(format!(
            "naomi-pump-test-{}-{}",
            label,
            uuid::Uuid::new_v4()
        ));
        d
    }

    fn read_jsonl(dir: &std::path::Path) -> Vec<serde_json::Value> {
        let events_dir = dir.join("events");
        let mut out = Vec::new();
        for entry in std::fs::read_dir(&events_dir).unwrap().flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            let body = std::fs::read_to_string(&path).unwrap();
            for line in body.lines() {
                out.push(serde_json::from_str(line).unwrap());
            }
        }
        out
    }

    #[tokio::test]
    async fn run_nap_emits_summary_and_reseeds_wm() {
        let dir = temp_dir("nap-summary");
        std::fs::create_dir_all(&dir).unwrap();
        let trace = TraceWriter::open(&dir, 32).await.unwrap();
        let clock = Clock::new();

        let config = Config {
            naomi_id: NaomiId::new(),
            data_dir: dir.clone(),
            planner_url: String::new(),
            embedder_url: String::new(),
            amygdala_url: String::new(),
            planner_model: String::new(),
            embedder_model: String::new(),
            tunables: Default::default(),
            prompts: Prompts::new(),
        };

        let planner = StubPlanner::new();
        let embedder = StubEmbedder::default();
        let amygdala = StubAmygdala::new();
        let mut wm = WorkingMemory::default();
        // Pre-populate WM with two conversation turns so render is non-empty.
        wm.push_turn(Message {
            role: Role::User,
            text: "I'm trying to figure out why the build broke.".into(),
        });
        wm.push_turn(Message {
            role: Role::Naomi,
            text: "Let me check the cargo log.".into(),
        });
        let mut bus = NeuromodBus::default();
        let mut hippo = InMemoryHippocampus::new(8);
        let tools = ToolRegistry::new();
        let mut sensors: Vec<Box<dyn Sensor>> = Vec::new();

        let mut ctx = PumpCtx {
            config: &config,
            clock: &clock,
            trace: &trace,
            planner: &planner,
            embedder: &embedder,
            amygdala: &amygdala,
            session: SessionId::new(),
            wm: &mut wm,
            bus: &mut bus,
            hippo: &mut hippo,
            tools: &tools,
            thread_id: None,
            adapter_id: None,
            sensors: &mut sensors,
            lifecycle: LifecycleHandle::new(),
            last_sleep: Arc::new(TokioMutex::new(None)),
            tui_bus: None,
        };

        run_nap(&mut ctx).await.expect("nap completes");
        trace.shutdown().await.unwrap();

        // Trace should contain a NapEnd with non-empty summary_text.
        let events = read_jsonl(&dir);
        let nap_end = events
            .iter()
            .find(|e| e.get("type").and_then(|v| v.as_str()) == Some("NapEnd"))
            .expect("NapEnd present");
        let summary = nap_end
            .get("data")
            .and_then(|d| d.get("summary_text"))
            .and_then(|v| v.as_str())
            .unwrap();
        assert!(!summary.is_empty(), "summary should be non-empty");

        // Post-nap WM should have been cleared and re-seeded with one
        // System-role turn whose text begins with the nap-summary prefix.
        assert_eq!(wm.conversation.turns.len(), 1);
        let turn = wm.conversation.turns.front().unwrap();
        assert_eq!(turn.role, Role::System);
        assert!(turn.text.starts_with("(nap summary) "));
        assert!(turn.text.contains(summary));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
