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
    AdapterId, AmygdalaTrunk, ChatCompletionRequest, ChatMessage, Embedder, Planner,
    PlannerAsJudge, SamplingConfig, SessionId,
};
use naomi_trace::{
    AmygdalaStateCheckpoint, CycleId, EntityRef, EpisodeId, Event, EventId, HippoConsolidation,
    Mode, NapEnd, NapStart, Payload, RelationRef, SleepCycleEnd, SleepCycleStart, SleepStatus,
    ThreadId, TraceWriter, event::Clock,
};
use serde::Deserialize;
use tracing::{info, warn};

use crate::sleep;

use crate::config::{Config, OrchestratorError};
use crate::cycle::{CycleCtx, run_cycle};
use crate::executor::ToolRegistry;
use crate::hippocampus::Hippocampus;
use crate::job_registry::JobRegistry;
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
    pub jobs: &'a Arc<JobRegistry>,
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
    /// Optional supervisor for the planner / amygdala child processes.
    /// `Some(...)` enables VRAM-management behavior at sleep
    /// (planner paused before training, resumed after).
    pub supervisor: Option<&'a mut crate::supervisor::Supervisor>,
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

        // 2) One cycle per tick — the planner sees the whole bundle of
        //    observations from this poll in a single call. Splitting a
        //    tick into N cycles let the planner re-act on stale context
        //    (heartbeat → planner → user line → planner sees its own
        //    just-pushed reply → loops).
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
            jobs: ctx.jobs,
            thread_id: ctx.thread_id,
            adapter_id: ctx.adapter_id.clone(),
            tui_bus: ctx.tui_bus.clone(),
        };
        run_cycle(&mut cycle_ctx, observations).await?;

        // 3) Check lifecycle after the cycle so naps / sleep / shutdown
        //    take effect at the earliest safe point.
        match ctx.lifecycle.take() {
            LifecycleSignal::Continue => {}
            LifecycleSignal::RequestNap => run_nap(ctx).await?,
            LifecycleSignal::RequestSleep => run_sleep(ctx).await?,
            LifecycleSignal::Shutdown => return Ok(()),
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
/// Flip the bus mode and emit a NeuromodSnapshot event so subscribers
/// (TUI client, future trace consumers) see the transition. The bus's
/// own mode field is the source of truth; we emit the snapshot so the
/// SSE event stream reflects the change without callers having to poll.
async fn announce_mode<P, E, A, H>(
    ctx: &mut PumpCtx<'_, P, E, A, H>,
    cycle_id: CycleId,
    parent: Option<EventId>,
    new_mode: Mode,
) -> Result<EventId, OrchestratorError>
where
    P: ?Sized,
    E: ?Sized,
    A: ?Sized,
{
    ctx.bus.mode = new_mode;
    let snap = ctx.bus.snapshot();
    let ev = Event::new(
        ctx.clock,
        cycle_id,
        parent,
        ctx.thread_id,
        Payload::NeuromodSnapshot(snap),
    );
    let id = ev.event_id;
    ctx.trace.write(ev).await?;
    Ok(id)
}

pub async fn run_nap<P, E, A, H>(
    ctx: &mut PumpCtx<'_, P, E, A, H>,
) -> Result<(), OrchestratorError>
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
        Payload::NapStart(NapStart {
            trigger_reason: "planner_decision".into(),
        }),
    );
    let nap_start_id = start.event_id;
    ctx.trace.write(start).await?;
    // Flip mode so the TUI's status header reflects "nap" while the
    // summary call runs.
    let _ = announce_mode(ctx, cycle_id, Some(nap_start_id), Mode::Nap).await?;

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
    // `/no_think` suppresses Qwen3's `<think>...</think>` reasoning
    // block; without it the block leaks into NapEnd.summary_text. Other
    // model families ignore the token.
    let req = ChatCompletionRequest {
        naomi_id: ctx.config.naomi_id,
        adapter_id: None,
        system,
        messages: vec![ChatMessage::user(format!("{user}\n\n/no_think"))],
        response_schema: None,
        tools: Vec::new(),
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

    // Write-time consolidation pass over the just-completed task's
    // episodes. Best-effort: failure here drops to a warning and the
    // nap proceeds with the bare reset.
    if ctx.config.tunables.nap_consolidation_enabled {
        if let Err(err) = consolidate_recent_thread(ctx, cycle_id).await {
            warn!(error = %err, "nap consolidation failed; continuing with bare reset");
        }
    }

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

    // GC python_jobs/. Nap is when ephemeral state resets — completed
    // job log dirs go away. In-flight jobs (still tracked in the
    // JobRegistry) survive. Best-effort: a file-system error here
    // should not bail nap.
    if let Err(e) = gc_python_jobs(&ctx.config.data_dir, ctx.jobs.as_ref()).await {
        warn!(error = %e, "nap: python_jobs gc skipped");
    }

    persist_checkpoint(ctx, cycle_id).await;

    // Restore Wake mode so the next cycle's planner sees the right
    // posture and the TUI status header flips back.
    let _ = announce_mode(ctx, cycle_id, None, Mode::Wake).await?;

    Ok(())
}

/// Remove every `python_jobs/<job_id>/` directory whose `job_id` isn't
/// in the live registry snapshot. Jobs that are still in flight at nap
/// time keep their log dirs so an unfinished script's `tail -f`-able
/// output isn't yanked out from under it. Persistent output that
/// should outlive nap belongs in `scratch/`, not `python_jobs/`.
async fn gc_python_jobs(
    data_dir: &std::path::Path,
    jobs: &JobRegistry,
) -> std::io::Result<()> {
    let root = data_dir.join("python_jobs");
    let mut dir = match tokio::fs::read_dir(&root).await {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let live: std::collections::HashSet<String> = jobs
        .snapshot()
        .await
        .into_iter()
        .map(|j| j.job_id.to_string())
        .collect();
    while let Some(entry) = dir.next_entry().await? {
        let name = entry.file_name();
        let name_str = match name.to_str() {
            Some(s) => s,
            None => continue,
        };
        if live.contains(name_str) {
            continue;
        }
        let _ = tokio::fs::remove_dir_all(entry.path()).await;
    }
    Ok(())
}

/// JSON shape the consolidation prompt asks the planner to return.
/// One refined entry per episode the prompt presented; entries that
/// don't match an episode_id we know are dropped on parse.
#[derive(Debug, Deserialize)]
struct ConsolidationOutput {
    #[serde(default)]
    episodes: Vec<ConsolidatedEpisode>,
}

#[derive(Debug, Deserialize)]
struct ConsolidatedEpisode {
    /// String form of the episode UUID, copied verbatim from the prompt.
    episode_id: String,
    #[serde(default)]
    summary: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    entities: Vec<ConsolidatedEntity>,
    #[serde(default)]
    relations: Vec<ConsolidatedRelation>,
    #[serde(default)]
    redundant_alias_of: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ConsolidatedEntity {
    #[serde(default)]
    id: String,
    #[serde(default)]
    kind: String,
    #[serde(default)]
    surface: String,
}

#[derive(Debug, Deserialize)]
struct ConsolidatedRelation {
    #[serde(default)]
    src: String,
    #[serde(default)]
    dst: String,
    #[serde(default)]
    kind: String,
}

const CONSOLIDATION_SYSTEM: &str = "You are taking a nap, refining your own past episodes. \
You are NOT continuing any user task — you are annotating finished history. \
Re-read each episode below with the benefit of knowing how it ended. Refine its summary, \
extract tags, and identify entities and relations. \
Output a single JSON object and NOTHING ELSE — no prose, no commentary, no `<think>` blocks. \
Begin your reply with `{`. Use the exact episode_id strings from the prompt verbatim.";

/// Pull the recent thread's episodes from the hippocampus, ask the
/// planner for refined summaries + tags + entities + relations, write
/// `HippoConsolidation` events, and update the in-memory index.
async fn consolidate_recent_thread<P, E, A, H>(
    ctx: &mut PumpCtx<'_, P, E, A, H>,
    cycle_id: CycleId,
) -> Result<(), OrchestratorError>
where
    P: Planner + ?Sized,
    E: ?Sized,
    A: ?Sized,
    H: Hippocampus,
{
    let n = ctx.config.tunables.nap_consolidation_neighbor_k;
    if n == 0 {
        return Ok(());
    }
    let recent = ctx
        .hippo
        .recent_for_thread(ctx.thread_id, n)
        .await
        .map_err(|e| OrchestratorError::Hippocampus(e.to_string()))?;
    if recent.is_empty() {
        return Ok(());
    }

    let prompt = render_consolidation_prompt(&recent);
    let req = ChatCompletionRequest {
        naomi_id: ctx.config.naomi_id,
        adapter_id: None,
        system: ctx
            .config
            .prompts
            .get_or("nap_consolidation", CONSOLIDATION_SYSTEM)
            .to_string(),
        // `/no_think` disables Qwen3's `<think>...</think>` reasoning
        // block so the budget goes to JSON, not prose.
        messages: vec![ChatMessage::user(format!("{prompt}\n\n/no_think"))],
        response_schema: None,
        tools: Vec::new(),
        sampling: SamplingConfig {
            temperature: 0.2,
            top_p: 0.9,
            max_tokens: ctx.config.tunables.nap_consolidation_max_tokens,
            stop: Vec::new(),
        },
    };
    let resp = ctx.planner.propose(req).await?;
    let parsed = match parse_consolidation(&resp.text) {
        Some(p) => p,
        None => {
            warn!("nap consolidation response did not parse as JSON; skipping");
            return Ok(());
        }
    };

    // Build a quick lookup so we drop entries that don't match a real
    // episode id (LMs hallucinate ids).
    let valid_ids: std::collections::HashMap<String, EpisodeId> = recent
        .iter()
        .map(|ep| (ep.episode_id.to_string(), ep.episode_id))
        .collect();
    // Lookup for the original HippoWrite event_id keyed by episode, used as
    // parent_id on the back-fill HippoConsolidation event.
    let parent_lookup: std::collections::HashMap<EpisodeId, Option<EventId>> = recent
        .iter()
        .map(|ep| (ep.episode_id, ep.original_hippo_write_id))
        .collect();

    let mut applied = 0usize;
    for entry in parsed.episodes {
        let Some(&episode_id) = valid_ids.get(entry.episode_id.trim()) else {
            warn!(id = %entry.episode_id, "consolidation referenced unknown episode_id; dropping");
            continue;
        };
        let entities: Vec<EntityRef> = entry
            .entities
            .into_iter()
            .filter(|e| !e.id.trim().is_empty())
            .map(|e| EntityRef {
                id: e.id.trim().to_string(),
                kind: e.kind,
                surface: e.surface,
            })
            .collect();
        let relations: Vec<RelationRef> = entry
            .relations
            .into_iter()
            .filter(|r| !r.src.trim().is_empty() && !r.dst.trim().is_empty())
            .map(|r| RelationRef {
                src: r.src.trim().to_string(),
                dst: r.dst.trim().to_string(),
                kind: r.kind,
            })
            .collect();
        let alias = entry
            .redundant_alias_of
            .as_deref()
            .and_then(|s| valid_ids.get(s.trim()).copied());

        // Update the in-memory index so retrieval immediately benefits.
        let _ = ctx
            .hippo
            .update_summary_and_tags(
                episode_id,
                entry.summary.clone(),
                entry.tags.clone(),
                entities.clone(),
                relations.clone(),
            )
            .await
            .map_err(|e| OrchestratorError::Hippocampus(e.to_string()))?;

        // Append the back-fill annotation to the trace, parented at the
        // original HippoWrite so reflection / replay walkers can join cleanly.
        let parent_id = parent_lookup.get(&episode_id).copied().flatten();
        let ev = Event::new(
            ctx.clock,
            cycle_id,
            parent_id,
            ctx.thread_id,
            Payload::HippoConsolidation(HippoConsolidation {
                episode_id,
                summary_text: entry.summary,
                tags: entry.tags,
                entities,
                relations,
                redundant_alias_of: alias,
            }),
        );
        ctx.trace.write(ev).await?;
        applied += 1;
    }
    ctx.trace.fsync().await?;
    info!(applied = applied, "nap consolidation complete");
    Ok(())
}

fn render_consolidation_prompt(episodes: &[crate::hippocampus::HippoEpisode]) -> String {
    let mut s = String::new();
    s.push_str("# Episodes from the just-completed task\n\n");
    s.push_str("For each episode below, return a refined summary, useful tags, the entities \
        mentioned, and any relations between them. Mark `redundant_alias_of: <episode_id>` if \
        the episode is substantively a duplicate of an earlier one in this list (otherwise omit \
        the field).\n\n");
    s.push_str("## Output format\n\n```json\n{\n  \"episodes\": [\n    {\n      \
        \"episode_id\": \"<verbatim from below>\",\n      \"summary\": \"...\",\n      \
        \"tags\": [\"...\"],\n      \"entities\": [{\"id\": \"slug\", \"kind\": \"person|place|project|concept\", \"surface\": \"as written\"}],\n      \
        \"relations\": [{\"src\": \"slug\", \"dst\": \"slug\", \"kind\": \"...\"}],\n      \
        \"redundant_alias_of\": null\n    }\n  ]\n}\n```\n\n");
    s.push_str("## Episodes\n\n");
    for (i, ep) in episodes.iter().enumerate() {
        s.push_str(&format!(
            "### Episode {i}\nepisode_id: {}\nprior summary: {}\n",
            ep.episode_id, ep.summary_text,
        ));
        if !ep.tags.is_empty() {
            s.push_str(&format!("prior tags: {}\n", ep.tags.join(", ")));
        }
        s.push('\n');
    }
    s
}

fn parse_consolidation(text: &str) -> Option<ConsolidationOutput> {
    let body = extract_json_object(text)?;
    serde_json::from_str(&body).ok()
}

/// Find the first balanced `{...}` block in `text`. Same shape as the
/// helper in `sleep::reflection`; duplicated rather than re-exported to
/// keep that module's surface area private.
fn extract_json_object(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth: usize = 0;
    let mut in_str = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if escape {
            escape = false;
            continue;
        }
        match b {
            b'\\' if in_str => escape = true,
            b'"' => in_str = !in_str,
            b'{' if !in_str => depth += 1,
            b'}' if !in_str => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[start..=i].to_string());
                }
            }
            _ => {}
        }
    }
    None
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
    let sleep_start_id = start.event_id;
    ctx.trace.write(start).await?;
    ctx.trace.fsync().await?;

    // The cycle's transition: from this point on neuromod state can be
    // wiped. Doing it before the offline pipeline keeps the sleep run
    // from competing with stale wake state.
    ctx.wm.nap_clear();
    ctx.bus.reset_to_baseline();

    // Flip mode to Sleep so the TUI's status header reflects what's
    // happening. Subscribers see this on the SSE event stream right
    // after SleepCycleStart.
    let _ = announce_mode(ctx, cycle_id, Some(sleep_start_id), Mode::Sleep).await?;

    let judge = PlannerAsJudge(ctx.planner);
    let personality = ctx.config.prompts.get_or("personality", "");
    let mut sleep_ctx = sleep::SleepCtx {
        naomi_id: ctx.config.naomi_id,
        data_dir: &ctx.config.data_dir,
        clock: ctx.clock,
        trace: ctx.trace,
        judge: &judge,
        hippo: ctx.hippo,
        tunables: &ctx.config.tunables,
        training_mode: ctx.config.training_mode.clone(),
        supervisor: ctx.supervisor.as_deref_mut(),
        thread_id: ctx.thread_id,
        cycle_id,
        personality,
    };

    let (status, eligibility_ratio, mean_div) = match sleep::run(&mut sleep_ctx).await {
        Ok(stats) => {
            info!(
                batches = stats.batches,
                outcome_labels = stats.outcome_labels,
                preferences = stats.preferences,
                training_jobs = stats.training_jobs,
                episodes_decayed = stats.episodes_decayed,
                episodes_reinforced = stats.episodes_reinforced,
                eligibility_ratio = ?stats.training_eligibility_ratio,
                mean_abs_divergence = ?stats.mean_abs_judgment_divergence,
                "sleep cycle complete",
            );
            (
                SleepStatus::Ok,
                stats.training_eligibility_ratio,
                stats.mean_abs_judgment_divergence,
            )
        }
        Err(err) => {
            warn!(error = %err, "sleep cycle failed; emitting Crashed status");
            (SleepStatus::Crashed, None, None)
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
            mean_abs_judgment_divergence: mean_div,
            training_eligibility_ratio: eligibility_ratio,
        }),
    );
    ctx.trace.write(end).await?;
    ctx.trace.fsync().await?;

    persist_checkpoint(ctx, cycle_id).await;

    *ctx.last_sleep.lock().await = Some(Instant::now());

    // Restore Wake so the next cycle is correctly posed. Emit a
    // NeuromodSnapshot so the TUI flips its status header back.
    let _ = announce_mode(ctx, cycle_id, None, Mode::Wake).await?;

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
            training_mode: Default::default(),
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
        let (jobs, _completions) = JobRegistry::new();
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
            jobs: &jobs,
            thread_id: None,
            adapter_id: None,
            sensors: &mut sensors,
            lifecycle: LifecycleHandle::new(),
            last_sleep: Arc::new(TokioMutex::new(None)),
            tui_bus: None,
            supervisor: None,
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
