//! The serial wake cycle.
//!
//! One observation in, one external action out. Branches on
//! `(active_plan?, amygdala_interrupt?)` per `docs/wake/overview.md`. When
//! the planner is engaged, retries are capped by `Tunables::planner_retry_cap`.

use std::sync::Arc;

use naomi_inference::{
    AdapterId, AmygdalaTrunk, ChatCompletionRequest, ChatMessage, EmbedRequest,
    Embedder, Planner, ReadoutKind, SamplingConfig, SessionId, ToolDef,
};
use naomi_trace::{
    Action, AmygdalaReadout, AmygdalaSignal, BoundaryKind, CycleEnd, CycleId, EpisodeBoundary,
    EpisodeId, EpisodeOutcome, EpisodeWrite, Event, EventId, ExecutorCall, ExecutorCallKind,
    ExecutorResult, HippoRetrieval, Interrupt, JobId, NeuromodSnapshot, Observation, Payload,
    Plan, PlanCommit, PlanId, PlannerProposal, Step, TerminalStatus, ThreadId, TraceWriter,
    event::Clock,
};
use serde_json::Value;

use crate::config::{Config, OrchestratorError};
use crate::executor::{ToolKind, ToolRegistry, extract_reason, tool_def_for};
use crate::hippocampus::{HippoEpisode, Hippocampus};
use crate::job_registry::{JobRegistry, StepRef};
use crate::neuromod::NeuromodBus;
use crate::render::render_for_amygdala;
use crate::tui::{AmygdalaEntry, ExecutorEntry, PlanSnapshot, TuiBus};
use crate::working_memory::{PendingEpisode, TracedToolCall, WorkingMemory};

pub struct CycleCtx<'a, P: ?Sized, E: ?Sized, A: ?Sized, H> {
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
    /// Tracker for `ToolKind::Async` dispatches. The cycle hands jobs to
    /// the registry and the corresponding `ToolResultSensor` surfaces
    /// completions on later cycles.
    pub jobs: &'a Arc<JobRegistry>,
    pub thread_id: Option<ThreadId>,
    pub adapter_id: Option<AdapterId>,
    /// Optional sink for TUI debug-pane events. `None` outside `--tui`.
    /// All taps below short-circuit when this is `None`, so the non-TUI
    /// path costs one branch per tap point and nothing else.
    pub tui_bus: Option<Arc<TuiBus>>,
}

/// One cycle integrates the *whole* sensor bundle that the pump collected
/// this tick. All observations are applied to WM, the amygdala consumes
/// them in arrival order, and the planner runs at most once. Splitting a
/// tick across N planner calls (the prior shape) let the planner re-act on
/// stale context and amplified loops on heartbeat ticks.
///
/// The last observation's event_id is the canonical "primary stimulus"
/// for downstream parenting — the Input readout is taken after every obs
/// has been integrated, so the freshest event is the one the readout
/// answers to.
pub async fn run_cycle<P, E, A, H>(
    ctx: &mut CycleCtx<'_, P, E, A, H>,
    observations: Vec<Observation>,
) -> Result<TerminalStatus, OrchestratorError>
where
    P: Planner + ?Sized,
    E: Embedder + ?Sized,
    A: AmygdalaTrunk + ?Sized,
    H: Hippocampus,
{
    if observations.is_empty() {
        return Ok(TerminalStatus::Ok);
    }
    let cycle_id = CycleId::new();

    // 1. Observation events + WM update. Each obs becomes a root-parented
    //    Event in the trace; WM holds the whole bundle for rendering.
    ctx.wm.clear_current_observations();
    let mut obs_events: Vec<Event> = Vec::with_capacity(observations.len());
    for obs in &observations {
        let ev = Event::new(
            ctx.clock,
            cycle_id,
            None,
            ctx.thread_id,
            Payload::Observation(obs.clone()),
        );
        ctx.wm.apply_observation(obs);
        write_event(ctx, &ev).await?;
        obs_events.push(ev);
    }
    let primary_event_id = obs_events
        .last()
        .map(|e| e.event_id)
        .expect("non-empty bundle guaranteed above");

    // 2. Update context_pressure from current WM size, then snapshot.
    //    Rough char-to-token ratio of 4. Clamped to [0, 1].
    {
        let chars = ctx.wm.render_for_planner().len() as f32;
        let approx_tokens = chars / 4.0;
        let budget = ctx.config.tunables.context_token_budget.max(1) as f32;
        ctx.bus.context_pressure = (approx_tokens / budget).clamp(0.0, 1.0);
    }
    let snap = ctx.bus.snapshot();
    if let Some(tui) = &ctx.tui_bus {
        tui.push_neuromod(snap.clone());
    }
    write_payload(ctx, cycle_id, Some(primary_event_id), Payload::NeuromodSnapshot(snap)).await?;

    // 3. Anchor readout — the amygdala state right before consuming this
    //    tick's bundle. Subtracted from each per-obs after-state to give
    //    the planner a per-obs Δ, so it can rank salience by attribution
    //    rather than by inferring trajectory.
    let anchor_signal = readout(ctx, cycle_id, primary_event_id, ReadoutKind::Input).await?;

    // 4. Per-obs fan-out: retrieval + amygdala consume + after-readout.
    //    Δᵢ = afterᵢ − afterᵢ₋₁ (with after₀ ≡ anchor) is what the planner
    //    sees rendered next to each obs.
    let mut after_signals: Vec<AmygdalaSignal> = Vec::with_capacity(obs_events.len());
    let mut deltas: Vec<AmygdalaSignal> = Vec::with_capacity(obs_events.len());
    let mut prev_signal = anchor_signal.clone();
    for ev in &obs_events {
        if let Payload::Observation(obs) = &ev.payload {
            fan_out_retrieval(ctx, cycle_id, ev.event_id, obs).await?;
        }
        fan_out_amygdala_consume(ctx, ev).await?;
        let after = readout(ctx, cycle_id, ev.event_id, ReadoutKind::Input).await?;
        let delta = sub_signal(&after, &prev_signal);
        prev_signal = after.clone();
        after_signals.push(after);
        deltas.push(delta);
    }
    let input_signal = after_signals
        .last()
        .cloned()
        .expect("non-empty bundle guaranteed above");
    ctx.bus.arousal = input_signal.arousal;
    ctx.wm.set_observation_deltas(deltas.clone());

    // 4a. Finalize any PendingEpisode whose tool_result arrived this tick.
    //     The outcome_signal for a tool's Episode is the after-state taken
    //     right after consuming THAT tool's result — so an error landing
    //     alongside two ok results gets its own reading, not a smeared
    //     bundle average.
    for (idx, ev) in obs_events.iter().enumerate() {
        let Payload::Observation(obs) = &ev.payload else {
            continue;
        };
        if obs.channel != "tool_result" {
            continue;
        }
        let Some(job_id) = obs
            .raw
            .get("job_id")
            .and_then(|v| v.as_str())
            .and_then(|s| uuid::Uuid::parse_str(s).ok())
            .map(JobId)
        else {
            continue;
        };
        let Some(pending) = ctx.wm.take_pending_episode(job_id) else {
            continue;
        };
        let outcome_signal = after_signals
            .get(idx)
            .cloned()
            .unwrap_or_else(|| input_signal.clone());
        if let Err(e) = finalize_pending_episode(
            ctx,
            cycle_id,
            ev.event_id,
            pending,
            obs,
            outcome_signal,
        )
        .await
        {
            tracing::warn!(error = %e, "async Episode finalize failed; continuing");
        }
    }

    // 4b. Episode boundary classification — telemetry only in v1; the
    //     boundary does not yet split or coalesce write cadence.
    emit_episode_boundary(ctx, cycle_id, primary_event_id, &input_signal).await?;

    let interrupt = input_signal.interrupt_strength > ctx.config.tunables.interrupt_threshold;

    // 5. Branch — at most one planner call per cycle.
    let plan_exhausted = ctx.wm.plan_exhausted();
    let engage_planner = plan_exhausted || interrupt;
    if engage_planner {
        match engage_planner_loop(ctx, cycle_id, primary_event_id, interrupt).await? {
            Some(proposal_id) => {
                if let Some((step_idx, _)) = ctx.wm.next_step() {
                    execute_step(
                        ctx,
                        cycle_id,
                        proposal_id,
                        step_idx as u32,
                        primary_event_id,
                        input_signal.clone(),
                    )
                    .await?;
                }
            }
            None => {
                tracing::warn!(
                    "planner gave up after retry cap; cycle ends without a commit"
                );
            }
        }
    } else if let Some((step_idx, _)) = ctx.wm.next_step() {
        execute_step(
            ctx,
            cycle_id,
            primary_event_id,
            step_idx as u32,
            primary_event_id,
            input_signal.clone(),
        )
        .await?;
    }

    // 6. CycleEnd + durability
    let end = Event::new(
        ctx.clock,
        cycle_id,
        Some(primary_event_id),
        ctx.thread_id,
        Payload::CycleEnd(CycleEnd {
            terminal_status: TerminalStatus::Ok,
        }),
    );
    write_event(ctx, &end).await?;
    ctx.trace.fsync().await?;

    Ok(TerminalStatus::Ok)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

async fn write_event<P, E, A, H>(
    ctx: &CycleCtx<'_, P, E, A, H>,
    event: &Event,
) -> Result<(), OrchestratorError>
where
    P: ?Sized,
    E: ?Sized,
    A: ?Sized,
{
    ctx.trace.write(event.clone()).await?;
    Ok(())
}

async fn write_payload<P, E, A, H>(
    ctx: &CycleCtx<'_, P, E, A, H>,
    cycle_id: CycleId,
    parent: Option<EventId>,
    payload: Payload,
) -> Result<EventId, OrchestratorError>
where
    P: ?Sized,
    E: ?Sized,
    A: ?Sized,
{
    let event = Event::new(ctx.clock, cycle_id, parent, ctx.thread_id, payload);
    let id = event.event_id;
    write_event(ctx, &event).await?;
    Ok(id)
}

/// Compose the natural-language summary used for retrieval and the
/// planner's `recent_episodes` view. Captures the CBT chain in one line:
/// "stim X → reasoned Y → did Z(args) → got W".
fn compose_episode_summary(
    stim_text: &str,
    action: &Action,
    reason: &str,
    outcome: &EpisodeOutcome,
) -> String {
    let args = serde_json::to_string(&action.args).unwrap_or_else(|_| "{}".into());
    let outcome_text = match outcome {
        EpisodeOutcome::Ok { summary, .. } => format!("ok: {summary}"),
        EpisodeOutcome::Err { error_kind, message, .. } => {
            format!("err: {error_kind}: {message}")
        }
    };
    // Don't slice stim_text here: when the prior step was a tool_result,
    // stim_text is the structured `outcome_text` (paths, exit codes, byte
    // counts, source-bounded tails). A blind char-cap shears those known-
    // length fields and leaves Naomi with sentence-fragments instead of
    // recoverable references. Bounding is the source's job — sync tools
    // self-bound, python's tails are capped at TAIL_CAP_BYTES, and user
    // text is whatever the user sent. See feedback_naomi_no_lossy_truncation.
    let stim_brief = if stim_text.is_empty() {
        "(observation)".to_string()
    } else {
        stim_text.to_string()
    };
    format!(
        "stim: {stim_brief} | reasoned: {reason} | did: {tool}({args}) | got: {outcome_text}",
        tool = action.tool_name,
    )
}

/// Render `outcome` for the WM `recent_episodes` ring (bounded). The full
/// payload is in the trace's `EpisodeWrite`; this is the planner's
/// at-a-glance view.
fn render_episode_outcome(r: &ExecutorResult) -> EpisodeOutcome {
    // No `truncate_for_wm` on tool output: sync tools self-bound their
    // output by design (see `read_file`'s MAX_MAX_BYTES, `list_files`'s
    // max_entries, `read_doc_chunk`'s pagination), and python returns
    // its own tail+spill shape via `execute_managed`. Lossy elision
    // here would hide tool-design bugs.
    match &r.error {
        None => EpisodeOutcome::Ok {
            summary: format!("{} ok: {}", r.tool, r.output),
            latency_ms: r.latency_ms,
        },
        Some(err) => EpisodeOutcome::Err {
            error_kind: err.kind.clone(),
            message: err.message.clone(),
            latency_ms: r.latency_ms,
        },
    }
}

/// Field-wise subtraction `a − b`. Used to compute per-obs Δ from the
/// amygdala readout taken before vs after consuming each observation.
fn sub_signal(a: &AmygdalaSignal, b: &AmygdalaSignal) -> AmygdalaSignal {
    AmygdalaSignal {
        valence: a.valence - b.valence,
        arousal: a.arousal - b.arousal,
        novelty: a.novelty - b.novelty,
        interrupt_strength: a.interrupt_strength - b.interrupt_strength,
    }
}

fn abs_valence_blend(input: &AmygdalaSignal, candidate: &AmygdalaSignal, outcome: &AmygdalaSignal) -> f32 {
    // Mean of |valence| across the three readouts. A simple, monotone
    // composite that picks up "this Episode mattered" from any side.
    (input.valence.abs() + candidate.valence.abs() + outcome.valence.abs()) / 3.0
}

fn replay_priority_for(
    input: &AmygdalaSignal,
    candidate: &AmygdalaSignal,
    outcome: &AmygdalaSignal,
) -> f32 {
    let val = abs_valence_blend(input, candidate, outcome);
    let novelty = (input.novelty + outcome.novelty) / 2.0;
    (val + novelty) / 2.0
}

/// Sync path: after `ExecutorResult` lands, take the Outcome readout,
/// compose an Episode, write it to the trace + hippocampus, and push
/// into WM's salience ring.
#[allow(clippy::too_many_arguments)]
async fn write_episode_for_step<P, E, A, H>(
    ctx: &mut CycleCtx<'_, P, E, A, H>,
    cycle_id: CycleId,
    parent: EventId,
    stimulus_event_id: EventId,
    plan_id: PlanId,
    step_index: u32,
    action: Action,
    reason: String,
    input_signal: AmygdalaSignal,
    candidate_signal: AmygdalaSignal,
    outcome_signal: AmygdalaSignal,
    outcome: EpisodeOutcome,
    stim_text: &str,
) -> Result<(), OrchestratorError>
where
    P: ?Sized,
    E: Embedder + ?Sized,
    A: ?Sized,
    H: Hippocampus,
{
    let summary_text = compose_episode_summary(stim_text, &action, &reason, &outcome);

    let embed = ctx
        .embedder
        .embed(EmbedRequest {
            naomi_id: ctx.config.naomi_id,
            texts: vec![summary_text.clone()],
        })
        .await?;
    let embedding = embed
        .vectors
        .into_iter()
        .next()
        .ok_or_else(|| OrchestratorError::Hippocampus("embedder returned no vectors".into()))?;

    let priority = replay_priority_for(&input_signal, &candidate_signal, &outcome_signal);
    let abs_val = abs_valence_blend(&input_signal, &candidate_signal, &outcome_signal);
    let episode_id = EpisodeId::new();
    let goals_snapshot = ctx
        .config
        .prompts
        .get_or("goals", "")
        .trim()
        .to_string();

    let event = Event::new(
        ctx.clock,
        cycle_id,
        Some(parent),
        ctx.thread_id,
        Payload::EpisodeWrite(EpisodeWrite {
            episode_id,
            cycle_id_dispatched: cycle_id,
            thread_id: ctx.thread_id,
            plan_id,
            step_index,
            stimulus_event_id,
            action,
            reason,
            outcome,
            input_signal,
            candidate_signal,
            outcome_signal,
            summary_text: summary_text.clone(),
            summary_embedding_ref: format!("inline-{episode_id}"),
            tags: Vec::new(),
            replay_priority: priority,
            bulk_ingested: false,
            entities: Vec::new(),
            relations: Vec::new(),
            goals_snapshot,
        }),
    );
    let write_event_id = event.event_id;

    let mut episode = HippoEpisode::without_entities(
        episode_id,
        summary_text.clone(),
        embedding,
        Vec::new(),
        ctx.thread_id,
        priority,
    );
    episode.original_hippo_write_id = Some(write_event_id);
    ctx.hippo
        .write(episode)
        .await
        .map_err(|e| OrchestratorError::Hippocampus(e.to_string()))?;

    write_event(ctx, &event).await?;

    ctx.wm.record_episode(summary_text, abs_val);
    Ok(())
}

/// Async settlement: when a `tool_result` Observation lands, the cycle's
/// fresh Input readout doubles as the prior Episode's outcome_signal.
/// Reconstruct the Episode from the WM's `PendingEpisode` lookaside,
/// emit `EpisodeWrite`, and write to hippocampus.
async fn finalize_pending_episode<P, E, A, H>(
    ctx: &mut CycleCtx<'_, P, E, A, H>,
    cycle_id: CycleId,
    parent: EventId,
    pending: PendingEpisode,
    observation: &Observation,
    outcome_signal: AmygdalaSignal,
) -> Result<(), OrchestratorError>
where
    P: ?Sized,
    E: Embedder + ?Sized,
    A: ?Sized,
    H: Hippocampus,
{
    // Reconstruct the EpisodeOutcome from the tool_result observation's
    // raw fields (job_registry packed these at completion time).
    let tool = observation
        .raw
        .get("tool")
        .and_then(|v| v.as_str())
        .unwrap_or_else(|| pending.action.tool_name.as_str())
        .to_string();
    let latency_ms = observation
        .raw
        .get("latency_ms")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    // The sensor always sets "error" — either an object or `null` on
    // success. `get` returns Some on null, so we have to filter is_null
    // explicitly; otherwise every successful async result is recorded as
    // `tool_failed` with an empty message.
    let err_obj = observation
        .raw
        .get("error")
        .filter(|v| !v.is_null());
    let outcome = if let Some(err) = err_obj {
        let kind_s = err.get("kind").and_then(|v| v.as_str()).unwrap_or("tool_failed").to_string();
        let msg = err.get("message").and_then(|v| v.as_str()).unwrap_or("").to_string();
        EpisodeOutcome::Err {
            error_kind: kind_s,
            message: msg,
            latency_ms,
        }
    } else {
        // Async tool output is bounded at the source: python returns
        // last-N tails plus file paths via `execute_managed`. No need
        // to truncate at the WM sink.
        let summary = observation
            .raw
            .get("outcome_text")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("{tool} ok"));
        EpisodeOutcome::Ok { summary, latency_ms }
    };

    // Stimulus text for summary composition: walk back to the original
    // observation that prompted dispatch. We don't have it cached; use
    // the action+reason as the textual anchor.
    let stim_text = pending.reason.clone();

    let summary_text = compose_episode_summary(&stim_text, &pending.action, &pending.reason, &outcome);
    let embed = ctx
        .embedder
        .embed(EmbedRequest {
            naomi_id: ctx.config.naomi_id,
            texts: vec![summary_text.clone()],
        })
        .await?;
    let embedding = embed
        .vectors
        .into_iter()
        .next()
        .ok_or_else(|| OrchestratorError::Hippocampus("embedder returned no vectors".into()))?;

    let priority = replay_priority_for(&pending.input_signal, &pending.candidate_signal, &outcome_signal);
    let abs_val = abs_valence_blend(&pending.input_signal, &pending.candidate_signal, &outcome_signal);
    let episode_id = EpisodeId::new();
    let goals_snapshot = ctx
        .config
        .prompts
        .get_or("goals", "")
        .trim()
        .to_string();

    // Project the async result into the live conversation ring keyed by
    // the original tool_call_id so the next planner emission sees a
    // properly-paired `tool` chat turn for what it dispatched earlier.
    if !pending.tool_call_id.is_empty() {
        let (output_value, error_info) = match &outcome {
            EpisodeOutcome::Ok { summary, .. } => {
                (Value::String(summary.clone()), None)
            }
            EpisodeOutcome::Err {
                error_kind,
                message,
                ..
            } => (
                Value::Null,
                Some(naomi_trace::ErrorInfo {
                    kind: error_kind.clone(),
                    message: message.clone(),
                }),
            ),
        };
        ctx.wm.push_tool_result(
            pending.tool_call_id.clone(),
            tool.clone(),
            output_value,
            error_info,
        );
    }

    let event = Event::new(
        ctx.clock,
        cycle_id,
        Some(parent),
        ctx.thread_id,
        Payload::EpisodeWrite(EpisodeWrite {
            episode_id,
            cycle_id_dispatched: pending.cycle_id_dispatched,
            thread_id: ctx.thread_id,
            plan_id: pending.plan_id,
            step_index: pending.step_index,
            stimulus_event_id: pending.stimulus_event_id,
            action: pending.action,
            reason: pending.reason,
            outcome,
            input_signal: pending.input_signal,
            candidate_signal: pending.candidate_signal,
            outcome_signal,
            summary_text: summary_text.clone(),
            summary_embedding_ref: format!("inline-{episode_id}"),
            tags: Vec::new(),
            replay_priority: priority,
            bulk_ingested: false,
            entities: Vec::new(),
            relations: Vec::new(),
            goals_snapshot,
        }),
    );
    let write_event_id = event.event_id;

    let mut episode = HippoEpisode::without_entities(
        episode_id,
        summary_text.clone(),
        embedding,
        Vec::new(),
        ctx.thread_id,
        priority,
    );
    episode.original_hippo_write_id = Some(write_event_id);
    ctx.hippo
        .write(episode)
        .await
        .map_err(|e| OrchestratorError::Hippocampus(e.to_string()))?;

    write_event(ctx, &event).await?;
    ctx.wm.record_episode(summary_text, abs_val);
    Ok(())
}

/// Classify and emit an `EpisodeBoundary` event from this cycle's input
/// readout against the previous cycle's. Telemetry only — `HippoWrite`
/// cadence is unaffected; the boundary event records what we *would*
/// have done once coalescing/splitting is wired up. Updates
/// `wm.last_input_signal` and `wm.cycles_seen` as a side effect.
async fn emit_episode_boundary<P, E, A, H>(
    ctx: &mut CycleCtx<'_, P, E, A, H>,
    cycle_id: CycleId,
    parent: EventId,
    current: &AmygdalaSignal,
) -> Result<(), OrchestratorError>
where
    P: ?Sized,
    E: ?Sized,
    A: ?Sized,
{
    let warmup = ctx.config.tunables.boundary_warmup_cycles;
    let cycles_seen = ctx.wm.cycles_seen;
    let prev = ctx.wm.last_input_signal.clone();

    let (kind, dvalence, darousal) = match prev {
        None => (BoundaryKind::Warmup, 0.0_f32, 0.0_f32),
        Some(_) if cycles_seen < warmup => (BoundaryKind::Warmup, 0.0_f32, 0.0_f32),
        Some(prev) => {
            let dv = current.valence - prev.valence;
            let da = current.arousal - prev.arousal;
            let t = &ctx.config.tunables;
            let kind = if dv.abs() >= t.valence_boundary_delta {
                BoundaryKind::HardValence
            } else if current.arousal >= t.arousal_boundary_high
                && prev.arousal < t.arousal_boundary_high
            {
                BoundaryKind::HardArousal
            } else if (dv.abs() + da.abs()) <= t.episode_coalesce_floor {
                BoundaryKind::SoftCoalesce
            } else {
                // Between coalesce floor and hard-boundary thresholds —
                // not a boundary by either rule. Surface as
                // SoftCoalesce so the variant stays meaningful; we will
                // not act on it until coalescing is wired up.
                BoundaryKind::SoftCoalesce
            };
            (kind, dv, da)
        }
    };

    write_payload(
        ctx,
        cycle_id,
        Some(parent),
        Payload::EpisodeBoundary(EpisodeBoundary {
            kind,
            delta_valence: dvalence,
            delta_arousal: darousal,
            current_valence: current.valence,
            current_arousal: current.arousal,
        }),
    )
    .await?;

    ctx.wm.last_input_signal = Some(current.clone());
    ctx.wm.cycles_seen = ctx.wm.cycles_seen.saturating_add(1);
    Ok(())
}

async fn fan_out_retrieval<P, E, A, H>(
    ctx: &mut CycleCtx<'_, P, E, A, H>,
    cycle_id: CycleId,
    parent: EventId,
    observation: &Observation,
) -> Result<(), OrchestratorError>
where
    P: ?Sized,
    E: Embedder + ?Sized,
    A: ?Sized,
    H: Hippocampus,
{
    let query_text = observation
        .raw
        .get("text")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| observation.raw.to_string());

    let embed = ctx
        .embedder
        .embed(EmbedRequest {
            naomi_id: ctx.config.naomi_id,
            texts: vec![query_text.clone()],
        })
        .await?;
    let query_vec = embed
        .vectors
        .into_iter()
        .next()
        .ok_or_else(|| OrchestratorError::Hippocampus("embedder returned no vectors".into()))?;

    let hits = ctx
        .hippo
        .retrieve(&query_vec, ctx.config.tunables.retrieval_top_k)
        .await
        .map_err(|e| OrchestratorError::Hippocampus(e.to_string()))?;

    write_payload(
        ctx,
        cycle_id,
        Some(parent),
        Payload::HippoRetrieval(HippoRetrieval {
            query: query_text,
            episode_ids: hits.iter().map(|h| h.episode_id).collect(),
            scores: hits.iter().map(|h| h.score).collect(),
        }),
    )
    .await?;
    Ok(())
}

async fn fan_out_amygdala_consume<P, E, A, H>(
    ctx: &CycleCtx<'_, P, E, A, H>,
    event: &Event,
) -> Result<(), OrchestratorError>
where
    P: ?Sized,
    E: ?Sized,
    A: AmygdalaTrunk + ?Sized,
{
    if let Some(rendered) = render_for_amygdala(event) {
        ctx.amygdala
            .consume(ctx.config.naomi_id, ctx.session, vec![rendered])
            .await?;
    }
    Ok(())
}

async fn readout<P, E, A, H>(
    ctx: &CycleCtx<'_, P, E, A, H>,
    cycle_id: CycleId,
    parent: EventId,
    kind: ReadoutKind,
) -> Result<AmygdalaSignal, OrchestratorError>
where
    P: ?Sized,
    E: ?Sized,
    A: AmygdalaTrunk + ?Sized,
{
    let resp = ctx
        .amygdala
        .readout(ctx.config.naomi_id, ctx.session, kind)
        .await?;
    let trace_kind = match kind {
        ReadoutKind::Input => naomi_trace::AmygdalaReadoutKind::Input,
        ReadoutKind::Candidate { idx } => naomi_trace::AmygdalaReadoutKind::Candidate { idx },
        ReadoutKind::Outcome => naomi_trace::AmygdalaReadoutKind::Outcome,
    };
    if let Some(tui) = &ctx.tui_bus {
        let kind_str = match kind {
            ReadoutKind::Input => "input".to_string(),
            ReadoutKind::Candidate { idx } => format!("candidate({idx})"),
            ReadoutKind::Outcome => "outcome".to_string(),
        };
        tui.push_amygdala(AmygdalaEntry {
            kind: kind_str,
            signal: resp.signal.clone(),
            rnd_loss: resp.rnd_loss,
            state_hash: resp.state_hash.clone(),
        });
    }
    write_payload(
        ctx,
        cycle_id,
        Some(parent),
        Payload::AmygdalaReadout(AmygdalaReadout {
            readout_kind: trace_kind,
            signal: resp.signal.clone(),
            rnd_loss: resp.rnd_loss,
            state_hash: resp.state_hash,
        }),
    )
    .await?;
    Ok(resp.signal)
}

async fn engage_planner_loop<P, E, A, H>(
    ctx: &mut CycleCtx<'_, P, E, A, H>,
    cycle_id: CycleId,
    cycle_parent: EventId,
    triggered_by_interrupt: bool,
) -> Result<Option<EventId>, OrchestratorError>
where
    P: Planner + ?Sized,
    E: ?Sized,
    A: AmygdalaTrunk + ?Sized,
{
    let mut iteration: u32 = 0;
    let mut prior_proposal: Option<EventId> = None;
    let mut prior_interrupt: Option<NeuromodSnapshot> = None;

    loop {
        // Build the planner request
        let req = build_planner_request(ctx, triggered_by_interrupt, iteration, prior_interrupt);
        // Backend errors (subprocess crash, 5xx, network) bubble up
        // and kill the pump intentionally. Without the planner there's
        // nothing useful naomi can do, and a loud death surfaces the
        // problem rather than burying it under retry spam.
        let resp = ctx.planner.propose(req).await?;

        // Native tool_calls win — that's how Qwen3 (and every modern
        // instruct model) was trained to emit a multi-step plan. Pure prose
        // with zero tool_calls is the documented "idle this cycle" emission
        // (see `prompts/system_core.txt`); we end the cycle cleanly so the
        // next observation re-engages. Schema-invalid tool_calls (calls
        // attempted but none survive registry/JSON validation) get
        // `planner_retry_cap` retries before giving up.
        let (plan, parsed_calls) = match parse_native_tool_calls(&resp, ctx.tools) {
            ParsedEmission::Plan(plan, calls) => (plan, calls),
            ParsedEmission::Idle => {
                // Preserve the model's reasoning in WM so it carries into
                // the next cycle's prompt; no Episode write — nothing
                // happened in the world. Strip any `<tool_call>` blocks
                // for symmetry with the Plan path (Idle by definition has
                // none, but a malformed-but-bracketed false positive
                // could slip through; cheap to be defensive).
                let stripped_content = strip_tool_call_blocks(&resp.text);
                ctx.wm
                    .push_assistant_turn(stripped_content.clone(), Vec::new());
                // Emit a no-op PlannerProposal so the trace (and any
                // observers — TUI thinking pane, sleep reflection)
                // can see the model's reasoning for the silent cycle.
                // Without this, an idle emission is indistinguishable
                // from a hang in any view that watches the event stream.
                let _ = write_payload(
                    ctx,
                    cycle_id,
                    prior_proposal.or(Some(cycle_parent)),
                    Payload::PlannerProposal(PlannerProposal {
                        iteration_n: iteration,
                        candidates: Vec::new(),
                        reasoning_text: stripped_content,
                    }),
                )
                .await;
                return Ok(None);
            }
            ParsedEmission::Invalid => {
                let full = truncate_for_log(&resp.text, 8000);
                tracing::warn!(
                    iteration,
                    full = %full,
                    n_tool_calls = resp.tool_calls.len(),
                    "planner emitted tool_calls but none survived validation; retrying"
                );
                // Same as the Idle path: emit a no-op proposal so the
                // emission (with whatever broken text the model
                // produced) is visible in the trace. Useful both for
                // debugging "she keeps producing garbage" and for
                // future training to learn that this shape of output
                // gets dropped.
                let _ = write_payload(
                    ctx,
                    cycle_id,
                    prior_proposal.or(Some(cycle_parent)),
                    Payload::PlannerProposal(PlannerProposal {
                        iteration_n: iteration,
                        candidates: Vec::new(),
                        reasoning_text: resp.text.clone(),
                    }),
                )
                .await;
                if iteration >= ctx.config.tunables.planner_retry_cap {
                    return Ok(None);
                }
                iteration += 1;
                prior_proposal = None;
                prior_interrupt = Some(ctx.bus.snapshot());
                continue;
            }
        };

        // Project the planner's emission into the live conversation ring
        // so it shows up as the assistant turn the model sees on the next
        // cycle. Captured here (before commit) so retries also see it —
        // each retry is the model's own assistant turn from this iteration.
        // `parsed_calls` is what survived schema validation (vs. raw
        // `resp.tool_calls`); using it keeps the assistant turn aligned
        // with the executable steps.
        //
        // Strip `<tool_call>` blocks out of the content: the structured
        // `tool_calls` field is the canonical record, and Qwen3's Jinja
        // chat template re-emits the call from there. Leaving the literal
        // `<tool_call>` text in `content` makes the next prompt show the
        // model's own prior call twice, which it learns to imitate — the
        // count creeps up emission-to-emission until the same step
        // dispatches three or four times in parallel.
        let stripped_content = strip_tool_call_blocks(&resp.text);
        let traced_calls: Vec<TracedToolCall> = parsed_calls
            .iter()
            .map(|tc| TracedToolCall {
                id: tc.id.clone(),
                name: tc.function.name.clone(),
                arguments: tc.function.arguments.clone(),
            })
            .collect();
        ctx.wm
            .push_assistant_turn(stripped_content, traced_calls);

        // Emit PlannerProposal
        let proposal_id = write_payload(
            ctx,
            cycle_id,
            prior_proposal.or(Some(cycle_parent)),
            Payload::PlannerProposal(PlannerProposal {
                iteration_n: iteration,
                candidates: vec![plan.clone()],
                reasoning_text: resp.text.clone(),
            }),
        )
        .await?;

        // Render proposal into amygdala stream
        let proposal_event = Event::new(
            ctx.clock,
            cycle_id,
            Some(cycle_parent),
            ctx.thread_id,
            Payload::PlannerProposal(PlannerProposal {
                iteration_n: iteration,
                candidates: vec![plan.clone()],
                reasoning_text: resp.text.clone(),
            }),
        );
        fan_out_amygdala_consume(ctx, &proposal_event).await?;

        // Per-candidate readout (single candidate in v1)
        let signal = readout(ctx, cycle_id, proposal_id, ReadoutKind::Candidate { idx: 0 }).await?;
        // Stash the candidate readout so each step's Episode can carry
        // it as `candidate_signal`. Cleared on plan replacement / nap.
        ctx.wm.last_candidate_signal = Some(signal.clone());

        let strength = signal.interrupt_strength;
        let must_interrupt = strength > ctx.config.tunables.interrupt_threshold
            && iteration < ctx.config.tunables.planner_retry_cap;

        if must_interrupt {
            write_payload(
                ctx,
                cycle_id,
                Some(proposal_id),
                Payload::Interrupt(Interrupt {
                    candidate_idx: 0,
                    strength,
                }),
            )
            .await?;
            iteration += 1;
            prior_proposal = Some(proposal_id);
            prior_interrupt = Some(ctx.bus.snapshot());
            continue;
        }

        // Commit
        let commit_id = write_payload(
            ctx,
            cycle_id,
            Some(proposal_id),
            Payload::PlanCommit(PlanCommit {
                plan: plan.clone(),
                source_proposal_id: proposal_id,
            }),
        )
        .await?;
        ctx.wm.apply_plan_commit(plan);
        // Record the native tool_call_ids parallel to the plan's steps so
        // sync ToolResult pushes and async PendingEpisode capture can key
        // their ring entries back to the assistant turn that emitted them.
        ctx.wm.active_call_ids = parsed_calls.iter().map(|c| c.id.clone()).collect();
        if let Some(tui) = &ctx.tui_bus {
            tui.push_plan(PlanSnapshot::from_plan(
                ctx.wm.active_plan.as_ref(),
                ctx.wm.cursor,
            ));
        }
        return Ok(Some(commit_id));
    }
}

/// Extract `<tool_call>...</tool_call>` blocks from a Qwen3-style response
/// body. Each block's body must be a JSON object with `name` and
/// `arguments`. Malformed blocks are skipped with a warning. This is the
/// fallback when the underlying server doesn't surface `resp.tool_calls`
/// — `llama_cpp.server` doesn't, so this is the live path on the local
/// stack today.
fn parse_qwen_tool_calls_from_text(text: &str) -> Vec<naomi_inference::ToolCall> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(open) = text[cursor..].find("<tool_call>") {
        let block_start = cursor + open + "<tool_call>".len();
        let close = match text[block_start..].find("</tool_call>") {
            Some(c) => c,
            None => break,
        };
        let body = text[block_start..block_start + close].trim();
        cursor = block_start + close + "</tool_call>".len();

        let parsed: Value = match serde_json::from_str(body) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, body = %body, "tool_call body did not parse as JSON; skipping");
                continue;
            }
        };
        let name = match parsed.get("name").and_then(|v| v.as_str()) {
            Some(n) => n.to_string(),
            None => {
                tracing::warn!(body = %body, "tool_call missing 'name'; skipping");
                continue;
            }
        };
        // Arguments: serialize back to a JSON string so the round-trip
        // matches what the OpenAI tool-call schema expects (`arguments` is
        // a JSON string, not an object).
        let args_value = parsed
            .get("arguments")
            .cloned()
            .unwrap_or(Value::Object(Default::default()));
        let arguments_str =
            serde_json::to_string(&args_value).unwrap_or_else(|_| "{}".into());
        out.push(naomi_inference::ToolCall {
            id: format!("call_{}", uuid::Uuid::new_v4().simple()),
            call_type: "function".into(),
            function: naomi_inference::ToolCallFunction {
                name,
                arguments: arguments_str,
            },
        });
    }
    out
}

/// Remove every `<tool_call>...</tool_call>` block from a planner emission's
/// text content. The model's tool calls live in the structured `tool_calls`
/// field; the Jinja chat template re-emits them on the next render. Leaving
/// the literal blocks in `content` causes them to appear twice in the next
/// prompt, which the model learns to imitate by doubling its own emissions.
/// Unclosed `<tool_call>` (missing `</tool_call>`) is left intact so a
/// truncated emission shows up in trace as obviously malformed rather than
/// silently swallowed.
fn strip_tool_call_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    while let Some(rel_open) = text[cursor..].find("<tool_call>") {
        let open = cursor + rel_open;
        let after_open = open + "<tool_call>".len();
        match text[after_open..].find("</tool_call>") {
            Some(rel_close) => {
                out.push_str(&text[cursor..open]);
                cursor = after_open + rel_close + "</tool_call>".len();
            }
            None => break,
        }
    }
    out.push_str(&text[cursor..]);
    // Collapse leading/trailing whitespace runs left behind by the elision;
    // also fold runs of 3+ blank lines back down to 2.
    let mut collapsed = String::with_capacity(out.len());
    let mut blank_run = 0;
    for line in out.lines() {
        if line.trim().is_empty() {
            blank_run += 1;
            if blank_run <= 2 {
                collapsed.push('\n');
            }
        } else {
            blank_run = 0;
            collapsed.push_str(line);
            collapsed.push('\n');
        }
    }
    collapsed.trim().to_string()
}

/// Project the model's tool calls into a runtime `Plan`. Prefers native
/// `resp.tool_calls` (when the server honors the structured tools field);
/// falls back to scanning `<tool_call>` markers out of `resp.text` when
/// the server doesn't (Qwen3 via `llama_cpp.server` is the live case).
/// Each call becomes one `Step`: function name is the tool, JSON-decoded
/// `arguments` are the args, planner's stated `reason` is pulled from the
/// args (every tool schema requires it). Calls naming tools the registry
/// doesn't know are dropped.
///
/// Returns `None` when neither path yields any usable calls — the cycle
/// treats that as "model emitted prose only, retry." Mutates `resp` to
/// install the parsed calls so they round-trip into the assistant turn
/// recorded in the conversation ring.
/// Outcome of parsing a planner emission. Distinguishes the three cases the
/// cycle has to react to differently: a usable plan, a deliberate idle
/// (zero tool calls — the model decided nothing needs doing this tick), and
/// an attempted-but-invalid emission (calls were present but none survived
/// schema/registry validation, so we should retry).
enum ParsedEmission {
    Plan(Plan, Vec<naomi_inference::ToolCall>),
    Idle,
    Invalid,
}

fn parse_native_tool_calls(
    resp: &naomi_inference::ChatCompletionResponse,
    tools: &ToolRegistry,
) -> ParsedEmission {
    let mut calls = resp.tool_calls.clone();
    if calls.is_empty() {
        // Fallback: scan response text for Qwen3-style `<tool_call>` blocks.
        calls = parse_qwen_tool_calls_from_text(&resp.text);
    }
    if calls.is_empty() {
        // Zero attempts — the system prompt makes pure-prose turns a valid
        // "idle this cycle" emission, so let the cycle treat it as such.
        return ParsedEmission::Idle;
    }
    // Filter to known tools and align surviving calls with surviving steps —
    // we drop both together so the call_id ↔ step_index mapping stays
    // parallel for downstream PendingEpisode + ToolResult routing.
    let mut steps: Vec<Step> = Vec::with_capacity(calls.len());
    let mut surviving_calls: Vec<naomi_inference::ToolCall> = Vec::with_capacity(calls.len());
    for tc in calls {
        let name = tc.function.name.trim().to_string();
        if tools.get(&name).is_none() {
            tracing::warn!(name = %name, "planner called unknown tool; dropping step");
            continue;
        }
        let args: Value = serde_json::from_str(&tc.function.arguments).unwrap_or_else(|err| {
            tracing::warn!(
                error = %err,
                name = %name,
                "tool_call arguments did not parse as JSON; using empty object"
            );
            Value::Object(Default::default())
        });
        let reason = extract_reason(&args);
        steps.push(Step {
            action: Action {
                tool_name: name,
                args,
            },
            reason,
        });
        surviving_calls.push(tc);
    }
    if steps.is_empty() {
        // Calls were attempted but every one got filtered out — that's a
        // malformed emission, retry.
        return ParsedEmission::Invalid;
    }
    let plan = Plan {
        plan_id: PlanId::new(),
        steps,
        parent: None,
    };
    ParsedEmission::Plan(plan, surviving_calls)
}

/// Truncate `s` to at most `max` chars, marking the elision. Used in
/// log breadcrumbs where the full payload belongs in the trace, not the
/// terminal.
fn truncate_for_log(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max).collect();
    format!("{head}…<{} chars elided>", s.chars().count() - max)
}

fn build_planner_request<P, E, A, H>(
    ctx: &CycleCtx<'_, P, E, A, H>,
    triggered_by_interrupt: bool,
    iteration: u32,
    prior: Option<NeuromodSnapshot>,
) -> ChatCompletionRequest
where
    P: ?Sized,
    E: ?Sized,
    A: ?Sized,
{
    let prompts = &ctx.config.prompts;

    let mut system = String::new();
    // Personality first — who Naomi is. The first self-editable prompt;
    // `edit_file` on `prompts/personality.txt` targets it.
    let personality = prompts.get_or("personality", "").trim();
    if !personality.is_empty() {
        system.push_str(personality);
        system.push_str("\n\n");
    }
    // Goals — the second self-editable prompt. Carries short and long-term
    // goals Naomi has set for herself; defaults to "learn and grow" so a
    // fresh boot has a soft direction. Naomi rewrites this via `edit_file`
    // on `prompts/goals.txt` whenever her aim shifts.
    let goals = prompts.get_or("goals", "").trim();
    if !goals.is_empty() {
        system.push_str("## current goals\n");
        system.push_str(goals);
        system.push_str("\n\n");
    }
    system.push_str(prompts.get_or("system_core", "You are Naomi.").trim_end());
    system.push_str("\n\n");
    system.push_str(&render_environment_section(&ctx.config.data_dir));
    system.push_str("\n## neuromodulators\n");
    system.push_str(prompts.get_or("neuromod_guidance", "").trim_end());
    system.push_str("\n\n");
    system.push_str(&render_neuromod_section(&ctx.bus.snapshot()));

    // Tool definitions ride as the structured `tools` field on the request.
    // Qwen3's bundled Jinja chat template renders them as the native
    // `<tools>...</tools>` block the model was trained on, so we don't need
    // to inject anything into the system prompt by hand.
    let tools: Vec<ToolDef> = ctx.tools.iter().map(|t| tool_def_for(t.as_ref())).collect();

    // Conversation as multi-turn chat — built from Tier-1 trace ring.
    let mut messages = ctx.wm.render_as_chat();

    // Append a leading user turn carrying retry/interrupt context when
    // applicable. The current observations and ring history are already in
    // `messages`; this is the orchestrator's running commentary on the
    // *next* emission.
    let mut postscript = String::new();
    if triggered_by_interrupt {
        postscript.push_str(
            "\n## amygdala interrupt\nThe amygdala flagged the current trajectory.\n",
        );
    }
    if iteration > 0 {
        postscript.push_str(&format!(
            "\n## retry context\nThis is retry iteration {iteration}. Prior proposal was interrupted.\n"
        ));
        if let Some(snap) = prior {
            postscript.push_str(&format!(
                "Arousal at prior interrupt: {:.2}\n",
                snap.arousal
            ));
        }
    }
    if !postscript.is_empty() {
        messages.push(ChatMessage::user(postscript.trim_end().to_string()));
    }

    ChatCompletionRequest {
        naomi_id: ctx.config.naomi_id,
        adapter_id: ctx.adapter_id.clone(),
        system,
        messages,
        response_schema: None,
        tools,
        sampling: SamplingConfig {
            temperature: (0.5 + ctx.bus.arousal * 0.5).min(1.0),
            max_tokens: ctx.config.tunables.planner_max_tokens,
            ..SamplingConfig::default()
        },
    }
}

/// Render an `## environment` section listing the absolute data_dir and
/// the standard subdirs. Without this, the planner sees literal
/// `<data_dir>` placeholders in tool descriptions and has no way to
/// substitute them — which leads to hallucinated paths like
/// `/home/user/skills/foo.py`. Canonicalizing absorbs relative CLI
/// args (`--data-dir naomi-data`) into the absolute path the worker
/// actually chdir'd into; on the rare error we fall back to the
/// uncanonicalized form rather than dropping the section entirely.
fn render_environment_section(data_dir: &std::path::Path) -> String {
    let abs = data_dir
        .canonicalize()
        .unwrap_or_else(|_| data_dir.to_path_buf());
    let abs = abs.display();
    format!(
        "## environment\n\
         - data_dir (your working directory; cwd for every file and python tool): {abs}\n\
         - skills/ — your reusable Python skills. `read_file`, `edit_file`, and \
         `python script=\"skills/foo.py\"` all resolve relative paths against \
         data_dir, so use `skills/foo.py` (not an absolute or fictional path).\n\
         - scratch/ — write here for output that should survive a nap.\n\
         - prompts/ — your self-editable prompts (personality.txt, goals.txt, \
         tool_*.txt). Edit via `edit_file path=\"prompts/<key>.txt\"`.\n\
         - venv/ — your Python virtualenv. Packages installed with \
         `pip_install` live here and are importable from any subsequent \
         `python` call.\n\
         - python_jobs/<job_id>/ and pip_logs/<id>/ — full stdout/stderr from \
         past tool runs. Tool results give you the absolute paths; pass them \
         straight to `read_file` if the inline tail isn't enough.\n\n"
    )
}

fn render_neuromod_section(snap: &NeuromodSnapshot) -> String {
    let mode = match snap.mode {
        naomi_trace::Mode::Wake => "wake",
        naomi_trace::Mode::Nap => "nap",
        naomi_trace::Mode::Sleep => "sleep",
    };
    format!(
        "## current neuromod state\n\
         arousal: {:.2}\n\
         mode: {mode}\n\
         context_pressure: {:.2}\n",
        snap.arousal, snap.context_pressure,
    )
}

fn tool_descriptions(tools: &ToolRegistry, prompts: &crate::prompts::Prompts) -> String {
    let mut entries: Vec<(String, String)> = tools
        .iter()
        .map(|t| {
            let name = t.name().to_string();
            let prompt_key = format!("tool_{name}");
            let desc = prompts
                .get(&prompt_key)
                .map(|s| s.trim_end().to_string())
                .unwrap_or_else(|| format!("{name} — {}", t.description()));
            (name, desc)
        })
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries
        .into_iter()
        .map(|(_, desc)| desc)
        .collect::<Vec<_>>()
        .join("\n")
}

async fn execute_step<P, E, A, H>(
    ctx: &mut CycleCtx<'_, P, E, A, H>,
    cycle_id: CycleId,
    parent: EventId,
    step_index: u32,
    stimulus_event_id: EventId,
    input_signal: AmygdalaSignal,
) -> Result<(), OrchestratorError>
where
    P: Planner + ?Sized,
    E: Embedder + ?Sized,
    A: AmygdalaTrunk + ?Sized,
    H: Hippocampus,
{
    let (tool_name, args, reason, plan_id) = {
        let plan = ctx
            .wm
            .active_plan
            .as_ref()
            .expect("execute_step called without active plan");
        let step = plan
            .steps
            .get(step_index as usize)
            .expect("execute_step called with out-of-range cursor");
        (
            step.action.tool_name.clone(),
            step.action.args.clone(),
            step.reason.clone(),
            plan.plan_id,
        )
    };
    // Native tool_call_id for this step. Empty when the planner committed a
    // plan without a corresponding native emission (e.g. recovery-replayed
    // plans pre-refactor); the `ToolResult` ring entry then carries an
    // empty key, which the renderer treats as a generic tool turn. Live
    // operation always has an id.
    let tool_call_id = ctx
        .wm
        .active_call_ids
        .get(step_index as usize)
        .cloned()
        .unwrap_or_default();
    let candidate_signal = ctx
        .wm
        .last_candidate_signal
        .clone()
        .unwrap_or_else(|| AmygdalaSignal {
            valence: 0.0,
            arousal: 0.0,
            novelty: 0.0,
            interrupt_strength: 0.0,
        });
    // Stimulus text used for Episode summary composition. Prefer the
    // first text-bearing observation in this tick's bundle; fall back to
    // the step's reason when the tick is bare signals only (clock).
    let stim_text = ctx.wm.stim_text().unwrap_or_else(|| reason.clone());

    // Mirror outbound user_message into WM.conversation as a Naomi turn
    // *before* dispatch, so the planner sees its own reply on the next
    // cycle's render. Without this, the planner has no record of having
    // spoken — clock heartbeats keep re-prompting the same response.
    if tool_name == "user_message" {
        if let Some(text) = args.get("text").and_then(|v| v.as_str()) {
            ctx.wm.push_turn(crate::working_memory::Message {
                role: crate::working_memory::Role::Naomi,
                text: text.to_string(),
            });
        }
    }

    // deep_recall is short-circuited: dispatched in-cycle so it can use
    // cycle-scope refs (embedder, hippo) without an Arc/Mutex refactor.
    // Every other tool routes through the registry.
    let is_deep_recall = tool_name == crate::deep_recall::DEEP_RECALL_TOOL_NAME;

    // Look up tool kind early so we can pick the dispatch path. Missing
    // tools fall through to the sync registry path which produces a
    // structured `unknown_tool` error.
    let tool_kind = ctx.tools.get(&tool_name).map(|t| t.kind());

    if matches!(tool_kind, Some(ToolKind::Async)) {
        // Async dispatch: spawn into the JobRegistry and mark the step
        // Pending. The cycle continues without waiting; the result will
        // arrive on a later cycle as a `tool_result` observation.
        let tool_arc = ctx
            .tools
            .get(&tool_name)
            .expect("tool_kind was Some, lookup must succeed")
            .clone();
        let job_id = ctx
            .jobs
            .spawn(
                tool_arc,
                args.clone(),
                StepRef {
                    cycle_id,
                    step_index,
                },
            )
            .await;

        let _call_id = write_payload(
            ctx,
            cycle_id,
            Some(parent),
            Payload::ExecutorCall(ExecutorCall {
                tool: tool_name.clone(),
                args: args.clone(),
                kind: ExecutorCallKind::Async {
                    step_index,
                    job_id,
                },
            }),
        )
        .await?;

        if let Some(tui) = &ctx.tui_bus {
            tui.push_executor(ExecutorEntry {
                tool: tool_name.clone(),
                args: args.clone(),
                output: serde_json::json!({ "spawned": true, "job_id": job_id.to_string() }),
                error: None,
                latency_ms: 0,
            });
        }

        ctx.wm.mark_step_pending(step_index as usize, job_id);
        // Breadcrumb the planner sees on cycle N+1 — the paths where
        // python is tee'ing this job's stdout/stderr. Means the planner
        // can `read_file` mid-run before the first `process_status`
        // tick lands. Python is the only async tool, so this is gated
        // on the name explicitly rather than on `kind == Async`.
        if tool_name == "python" {
            let job_dir = ctx
                .config
                .data_dir
                .join("python_jobs")
                .join(job_id.to_string());
            let stdout_path = job_dir.join("stdout.txt");
            let stderr_path = job_dir.join("stderr.txt");
            ctx.wm.push_outcome(format!(
                "python spawned: job_id={job_id} stdout={} stderr={}",
                stdout_path.display(),
                stderr_path.display(),
            ));
        }
        // Capture the partial Episode under the JobId so the result-
        // settlement tick (when ToolResultSensor surfaces a tool_result
        // Observation) can finalize it with the outcome readout.
        ctx.wm.capture_pending_episode(
            job_id,
            PendingEpisode {
                cycle_id_dispatched: cycle_id,
                stimulus_event_id,
                plan_id,
                step_index,
                action: Action {
                    tool_name: tool_name.clone(),
                    args: args.clone(),
                },
                reason: reason.clone(),
                input_signal: input_signal.clone(),
                candidate_signal: candidate_signal.clone(),
                tool_call_id: tool_call_id.clone(),
            },
        );
        if let Some(tui) = &ctx.tui_bus {
            tui.push_plan(PlanSnapshot::from_plan(
                ctx.wm.active_plan.as_ref(),
                ctx.wm.cursor,
            ));
        }
        return Ok(());
    }

    let call_kind = if is_deep_recall {
        ExecutorCallKind::Internal
    } else {
        ExecutorCallKind::External { step_index }
    };

    let call_id = write_payload(
        ctx,
        cycle_id,
        Some(parent),
        Payload::ExecutorCall(ExecutorCall {
            tool: tool_name.clone(),
            args: args.clone(),
            kind: call_kind.clone(),
        }),
    )
    .await?;

    let result: ExecutorResult = if is_deep_recall {
        let started = std::time::Instant::now();
        match crate::deep_recall::run_deep_recall(
            ctx.embedder,
            ctx.hippo,
            ctx.config.naomi_id,
            &args,
        )
        .await
        {
            Ok(output) => ExecutorResult {
                tool: tool_name.clone(),
                output,
                error: None,
                latency_ms: started.elapsed().as_millis() as u64,
                job_id: None,
            },
            Err(err) => ExecutorResult {
                tool: tool_name.clone(),
                output: serde_json::Value::Null,
                error: Some(naomi_trace::ErrorInfo {
                    kind: "tool_failed".into(),
                    message: err.to_string(),
                }),
                latency_ms: started.elapsed().as_millis() as u64,
                job_id: None,
            },
        }
    } else {
        ctx.tools.dispatch(&tool_name, args.clone()).await
    };
    let outcome_text = render_outcome(&result);

    if let Some(tui) = &ctx.tui_bus {
        tui.push_executor(ExecutorEntry {
            tool: result.tool.clone(),
            args: args.clone(),
            output: result.output.clone(),
            error: result
                .error
                .as_ref()
                .map(|e| (e.kind.clone(), e.message.clone())),
            latency_ms: result.latency_ms,
        });
    }

    let result_event = Event::new(
        ctx.clock,
        cycle_id,
        Some(call_id),
        ctx.thread_id,
        Payload::ExecutorResult(result.clone()),
    );
    let result_event_id = result_event.event_id;
    fan_out_amygdala_consume(ctx, &result_event).await?;
    write_event(ctx, &result_event).await?;

    // Project the result into the live conversation ring so the next
    // planner emission sees a properly-keyed `tool` chat turn matching the
    // assistant's tool_call. Suppressed for purely-internal helpers
    // (deep_recall) — those don't surface to the model as tool turns.
    if !is_deep_recall {
        ctx.wm.push_tool_result(
            tool_call_id.clone(),
            result.tool.clone(),
            result.output.clone(),
            result.error.clone(),
        );
    }

    // Mark the cursor's step Done so plan_exhausted advances and any
    // remaining Ready steps are scheduled on the next cycle.
    ctx.wm.mark_cursor_done();

    // Take the Outcome readout, closing the CBT loop for this Episode.
    let outcome_signal = readout(ctx, cycle_id, result_event_id, ReadoutKind::Outcome).await?;
    let outcome = render_episode_outcome(&result);

    // Skip Episode write for purely-internal helpers (deep_recall) — they
    // belong to a planning step, not an external action commit. Sync
    // External tools always write an Episode.
    let suppress_episode = is_deep_recall || matches!(call_kind, ExecutorCallKind::Internal);
    if !suppress_episode {
        if let Err(e) = write_episode_for_step(
            ctx,
            cycle_id,
            result_event_id,
            stimulus_event_id,
            plan_id,
            step_index,
            Action {
                tool_name: tool_name.clone(),
                args: args.clone(),
            },
            reason.clone(),
            input_signal,
            candidate_signal,
            outcome_signal,
            outcome,
            &stim_text,
        )
        .await
        {
            tracing::warn!(error = %e, "Episode write failed; continuing");
        }
    } else {
        // Internal helpers don't write an Episode but should still
        // surface in WM for planner context (small footprint via
        // truncated outcome_text).
        let _ = outcome_text;
    }
    if let Some(tui) = &ctx.tui_bus {
        tui.push_plan(PlanSnapshot::from_plan(
            ctx.wm.active_plan.as_ref(),
            ctx.wm.cursor,
        ));
    }
    Ok(())
}

/// Render a sync executor result for WM. Compiled-Rust tools must
/// produce bounded output by their own contract — `read_doc_chunk`
/// paginates, `list_files` caps `max_entries`, `read_file` enforces
/// `MAX_MAX_BYTES`, etc. — so this is a straight serialize, no lossy
/// truncation at the sink. If a sync tool's output ever blows up the
/// planner prompt, fix the tool, not this function. (The python tool
/// returns its own bounded shape via `execute_managed`; results land
/// through the async observation path, not here.)
fn render_outcome(r: &ExecutorResult) -> String {
    match &r.error {
        Some(err) => format!("{} failed: {} - {}", r.tool, err.kind, err.message),
        None => format!("{} ok: {}", r.tool, r.output),
    }
}

#[cfg(test)]
mod strip_tests {
    use super::strip_tool_call_blocks;

    #[test]
    fn strips_single_tool_call_keeps_think() {
        let s = "<think>plan</think>\n\n<tool_call>\n{\"name\":\"x\"}\n</tool_call>";
        assert_eq!(strip_tool_call_blocks(s), "<think>plan</think>");
    }

    #[test]
    fn strips_multiple_tool_calls() {
        let s = "<tool_call>{}</tool_call>between<tool_call>{}</tool_call>";
        assert_eq!(strip_tool_call_blocks(s), "between");
    }

    #[test]
    fn leaves_unclosed_tool_call_intact() {
        let s = "before<tool_call>{\"name\":\"truncated\"";
        assert_eq!(strip_tool_call_blocks(s), s.trim());
    }

    #[test]
    fn idle_text_unchanged() {
        let s = "<think>nothing to do</think>";
        assert_eq!(strip_tool_call_blocks(s), s);
    }
}

