//! The serial wake cycle.
//!
//! One observation in, one external action out. Branches on
//! `(active_plan?, amygdala_interrupt?)` per `docs/wake/overview.md`. When
//! the planner is engaged, retries are capped by `Tunables::planner_retry_cap`.

use std::sync::Arc;

use naomi_inference::{
    AdapterId, AmygdalaTrunk, ChatCompletionRequest, ChatMessage, ChatRole, EmbedRequest,
    Embedder, Planner, ReadoutKind, SamplingConfig, SessionId,
};
use naomi_trace::{
    AmygdalaReadout, AmygdalaSignal, BoundaryKind, CycleEnd, CycleId, EpisodeBoundary, EpisodeId,
    Event, EventId, ExecutorCall, ExecutorCallKind, ExecutorResult, HippoRetrieval, HippoWrite,
    Interrupt, NeuromodSnapshot, Observation, Payload, PlanCommit, PlannerProposal,
    TerminalStatus, ThreadId, TraceWriter,
    event::Clock,
};

use crate::config::{Config, OrchestratorError};
use crate::executor::ToolRegistry;
use crate::hippocampus::{HippoEpisode, Hippocampus};
use crate::neuromod::NeuromodBus;
use crate::parser::{ParseError, parse};
use crate::render::render_for_amygdala;
use crate::tui::{AmygdalaEntry, ExecutorEntry, PlanSnapshot, TuiBus};
use crate::working_memory::WorkingMemory;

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
    pub thread_id: Option<ThreadId>,
    pub adapter_id: Option<AdapterId>,
    /// Optional sink for TUI debug-pane events. `None` outside `--tui`.
    /// All taps below short-circuit when this is `None`, so the non-TUI
    /// path costs one branch per tap point and nothing else.
    pub tui_bus: Option<Arc<TuiBus>>,
}

pub async fn run_cycle<P, E, A, H>(
    ctx: &mut CycleCtx<'_, P, E, A, H>,
    observation: Observation,
) -> Result<TerminalStatus, OrchestratorError>
where
    P: Planner + ?Sized,
    E: Embedder + ?Sized,
    A: AmygdalaTrunk + ?Sized,
    H: Hippocampus,
{
    let cycle_id = CycleId::new();

    // 1. Observation event + WM update
    let obs_event = Event::new(
        ctx.clock,
        cycle_id,
        None,
        ctx.thread_id,
        Payload::Observation(observation.clone()),
    );
    ctx.wm.apply_observation(&observation);
    write_event(ctx, &obs_event).await?;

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
    write_payload(ctx, cycle_id, None, Payload::NeuromodSnapshot(snap)).await?;

    // 3. Fan-out: hippocampus retrieval + amygdala consume
    fan_out_retrieval(ctx, cycle_id, obs_event.event_id, &observation).await?;
    fan_out_amygdala_consume(ctx, &obs_event).await?;

    // 4. Amygdala input readout
    let input_signal = readout(ctx, cycle_id, obs_event.event_id, ReadoutKind::Input).await?;
    ctx.bus.arousal = input_signal.arousal;

    // 4b. Episode boundary classification — telemetry only in v1; the
    //     boundary does not yet split or coalesce HippoWrite cadence.
    //     Emitted before plan execution so a `HardArousal` boundary on
    //     a scary observation lands in the trace next to the readout
    //     that produced it.
    emit_episode_boundary(ctx, cycle_id, obs_event.event_id, &input_signal).await?;

    let interrupt = input_signal.interrupt_strength > ctx.config.tunables.interrupt_threshold;

    // 5. Branch
    let plan_exhausted = ctx.wm.plan_exhausted();
    let engage_planner = plan_exhausted || interrupt;
    if engage_planner {
        let proposal_id =
            engage_planner_loop(ctx, cycle_id, obs_event.event_id, interrupt).await?;
        if let Some((step_idx, _)) = ctx.wm.next_step() {
            execute_step(ctx, cycle_id, proposal_id, step_idx as u32).await?;
        }
    } else if let Some((step_idx, _)) = ctx.wm.next_step() {
        execute_step(ctx, cycle_id, obs_event.event_id, step_idx as u32).await?;
    }

    // 6. Hippocampus episode write — one episode per cycle, summarizing
    //    observation + last outcome. Cheap: one embed call against text
    //    we already have. Replay priority biased by amygdala salience so
    //    sleep replay favors emotionally-significant cycles.
    if let Err(e) = write_hippo_episode(ctx, cycle_id, obs_event.event_id, &input_signal).await {
        // Best-effort: a hippo write failure shouldn't kill the cycle.
        // The trace already has the cycle's events; we just lose this
        // episode in the retrieval index.
        tracing::warn!(error = %e, "hippo write failed; continuing");
    }

    // 7. CycleEnd + durability
    let end = Event::new(
        ctx.clock,
        cycle_id,
        Some(obs_event.event_id),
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

/// Write the cycle's episode to the hippocampus and emit a `HippoWrite`
/// trace event. Summary text composes the observation + most-recent
/// outcome; replay_priority is biased by amygdala salience so sleep
/// replay favors emotionally-significant cycles.
async fn write_hippo_episode<P, E, A, H>(
    ctx: &mut CycleCtx<'_, P, E, A, H>,
    cycle_id: CycleId,
    parent: EventId,
    input_signal: &AmygdalaSignal,
) -> Result<(), OrchestratorError>
where
    P: ?Sized,
    E: Embedder + ?Sized,
    A: ?Sized,
    H: Hippocampus,
{
    let obs_text = ctx
        .wm
        .current_observation
        .as_ref()
        .and_then(|o| o.raw.get("text").and_then(|v| v.as_str()).map(String::from))
        .unwrap_or_default();
    let last_outcome = ctx
        .wm
        .recent_outcomes
        .back()
        .cloned()
        .unwrap_or_default();
    let summary = if last_outcome.is_empty() {
        format!("obs: {obs_text}")
    } else {
        format!("obs: {obs_text}\noutcome: {last_outcome}")
    };

    let embed = ctx
        .embedder
        .embed(EmbedRequest {
            naomi_id: ctx.config.naomi_id,
            texts: vec![summary.clone()],
        })
        .await?;
    let embedding = embed
        .vectors
        .into_iter()
        .next()
        .ok_or_else(|| OrchestratorError::Hippocampus("embedder returned no vectors".into()))?;

    let priority = (input_signal.valence.abs() + input_signal.novelty) / 2.0;
    let episode_id = EpisodeId::new();
    let episode = HippoEpisode::without_entities(
        episode_id,
        summary.clone(),
        embedding,
        Vec::new(),
        ctx.thread_id,
        priority,
    );
    ctx.hippo
        .write(episode)
        .await
        .map_err(|e| OrchestratorError::Hippocampus(e.to_string()))?;

    write_payload(
        ctx,
        cycle_id,
        Some(parent),
        Payload::HippoWrite(HippoWrite {
            episode_id,
            summary_text: summary,
            summary_embedding_ref: format!("inline-{episode_id}"),
            tags: Vec::new(),
            thread_id: ctx.thread_id,
            replay_priority: priority,
            bulk_ingested: false,
            entities: Vec::new(),
            relations: Vec::new(),
        }),
    )
    .await?;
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
    };
    if let Some(tui) = &ctx.tui_bus {
        let kind_str = match kind {
            ReadoutKind::Input => "input".to_string(),
            ReadoutKind::Candidate { idx } => format!("candidate({idx})"),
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
) -> Result<EventId, OrchestratorError>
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
        let resp = ctx.planner.propose(req).await?;

        // Parse the structured plan from raw text
        let parsed = parse(&resp.text, ctx.tools).map_err(plan_parse_to_orchestrator)?;

        // Emit PlannerProposal
        let proposal_id = write_payload(
            ctx,
            cycle_id,
            prior_proposal.or(Some(cycle_parent)),
            Payload::PlannerProposal(PlannerProposal {
                iteration_n: iteration,
                candidates: vec![parsed.plan.clone()],
                reasoning_text: parsed.thinking.clone(),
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
                candidates: vec![parsed.plan.clone()],
                reasoning_text: parsed.thinking,
            }),
        );
        fan_out_amygdala_consume(ctx, &proposal_event).await?;

        // Per-candidate readout (single candidate in v1)
        let signal = readout(ctx, cycle_id, proposal_id, ReadoutKind::Candidate { idx: 0 }).await?;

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
                plan: parsed.plan.clone(),
                source_proposal_id: proposal_id,
            }),
        )
        .await?;
        ctx.wm.apply_plan_commit(parsed.plan);
        if let Some(tui) = &ctx.tui_bus {
            tui.push_plan(PlanSnapshot::from_plan(
                ctx.wm.active_plan.as_ref(),
                ctx.wm.cursor,
            ));
        }
        return Ok(commit_id);
    }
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
    // Personality first — who Naomi is. This is the first self-editable
    // prompt; future `edit_prompt` tool targets this key by default.
    let personality = prompts.get_or("personality", "").trim();
    if !personality.is_empty() {
        system.push_str(personality);
        system.push_str("\n\n");
    }
    system.push_str(prompts.get_or("system_core", "You are Naomi.").trim_end());
    system.push_str("\n\n## tools\n");
    system.push_str(&tool_descriptions(ctx.tools, prompts));
    system.push_str("\n\n## neuromodulators\n");
    system.push_str(prompts.get_or("neuromod_guidance", "").trim_end());

    let mut user = String::new();
    user.push_str(&render_neuromod_section(&ctx.bus.snapshot()));
    user.push('\n');
    user.push_str(&ctx.wm.render_for_planner());
    if triggered_by_interrupt {
        user.push_str("\n## amygdala interrupt\nThe amygdala flagged the current trajectory.\n");
    }
    if iteration > 0 {
        user.push_str(&format!(
            "\n## retry context\nThis is retry iteration {iteration}. Prior proposal was interrupted.\n"
        ));
        if let Some(snap) = prior {
            user.push_str(&format!(
                "Arousal at prior interrupt: {:.2}\n",
                snap.arousal
            ));
        }
    }

    ChatCompletionRequest {
        naomi_id: ctx.config.naomi_id,
        adapter_id: ctx.adapter_id.clone(),
        system,
        messages: vec![ChatMessage {
            role: ChatRole::User,
            content: user,
        }],
        response_schema: None,
        sampling: SamplingConfig {
            temperature: (0.5 + ctx.bus.arousal * 0.5).min(1.0),
            ..SamplingConfig::default()
        },
    }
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
         tonic_reward: {:+.2}\n\
         mode: {mode}\n\
         context_pressure: {:.2}\n",
        snap.arousal, snap.tonic_reward, snap.context_pressure,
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
) -> Result<(), OrchestratorError>
where
    P: ?Sized,
    E: ?Sized,
    A: AmygdalaTrunk + ?Sized,
{
    let (tool_name, args) = {
        let plan = ctx
            .wm
            .active_plan
            .as_ref()
            .expect("execute_step called without active plan");
        let step = plan
            .steps
            .get(step_index as usize)
            .expect("execute_step called with out-of-range cursor");
        (step.action.tool_name.clone(), step.action.args.clone())
    };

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

    let call_id = write_payload(
        ctx,
        cycle_id,
        Some(parent),
        Payload::ExecutorCall(ExecutorCall {
            tool: tool_name.clone(),
            args: args.clone(),
            kind: ExecutorCallKind::External { step_index },
        }),
    )
    .await?;

    let result: ExecutorResult = ctx.tools.dispatch(&tool_name, args.clone()).await;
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
    fan_out_amygdala_consume(ctx, &result_event).await?;
    write_event(ctx, &result_event).await?;

    ctx.wm.apply_executor_result(outcome_text);
    if let Some(tui) = &ctx.tui_bus {
        tui.push_plan(PlanSnapshot::from_plan(
            ctx.wm.active_plan.as_ref(),
            ctx.wm.cursor,
        ));
    }
    Ok(())
}

fn render_outcome(r: &ExecutorResult) -> String {
    match &r.error {
        Some(err) => format!("{} failed: {} - {}", r.tool, err.kind, err.message),
        None => format!("{} ok: {}", r.tool, r.output),
    }
}

fn plan_parse_to_orchestrator(err: ParseError) -> OrchestratorError {
    OrchestratorError::Parse(err.to_string())
}
