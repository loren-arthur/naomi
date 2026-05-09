//! End-to-end integration test for the memory subsystem.
//!
//! Drives the five 2026-05 revisions against real `Hippocampus`, real
//! `TraceWriter`, real `sleep::run`, and a real `pump::run_nap`. Stubs
//! only what's outside the memory boundary (the planner LM, the
//! amygdala trunk, the embedder).
//!
//! Coverage map:
//!   - #1 nap consolidation        → `consolidation_writes_event_and_updates_index`
//!   - #2 episode boundaries       → `episode_boundary_progression`
//!   - #3 judgment divergence      → `reflection_emits_judgment_divergence`
//!   - #4 graph-aware retrieval    → `graph_channel_surfaces_entity_anchored_episodes`
//!   - #5 training eligibility     → `eligibility_filters_shy_and_populates_sleep_cycle_end`

use std::path::PathBuf;
use std::sync::{Arc, Mutex as StdMutex};

use async_trait::async_trait;
use serde_json::json;
use tokio::sync::Mutex as TokioMutex;
use tokio::sync::Notify;

use naomi_inference::{
    AmygdalaTrunk, ChatCompletionRequest, ChatCompletionResponse, ChatRole, EmbedRequest,
    EmbedResponse, Embedder, InferenceError, NaomiId, Planner, ReadoutKind, ReadoutResponse,
    ReflectionJudge, RenderedEvent, SessionId, Usage,
};
use naomi_trace::AmygdalaSignal;
use naomi_orchestrator::dev_stubs::StubPlanner;
use naomi_orchestrator::executor::ToolRegistry;
use naomi_orchestrator::SpeechSink;
use naomi_orchestrator::hippocampus::FusedRetrievalConfig;
use naomi_orchestrator::sensor::Sensor;
use naomi_orchestrator::sleep::training::TrainingMode;
use naomi_orchestrator::sleep::{self, SleepCtx};
use naomi_orchestrator::{
    Config, CycleCtx, Hippocampus, HippoEpisode, InMemoryHippocampus, LifecycleHandle,
    NeuromodBus, Prompts, PumpCtx, Tunables, WorkingMemory, pump, run_cycle,
};
use naomi_trace::{
    AmygdalaReadout, AmygdalaReadoutKind, CycleId, EntityRef, Event, EventId, Payload, ThreadId,
    TraceWriter, event::Clock,
};

// ---------------------------------------------------------------------------
// Stubs scoped to the memory tests
// ---------------------------------------------------------------------------

/// Planner stub that knows two prompt shapes and returns canned JSON
/// for each: the nap consolidation prompt and anything else (which
/// gets a tiny prose response). Reflection is exercised via dedicated
/// `ReflectionJudge` impls below, not through this stub.
struct ConsolidationPlanner;

#[async_trait]
impl Planner for ConsolidationPlanner {
    async fn propose(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, InferenceError> {
        let user_text = req
            .messages
            .iter()
            .find(|m| matches!(m.role, ChatRole::User))
            .map(|m| m.content.clone())
            .unwrap_or_default();

        // Nap consolidation prompt is the only one that lists episodes
        // by `episode_id:` lines. Pick out the ids and return one
        // refined entry per episode that names a `loren` entity.
        if user_text.contains("episode_id:") {
            let mut ids = Vec::new();
            for line in user_text.lines() {
                if let Some(rest) = line.trim_start().strip_prefix("episode_id:") {
                    ids.push(rest.trim().to_string());
                }
            }
            let mut episodes = Vec::new();
            for id in ids {
                episodes.push(json!({
                    "episode_id": id,
                    "summary": "(refined) talked about Loren and the build",
                    "tags": ["build", "personal"],
                    "entities": [
                        {"id": "loren", "kind": "person", "surface": "Loren"},
                        {"id": "build", "kind": "concept", "surface": "build"}
                    ],
                    "relations": [
                        {"src": "loren", "dst": "build", "kind": "discusses"}
                    ]
                }));
            }
            let body = json!({"episodes": episodes});
            return Ok(ChatCompletionResponse {
                text: body.to_string(),
                structured: None,
                tool_calls: Vec::new(),
                usage: Usage::default(),
            });
        }

        // Nap summary prompt (the "summarize WM as one paragraph" call
        // that fires before consolidation). Plain prose.
        Ok(ChatCompletionResponse {
            text: "(stub) prior conversation pending; nothing lost.".to_string(),
            structured: None,
            tool_calls: Vec::new(),
            usage: Usage::default(),
        })
    }
}

/// Embedder that returns a deterministic vector from the text bytes.
/// Lets us write episodes and retrieve them without a real model.
struct HashEmbedder {
    dim: u32,
}

#[async_trait]
impl Embedder for HashEmbedder {
    async fn embed(&self, req: EmbedRequest) -> Result<EmbedResponse, InferenceError> {
        let mut vectors = Vec::with_capacity(req.texts.len());
        for text in req.texts {
            let mut v = vec![0.0_f32; self.dim as usize];
            for (i, byte) in text.bytes().enumerate() {
                v[i % self.dim as usize] += (byte as f32) / 255.0;
            }
            vectors.push(v);
        }
        Ok(EmbedResponse {
            vectors,
            dim: self.dim,
        })
    }
}

/// Quiet amygdala — every readout returns the zero signal. Used by the
/// nap-consolidation test where boundary details don't matter.
struct QuietAmygdala;

#[async_trait]
impl AmygdalaTrunk for QuietAmygdala {
    async fn open_session(&self, _naomi: NaomiId) -> Result<SessionId, InferenceError> {
        Ok(SessionId::new())
    }
    async fn restore_session(
        &self,
        _naomi: NaomiId,
        _blob: Vec<u8>,
    ) -> Result<SessionId, InferenceError> {
        Ok(SessionId::new())
    }
    async fn consume(
        &self,
        _naomi: NaomiId,
        _session: SessionId,
        _events: Vec<RenderedEvent>,
    ) -> Result<(), InferenceError> {
        Ok(())
    }
    async fn readout(
        &self,
        _naomi: NaomiId,
        _session: SessionId,
        _kind: ReadoutKind,
    ) -> Result<ReadoutResponse, InferenceError> {
        Ok(ReadoutResponse {
            signal: AmygdalaSignal {
                valence: 0.0,
                arousal: 0.0,
                novelty: 0.0,
                interrupt_strength: 0.0,
            },
            rnd_loss: 0.0,
            state_hash: "stub".into(),
        })
    }
    async fn checkpoint(
        &self,
        _naomi: NaomiId,
        _session: SessionId,
    ) -> Result<Vec<u8>, InferenceError> {
        Ok(Vec::new())
    }
    async fn close_session(
        &self,
        _naomi: NaomiId,
        _session: SessionId,
    ) -> Result<(), InferenceError> {
        Ok(())
    }
}

/// Mock amygdala that returns a sequence of pre-canned signals — each
/// `readout` call advances the cursor. Drives boundary classification
/// through a deterministic sequence of cycles.
struct ScriptedAmygdala {
    signals: StdMutex<std::collections::VecDeque<AmygdalaSignal>>,
}

impl ScriptedAmygdala {
    fn new(signals: Vec<AmygdalaSignal>) -> Self {
        Self {
            signals: StdMutex::new(signals.into()),
        }
    }
}

#[async_trait]
impl AmygdalaTrunk for ScriptedAmygdala {
    async fn open_session(&self, _naomi: NaomiId) -> Result<SessionId, InferenceError> {
        Ok(SessionId::new())
    }
    async fn restore_session(
        &self,
        _naomi: NaomiId,
        _blob: Vec<u8>,
    ) -> Result<SessionId, InferenceError> {
        Ok(SessionId::new())
    }
    async fn consume(
        &self,
        _naomi: NaomiId,
        _session: SessionId,
        _events: Vec<RenderedEvent>,
    ) -> Result<(), InferenceError> {
        Ok(())
    }
    async fn readout(
        &self,
        _naomi: NaomiId,
        _session: SessionId,
        kind: ReadoutKind,
    ) -> Result<ReadoutResponse, InferenceError> {
        // Only the Input readout advances the script — Candidate
        // readouts (which fire one per planner candidate) reuse the
        // current cycle's input signal so multi-candidate planning
        // doesn't burn through the script.
        let signal = match kind {
            ReadoutKind::Input => self
                .signals
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(AmygdalaSignal {
                    valence: 0.0,
                    arousal: 0.0,
                    novelty: 0.0,
                    interrupt_strength: 0.0,
                }),
            ReadoutKind::Candidate { .. } | ReadoutKind::Outcome => AmygdalaSignal {
                valence: 0.0,
                arousal: 0.0,
                novelty: 0.0,
                interrupt_strength: 0.0,
            },
        };
        Ok(ReadoutResponse {
            signal,
            rnd_loss: 0.0,
            state_hash: "stub".into(),
        })
    }
    async fn checkpoint(
        &self,
        _naomi: NaomiId,
        _session: SessionId,
    ) -> Result<Vec<u8>, InferenceError> {
        Ok(Vec::new())
    }
    async fn close_session(
        &self,
        _naomi: NaomiId,
        _session: SessionId,
    ) -> Result<(), InferenceError> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn temp_dir(label: &str) -> PathBuf {
    let mut d = std::env::temp_dir();
    d.push(format!("naomi-mem-e2e-{label}-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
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

fn make_config(dir: &std::path::Path, tunables: Tunables) -> Config {
    Config {
        naomi_id: NaomiId::new(),
        data_dir: dir.to_path_buf(),
        planner_url: String::new(),
        embedder_url: String::new(),
        amygdala_url: String::new(),
        planner_model: String::new(),
        embedder_model: String::new(),
        tunables,
        prompts: Prompts::new(),
        training_mode: TrainingMode::default(),
    }
}

/// Pre-seed the hippocampus with `n` thread-tagged episodes so the nap
/// consolidation has something to chew on.
async fn seed_episodes(
    hippo: &mut InMemoryHippocampus,
    thread: ThreadId,
    n: usize,
    dim: usize,
) -> Vec<naomi_trace::EpisodeId> {
    let mut ids = Vec::new();
    for i in 0..n {
        let id = naomi_trace::EpisodeId::new();
        ids.push(id);
        let mut embedding = vec![0.0_f32; dim];
        embedding[i % dim] = 1.0;
        let ep = HippoEpisode::without_entities(
            id,
            format!("seed episode {i}"),
            embedding,
            vec![],
            Some(thread),
            0.5,
        );
        hippo.write(ep).await.unwrap();
    }
    ids
}

// ---------------------------------------------------------------------------
// #1 — Nap consolidation
// ---------------------------------------------------------------------------

#[tokio::test]
async fn consolidation_writes_event_and_updates_index() {
    let dir = temp_dir("nap-consolidation");
    let trace = TraceWriter::open(&dir, 64).await.unwrap();
    let clock = Clock::new();
    let thread = ThreadId::new();
    let dim = 8u32;

    let mut hippo = InMemoryHippocampus::new(dim);
    let seeded = seed_episodes(&mut hippo, thread, 3, dim as usize).await;

    let config = make_config(&dir, Tunables::default());
    let planner = ConsolidationPlanner;
    let embedder = HashEmbedder { dim };
    let amygdala = QuietAmygdala;
    let corpus = Arc::new(TokioMutex::new(
        naomi_corpus::Corpus::open(dir.join("corpus")).unwrap(),
    ));
    let mut wm = WorkingMemory::default();
    let mut bus = NeuromodBus::default();
    let tools = ToolRegistry::new();
    let (jobs, _job_completions) = naomi_orchestrator::JobRegistry::new();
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
        corpus: &corpus,
        thread_id: Some(thread),
        adapter_id: None,
        sensors: &mut sensors,
        lifecycle: LifecycleHandle::new(),
        last_sleep: Arc::new(TokioMutex::new(None)),
        wake_notify: Arc::new(Notify::new()),
        tui_bus: None,
        speech_sink: SpeechSink::default(),
        supervisor: None,
    };

    pump::run_nap(&mut ctx).await.expect("nap completes");
    drop(ctx);
    trace.shutdown().await.unwrap();

    let events = read_jsonl(&dir);
    let consolidations: Vec<&serde_json::Value> = events
        .iter()
        .filter(|e| e.get("type").and_then(|v| v.as_str()) == Some("HippoConsolidation"))
        .collect();
    assert_eq!(
        consolidations.len(),
        seeded.len(),
        "expected one HippoConsolidation per seeded episode",
    );

    // Each consolidation should carry both entities and a relation.
    for ev in &consolidations {
        let data = ev.get("data").unwrap();
        let entities = data.get("entities").unwrap().as_array().unwrap();
        assert_eq!(entities.len(), 2, "two entities per refined episode");
        let relations = data.get("relations").unwrap().as_array().unwrap();
        assert_eq!(relations.len(), 1, "one relation per refined episode");
    }

    // The in-memory entity index should now know `loren` — confirm via
    // a graph-anchored retrieval.
    let post_hits = hippo
        .retrieve_fused(
            &vec![0.0_f32; dim as usize],
            &["loren".into()],
            FusedRetrievalConfig {
                vector_top_k: 3,
                graph_top_k: 5,
                final_top_k: 5,
                ppr_damping: 0.85,
                ppr_hops: 2,
                rrf_k: 60,
            },
        )
        .await
        .unwrap();
    let post_ids: std::collections::HashSet<_> =
        post_hits.iter().map(|h| h.episode_id).collect();
    for id in &seeded {
        assert!(
            post_ids.contains(id),
            "seeded episode {id} should be reachable via the `loren` entity after consolidation",
        );
    }
}

// ---------------------------------------------------------------------------
// #2 — Episode boundaries
// ---------------------------------------------------------------------------

#[tokio::test]
async fn episode_boundary_progression() {
    let dir = temp_dir("boundaries");
    let trace = TraceWriter::open(&dir, 64).await.unwrap();
    let clock = Clock::new();

    // Three cycles drive the three boundary kinds:
    //   cycle 1 — first signal; Warmup (no prior to compare against)
    //   cycle 2 — small delta; SoftCoalesce
    //   cycle 3 — big +Δvalence; HardValence
    let tunables = Tunables {
        boundary_warmup_cycles: 0,
        valence_boundary_delta: 0.4,
        arousal_boundary_high: 0.7,
        episode_coalesce_floor: 0.05,
        ..Default::default()
    };

    // Each cycle now takes two `Input` readouts: an anchor right before
    // consuming the bundle, and a per-obs after-readout. `input_signal`
    // (used by boundary detection) is the last after-readout, so the
    // boundary-relevant entries are at indices 1, 3, 5.
    let signals = vec![
        // cycle 1 — anchor, then after (same; nothing is happening yet)
        AmygdalaSignal {
            valence: 0.0,
            arousal: 0.1,
            novelty: 0.0,
            interrupt_strength: 0.0,
        },
        AmygdalaSignal {
            valence: 0.0,
            arousal: 0.1,
            novelty: 0.0,
            interrupt_strength: 0.0,
        },
        // cycle 2 — small Δ, SoftCoalesce
        AmygdalaSignal {
            valence: 0.0,
            arousal: 0.1,
            novelty: 0.0,
            interrupt_strength: 0.0,
        },
        AmygdalaSignal {
            valence: 0.02,
            arousal: 0.11,
            novelty: 0.0,
            interrupt_strength: 0.0,
        },
        // cycle 3 — big +Δvalence, HardValence
        AmygdalaSignal {
            valence: 0.02,
            arousal: 0.11,
            novelty: 0.0,
            interrupt_strength: 0.0,
        },
        AmygdalaSignal {
            valence: 0.6,
            arousal: 0.2,
            novelty: 0.0,
            interrupt_strength: 0.0,
        },
    ];
    let amygdala = ScriptedAmygdala::new(signals);

    let config = make_config(&dir, tunables);
    // Boundaries test runs the full wake cycle, which calls the planner.
    // Use the orchestrator's StubPlanner which emits hermes-format native
    // tool_calls the cycle dispatches via `parse_native_tool_calls`.
    let planner = StubPlanner::new();
    let embedder = HashEmbedder { dim: 8 };
    let corpus = Arc::new(TokioMutex::new(
        naomi_corpus::Corpus::open(dir.join("corpus")).unwrap(),
    ));
    let mut wm = WorkingMemory::default();
    let mut bus = NeuromodBus::default();
    let mut hippo = InMemoryHippocampus::new(8);
    // StubPlanner emits free text in `content`; the cycle's speech path
    // surfaces it without a tool call, so the registry stays empty here.
    let tools = ToolRegistry::new();
    let (jobs, _job_completions) = naomi_orchestrator::JobRegistry::new();

    use naomi_trace::{Observation, Sensitivity};

    for i in 0..3 {
        let mut cycle_ctx = CycleCtx {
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
            corpus: &corpus,
            thread_id: None,
            adapter_id: None,
            tui_bus: None,
            speech_sink: SpeechSink::default(),
        };
        let obs = Observation {
            channel: "chat".into(),
            raw: json!({"text": format!("turn {i}")}),
            structured: None,
            source: None,
            sensitivity: Sensitivity::Public,
        };
        run_cycle(&mut cycle_ctx, vec![obs]).await.expect("cycle runs");
    }
    trace.fsync().await.unwrap();
    trace.shutdown().await.unwrap();

    let events = read_jsonl(&dir);
    let boundaries: Vec<&serde_json::Value> = events
        .iter()
        .filter(|e| e.get("type").and_then(|v| v.as_str()) == Some("EpisodeBoundary"))
        .collect();
    assert_eq!(boundaries.len(), 3, "one EpisodeBoundary per cycle");

    let kinds: Vec<&str> = boundaries
        .iter()
        .map(|b| b.get("data").unwrap().get("kind").unwrap().as_str().unwrap())
        .collect();
    assert_eq!(kinds[0], "warmup", "first cycle has no prior signal");
    assert_eq!(kinds[1], "soft_coalesce", "small delta should coalesce");
    assert_eq!(
        kinds[2], "hard_valence",
        "Δvalence above threshold should fire HardValence"
    );
}

// ---------------------------------------------------------------------------
// #3 — JudgmentDivergence emission from reflection
// ---------------------------------------------------------------------------

/// Reflection judge that labels a specific AmygdalaReadout with a
/// hindsight valence. The wake-time signal is constructed by the test
/// so we know exactly what divergence to expect.
struct DivergenceJudge {
    readout_id: String,
    plan_commit_id: String,
    hindsight_valence: f32,
    hindsight_goal_progress: f32,
}

#[async_trait]
impl ReflectionJudge for DivergenceJudge {
    async fn judge(
        &self,
        _req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, InferenceError> {
        let body = json!({
            "summary": "test reflection",
            "outcome_labels": [
                {
                    "target_event_id": self.readout_id,
                    "label_kind": "valence",
                    "value": self.hindsight_valence,
                    "rationale": "hindsight"
                },
                {
                    "target_event_id": self.plan_commit_id,
                    "label_kind": "goal_progress",
                    "value": self.hindsight_goal_progress,
                    "rationale": "hindsight"
                }
            ],
            "preferences": []
        });
        Ok(ChatCompletionResponse {
            text: String::new(),
            structured: Some(body),
            tool_calls: Vec::new(),
            usage: Usage::default(),
        })
    }
}

/// Forge a minimal one-cycle trace on disk. Returns (readout_id,
/// plan_commit_id) so the judge can target them.
async fn forge_one_cycle_trace(
    dir: &std::path::Path,
    wake_valence: f32,
) -> (String, String) {
    let trace = TraceWriter::open(dir, 64).await.unwrap();
    let clock = Clock::new();
    let cycle = CycleId::new();

    let obs = Event::new(
        &clock,
        cycle,
        None,
        None,
        Payload::Observation(naomi_trace::Observation {
            channel: "chat".into(),
            raw: json!({"text": "hello"}),
            structured: None,
            source: None,
            sensitivity: naomi_trace::Sensitivity::Public,
        }),
    );
    let obs_id = obs.event_id;
    trace.write(obs).await.unwrap();

    let readout = Event::new(
        &clock,
        cycle,
        Some(obs_id),
        None,
        Payload::AmygdalaReadout(AmygdalaReadout {
            readout_kind: AmygdalaReadoutKind::Input,
            signal: AmygdalaSignal {
                valence: wake_valence,
                arousal: wake_valence.abs(),
                novelty: 0.0,
                interrupt_strength: 0.0,
            },
            rnd_loss: 0.0,
            state_hash: "stub".into(),
        }),
    );
    let readout_id = readout.event_id;
    trace.write(readout).await.unwrap();

    let proposal = Event::new(
        &clock,
        cycle,
        Some(obs_id),
        None,
        Payload::PlannerProposal(naomi_trace::PlannerProposal {
            iteration_n: 0,
            candidates: vec![],
            reasoning_text: "stub".into(),
        }),
    );
    let proposal_id = proposal.event_id;
    trace.write(proposal).await.unwrap();

    let commit = Event::new(
        &clock,
        cycle,
        Some(proposal_id),
        None,
        Payload::PlanCommit(naomi_trace::PlanCommit {
            plan: naomi_trace::Plan {
                plan_id: naomi_trace::PlanId::new(),
                steps: vec![],
                parent: None,
            },
            source_proposal_id: proposal_id,
        }),
    );
    let commit_id = commit.event_id;
    trace.write(commit).await.unwrap();

    let hw = Event::new(
        &clock,
        cycle,
        Some(obs_id),
        None,
        Payload::HippoWrite(naomi_trace::HippoWrite {
            episode_id: naomi_trace::EpisodeId::new(),
            summary_text: "ep".into(),
            summary_embedding_ref: "stub".into(),
            tags: vec![],
            thread_id: None,
            replay_priority: 0.9,
            bulk_ingested: false,
            entities: vec![],
            relations: vec![],
        }),
    );
    trace.write(hw).await.unwrap();

    let end = Event::new(
        &clock,
        cycle,
        Some(obs_id),
        None,
        Payload::CycleEnd(naomi_trace::CycleEnd {
            terminal_status: naomi_trace::TerminalStatus::Ok,
        }),
    );
    trace.write(end).await.unwrap();

    trace.fsync().await.unwrap();
    trace.shutdown().await.unwrap();

    (readout_id.to_string(), commit_id.to_string())
}

#[tokio::test]
async fn reflection_emits_judgment_divergence() {
    let dir = temp_dir("divergence");
    let wake_valence = 0.1_f32;
    let hindsight_valence = 0.7_f32;
    let (readout_id, commit_id) = forge_one_cycle_trace(&dir, wake_valence).await;

    let trace = TraceWriter::open(&dir, 64).await.unwrap();
    let clock = Clock::new();
    let mut hippo = InMemoryHippocampus::new(8);
    #[allow(deprecated)]
    let tunables = Tunables {
        replay_priority_floor: 0.0,
        reflection_batch_cap: 1,
        rpe_train_floor: 0.3,
        valence_train_floor: 0.3,
        // This test builds a tiny 1-2 cycle trace and asserts on
        // labeling output. The default `hindsight_horizon=5` would
        // gate every cycle out via the eligibility filter (sweep
        // mode requires `horizon` future cycles). Set to 0 here
        // since we're testing label emission, not hindsight depth.
        hindsight_horizon: 0,
        ..Default::default()
    };
    let judge = DivergenceJudge {
        readout_id: readout_id.clone(),
        plan_commit_id: commit_id,
        hindsight_valence,
        hindsight_goal_progress: 0.8,
    };

    let mut ctx = SleepCtx {
        naomi_id: NaomiId::new(),
        data_dir: &dir,
        clock: &clock,
        trace: &trace,
        judge: &judge,
        hippo: &mut hippo,
        tunables: &tunables,
        training_mode: TrainingMode::Marker,
        supervisor: None,
        thread_id: None,
        cycle_id: CycleId::new(),
        personality: "",
    };

    let stats = sleep::run(&mut ctx).await.expect("sleep runs");
    trace.fsync().await.unwrap();
    trace.shutdown().await.unwrap();

    assert_eq!(
        stats.judgment_divergences, 1,
        "exactly one divergence: {stats:?}"
    );
    let expected = (hindsight_valence - wake_valence).abs();
    let mean = stats.mean_abs_judgment_divergence.unwrap();
    assert!((mean - expected).abs() < 1e-5, "mean {mean} != {expected}");

    let events = read_jsonl(&dir);
    let div = events
        .iter()
        .find(|e| e.get("type").and_then(|v| v.as_str()) == Some("JudgmentDivergence"))
        .expect("JudgmentDivergence on disk");
    let data = div.get("data").unwrap();
    let wake = data.get("wake_value").unwrap().as_f64().unwrap() as f32;
    let hindsight = data.get("hindsight_value").unwrap().as_f64().unwrap() as f32;
    let divergence = data.get("divergence").unwrap().as_f64().unwrap() as f32;
    assert!((wake - wake_valence).abs() < 1e-5);
    assert!((hindsight - hindsight_valence).abs() < 1e-5);
    assert!((divergence - (hindsight_valence - wake_valence)).abs() < 1e-5);
}

// ---------------------------------------------------------------------------
// #4 — Graph-aware retrieval (in isolation; #1 also exercises it)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn graph_channel_surfaces_entity_anchored_episodes() {
    let mut hippo = InMemoryHippocampus::new(2);

    let far_with_entity = naomi_trace::EpisodeId::new();
    let close_without = naomi_trace::EpisodeId::new();

    let mut ep1 = HippoEpisode::without_entities(
        far_with_entity,
        "talking about loren".into(),
        vec![0.0, 1.0],
        vec![],
        None,
        1.0,
    );
    ep1.entities = vec![EntityRef {
        id: "loren".into(),
        kind: "person".into(),
        surface: "Loren".into(),
    }];
    hippo.write(ep1).await.unwrap();

    let ep2 = HippoEpisode::without_entities(
        close_without,
        "vector-similar but unrelated".into(),
        vec![1.0, 0.0],
        vec![],
        None,
        1.0,
    );
    hippo.write(ep2).await.unwrap();

    let cfg = FusedRetrievalConfig {
        vector_top_k: 5,
        graph_top_k: 5,
        final_top_k: 5,
        ppr_damping: 0.85,
        ppr_hops: 2,
        rrf_k: 60,
    };

    let vec_only = hippo.retrieve_fused(&[1.0, 0.0], &[], cfg).await.unwrap();
    assert_eq!(vec_only.first().unwrap().episode_id, close_without);

    let fused = hippo
        .retrieve_fused(&[1.0, 0.0], &["loren".into()], cfg)
        .await
        .unwrap();
    let ids: std::collections::HashSet<_> = fused.iter().map(|h| h.episode_id).collect();
    assert!(
        ids.contains(&far_with_entity),
        "graph channel should surface entity-tagged episode"
    );
    assert!(
        ids.contains(&close_without),
        "vector channel should still surface vector-close episode"
    );
}

// ---------------------------------------------------------------------------
// #5 — Eligibility filter end-to-end (reflection emits → SHY consumes)
// ---------------------------------------------------------------------------

struct EligibilityJudge {
    eligible_target: String,
    ineligible_target: String,
}

#[async_trait]
impl ReflectionJudge for EligibilityJudge {
    async fn judge(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, InferenceError> {
        // Only emit a label whose target event is actually in the
        // batch the judge was asked about. The reflector now runs as a
        // sweep — each eligible cycle becomes the primary of its own
        // batch — so emitting bilateral labels every call duplicates
        // judgments. Real judges only label what's in front of them;
        // this stub does the same by scanning the rendered prompt.
        let prompt_text = req
            .messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let mut labels = Vec::new();
        if prompt_text.contains(&self.eligible_target) {
            labels.push(json!({
                "target_event_id": self.eligible_target,
                "label_kind": "goal_progress",
                "value": 0.9,
                "rationale": "clears RPE floor and salience"
            }));
        }
        if prompt_text.contains(&self.ineligible_target) {
            labels.push(json!({
                "target_event_id": self.ineligible_target,
                "label_kind": "goal_progress",
                "value": 0.9,
                "rationale": "clears RPE but cycle has no salience"
            }));
        }
        let body = json!({
            "summary": "eligibility test",
            "outcome_labels": labels,
            "preferences": []
        });
        Ok(ChatCompletionResponse {
            text: String::new(),
            structured: Some(body),
            tool_calls: Vec::new(),
            usage: Usage::default(),
        })
    }
}

/// Forge a trace with two cycles. The first has high amygdala valence
/// so it clears the AND rule's salience half; the second has zero
/// valence so it does not. Returns the two `ExecutorResult` event ids
/// (the canonical `goal_progress` target) and the two `HippoWrite`
/// episode ids.
async fn forge_two_cycle_trace_for_eligibility(
    dir: &std::path::Path,
) -> (
    String,
    String,
    naomi_trace::EpisodeId,
    naomi_trace::EpisodeId,
) {
    let trace = TraceWriter::open(dir, 64).await.unwrap();
    let clock = Clock::new();

    async fn one_cycle(
        trace: &TraceWriter,
        clock: &Clock,
        salience: f32,
        replay_priority: f32,
    ) -> (EventId, naomi_trace::EpisodeId) {
        let cycle = CycleId::new();
        let obs = Event::new(
            clock,
            cycle,
            None,
            None,
            Payload::Observation(naomi_trace::Observation {
                channel: "chat".into(),
                raw: json!({"text": "x"}),
                structured: None,
                source: None,
                sensitivity: naomi_trace::Sensitivity::Public,
            }),
        );
        let obs_id = obs.event_id;
        trace.write(obs).await.unwrap();

        let readout = Event::new(
            clock,
            cycle,
            Some(obs_id),
            None,
            Payload::AmygdalaReadout(AmygdalaReadout {
                readout_kind: AmygdalaReadoutKind::Input,
                signal: AmygdalaSignal {
                    valence: salience,
                    arousal: salience.abs(),
                    novelty: 0.0,
                    interrupt_strength: 0.0,
                },
                rnd_loss: 0.0,
                state_hash: "stub".into(),
            }),
        );
        trace.write(readout).await.unwrap();

        let proposal = Event::new(
            clock,
            cycle,
            Some(obs_id),
            None,
            Payload::PlannerProposal(naomi_trace::PlannerProposal {
                iteration_n: 0,
                candidates: vec![],
                reasoning_text: "stub".into(),
            }),
        );
        let proposal_id = proposal.event_id;
        trace.write(proposal).await.unwrap();

        let commit = Event::new(
            clock,
            cycle,
            Some(proposal_id),
            None,
            Payload::PlanCommit(naomi_trace::PlanCommit {
                plan: naomi_trace::Plan {
                    plan_id: naomi_trace::PlanId::new(),
                    steps: vec![],
                    parent: None,
                },
                source_proposal_id: proposal_id,
            }),
        );
        let commit_id = commit.event_id;
        trace.write(commit).await.unwrap();

        // GoalProgress labels target ExecutorResult events (see
        // reflection::label_target_matches). Forge a noop call+result
        // pair so the eligibility judge has something valid to label.
        let call = Event::new(
            clock,
            cycle,
            Some(commit_id),
            None,
            Payload::ExecutorCall(naomi_trace::ExecutorCall {
                tool: "noop".into(),
                args: json!({}),
                kind: naomi_trace::ExecutorCallKind::Internal,
            }),
        );
        let call_id = call.event_id;
        trace.write(call).await.unwrap();

        let result = Event::new(
            clock,
            cycle,
            Some(call_id),
            None,
            Payload::ExecutorResult(naomi_trace::ExecutorResult {
                tool: "noop".into(),
                output: json!({}),
                error: None,
                latency_ms: 1,
                job_id: None,
            }),
        );
        let result_id = result.event_id;
        trace.write(result).await.unwrap();

        let episode_id = naomi_trace::EpisodeId::new();
        let hw = Event::new(
            clock,
            cycle,
            Some(obs_id),
            None,
            Payload::HippoWrite(naomi_trace::HippoWrite {
                episode_id,
                summary_text: "ep".into(),
                summary_embedding_ref: "stub".into(),
                tags: vec![],
                thread_id: None,
                replay_priority,
                bulk_ingested: false,
                entities: vec![],
                relations: vec![],
            }),
        );
        trace.write(hw).await.unwrap();

        let end = Event::new(
            clock,
            cycle,
            Some(obs_id),
            None,
            Payload::CycleEnd(naomi_trace::CycleEnd {
                terminal_status: naomi_trace::TerminalStatus::Ok,
            }),
        );
        trace.write(end).await.unwrap();

        (result_id, episode_id)
    }

    // Give the eligible cycle a higher replay_priority so the sampler
    // makes it the batch primary; the ineligible cycle becomes
    // context. With batch_size_context=1, both are visible so the
    // judge's per-result labels both find their target events.
    let (eligible_result, eligible_episode) = one_cycle(&trace, &clock, 0.8, 0.9).await;
    let (ineligible_result, ineligible_episode) = one_cycle(&trace, &clock, 0.0, 0.3).await;

    trace.fsync().await.unwrap();
    trace.shutdown().await.unwrap();

    (
        eligible_result.to_string(),
        ineligible_result.to_string(),
        eligible_episode,
        ineligible_episode,
    )
}

#[tokio::test]
async fn eligibility_filters_shy_and_populates_sleep_cycle_end() {
    let dir = temp_dir("eligibility");
    let (eligible_target, ineligible_target, eligible_episode, ineligible_episode) =
        forge_two_cycle_trace_for_eligibility(&dir).await;

    let mut hippo = InMemoryHippocampus::new(8);
    for &id in &[eligible_episode, ineligible_episode] {
        hippo
            .write(HippoEpisode::without_entities(
                id,
                "ep".into(),
                vec![0.5; 8],
                vec![],
                None,
                1.0,
            ))
            .await
            .unwrap();
    }

    let trace = TraceWriter::open(&dir, 64).await.unwrap();
    let clock = Clock::new();
    #[allow(deprecated)]
    let tunables = Tunables {
        replay_priority_floor: 0.0,
        reflection_batch_cap: 1,
        // Single primary, no context. The cycle-aware judge stub
        // emits only the label whose target appears in the prompt;
        // with no context, each batch's prompt mentions only its own
        // primary's events, so each cycle gets exactly one label
        // across the sweep.
        batch_size_primary: 1,
        batch_size_context: 0,
        // Tiny 2-cycle trace; default horizon=5 would gate everything
        // out of the eligibility filter. We're testing eligibility +
        // SHY behavior, not hindsight depth.
        hindsight_horizon: 0,
        rpe_train_floor: 0.3,
        valence_train_floor: 0.3,
        shy_hippo_decay: 0.5,
        shy_reinforce_bump: 0.4,
        shy_reinforce_threshold: 0.5,
        ..Default::default()
    };
    let judge = EligibilityJudge {
        eligible_target,
        ineligible_target,
    };

    let mut ctx = SleepCtx {
        naomi_id: NaomiId::new(),
        data_dir: &dir,
        clock: &clock,
        trace: &trace,
        judge: &judge,
        hippo: &mut hippo,
        tunables: &tunables,
        training_mode: TrainingMode::Marker,
        supervisor: None,
        thread_id: None,
        cycle_id: CycleId::new(),
        personality: "",
    };

    let stats = sleep::run(&mut ctx).await.expect("sleep runs");
    trace.fsync().await.unwrap();
    trace.shutdown().await.unwrap();

    assert_eq!(stats.outcome_labels, 2, "both cycles labeled: {stats:?}");
    assert_eq!(
        stats.training_eligibility_ratio,
        Some(0.5),
        "exactly one of two labels should clear the AND rule",
    );
    assert_eq!(
        stats.episodes_reinforced, 1,
        "SHY should reinforce exactly the eligible episode",
    );

    let events = read_jsonl(&dir);
    let labels: Vec<&serde_json::Value> = events
        .iter()
        .filter(|e| e.get("type").and_then(|v| v.as_str()) == Some("OutcomeLabel"))
        .collect();
    assert_eq!(labels.len(), 2);
    let mut eligible_count = 0;
    let mut ineligible_count = 0;
    for label in &labels {
        let eligible = label
            .get("data")
            .unwrap()
            .get("training_eligible")
            .and_then(|v| v.as_bool())
            .expect("training_eligible field present");
        if eligible {
            eligible_count += 1;
        } else {
            ineligible_count += 1;
        }
    }
    assert_eq!(eligible_count, 1, "exactly one label is eligible");
    assert_eq!(ineligible_count, 1, "exactly one label is not eligible");
}
