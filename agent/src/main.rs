//! Naomi binary entrypoint.
//!
//! Wires the wake pump up against either in-process stubs or real HTTP
//! backends, picked per-trait at startup. Each backend is independently
//! selectable: you can run with a real planner against vLLM and a stub
//! amygdala, or any other mix, by which `--*-url` flags you pass.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use tokio::sync::Mutex;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use naomi_inference::http::{HttpAmygdalaTrunk, HttpEndpoint, OpenAiCompatEmbedder, OpenAiCompatPlanner};
use naomi_inference::{AmygdalaTrunk, Embedder, NaomiId, Planner};
use naomi_orchestrator::dev_stubs::{StubAmygdala, StubEmbedder, StubPlanner};
use naomi_orchestrator::{
    BusUserMessageTool, ClockSensor, Config, InMemoryHippocampus, LifecycleHandle, LifecycleSignal,
    NeuromodBus, Prompts, PumpCtx, Sensor, StartSleepTool, StdinChat, TakeNapTool, TappedPlanner,
    Tool, ToolRegistry, TuiBus, TuiSensor, Tunables, UserMessageTool, WaitTool, WorkingMemory,
    run_pump, run_tui, tui_layer,
};
use naomi_trace::{TraceWriter, event::Clock};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

const DEFAULT_EMBED_DIM: u32 = 1024;

#[derive(Parser, Debug)]
#[command(
    name = "naomi",
    about = "Naomi wake-loop binary. Each backend is stub by default; pass --*-url to use a real server.",
    version
)]
struct Cli {
    /// Where to write the trace, prompts, and checkpoints.
    #[arg(long, default_value = "./naomi-data")]
    data_dir: PathBuf,

    // ---- planner ---------------------------------------------------------
    /// Base URL of an OpenAI-compatible planner server (vLLM, llama.cpp, Fireworks).
    /// Leave unset to use the in-process stub.
    #[arg(long)]
    planner_url: Option<String>,
    /// Model id sent in the chat-completions `model` field when no
    /// per-naomi adapter is selected. Must match the name vLLM serves.
    #[arg(long, default_value = "Qwen/Qwen3-14B")]
    planner_model: String,
    /// Optional bearer token for the planner endpoint.
    #[arg(long)]
    planner_bearer: Option<String>,

    // ---- embedder --------------------------------------------------------
    /// Base URL of an OpenAI-compatible embeddings server (text-embeddings-inference).
    #[arg(long)]
    embedder_url: Option<String>,
    /// Model id sent in the embeddings request. Must match what TEI
    /// was launched with.
    #[arg(long, default_value = "BAAI/bge-m3")]
    embedder_model: String,
    /// Embedding dim. Must match the embedder you're pointing at; default
    /// matches bge-m3 / the stub embedder.
    #[arg(long, default_value_t = DEFAULT_EMBED_DIM)]
    embedder_dim: u32,

    // ---- amygdala --------------------------------------------------------
    /// Base URL of the naomi amygdala service (`services/amygdala/`).
    #[arg(long)]
    amygdala_url: Option<String>,

    // ---- ui --------------------------------------------------------------
    /// Run the split-pane terminal UI instead of plain stdin/stdout.
    /// Off by default; the existing stdin path is the safe fallback.
    #[arg(long)]
    tui: bool,

    /// Skip startup recovery: ignore prior trace + amygdala checkpoint
    /// and start with empty WM / fresh amygdala session. Off by default.
    #[arg(long)]
    no_recover: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // TUI mode allocates the bus up-front so the tracing layer can hook
    // into the same channels as the rest of the wiring. Allocate even in
    // non-TUI mode is fine but unused; we only allocate when needed.
    let tui_bus = if cli.tui { Some(TuiBus::new()) } else { None };

    let env_filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    if let Some(bus) = &tui_bus {
        // Route logs into the TUI's log pane only — writing to stderr
        // would corrupt the alternate screen.
        tracing_subscriber::registry()
            .with(env_filter)
            .with(tui_layer::<tracing_subscriber::Registry>(bus.clone()))
            .init();
    } else {
        tracing_subscriber::fmt().with_env_filter(env_filter).init();
    }

    // 1. Filesystem layout.
    std::fs::create_dir_all(&cli.data_dir)?;
    std::fs::create_dir_all(cli.data_dir.join("events"))?;
    std::fs::create_dir_all(cli.data_dir.join("checkpoints"))?;
    let prompts_dir = cli.data_dir.join("prompts");
    std::fs::create_dir_all(&prompts_dir)?;

    // 2. Config.
    let tunables = Tunables::default();
    let prompts = Prompts::load_or_default(&prompts_dir);
    let naomi_id = NaomiId::new();
    let config = Config {
        naomi_id,
        data_dir: cli.data_dir.clone(),
        planner_url: cli.planner_url.clone().unwrap_or_else(|| "stub".into()),
        embedder_url: cli.embedder_url.clone().unwrap_or_else(|| "stub".into()),
        amygdala_url: cli.amygdala_url.clone().unwrap_or_else(|| "stub".into()),
        planner_model: cli.planner_model.clone(),
        embedder_model: cli.embedder_model.clone(),
        tunables,
        prompts,
    };

    // 3. Trace + clock.
    let trace = TraceWriter::open(&config.data_dir, config.tunables.trace_queue_capacity).await?;
    let clock = Clock::new();

    // 4. Wake-side mutable state. Hippocampus dim must match the embedder.
    let mut bus = NeuromodBus::default();
    let mut wm = WorkingMemory::default();
    let mut hippo = InMemoryHippocampus::new(cli.embedder_dim);

    // ---- recovery (begin) -----------------------------------------------
    // Replay the on-disk trace into a fresh WM and remember the latest
    // amygdala checkpoint blob, so a restart resumes mid-conversation
    // rather than waking up amnesiac. Best-effort: any failure here
    // logs and falls back to a fresh start.
    let recovered_checkpoint_path: Option<PathBuf> = if cli.no_recover {
        None
    } else {
        match naomi_orchestrator::recovery::recover(&cli.data_dir.join("events")).await {
            Ok(rec) => {
                info!(
                    cycles = rec.cycles_recovered,
                    turns = rec.turns_recovered,
                    "recovered prior state from trace",
                );
                wm = rec.wm;
                bus = rec.neuromod;
                rec.last_checkpoint_path
            }
            Err(e) => {
                warn!(error = %e, "recovery failed; starting fresh");
                None
            }
        }
    };
    // ---- recovery (end) -------------------------------------------------

    // 5. Lifecycle handle, shared by lifecycle tools and the pump.
    let lifecycle = LifecycleHandle::new();

    // 6. Tool registry. Swap the user_message tool for the bus-aware
    //    variant when the TUI is on so Naomi's words land in the chat
    //    pane instead of stdout.
    let mut tools = ToolRegistry::new();
    let user_message_tool: Arc<dyn Tool> = match &tui_bus {
        Some(bus) => Arc::new(BusUserMessageTool::new(bus.clone())),
        None => Arc::new(UserMessageTool::new()),
    };
    tools.register(user_message_tool);
    tools.register(Arc::new(WaitTool));
    tools.register(Arc::new(TakeNapTool::new(lifecycle.clone())));
    tools.register(Arc::new(StartSleepTool::new(lifecycle.clone())));

    // 7. Sensors. TUI swaps stdin for the input-field channel.
    let last_sleep: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
    let chat_sensor: Box<dyn Sensor> = match &tui_bus {
        Some(bus) => {
            let rx = bus
                .take_user_in_rx()
                .await
                .expect("user_in_rx not yet taken");
            Box::new(TuiSensor::new(rx))
        }
        None => Box::new(StdinChat::new()),
    };
    let mut sensors: Vec<Box<dyn Sensor>> = vec![
        chat_sensor,
        Box::new(ClockSensor::new(
            Duration::from_millis(config.tunables.clock_interval_ms),
            last_sleep.clone(),
        )),
    ];

    // 8. Backends — each independently stub-or-real.
    let inner_planner: Box<dyn Planner> = match &cli.planner_url {
        None => {
            info!("planner: stub");
            Box::new(StubPlanner::new())
        }
        Some(url) => {
            info!(url = %url, model = %cli.planner_model, "planner: HTTP");
            let mut endpoint = HttpEndpoint::new(url.clone(), cli.planner_model.clone());
            if let Some(token) = &cli.planner_bearer {
                endpoint = endpoint.with_bearer(token.clone());
            }
            Box::new(OpenAiCompatPlanner::new(endpoint).context("build planner")?)
        }
    };

    // Tap the planner's responses into the TUI thinking pane when active.
    let planner: Box<dyn Planner> = match &tui_bus {
        Some(bus) => Box::new(TappedPlanner::new(inner_planner, bus.clone())),
        None => inner_planner,
    };

    let embedder: Box<dyn Embedder> = match &cli.embedder_url {
        None => {
            info!(dim = cli.embedder_dim, "embedder: stub");
            Box::new(StubEmbedder::new(cli.embedder_dim))
        }
        Some(url) => {
            info!(url = %url, model = %cli.embedder_model, "embedder: HTTP");
            let endpoint = HttpEndpoint::new(url.clone(), cli.embedder_model.clone());
            Box::new(OpenAiCompatEmbedder::new(endpoint).context("build embedder")?)
        }
    };

    let amygdala: Box<dyn AmygdalaTrunk> = match &cli.amygdala_url {
        None => {
            info!("amygdala: stub");
            Box::new(StubAmygdala::new())
        }
        Some(url) => {
            info!(url = %url, "amygdala: HTTP");
            let endpoint = HttpEndpoint::new(url.clone(), "rwkv7-trunk".to_string());
            Box::new(HttpAmygdalaTrunk::new(endpoint).context("build amygdala")?)
        }
    };

    let session = if let Some(blob_path) = recovered_checkpoint_path {
        match tokio::fs::read(&blob_path).await {
            Ok(blob) => match amygdala.restore_session(naomi_id, blob).await {
                Ok(sid) => {
                    info!(path = %blob_path.display(), "amygdala session restored");
                    sid
                }
                Err(e) => {
                    warn!(error = %e, "amygdala restore failed; opening fresh");
                    amygdala.open_session(naomi_id).await?
                }
            },
            Err(e) => {
                warn!(error = %e, "checkpoint blob read failed; opening fresh");
                amygdala.open_session(naomi_id).await?
            }
        }
    } else {
        amygdala.open_session(naomi_id).await?
    };

    info!(
        naomi_id = %naomi_id,
        data_dir = %config.data_dir.display(),
        tui = cli.tui,
        "naomi up — type to chat, Ctrl+C to exit"
    );

    // 9. Pump + Ctrl+C race.
    let mut pump_ctx = PumpCtx {
        config: &config,
        clock: &clock,
        trace: &trace,
        planner: &*planner,
        embedder: &*embedder,
        amygdala: &*amygdala,
        session,
        wm: &mut wm,
        bus: &mut bus,
        hippo: &mut hippo,
        tools: &tools,
        thread_id: None,
        adapter_id: None,
        sensors: &mut sensors,
        lifecycle: lifecycle.clone(),
        last_sleep: last_sleep.clone(),
        tui_bus: tui_bus.clone(),
    };

    if let Some(bus) = tui_bus.clone() {
        // TUI mode: run the pump and the TUI in parallel. Either Esc /
        // Ctrl+C inside the TUI or Ctrl+C from the OS sets the shutdown
        // signal; whichever exits first, we drain the pump.
        let tui_handle = lifecycle.clone();
        tokio::select! {
            res = run_pump(&mut pump_ctx) => {
                if let Err(e) = res {
                    warn!("pump exited with error: {e}");
                }
            }
            res = run_tui(bus, tui_handle) => {
                if let Err(e) = res {
                    warn!("tui exited with error: {e}");
                }
                if let Err(e) = run_pump(&mut pump_ctx).await {
                    warn!("pump drain exited with error: {e}");
                }
            }
            _ = tokio::signal::ctrl_c() => {
                lifecycle.request(LifecycleSignal::Shutdown);
                if let Err(e) = run_pump(&mut pump_ctx).await {
                    warn!("pump drain exited with error: {e}");
                }
            }
        }
    } else {
        tokio::select! {
            res = run_pump(&mut pump_ctx) => {
                if let Err(e) = res {
                    warn!("pump exited with error: {e}");
                }
            }
            _ = tokio::signal::ctrl_c() => {
                info!("Ctrl+C received — requesting shutdown");
                lifecycle.request(LifecycleSignal::Shutdown);
                if let Err(e) = run_pump(&mut pump_ctx).await {
                    warn!("pump drain exited with error: {e}");
                }
            }
        }
    }

    if let Err(e) = trace.shutdown().await {
        warn!("trace writer shutdown error: {e}");
    }

    info!("goodbye");
    Ok(())
}
