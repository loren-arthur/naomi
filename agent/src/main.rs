//! `naomi` — the wake binary.
//!
//! Single CLI: `naomi [--data-dir DIR]`. Everything else is read from
//! `<data_dir>/naomi.toml`. Missing config = stubs everywhere; first
//! run drops a starter `naomi.toml` next to the trace so you have a
//! template to edit.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use tokio::sync::Mutex;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

use naomi_inference::http::{
    HttpAmygdalaTrunk, HttpEndpoint, OpenAiCompatEmbedder, OpenAiCompatPlanner,
};
use naomi_inference::{AmygdalaTrunk, Embedder, NaomiId, Planner};
use naomi_orchestrator::cfg::NaomiCfg;
use naomi_orchestrator::dev_stubs::{StubAmygdala, StubEmbedder, StubPlanner};
use naomi_orchestrator::{
    BusUserMessageTool, ClockSensor, Config, InMemoryHippocampus, LifecycleHandle, LifecycleSignal,
    NeuromodBus, Prompts, PumpCtx, ReadDocChunkTool, Sensor, StartSleepTool, StdinChat,
    TakeNapTool, TappedPlanner, Tool, ToolRegistry, TuiBus, TuiSensor, Tunables, UserMessageTool,
    WaitTool, WorkingMemory, run_pump, run_tui, tui_layer,
};
use naomi_trace::{TraceWriter, event::Clock};

const DEFAULT_EMBED_DIM: u32 = 1024;
const DEFAULT_PLANNER_MODEL: &str = "Qwen/Qwen3-14B";
const DEFAULT_EMBEDDER_MODEL: &str = "BAAI/bge-m3";

#[derive(Parser, Debug)]
#[command(
    name = "naomi",
    about = "Naomi wake binary. All knobs live in <data-dir>/naomi.toml.",
    version
)]
struct Cli {
    /// Where the trace, prompts, checkpoints, and `naomi.toml` live.
    #[arg(long, default_value = "./naomi-data")]
    data_dir: PathBuf,

    /// Skip startup recovery: ignore prior trace + amygdala checkpoint
    /// and start with empty WM / fresh amygdala session.
    #[arg(long)]
    no_recover: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // 1. Filesystem layout + config bootstrap.
    std::fs::create_dir_all(&cli.data_dir)?;
    std::fs::create_dir_all(cli.data_dir.join("events"))?;
    std::fs::create_dir_all(cli.data_dir.join("checkpoints"))?;
    let prompts_dir = cli.data_dir.join("prompts");
    std::fs::create_dir_all(&prompts_dir)?;
    NaomiCfg::write_starter_if_missing(&cli.data_dir).context("write starter naomi.toml")?;
    let cfg = NaomiCfg::load(&cli.data_dir).context("load naomi.toml")?;

    // 2. Logging. TUI mode allocates the bus up-front so the tracing
    //    layer can route into the same channels.
    let tui_bus = if cfg.ui.tui { Some(TuiBus::new()) } else { None };
    let env_filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    if let Some(bus) = &tui_bus {
        tracing_subscriber::registry()
            .with(env_filter)
            .with(tui_layer::<tracing_subscriber::Registry>(bus.clone()))
            .init();
    } else {
        tracing_subscriber::fmt().with_env_filter(env_filter).init();
    }

    // 3. Optional supervisor — naomi owns the planner / amygdala
    //    children so it can stop the planner before sleep-time
    //    training claims the GPU.
    let mut supervisor = cfg.build_supervisor();
    if let Some(sup) = supervisor.as_mut() {
        sup.start_all().await.context("supervisor: start managed children")?;
    }

    // 4. Runtime config. URLs/model names come from naomi.toml; the
    //    `String::new()` slots are overwritten by `build_*` below when
    //    enabled, and ignored by stubs otherwise.
    let tunables = Tunables::default();
    let prompts = Prompts::load_or_default(&prompts_dir);
    let naomi_id = NaomiId::new();
    let planner_url = cfg.planner_url();
    let amygdala_url = cfg.amygdala_url();
    let embedder_url = cfg.embedder.url.clone();
    let planner_model = cfg
        .planner
        .model
        .clone()
        .unwrap_or_else(|| DEFAULT_PLANNER_MODEL.to_string());
    let embedder_model = cfg
        .embedder
        .model
        .clone()
        .unwrap_or_else(|| DEFAULT_EMBEDDER_MODEL.to_string());
    let embedder_dim = cfg.embedder.dim.unwrap_or(DEFAULT_EMBED_DIM);
    let config = Config {
        naomi_id,
        data_dir: cli.data_dir.clone(),
        planner_url: planner_url.clone().unwrap_or_else(|| "stub".into()),
        embedder_url: embedder_url.clone().unwrap_or_else(|| "stub".into()),
        amygdala_url: amygdala_url.clone().unwrap_or_else(|| "stub".into()),
        planner_model: planner_model.clone(),
        embedder_model: embedder_model.clone(),
        tunables,
        prompts,
        training_mode: cfg.training_mode(),
    };

    // 5. Trace + clock + wake-side mutable state.
    let trace = TraceWriter::open(&config.data_dir, config.tunables.trace_queue_capacity).await?;
    let clock = Clock::new();
    let mut bus = NeuromodBus::default();
    let mut wm = WorkingMemory::default();
    let mut hippo = InMemoryHippocampus::new(embedder_dim);

    // 6. Recovery — replay trace into a fresh WM + remember last
    //    amygdala checkpoint blob so we resume mid-conversation.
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

    // 7. Lifecycle handle + tool registry.
    let lifecycle = LifecycleHandle::new();
    let mut tools = ToolRegistry::new();
    let user_message_tool: Arc<dyn Tool> = match &tui_bus {
        Some(bus) => Arc::new(BusUserMessageTool::new(bus.clone())),
        None => Arc::new(UserMessageTool::new()),
    };
    tools.register(user_message_tool);
    tools.register(Arc::new(WaitTool));
    tools.register(Arc::new(TakeNapTool::new(lifecycle.clone())));
    tools.register(Arc::new(StartSleepTool::new(lifecycle.clone())));
    tools.register(Arc::new(ReadDocChunkTool));

    // 8. Sensors. TUI swaps stdin for the input-field channel.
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

    // 9. Backends — stubs unless naomi.toml enables a real server.
    let inner_planner: Box<dyn Planner> = match (cfg.planner.enabled, &planner_url) {
        (false, _) | (_, None) => {
            info!("planner: stub");
            Box::new(StubPlanner::new())
        }
        (true, Some(url)) => {
            info!(url = %url, model = %planner_model, "planner: HTTP");
            let mut endpoint = HttpEndpoint::new(url.clone(), planner_model.clone());
            if let Some(token) = &cfg.planner.bearer_token {
                endpoint = endpoint.with_bearer(token.clone());
            }
            Box::new(OpenAiCompatPlanner::new(endpoint).context("build planner")?)
        }
    };
    let planner: Box<dyn Planner> = match &tui_bus {
        Some(bus) => Box::new(TappedPlanner::new(inner_planner, bus.clone())),
        None => inner_planner,
    };

    let embedder: Box<dyn Embedder> = match (cfg.embedder.enabled, &embedder_url) {
        (false, _) | (_, None) => {
            info!(dim = embedder_dim, "embedder: stub");
            Box::new(StubEmbedder::new(embedder_dim))
        }
        (true, Some(url)) => {
            info!(url = %url, model = %embedder_model, "embedder: HTTP");
            let endpoint = HttpEndpoint::new(url.clone(), embedder_model.clone());
            Box::new(OpenAiCompatEmbedder::new(endpoint).context("build embedder")?)
        }
    };

    let amygdala: Box<dyn AmygdalaTrunk> = match (cfg.amygdala.enabled, &amygdala_url) {
        (false, _) | (_, None) => {
            info!("amygdala: stub");
            Box::new(StubAmygdala::new())
        }
        (true, Some(url)) => {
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
        tui = cfg.ui.tui,
        managed_planner = cfg.planner.manage,
        managed_amygdala = cfg.amygdala.manage,
        "naomi up — type to chat, Ctrl+C to exit"
    );

    // 10. Pump + Ctrl+C race.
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
        supervisor: supervisor.as_mut(),
    };

    if let Some(bus) = tui_bus.clone() {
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

    // Drop the supervisor borrow before tearing down children. The
    // pump_ctx held a `&mut` to it during the run; ending the scope
    // above releases it.
    drop(pump_ctx);

    if let Some(sup) = supervisor.as_mut() {
        sup.stop_all().await;
    }

    if let Err(e) = trace.shutdown().await {
        warn!("trace writer shutdown error: {e}");
    }

    info!("goodbye");
    Ok(())
}
