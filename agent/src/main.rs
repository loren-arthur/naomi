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
    Config, DeepRecallTool, DeleteFileTool, EditFileTool, InMemoryHippocampus, JobRegistry,
    LifecycleHandle, LifecycleSignal, LinkTool, ListFilesTool, MemoryIndexer, NeuromodBus,
    ProcessStatusSensor, Prompts, PumpCtx, ReadDocChunkTool, ReadFileTool, Sensor, SpeechSink,
    StartSleepTool, StdinChat, TakeNapTool, TappedPlanner, ToolRegistry, ToolResultSensor,
    TuiBus, TuiSensor, Tunables, UnlinkTool, WebFetchTool, WebSearchTool, WorkerHandle,
    WorkingMemory, WriteFileTool, run_pump, run_tui, run_worker, tui_layer,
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

    /// Process role. `core` (default) runs the orchestrator; `worker`
    /// runs the world-tool host that core spawns. The worker is meant
    /// to be spawned by core, not invoked directly.
    #[arg(long, value_enum, default_value_t = Mode::Core)]
    mode: Mode,

    /// Worker-only: path to the UDS the worker should bind. Set by core
    /// when it spawns the worker; ignored in core mode.
    #[arg(long)]
    worker_socket: Option<PathBuf>,

    /// Skip startup recovery: ignore prior trace + amygdala checkpoint
    /// and start with empty WM / fresh amygdala session.
    #[arg(long)]
    no_recover: bool,

    /// Force plain stdin/stdout chat, overriding `[ui] tui` from
    /// naomi.toml. Useful for tests, scripted runs, and piping.
    #[arg(long)]
    headless: bool,

    /// Run as a daemon: expose an IPC server on a Unix domain socket,
    /// take chat input via `POST /input` instead of stdin, and stream
    /// trace events via `GET /events` (SSE). Implies `--headless`.
    /// Default socket: <data-dir>/naomid.sock.
    #[arg(long)]
    ipc: bool,

    /// Override the IPC socket path. Only meaningful with `--ipc`.
    #[arg(long)]
    ipc_socket: Option<PathBuf>,
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Core,
    Worker,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.mode == Mode::Worker {
        return run_worker_mode(cli).await;
    }

    // 1. Filesystem layout + config bootstrap.
    //
    // The parent provisions only orchestrator-owned dirs (events,
    // checkpoints, prompts) — these stay loren-owned and physically
    // out of reach of skill subprocesses. Worker-writable dirs
    // (skills, scratch, run, python_jobs, pip_logs, venv) are
    // operator-provisioned; the worker is the only thing that writes
    // *inside* data_dir, preserving the sandbox boundary.
    std::fs::create_dir_all(&cli.data_dir)?;
    std::fs::create_dir_all(cli.data_dir.join("events"))?;
    std::fs::create_dir_all(cli.data_dir.join("checkpoints"))?;
    let prompts_dir = cli.data_dir.join("prompts");
    std::fs::create_dir_all(&prompts_dir)?;
    // Materialize compiled-in prompt defaults to disk so `read_file` and
    // `edit_file` see the same content the planner does. Existing files on
    // disk (overrides) are left alone — only missing keys get written.
    for (key, body) in naomi_orchestrator::prompts::defaults() {
        let path = prompts_dir.join(format!("{key}.txt"));
        if !path.exists() {
            std::fs::write(&path, body).with_context(|| {
                format!("seed default prompt to {}", path.display())
            })?;
        }
    }
    NaomiCfg::write_starter_if_missing(&cli.data_dir).context("write starter naomi.toml")?;
    let cfg = NaomiCfg::load(&cli.data_dir).context("load naomi.toml")?;

    // 2. Logging. Every mode writes to <data-dir>/logs/<name>.log.
    //
    //    - TUI mode: file is the only sink (the fmt layer can't write
    //      to stdout — that's the alt-screen). The tui layer routes
    //      to in-app panes alongside.
    //    - IPC daemon: file only. Users interact via the TUI client,
    //      which renders the trace stream — daemon stderr would just
    //      clutter whatever terminal launched it.
    //    - Headless: file + stderr.
    //
    //    `--ipc` takes the chat sensor over IPC, so the local TUI /
    //    stdin chat stops making sense in the same process; force it
    //    off.
    let tui_enabled = cfg.ui.tui && !cli.headless && !cli.ipc;
    let tui_bus = if tui_enabled { Some(TuiBus::new()) } else { None };
    let log_dir = cli.data_dir.join("logs");
    std::fs::create_dir_all(&log_dir).context("create logs/")?;
    let log_basename = if cli.ipc { "naomid.log" } else { "naomi.log" };
    let log_path = log_dir.join(log_basename);
    let env_filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let open_log = || -> Result<std::fs::File> {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .with_context(|| format!("open {}", log_path.display()))
    };
    if let Some(bus) = &tui_bus {
        let log_file = open_log()?;
        let file_layer = tracing_subscriber::fmt::layer()
            .with_writer(std::sync::Mutex::new(log_file))
            .with_ansi(false);
        tracing_subscriber::registry()
            .with(env_filter)
            .with(tui_layer::<tracing_subscriber::Registry>(bus.clone()))
            .with(file_layer)
            .init();

        // Panic hook: leave the alt screen / disable raw mode / show
        // cursor before printing, then dump the panic to the log file
        // so it survives the terminal reset.
        let panic_log_path = log_path.clone();
        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let _ = crossterm::terminal::disable_raw_mode();
            let _ = crossterm::execute!(
                std::io::stdout(),
                crossterm::event::DisableMouseCapture,
                crossterm::terminal::LeaveAlternateScreen,
                crossterm::cursor::Show
            );
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&panic_log_path)
            {
                use std::io::Write;
                let _ = writeln!(f, "\n=== PANIC ===\n{info}\n");
            }
            prev_hook(info);
        }));
    } else if cli.ipc {
        // Daemon: file only. The TUI client owns the user-facing
        // surface; daemon stderr would just leak into whatever terminal
        // launched it.
        let log_file = open_log()?;
        let file_layer = tracing_subscriber::fmt::layer()
            .with_writer(std::sync::Mutex::new(log_file))
            .with_ansi(false);
        tracing_subscriber::registry()
            .with(env_filter)
            .with(file_layer)
            .init();
    } else {
        // Headless: file + stderr.
        let log_file = open_log()?;
        let file_layer = tracing_subscriber::fmt::layer()
            .with_writer(std::sync::Mutex::new(log_file))
            .with_ansi(false);
        let stderr_layer = tracing_subscriber::fmt::layer().with_writer(std::io::stderr);
        tracing_subscriber::registry()
            .with(env_filter)
            .with(file_layer)
            .with(stderr_layer)
            .init();
    }
    info!(log = %log_path.display(), "startup: logs going here");

    // 3. Optional supervisor — naomi owns the planner / amygdala
    //    children so it can stop the planner before sleep-time
    //    training claims the GPU.
    let mut supervisor = cfg
        .build_supervisor()
        .map(|sup| sup.with_log_dir(log_dir.clone()));
    if let Some(sup) = supervisor.as_mut() {
        info!("startup: starting managed children (planner/amygdala/embedder)");
        sup.start_all().await.context("supervisor: start managed children")?;
        info!("startup: managed children healthy");
    }

    // 4. Runtime config. URLs/model names come from naomi.toml; the
    //    `String::new()` slots are overwritten by `build_*` below when
    //    enabled, and ignored by stubs otherwise.
    let tunables = Tunables::default();
    let prompts = Prompts::load_or_default(&prompts_dir);
    let naomi_id = load_or_mint_naomi_id(&cli.data_dir)?;
    let planner_url = cfg.planner_url();
    let amygdala_url = cfg.amygdala_url();
    let embedder_url = cfg.embedder_url();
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

    info!("startup: opening trace + initializing wake-side state");
    // 5. Trace + clock + wake-side mutable state.
    //
    // In `--ipc` mode the trace is opened with a broadcast tee so the
    // IPC server can fan events out to subscribed clients without
    // adding any path through the cycle.
    let event_tee = if cli.ipc {
        Some(tokio::sync::broadcast::channel::<naomi_trace::Event>(1024).0)
    } else {
        None
    };
    let trace = TraceWriter::open_with_tee(
        &config.data_dir,
        config.tunables.trace_queue_capacity,
        event_tee.clone(),
    )
    .await?;
    let clock = Clock::new();
    let mut bus = NeuromodBus::default();
    let mut wm = WorkingMemory::default();
    let mut hippo = InMemoryHippocampus::new(embedder_dim)
        .with_salience_weight(tunables.retrieval_salience_weight);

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

    // 7. Lifecycle handle + tool registry. Organ tools (lifecycle,
    //    deep_recall) live in core. World tools (filesystem + subprocess)
    //    live in the worker process under a separate UID;
    //    we ask it to enumerate them and register a `RemoteTool` shim per
    //    name. Worker spawn is awaited here because the planner's first
    //    prompt depends on the registry being populated.
    let lifecycle = LifecycleHandle::new();
    let (worker, remote_tools) = if cfg.worker.enabled {
        info!("startup: spawning tool worker");
        let w = match tokio::time::timeout(
            Duration::from_secs(15),
            WorkerHandle::spawn(&cli.data_dir, cfg.worker.run_as.as_deref()),
        )
        .await
        {
            Ok(Ok(w)) => w,
            Ok(Err(e)) => return Err(e).context("spawn tool worker"),
            Err(_) => {
                anyhow::bail!(
                    "tool worker did not come up within 15s — check {}/logs/ for the worker subprocess.",
                    cli.data_dir.display()
                );
            }
        };
        info!("startup: worker connected, listing tools");
        let tools =
            match tokio::time::timeout(Duration::from_secs(10), w.list_tools()).await {
                Ok(Ok(tools)) => tools,
                Ok(Err(e)) => return Err(e).context("list worker tools"),
                Err(_) => anyhow::bail!("worker list_tools hung past 10s"),
            };
        info!(count = tools.len(), "worker: registered remote tools");
        (Some(w), tools)
    } else {
        info!("startup: tool worker disabled (knowledge-engine mode); skipping spawn");
        (None, Vec::new())
    };

    let (jobs, job_completions) = JobRegistry::new();

    // Knowledge-engine tool surface. Worker still spawns (vestigial — the
    // remote-tool enumeration is intentionally not registered) but every
    // tool the planner sees runs in-process. bash / pip_install / python /
    // kill_job were dropped because the knowledge engine doesn't execute
    // arbitrary code.
    //
    // Read-side tools are unscoped — the planner needs to read across
    // memories/, inbox/, events/, episodes/, prompts/, and may want to
    // read project source the user copies in. Write-side tools are
    // path-scoped to memories/ via `MemoryIndexer` (registered below
    // alongside the corpus open).
    let _ = remote_tools; // intentionally unused; see comment above.
    let mut tools = ToolRegistry::new();
    tools.register(Arc::new(TakeNapTool::new(lifecycle.clone())));
    tools.register(Arc::new(StartSleepTool::new(lifecycle.clone())));
    tools.register(Arc::new(DeepRecallTool));

    // 8. Sensors. TUI swaps stdin for the input-field channel; `--ipc`
    // swaps stdin for an mpsc fed by the IPC server's `POST /input`.
    let last_sleep: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
    // Shared input notify: every chat producer pings this so the pump
    // can interrupt long-running idle work the moment a human types.
    let wake_notify: Arc<tokio::sync::Notify> = Arc::new(tokio::sync::Notify::new());
    let (ipc_input_tx, ipc_chat_sensor) = if cli.ipc {
        let (tx, sensor) = naomi_orchestrator::IpcSensor::channel(wake_notify.clone());
        (Some(tx), Some(sensor))
    } else {
        (None, None)
    };
    let chat_sensor: Box<dyn Sensor> = if let Some(sensor) = ipc_chat_sensor {
        Box::new(sensor)
    } else {
        match &tui_bus {
            Some(bus) => {
                let rx = bus
                    .take_user_in_rx()
                    .await
                    .expect("user_in_rx not yet taken");
                Box::new(TuiSensor::new(rx, wake_notify.clone()))
            }
            None => Box::new(StdinChat::new(wake_notify.clone())),
        }
    };

    info!("startup: sensors ready");
    // Spawn the IPC server now that we have both the event tee and the
    // input sender. Health is best-effort: a bind failure aborts.
    if cli.ipc {
        let socket_path = cli
            .ipc_socket
            .clone()
            .unwrap_or_else(|| naomi_orchestrator::ipc::default_socket_path(&cli.data_dir));
        let tee = event_tee
            .clone()
            .expect("event_tee allocated when --ipc is set");
        let input_tx = ipc_input_tx
            .clone()
            .expect("ipc_input_tx allocated when --ipc is set");
        naomi_orchestrator::ipc::serve(
            socket_path.clone(),
            cli.data_dir.join("events"),
            tee,
            input_tx,
        )
        .await
        .context("start ipc server")?;
        info!(socket = %socket_path.display(), "ipc: ready");
    }
    let mut sensors: Vec<Box<dyn Sensor>> = vec![
        chat_sensor,
        Box::new(ToolResultSensor::new(job_completions)),
        Box::new(ProcessStatusSensor::new(
            jobs.clone(),
            Duration::from_millis(config.tunables.process_status_interval_ms),
            config.data_dir.join("python_jobs"),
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

    let embedder: Arc<dyn Embedder> = match (cfg.embedder.enabled, &embedder_url) {
        (false, _) | (_, None) => {
            info!(dim = embedder_dim, "embedder: stub");
            Arc::new(StubEmbedder::new(embedder_dim))
        }
        (true, Some(url)) => {
            info!(url = %url, model = %embedder_model, "embedder: HTTP");
            let endpoint = HttpEndpoint::new(url.clone(), embedder_model.clone());
            Arc::new(OpenAiCompatEmbedder::new(endpoint).context("build embedder")?)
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
        tui = tui_enabled,
        headless = cli.headless,
        managed_planner = cfg.planner.manage,
        managed_amygdala = cfg.amygdala.manage,
        managed_embedder = cfg.embedder.manage,
        "naomi up — type to chat, Ctrl+C to exit"
    );

    // 10. Pump + Ctrl+C race.
    let speech_sink = match (&tui_bus, cli.ipc) {
        (Some(bus), _) => SpeechSink::Bus(bus.chat_tx.clone()),
        (None, true) => SpeechSink::Silent,
        (None, false) => SpeechSink::Stdout,
    };
    // Open the knowledge-engine corpus with split roots: loren-only state
    // (trace, SQLite, episodes, checkpoints) stays under `--data-dir`;
    // naomi's read+write workspace (memories/, inbox/) lives under
    // `cfg.paths.workspace` (default `~/naomi`). The planner's edit
    // surface gets locked to the workspace root in pass 2 of the cap-std
    // refactor; this pass just relocates the directories.
    let workspace_dir = cfg.paths.resolved_workspace();
    info!(
        data_dir = %config.data_dir.display(),
        workspace = %workspace_dir.display(),
        "corpus: opening with split roots",
    );
    let corpus = Arc::new(tokio::sync::Mutex::new(
        naomi_corpus::Corpus::open_split(&config.data_dir, &workspace_dir)
            .context("open knowledge-engine corpus")?,
    ));
    let corpus_embedder = Arc::new(naomi_orchestrator::CorpusEmbedder::new(
        Arc::clone(&embedder),
        Arc::clone(&corpus),
        naomi_id,
    ));

    // Register the write-side and stateful-read tools now that the corpus
    // exists. EditFile + WriteFile are scoped to memories/ via MemoryIndexer
    // and every successful write re-indexes + embeds. ReadDocChunkTool is
    // bound to inbox/ so reads of inbox files resume from SQLite and write
    // progress back (EOF transitions the row to status=done — the trigger
    // end-of-doc consolidation watches for).
    let memories_dir = corpus.lock().await.layout().memories_dir();
    let inbox_dir = corpus.lock().await.layout().inbox_dir();
    let indexer = MemoryIndexer::open(
        Arc::clone(&corpus),
        Some(Arc::clone(&corpus_embedder)),
        memories_dir.clone(),
    )
    .context("open cap-std capability over memories_dir")?;

    // Build the read allowlist: workspace + data_dir are always
    // implicit (otherwise the corpus and traces aren't readable);
    // additional roots come from `[reads] allow` (default `~/repo`,
    // `~/3p`). Each becomes a cap-std Dir capability — the kernel
    // refuses any read that escapes via symlink, `..`, or race-attack
    // file swap.
    let mut read_roots: Vec<PathBuf> = Vec::new();
    read_roots.push(workspace_dir.clone());
    read_roots.push(config.data_dir.clone());
    for extra in cfg.reads.resolved_allow() {
        if !read_roots.iter().any(|r| r == &extra) {
            read_roots.push(extra);
        }
    }
    info!(
        roots = ?read_roots.iter().map(|r| r.display().to_string()).collect::<Vec<_>>(),
        "read_allowlist: configured roots",
    );
    let allowlist = naomi_orchestrator::ReadAllowlist::open(read_roots)
        .context("open cap-std capabilities for read allowlist")?;

    tools.register(Arc::new(WriteFileTool::with_corpus(indexer.clone())));
    tools.register(Arc::new(EditFileTool::with_corpus(indexer.clone())));
    tools.register(Arc::new(ReadFileTool::with_allowlist(allowlist.clone())));
    tools.register(Arc::new(ListFilesTool::with_allowlist(allowlist.clone())));
    tools.register(Arc::new(ReadDocChunkTool::with_corpus_and_allowlist(
        Arc::clone(&corpus),
        inbox_dir,
        allowlist,
    )));
    tools.register(Arc::new(LinkTool::new(indexer.clone())));
    tools.register(Arc::new(UnlinkTool::new(indexer.clone())));
    tools.register(Arc::new(DeleteFileTool::new(indexer)));
    let _ = memories_dir; // now consumed by the indexer
    tools.register(Arc::new(WebSearchTool::new()));
    let inbox_dir_for_fetch = corpus.lock().await.layout().inbox_dir();
    tools.register(Arc::new(
        WebFetchTool::open(Arc::clone(&corpus), inbox_dir_for_fetch)
            .context("open cap-std capability over inbox_dir")?,
    ));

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
        jobs: &jobs,
        corpus: &corpus,
        thread_id: None,
        adapter_id: None,
        sensors: &mut sensors,
        lifecycle: lifecycle.clone(),
        last_sleep: last_sleep.clone(),
        wake_notify: wake_notify.clone(),
        tui_bus: tui_bus.clone(),
        speech_sink,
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
            res = run_tui(bus, tui_handle, wake_notify.clone()) => {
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

    if let Some(w) = &worker {
        w.shutdown().await;
    }

    if let Err(e) = trace.shutdown().await {
        warn!("trace writer shutdown error: {e}");
    }

    info!("goodbye");
    Ok(())
}

/// Worker subprocess entry point. Reached when the parent re-invokes
/// the binary with `--mode worker`; the parent passes `--worker-socket`
/// for the UDS to bind. Logs to `<data-dir>/run/worker.log` (the same
/// worker-owned dir that holds the UDS), so the naomi user can append
/// freely without crossing the sandbox boundary into the parent-owned
/// `<data-dir>/logs/` (where naomid.log / planner.log live).
/// Read `<data_dir>/naomi_id` if present; otherwise mint a fresh id and
/// write it. naomi_id is the unit of identity for memory/training routing,
/// so it must survive daemon restarts even though the trace and amygdala
/// checkpoint are independently persisted.
fn load_or_mint_naomi_id(data_dir: &std::path::Path) -> Result<NaomiId> {
    use std::io::Write;
    let path = data_dir.join("naomi_id");
    if path.exists() {
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("read {}", path.display()))?;
        let uuid = uuid::Uuid::parse_str(raw.trim())
            .with_context(|| format!("parse naomi_id at {}", path.display()))?;
        info!(naomi_id = %uuid, "startup: loaded naomi_id from disk");
        return Ok(NaomiId(uuid));
    }
    let id = NaomiId::new();
    std::fs::create_dir_all(data_dir)
        .with_context(|| format!("create {}", data_dir.display()))?;
    let mut f = std::fs::File::create(&path)
        .with_context(|| format!("create {}", path.display()))?;
    writeln!(f, "{id}").with_context(|| format!("write {}", path.display()))?;
    info!(naomi_id = %id, path = %path.display(), "startup: minted naomi_id");
    Ok(id)
}

async fn run_worker_mode(cli: Cli) -> Result<()> {
    let env_filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let log_dir = cli.data_dir.join("run");
    std::fs::create_dir_all(&log_dir).context("worker: create run/")?;
    let log_path = log_dir.join("worker.log");
    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .with_context(|| format!("worker: open {}", log_path.display()))?;
    tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_writer(std::sync::Mutex::new(log_file))
        .with_ansi(false)
        .init();

    let socket = cli
        .worker_socket
        .clone()
        .ok_or_else(|| anyhow::anyhow!("--worker-socket is required in worker mode"))?;
    info!(socket = %socket.display(), "worker: starting");
    run_worker(socket, cli.data_dir.clone()).await
}
