//! Out-of-process tool execution.
//!
//! The orchestrator (core) runs as one Unix user; "world" tools — those
//! that touch the filesystem or spawn subprocesses — run as a separate
//! user via a child worker process. Permissions are enforced by the
//! kernel uniformly across every world tool, and trace/memory/weights
//! are physically out of reach for skills.
//!
//! Wire protocol: line-delimited JSON over a Unix domain socket. One
//! message per line, request/response paired by an id. Single in-flight
//! request per connection; the cycle is serial so multiplexing isn't
//! needed.
//!
//! Layout:
//!  - `WorkerHandle` — parent side. Spawns the worker subprocess, owns
//!    the socket connection, exposes `list_tools` and `execute`.
//!  - `RemoteTool` — `Tool` impl that forwards to a `WorkerHandle`. The
//!    orchestrator's `ToolRegistry` is unchanged; remote tools register
//!    just like local ones.
//!  - `run_worker` — child side entry point. Builds a registry of world
//!    tools and dispatches incoming requests.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, oneshot};
use tokio::task::JoinHandle;
use tracing::{info, warn};

use naomi_trace::JobId;

use crate::executor::{Tool, ToolError, ToolKind, ToolRegistry};

// ---------------------------------------------------------------------------
// Protocol
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerRequest {
    /// Ask the worker to enumerate the tools it hosts. Sent once at
    /// startup so the parent can register a `RemoteTool` shim per name.
    ListTools,
    /// Dispatch a sync tool call. Used for every world tool except
    /// `python`. The parent picks `id`; the response carries it back so
    /// the parent's router can match the response to the awaiting caller.
    Execute {
        id: u64,
        tool: String,
        args: Value,
    },
    /// Spawn a managed python job. Worker tokio::spawns the python tool's
    /// execute() and tracks the JoinHandle by job_id; on completion sends
    /// `PythonCompletion`. Python is currently the only async-managed tool
    /// — every other world tool (file I/O, bash, pip_install) dispatches
    /// sync via `Execute`. The parent generates the JobId so it can
    /// correlate results across the JobRegistry without a round-trip
    /// handshake.
    SpawnPython {
        job_id: JobId,
        args: Value,
    },
    /// Cancel an in-flight python job. Worker calls `JoinHandle::abort()`
    /// on the matching task; `kill_on_drop` on the python `Child` reaps
    /// the subprocess. No-op on unknown job_id (already completed or
    /// never tracked). The corresponding `PythonCompletion` still fires
    /// with an error result.
    CancelPython {
        job_id: JobId,
    },
    /// Graceful exit. Worker acks then closes.
    Shutdown,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerResponse {
    ToolList {
        tools: Vec<RemoteToolDescriptor>,
    },
    ExecuteOk {
        id: u64,
        output: Value,
    },
    ExecuteErr {
        id: u64,
        error_kind: String,
        message: String,
    },
    /// Async result for a spawned python job. Pushed by the worker
    /// without a paired request — the parent's router dispatches by
    /// `job_id` to the awaiting `PythonRemoteTool::execute_with_job_id`.
    PythonCompletion {
        job_id: JobId,
        output: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<WorkerErrorInfo>,
        latency_ms: u64,
    },
    Ack,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WorkerErrorInfo {
    pub kind: String,
    pub message: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct RemoteToolDescriptor {
    pub name: String,
    pub description: String,
    pub args_schema: Value,
    pub kind: ToolKind,
}

async fn write_message<T, W>(writer: &mut W, msg: &T) -> Result<()>
where
    T: Serialize,
    W: AsyncWriteExt + Unpin,
{
    let mut bytes = serde_json::to_vec(msg).context("serialize worker message")?;
    bytes.push(b'\n');
    writer.write_all(&bytes).await.context("write worker message")?;
    writer.flush().await.context("flush worker message")?;
    Ok(())
}

async fn read_message<T, R>(reader: &mut R) -> Result<T>
where
    T: for<'de> Deserialize<'de>,
    R: AsyncBufReadExt + Unpin,
{
    let mut line = String::new();
    let n = reader
        .read_line(&mut line)
        .await
        .context("read worker message")?;
    if n == 0 {
        bail!("worker channel closed (EOF)");
    }
    let trimmed = line.trim_end_matches(['\n', '\r']);
    serde_json::from_str(trimmed).with_context(|| format!("deserialize worker message: {trimmed}"))
}

// ---------------------------------------------------------------------------
// Parent side: WorkerHandle + RemoteTool
// ---------------------------------------------------------------------------

type SyncSender = oneshot::Sender<Result<Value, ToolError>>;
type PythonSender = oneshot::Sender<Result<Value, ToolError>>;

/// Parent-side handle to the worker subprocess. Owns a writer mutex,
/// a router task that drains the reader, and two in-flight maps:
/// sync requests keyed by `id`, async python jobs keyed by `JobId`.
/// `ListTools` is captured synchronously at startup before the router
/// spawns, so the router never has to deal with it.
pub struct WorkerHandle {
    writer: Mutex<OwnedWriteHalf>,
    inflight_sync: Arc<Mutex<HashMap<u64, SyncSender>>>,
    inflight_python: Arc<Mutex<HashMap<JobId, PythonSender>>>,
    next_id: AtomicU64,
    child: Mutex<Option<Child>>,
    cached_tools: Vec<RemoteToolDescriptor>,
    /// Set to `false` when the router task exits (worker disconnect or
    /// shutdown). Methods short-circuit with a clear error instead of
    /// trying to send to a dead worker.
    alive: Arc<AtomicBool>,
    router_handle: Mutex<Option<JoinHandle<()>>>,
}

impl WorkerHandle {
    /// Spawn the worker subprocess and connect over a Unix socket at
    /// `<data_dir>/run/worker.sock`. Re-invokes the current binary with
    /// `--mode worker` — a separate binary isn't needed since the worker
    /// code is in the same crate.
    ///
    /// `run_as` (typically from `[worker] run_as` in naomi.toml) selects
    /// the unix user the worker runs as; `NAOMI_WORKER_AS` overrides it
    /// at runtime. When either is set, the worker is spawned via
    /// `sudo -n -u <user>` and a `NOPASSWD` sudoers entry is required.
    pub async fn spawn(data_dir: &Path, run_as: Option<&str>) -> Result<Arc<Self>> {
        let exe =
            std::env::current_exe().context("resolve current exe path for worker spawn")?;
        Self::spawn_with_binary(&exe, data_dir, run_as).await
    }

    /// Same as `spawn` but with an explicit binary path. Used by
    /// integration tests, which run inside their own test binary and
    /// need to point at `CARGO_BIN_EXE_naomi`.
    pub async fn spawn_with_binary(
        exe: &Path,
        data_dir: &Path,
        run_as: Option<&str>,
    ) -> Result<Arc<Self>> {
        let socket_path = default_worker_socket_path(data_dir);
        if let Some(parent) = socket_path.parent() {
            // Best-effort: if the run/ dir is owned by the naomi user,
            // we won't be able to create it from here. The worker will
            // create it itself once it has its own UID.
            let _ = tokio::fs::create_dir_all(parent).await;
        }

        let env_override = std::env::var("NAOMI_WORKER_AS").ok();
        let target_user: Option<&str> = env_override
            .as_deref()
            .or(run_as)
            .filter(|s| !s.is_empty());

        let mut cmd = if let Some(user) = target_user {
            info!(user = %user, "worker: spawning via sudo");
            let mut c = Command::new("sudo");
            c.arg("-n").arg("-u").arg(user).arg(exe);
            c
        } else {
            Command::new(exe)
        };
        // Capture worker stdout/stderr to a file so panics, sudo errors,
        // and any non-tracing output don't leak into the parent's
        // terminal. The worker's own tracing layer already writes to
        // `logs/worker.log`; this is a strictly belt-and-suspenders sink
        // for stray output. Best-effort: if the file can't be opened
        // (unusual permissions), fall back to inheriting.
        let log_dir = data_dir.join("logs");
        let _ = tokio::fs::create_dir_all(&log_dir).await;
        let stdio_log_path = log_dir.join("worker.stdio.log");
        let (stdout_io, stderr_io) = match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&stdio_log_path)
        {
            Ok(f) => {
                let dup = f.try_clone().unwrap_or_else(|_| {
                    std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&stdio_log_path)
                        .expect("reopen worker.stdio.log")
                });
                (Stdio::from(f), Stdio::from(dup))
            }
            Err(e) => {
                warn!(error = %e, path = %stdio_log_path.display(), "worker: open stdio log failed; inheriting");
                (Stdio::inherit(), Stdio::inherit())
            }
        };

        let child = cmd
            .arg("--mode")
            .arg("worker")
            .arg("--worker-socket")
            .arg(&socket_path)
            .arg("--data-dir")
            .arg(data_dir)
            .stdin(Stdio::null())
            .stdout(stdout_io)
            .stderr(stderr_io)
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("spawn worker: {}", exe.display()))?;

        let stream = connect_with_retry(&socket_path, Duration::from_secs(5))
            .await
            .with_context(|| format!("connect to worker at {}", socket_path.display()))?;

        let (read, mut write) = stream.into_split();
        let mut reader = BufReader::new(read);

        // Capture the tool list synchronously before the router takes
        // over the reader. This is the one request/response pair that
        // doesn't need router routing — it happens exactly once and
        // strictly before any other call.
        write_message(&mut write, &WorkerRequest::ListTools)
            .await
            .context("worker: send initial ListTools")?;
        let cached_tools = match read_message::<WorkerResponse, _>(&mut reader)
            .await
            .context("worker: read initial ToolList")?
        {
            WorkerResponse::ToolList { tools } => tools,
            other => bail!("worker: unexpected response to initial ListTools: {other:?}"),
        };

        let inflight_sync: Arc<Mutex<HashMap<u64, SyncSender>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let inflight_python: Arc<Mutex<HashMap<JobId, PythonSender>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let alive = Arc::new(AtomicBool::new(true));

        let router_handle = tokio::spawn(router_loop(
            reader,
            inflight_sync.clone(),
            inflight_python.clone(),
            alive.clone(),
        ));

        info!(socket = %socket_path.display(), "worker: connected");
        Ok(Arc::new(Self {
            writer: Mutex::new(write),
            inflight_sync,
            inflight_python,
            next_id: AtomicU64::new(1),
            child: Mutex::new(Some(child)),
            cached_tools,
            alive,
            router_handle: Mutex::new(Some(router_handle)),
        }))
    }

    /// Returns the tool list captured during `spawn`. The worker
    /// enumerates its tools once at startup; nothing about that list
    /// changes for the worker's lifetime.
    pub async fn list_tools(&self) -> Result<Vec<RemoteToolDescriptor>> {
        Ok(self.cached_tools.clone())
    }

    fn check_alive(&self) -> Result<(), ToolError> {
        if self.alive.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(ToolError::Failed("worker: router exited".into()))
        }
    }

    /// Sync execute path. Used for every world tool except `python`.
    /// Allocates an id, registers a oneshot, sends `Execute`, awaits the
    /// router-routed response.
    pub async fn execute(&self, tool: &str, args: Value) -> Result<Value, ToolError> {
        self.check_alive()?;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.inflight_sync.lock().await.insert(id, tx);

        let req = WorkerRequest::Execute {
            id,
            tool: tool.to_string(),
            args,
        };
        if let Err(e) = self.send(&req).await {
            // Roll back the registration so the entry doesn't leak.
            self.inflight_sync.lock().await.remove(&id);
            return Err(ToolError::Failed(format!("worker: {e}")));
        }
        match rx.await {
            Ok(result) => result,
            Err(_) => Err(ToolError::Failed(
                "worker: router dropped sync response sender".into(),
            )),
        }
    }

    /// Async python spawn path. Sends `SpawnPython` and awaits the
    /// router-routed `PythonCompletion`. The caller (PythonRemoteTool)
    /// supplies the JobId so the JobRegistry's id and the worker's id
    /// are the same — one identifier across the whole flow.
    pub async fn spawn_python(
        &self,
        job_id: JobId,
        args: Value,
    ) -> Result<Value, ToolError> {
        self.check_alive()?;
        let (tx, rx) = oneshot::channel();
        self.inflight_python.lock().await.insert(job_id, tx);

        let req = WorkerRequest::SpawnPython { job_id, args };
        if let Err(e) = self.send(&req).await {
            self.inflight_python.lock().await.remove(&job_id);
            return Err(ToolError::Failed(format!("worker: {e}")));
        }
        match rx.await {
            Ok(result) => result,
            Err(_) => Err(ToolError::Failed(
                "worker: router dropped python completion sender".into(),
            )),
        }
    }

    /// Fire-and-forget cancel. Errors are downgraded to a warning log —
    /// cancel is best-effort by design and the cycle should not block
    /// on a dead worker. The corresponding `PythonCompletion` (if the
    /// job was tracked) still arrives via the router.
    pub async fn cancel_python(&self, job_id: JobId) {
        if !self.alive.load(Ordering::Acquire) {
            return;
        }
        let req = WorkerRequest::CancelPython { job_id };
        if let Err(e) = self.send(&req).await {
            warn!(error = %e, %job_id, "worker: CancelPython send failed");
        }
    }

    async fn send(&self, req: &WorkerRequest) -> Result<()> {
        let mut writer = self.writer.lock().await;
        write_message(&mut *writer, req).await
    }

    /// Send Shutdown and wait for the child. Best-effort: errors are
    /// logged, not propagated, since this runs at orchestrator teardown.
    pub async fn shutdown(&self) {
        let send_result = if self.alive.load(Ordering::Acquire) {
            self.send(&WorkerRequest::Shutdown).await
        } else {
            Ok(())
        };
        if let Err(e) = send_result {
            warn!(error = %e, "worker: shutdown send failed");
        }
        // Wait for the router to observe EOF and exit (or until we time
        // out and abort it).
        if let Some(handle) = self.router_handle.lock().await.take() {
            match tokio::time::timeout(Duration::from_secs(2), handle).await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => warn!(error = %e, "worker: router task panicked"),
                Err(_) => {
                    warn!("worker: router task did not exit within 2s, aborting");
                }
            }
        }
        if let Some(mut child) = self.child.lock().await.take() {
            match tokio::time::timeout(Duration::from_secs(2), child.wait()).await {
                Ok(Ok(status)) => info!(?status, "worker: exited"),
                Ok(Err(e)) => warn!(error = %e, "worker: wait failed"),
                Err(_) => {
                    warn!("worker: shutdown timed out, killing");
                    let _ = child.start_kill();
                }
            }
        }
    }
}

/// Reads worker responses and dispatches by message type. ToolList is
/// never seen here (captured at startup). On EOF or read error, drains
/// all in-flight maps so awaiters get RecvError instead of waiting
/// forever.
async fn router_loop(
    mut reader: BufReader<OwnedReadHalf>,
    inflight_sync: Arc<Mutex<HashMap<u64, SyncSender>>>,
    inflight_python: Arc<Mutex<HashMap<JobId, PythonSender>>>,
    alive: Arc<AtomicBool>,
) {
    loop {
        let resp: WorkerResponse = match read_message(&mut reader).await {
            Ok(r) => r,
            Err(e) => {
                let was_alive = alive.swap(false, Ordering::AcqRel);
                if was_alive {
                    warn!(error = %e, "worker: reader closed; router exiting");
                }
                break;
            }
        };
        match resp {
            WorkerResponse::ExecuteOk { id, output } => {
                if let Some(tx) = inflight_sync.lock().await.remove(&id) {
                    let _ = tx.send(Ok(output));
                } else {
                    warn!(id, "worker: ExecuteOk for unknown id");
                }
            }
            WorkerResponse::ExecuteErr {
                id,
                error_kind: _,
                message,
            } => {
                if let Some(tx) = inflight_sync.lock().await.remove(&id) {
                    // Forward the bare message; the parent's executor
                    // dispatch will tag it with kind="tool_failed" when
                    // it builds the ErrorInfo. Re-prepending error_kind
                    // here was producing nested `tool_failed: tool failed:`
                    // prefixes once the parent's Display ran on this.
                    let _ = tx.send(Err(ToolError::Failed(message)));
                } else {
                    warn!(id, "worker: ExecuteErr for unknown id");
                }
            }
            WorkerResponse::PythonCompletion {
                job_id,
                output,
                error,
                latency_ms: _,
            } => {
                if let Some(tx) = inflight_python.lock().await.remove(&job_id) {
                    let outcome = match error {
                        None => Ok(output),
                        // Forward the bare message — same reasoning as
                        // the sync ExecuteErr branch above. The parent's
                        // dispatcher tags the kind separately.
                        Some(err) => Err(ToolError::Failed(err.message)),
                    };
                    let _ = tx.send(outcome);
                } else {
                    warn!(%job_id, "worker: PythonCompletion for unknown job_id");
                }
            }
            WorkerResponse::ToolList { .. } => {
                warn!("worker: unexpected mid-flight ToolList — ignoring");
            }
            WorkerResponse::Ack => {
                // Reserved for future; today only Shutdown elicits Ack
                // and shutdown is one-shot.
            }
        }
    }

    // Reader closed — drop every pending oneshot so awaiters fail fast
    // instead of waiting forever.
    inflight_sync.lock().await.clear();
    inflight_python.lock().await.clear();
}

async fn connect_with_retry(socket: &Path, total: Duration) -> Result<UnixStream> {
    let deadline = std::time::Instant::now() + total;
    let mut last_err: Option<std::io::Error> = None;
    while std::time::Instant::now() < deadline {
        match UnixStream::connect(socket).await {
            Ok(stream) => return Ok(stream),
            Err(e) => {
                last_err = Some(e);
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
    }
    Err(last_err
        .map(|e| anyhow!("connect timed out: {e}"))
        .unwrap_or_else(|| anyhow!("connect timed out")))
}

pub fn default_worker_socket_path(data_dir: &Path) -> PathBuf {
    data_dir.join("run").join("worker.sock")
}

/// `Tool` impl that forwards execution to a `WorkerHandle`. The planner
/// side only needs `name`, `description`, `kind`, and `args_schema` —
/// arguments arrive as a JSON `Value` straight from the model's hermes
/// tool call, so there's nothing to parse parent-side. We replay the
/// descriptor's schema and forward `execute` over the worker socket.
///
/// `RemoteTool` is for sync world tools only. The python tool uses
/// `PythonRemoteTool` instead — registered explicitly via name match in
/// `main.rs`, never auto-built from a descriptor.
pub struct RemoteTool {
    descriptor: RemoteToolDescriptor,
    handle: Arc<WorkerHandle>,
}

impl RemoteTool {
    pub fn new(descriptor: RemoteToolDescriptor, handle: Arc<WorkerHandle>) -> Self {
        debug_assert_ne!(
            descriptor.name, "python",
            "the python tool must be wrapped in PythonRemoteTool, not RemoteTool"
        );
        Self { descriptor, handle }
    }
}

#[async_trait]
impl Tool for RemoteTool {
    fn name(&self) -> &str {
        &self.descriptor.name
    }
    fn description(&self) -> &str {
        &self.descriptor.description
    }
    fn kind(&self) -> ToolKind {
        self.descriptor.kind
    }
    fn args_schema(&self) -> Value {
        self.descriptor.args_schema.clone()
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        self.handle.execute(&self.descriptor.name, args).await
    }
}

/// `Tool` impl for the python tool — the *only* async tool. Sends
/// `SpawnPython` to the worker, awaits `PythonCompletion` via the
/// router. On future drop (cancellation by the JobRegistry), fires a
/// best-effort `CancelPython` so the worker tears down the subprocess.
///
/// The descriptor still flows from the worker's `ListTools` so the
/// planner sees the same schema and description as every other remote
/// tool.
pub struct PythonRemoteTool {
    descriptor: RemoteToolDescriptor,
    handle: Arc<WorkerHandle>,
}

impl PythonRemoteTool {
    pub fn new(descriptor: RemoteToolDescriptor, handle: Arc<WorkerHandle>) -> Self {
        debug_assert_eq!(descriptor.name, "python");
        Self { descriptor, handle }
    }
}

/// RAII cancel-on-drop. If the python execute future is dropped before
/// completion (kill via JobRegistry, replanning, etc.), spawn a fire-
/// and-forget task that tells the worker to cancel.
struct PythonCancelGuard {
    handle: Arc<WorkerHandle>,
    job_id: JobId,
    completed: Arc<AtomicBool>,
}

impl Drop for PythonCancelGuard {
    fn drop(&mut self) {
        if !self.completed.load(Ordering::Acquire) {
            let handle = self.handle.clone();
            let job_id = self.job_id;
            tokio::spawn(async move {
                handle.cancel_python(job_id).await;
            });
        }
    }
}

#[async_trait]
impl Tool for PythonRemoteTool {
    fn name(&self) -> &str {
        &self.descriptor.name
    }
    fn description(&self) -> &str {
        &self.descriptor.description
    }
    fn kind(&self) -> ToolKind {
        // Always Async regardless of what the descriptor says — the
        // descriptor is authoritative for the schema, but the dispatch
        // mode for python is hardcoded.
        ToolKind::Async
    }
    fn args_schema(&self) -> Value {
        self.descriptor.args_schema.clone()
    }
    async fn execute(&self, _args: Value) -> Result<Value, ToolError> {
        // The cycle's Async branch always calls `execute_with_job_id`;
        // a direct `execute` call indicates a wiring bug.
        Err(ToolError::Failed(
            "PythonRemoteTool requires execute_with_job_id; direct execute is unsupported".into(),
        ))
    }
    async fn execute_with_job_id(
        &self,
        args: Value,
        job_id: JobId,
    ) -> Result<Value, ToolError> {
        let completed = Arc::new(AtomicBool::new(false));
        let _guard = PythonCancelGuard {
            handle: self.handle.clone(),
            job_id,
            completed: completed.clone(),
        };
        let result = self.handle.spawn_python(job_id, args).await;
        // Mark completed BEFORE returning so the guard's Drop is a no-op.
        completed.store(true, Ordering::Release);
        result
    }
}

// ---------------------------------------------------------------------------
// Child side: run_worker
// ---------------------------------------------------------------------------

/// Entry point for the worker subprocess. Binds a UDS, accepts one
/// connection from the parent, and serves requests until Shutdown or
/// the parent disconnects. Sync tools dispatch inline; the python tool
/// is spawned in a tracked tokio task so the worker can keep serving
/// requests (kill, status, other sync calls) while python runs.
pub async fn run_worker(socket_path: PathBuf, data_dir: PathBuf) -> Result<()> {
    // Resolve data_dir to an absolute path before anything else uses it.
    // We chdir to it below; if data_dir stays relative, every later
    // `data_dir.join(...)` resolves against the new cwd and doubles the
    // path (e.g. `naomi-data/python_jobs/...` becomes
    // `<abs>/naomi-data/naomi-data/python_jobs/...`, which mkdir
    // rejects with EACCES).
    tokio::fs::create_dir_all(&data_dir).await.ok();
    let data_dir = data_dir
        .canonicalize()
        .with_context(|| format!("canonicalize data_dir {}", data_dir.display()))?;

    // Skills directory is created if missing so `python script="skills/..."`
    // calls resolve cleanly. Same for scratch.
    let _ = tokio::fs::create_dir_all(data_dir.join("skills")).await;
    let _ = tokio::fs::create_dir_all(data_dir.join("scratch")).await;
    let _ = tokio::fs::create_dir_all(data_dir.join("bash_jobs")).await;

    if let Some(parent) = socket_path.parent() {
        tokio::fs::create_dir_all(parent).await.ok();
    }
    if socket_path.exists() {
        tokio::fs::remove_file(&socket_path).await.ok();
    }
    let listener = UnixListener::bind(&socket_path)
        .with_context(|| format!("bind worker socket {}", socket_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = std::fs::Permissions::from_mode(0o660);
        std::fs::set_permissions(&socket_path, perms)?;
    }
    info!(socket = %socket_path.display(), "worker: listening");

    // Pin cwd to data_dir so relative paths Naomi passes to file tools
    // (`prompts/goals.txt`, `skills/foo.py`) resolve against her data
    // directory. sudo doesn't preserve the parent's cwd, so without this
    // the worker would land in the naomi user's $HOME and every relative
    // path would miss. Done after the listener bind so the relative
    // socket path is still resolved against the original launch cwd.
    if let Err(err) = std::env::set_current_dir(&data_dir) {
        warn!(
            error = %err,
            data_dir = %data_dir.display(),
            "worker: could not chdir to data_dir; relative-path tools may fail"
        );
    }

    // Bootstrap Naomi's venv. Skills install packages into this venv
    // via `pip_install`; the python tool runs scripts inside it.
    // Created lazily on first worker startup into a pre-existing
    // operator-provisioned `<data_dir>/venv` directory, then reused
    // across restarts. A failure here is fatal — there's no useful
    // fallback: bare `python` would leak Naomi's installs into the
    // host's site-packages and break the sandbox.
    let venv_python = ensure_venv(&data_dir)
        .await
        .with_context(|| {
            format!(
                "bootstrap venv at {}/venv (does the directory exist and is it writable by the worker user?)",
                data_dir.display()
            )
        })?;

    let (tools, python) = build_worker_registry(&data_dir, &venv_python);
    let tools = Arc::new(tools);
    // Per-job log layout. The directory itself is created lazily by
    // `execute_managed` when the first job spawns; the parent only
    // needs the path to compute deterministic log paths in
    // `process_status`.
    let python_jobs_root = Arc::new(data_dir.join("python_jobs"));

    let (stream, _addr) = listener
        .accept()
        .await
        .context("accept worker connection")?;
    let (read, write) = stream.into_split();
    let mut reader = BufReader::new(read);
    // Writer is shared across the main loop and every spawned python
    // job task — they all need to send WorkerResponse messages. Mutex
    // gives us per-message atomicity over the line protocol.
    let writer = Arc::new(Mutex::new(write));
    let python_jobs: Arc<Mutex<HashMap<JobId, JoinHandle<()>>>> =
        Arc::new(Mutex::new(HashMap::new()));

    loop {
        let req = match read_message::<WorkerRequest, _>(&mut reader).await {
            Ok(req) => req,
            Err(e) => {
                warn!(error = %e, "worker: read failed; exiting");
                break;
            }
        };
        match req {
            WorkerRequest::ListTools => {
                let descriptors: Vec<RemoteToolDescriptor> = tools
                    .iter()
                    .map(|t| RemoteToolDescriptor {
                        name: t.name().to_string(),
                        description: t.description().to_string(),
                        args_schema: t.args_schema(),
                        kind: t.kind(),
                    })
                    .collect();
                let resp = WorkerResponse::ToolList { tools: descriptors };
                let mut w = writer.lock().await;
                write_message(&mut *w, &resp).await?;
            }
            WorkerRequest::Execute { id, tool, args } => {
                // Defense in depth: the parent should never send Execute
                // for the python tool (it uses SpawnPython). If it does,
                // bounce it as an error so the parent's sync waiter
                // doesn't hang.
                let kind = tools.get(&tool).map(|t| t.kind());
                let resp = if matches!(kind, Some(ToolKind::Async)) {
                    WorkerResponse::ExecuteErr {
                        id,
                        error_kind: "wrong_dispatch".into(),
                        message: format!(
                            "tool {tool:?} is async; parent must use SpawnPython"
                        ),
                    }
                } else {
                    let result = tools.dispatch(&tool, args).await;
                    match result.error {
                        None => WorkerResponse::ExecuteOk {
                            id,
                            output: result.output,
                        },
                        Some(err) => WorkerResponse::ExecuteErr {
                            id,
                            error_kind: err.kind,
                            message: err.message,
                        },
                    }
                };
                let mut w = writer.lock().await;
                write_message(&mut *w, &resp).await?;
            }
            WorkerRequest::SpawnPython { job_id, args } => {
                let writer_for_task = writer.clone();
                let jobs_for_task = python_jobs.clone();
                let python_for_task = python.clone();
                let jobs_root_for_task = python_jobs_root.clone();
                let started = Instant::now();
                let handle = tokio::spawn(async move {
                    let result = python_for_task
                        .execute_managed(args, job_id, &jobs_root_for_task)
                        .await;
                    // Remove ourselves before sending the Completion so
                    // a concurrent CancelPython observes "natural
                    // completion" (entry absent => no-op) instead of
                    // sending a duplicate synthetic completion.
                    jobs_for_task.lock().await.remove(&job_id);
                    let elapsed = started.elapsed().as_millis() as u64;
                    let resp = match result {
                        Ok(output) => WorkerResponse::PythonCompletion {
                            job_id,
                            output,
                            error: None,
                            latency_ms: elapsed,
                        },
                        Err(e) => WorkerResponse::PythonCompletion {
                            job_id,
                            output: Value::Null,
                            error: Some(WorkerErrorInfo {
                                kind: "tool_failed".into(),
                                message: e.to_string(),
                            }),
                            latency_ms: elapsed,
                        },
                    };
                    let mut w = writer_for_task.lock().await;
                    if let Err(e) = write_message(&mut *w, &resp).await {
                        warn!(error = %e, %job_id, "worker: PythonCompletion send failed");
                    }
                });
                python_jobs.lock().await.insert(job_id, handle);
            }
            WorkerRequest::CancelPython { job_id } => {
                // Remove-and-abort under one lock so the natural-
                // completion path in the spawned task observes the
                // empty entry and the cancel path takes over the send.
                let maybe_handle = python_jobs.lock().await.remove(&job_id);
                if let Some(handle) = maybe_handle {
                    handle.abort();
                    // The aborted task does not run its Completion
                    // send, so synthesize one here. `kill_on_drop` on
                    // the python `Child` reaps the subprocess as the
                    // future drops.
                    let resp = WorkerResponse::PythonCompletion {
                        job_id,
                        output: Value::Null,
                        error: Some(WorkerErrorInfo {
                            kind: "cancelled".into(),
                            message: "job cancelled by parent".into(),
                        }),
                        latency_ms: 0,
                    };
                    let mut w = writer.lock().await;
                    if let Err(e) = write_message(&mut *w, &resp).await {
                        warn!(error = %e, %job_id, "worker: cancel completion send failed");
                    }
                }
                // Unknown job_id: already completed, never tracked, or
                // raced with natural completion — no-op.
            }
            WorkerRequest::Shutdown => {
                // Abort every in-flight python job and synthesize
                // shutdown completions so any parent awaiter unblocks.
                let drained: Vec<(JobId, JoinHandle<()>)> =
                    python_jobs.lock().await.drain().collect();
                for (job_id, handle) in drained {
                    handle.abort();
                    let resp = WorkerResponse::PythonCompletion {
                        job_id,
                        output: Value::Null,
                        error: Some(WorkerErrorInfo {
                            kind: "shutdown".into(),
                            message: "worker shutting down".into(),
                        }),
                        latency_ms: 0,
                    };
                    let mut w = writer.lock().await;
                    let _ = write_message(&mut *w, &resp).await;
                }
                let mut w = writer.lock().await;
                let _ = write_message(&mut *w, &WorkerResponse::Ack).await;
                break;
            }
        }
    }

    // EOF or shutdown — abort any python jobs still tracked so we
    // don't leave subprocesses behind. (Shutdown above already drained;
    // this catches the EOF path.)
    for (_, handle) in python_jobs.lock().await.drain() {
        handle.abort();
    }

    let _ = tokio::fs::remove_file(&socket_path).await;
    Ok(())
}

/// Tools the worker hosts. Strictly "world" tools that touch the
/// filesystem or spawn subprocesses; organ tools (lifecycle, deep_recall)
/// stay in core. Returns the generic registry plus a
/// direct `Arc<PythonTool>` for the SpawnPython handler — there's no
/// downcast on `Arc<dyn Tool>` and python's `execute_managed` needs the
/// concrete type to thread the `JobId` through to the per-job log
/// directory. Python is still in the registry so `ListTools` enumerates
/// it (with `kind=Async`), but its `Tool::execute` is a wiring guard
/// that errors; real dispatch goes through `execute_managed`.
fn build_worker_registry(
    data_dir: &Path,
    venv_python: &Path,
) -> (ToolRegistry, Arc<crate::python_tool::PythonTool>) {
    let python = Arc::new(crate::python_tool::PythonTool::new(
        data_dir.to_path_buf(),
        venv_python.to_path_buf(),
    ));
    let mut tools = ToolRegistry::new();
    tools.register(Arc::new(crate::list_files::ListFilesTool::new()));
    tools.register(Arc::new(crate::read_file::ReadFileTool::new()));
    tools.register(Arc::new(crate::edit_file::EditFileTool::new()));
    tools.register(Arc::new(crate::write_file::WriteFileTool::new()));
    tools.register(Arc::new(crate::read_doc::ReadDocChunkTool::new()));
    tools.register(Arc::new(crate::bash::BashTool::new(data_dir.to_path_buf())));
    tools.register(python.clone() as Arc<dyn Tool>);
    tools.register(Arc::new(crate::pip_install::PipInstallTool::new(
        data_dir.to_path_buf(),
        venv_python.to_path_buf(),
    )));
    (tools, python)
}

/// Bootstrap Naomi's per-naomi virtualenv at `<data_dir>/venv` if it
/// doesn't exist yet. Idempotent: on reuse it just returns the path to
/// the venv's `python` binary. Uses the system `python` to seed the venv
/// (one-shot — once seeded, every subsequent invocation uses the venv's
/// own python). Pip is installed by the `venv` module itself on Python
/// 3.4+.
async fn ensure_venv(data_dir: &Path) -> Result<PathBuf> {
    let venv = data_dir.join("venv");
    let py = venv.join("bin/python");
    if py.exists() {
        return Ok(py);
    }
    info!(venv = %venv.display(), "worker: bootstrapping venv");
    let status = Command::new("python")
        .arg("-m")
        .arg("venv")
        .arg(&venv)
        .status()
        .await
        .with_context(|| format!("spawn `python -m venv {}`", venv.display()))?;
    if !status.success() {
        bail!("`python -m venv {}` exited with {status}", venv.display());
    }
    if !py.exists() {
        bail!(
            "venv bootstrap completed but {} is missing",
            py.display()
        );
    }
    Ok(py)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn protocol_round_trip_via_socketpair() {
        // End-to-end check of write_message/read_message over an in-memory
        // UDS pair — no subprocess, no filesystem.
        let (a, b) = UnixStream::pair().expect("socketpair");
        let (a_read, mut a_write) = a.into_split();
        let (b_read, mut b_write) = b.into_split();
        let mut a_reader = BufReader::new(a_read);
        let mut b_reader = BufReader::new(b_read);

        write_message(&mut a_write, &WorkerRequest::ListTools).await.unwrap();
        let req: WorkerRequest = read_message(&mut b_reader).await.unwrap();
        assert!(matches!(req, WorkerRequest::ListTools));

        write_message(
            &mut b_write,
            &WorkerResponse::ExecuteOk {
                id: 7,
                output: json!({ "ok": true }),
            },
        )
        .await
        .unwrap();
        let resp: WorkerResponse = read_message(&mut a_reader).await.unwrap();
        match resp {
            WorkerResponse::ExecuteOk { id, output } => {
                assert_eq!(id, 7);
                assert_eq!(output, json!({ "ok": true }));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }
}
