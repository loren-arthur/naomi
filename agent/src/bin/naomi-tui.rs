//! `naomi-tui` — TUI client for the `naomi` daemon.
//!
//! Connects to a running daemon over its Unix domain socket and renders
//! the trace event stream as it arrives. User input is POSTed to the
//! daemon as a chat observation.
//!
//! Run the daemon first: `naomi --data-dir <DIR> --ipc`. Then in another
//! terminal: `naomi-tui --data-dir <DIR>` (or `--socket <PATH>` for a
//! non-default socket location).

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use tracing_subscriber::EnvFilter;

use naomi_orchestrator::tui_client;

#[derive(Parser, Debug)]
#[command(name = "naomi-tui", about = "TUI client for the naomi daemon", version)]
struct Cli {
    /// Daemon's data directory. Used to find the IPC socket
    /// (`<data-dir>/run/naomid.sock`) when `--socket` is not set.
    #[arg(long, default_value = "./naomi-data")]
    data_dir: PathBuf,

    /// Explicit socket path. Overrides `<data-dir>/run/naomid.sock`.
    #[arg(long)]
    socket: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // Logs go to a sibling file — the TUI owns the alt-screen so we
    // can't write to stdout/stderr without garbling the UI.
    let log_dir = cli.data_dir.join("logs");
    std::fs::create_dir_all(&log_dir).context("create log dir")?;
    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_dir.join("naomi-tui.log"))
        .context("open naomi-tui.log")?;
    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_writer(std::sync::Mutex::new(log_file))
        .with_ansi(false)
        .init();

    let socket = cli
        .socket
        .clone()
        .unwrap_or_else(|| tui_client::default_socket_path(&cli.data_dir));
    if !socket.exists() {
        anyhow::bail!(
            "no daemon socket at {} — start the daemon first with `naomi --ipc`",
            socket.display()
        );
    }

    tui_client::run(socket).await
}
