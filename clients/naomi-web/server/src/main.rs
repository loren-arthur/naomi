//! naomi-web-bridge — TCP HTTP bridge for the web SPA.
//!
//! The naomi daemon's IPC is UDS-only by design (auth = filesystem
//! perms, loopback only). Browsers can't speak UDS, so this bridge
//! sits in front of it on a loopback TCP port and:
//!
//!   - proxies `/healthz`, `/events` (SSE), and `/input` to the UDS
//!   - serves `/api/memories` (list + read) from the workspace's
//!     `memories/` directory — read-only, scoped to that root
//!   - optionally serves a built SPA bundle at `/`
//!
//! Run only on loopback. There's no auth here.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use axum::{
    Router,
    body::Body,
    extract::State,
    http::{HeaderMap, Method, StatusCode, Uri, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::Parser;
use futures::TryStreamExt;
use http_body_util::{BodyExt, BodyStream, Full};
use hyper::body::Bytes;
use hyper_util::rt::TokioIo;
use tokio::net::UnixStream;
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::ServeDir;
use tracing::{info, warn};

mod memories;

#[derive(Parser, Debug)]
#[command(name = "naomi-web-bridge", about = "TCP/SPA bridge in front of the naomi UDS IPC")]
struct Args {
    /// Path to the daemon's UDS socket.
    #[arg(long, default_value = "naomi-data/naomid.sock")]
    socket: PathBuf,

    /// Workspace dir whose `memories/` subdir is exposed read-only via
    /// `/api/memories`. Defaults to `~/naomi`.
    #[arg(long)]
    workspace: Option<PathBuf>,

    /// TCP address to bind. Default loopback.
    #[arg(long, default_value = "127.0.0.1:8765")]
    bind: SocketAddr,

    /// If set, serve this directory as static files at `/` (SPA bundle).
    /// In dev you'll typically run Vite separately and leave this unset.
    #[arg(long)]
    static_dir: Option<PathBuf>,
}

fn default_workspace() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join("naomi")
    } else {
        PathBuf::from("naomi")
    }
}

#[derive(Clone)]
struct AppState {
    socket: Arc<PathBuf>,
    memories_dir: Arc<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "naomi_web_bridge=info,tower_http=info".into()),
        )
        .init();

    let args = Args::parse();
    let workspace = args.workspace.clone().unwrap_or_else(default_workspace);
    let memories_dir = workspace.join("memories");

    if !memories_dir.exists() {
        warn!(
            path = %memories_dir.display(),
            "memories dir not found — /api/memories will return empty"
        );
    }

    let state = AppState {
        socket: Arc::new(args.socket.clone()),
        memories_dir: Arc::new(memories_dir),
    };

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::POST])
        .allow_headers(Any);

    let mut app = Router::new()
        .route("/healthz", get(proxy_get))
        .route("/events", get(proxy_sse))
        .route("/input", post(proxy_post))
        .route("/api/memories", get(memories::list_memories))
        .route("/api/memories/{*name}", get(memories::read_memory))
        .with_state(state)
        .layer(cors);

    if let Some(static_dir) = args.static_dir.as_ref() {
        let index = static_dir.join("index.html");
        let serve = ServeDir::new(static_dir.clone()).fallback(
            tower_http::services::ServeFile::new(index.clone()),
        );
        app = app.fallback_service(serve);
        info!(static_dir = %static_dir.display(), "serving SPA");
    }

    info!(addr = %args.bind, socket = %args.socket.display(), "naomi-web-bridge listening");
    let listener = tokio::net::TcpListener::bind(&args.bind)
        .await
        .with_context(|| format!("bind tcp {}", args.bind))?;
    axum::serve(listener, app).await?;
    Ok(())
}

/// Open a fresh UDS connection and run a hyper http/1 client handshake
/// over it. We do one connection per request — naomi's IPC traffic is
/// low rate, and the daemon's `/events` stream is the only long-lived
/// route, so pooling buys us nothing.
async fn uds_send(
    socket: &Path,
    req: hyper::Request<Full<Bytes>>,
) -> Result<hyper::Response<hyper::body::Incoming>> {
    let stream = UnixStream::connect(socket)
        .await
        .with_context(|| format!("connect uds {}", socket.display()))?;
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await?;
    tokio::spawn(async move {
        if let Err(e) = conn.await {
            warn!(error = %e, "uds connection driver exited");
        }
    });
    let resp = sender.send_request(req).await?;
    Ok(resp)
}

fn build_uds_request(
    method: Method,
    path_and_query: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<hyper::Request<Full<Bytes>>> {
    let mut builder = hyper::Request::builder()
        .method(method)
        .uri(path_and_query)
        .header("host", "naomid");
    for (name, value) in headers.iter() {
        let n = name.as_str();
        // Filter hop-by-hop headers and host (we set our own).
        if matches!(
            n,
            "host"
                | "connection"
                | "content-length"
                | "transfer-encoding"
                | "upgrade"
                | "proxy-authorization"
                | "proxy-authenticate"
                | "te"
                | "trailer"
        ) {
            continue;
        }
        builder = builder.header(n, value);
    }
    Ok(builder.body(Full::new(body))?)
}

async fn proxy_get(
    State(state): State<AppState>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let pq = uri
        .path_and_query()
        .map(|p| p.as_str())
        .unwrap_or(uri.path());
    let req = match build_uds_request(Method::GET, pq, &headers, Bytes::new()) {
        Ok(r) => r,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    forward(&state.socket, req).await
}

async fn proxy_post(
    State(state): State<AppState>,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let pq = uri
        .path_and_query()
        .map(|p| p.as_str())
        .unwrap_or(uri.path());
    let req = match build_uds_request(Method::POST, pq, &headers, body) {
        Ok(r) => r,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    forward(&state.socket, req).await
}

/// SSE proxy: same as `proxy_get` but we explicitly preserve the
/// streaming body (no buffering) and force the response content-type.
async fn proxy_sse(
    State(state): State<AppState>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let pq = uri
        .path_and_query()
        .map(|p| p.as_str())
        .unwrap_or(uri.path());
    let req = match build_uds_request(Method::GET, pq, &headers, Bytes::new()) {
        Ok(r) => r,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    forward_streaming(&state.socket, req).await
}

async fn forward(socket: &Path, req: hyper::Request<Full<Bytes>>) -> Response {
    match uds_send(socket, req).await {
        Ok(resp) => {
            let (parts, body) = resp.into_parts();
            let collected = match body.collect().await {
                Ok(c) => c.to_bytes(),
                Err(e) => {
                    return (StatusCode::BAD_GATEWAY, format!("upstream body: {e}"))
                        .into_response();
                }
            };
            let mut builder = Response::builder().status(parts.status);
            for (name, value) in parts.headers.iter() {
                if matches!(
                    name.as_str(),
                    "connection" | "transfer-encoding" | "content-length"
                ) {
                    continue;
                }
                builder = builder.header(name, value);
            }
            builder
                .body(Body::from(collected))
                .unwrap_or_else(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response())
        }
        Err(e) => (StatusCode::BAD_GATEWAY, format!("uds: {e}")).into_response(),
    }
}

async fn forward_streaming(socket: &Path, req: hyper::Request<Full<Bytes>>) -> Response {
    match uds_send(socket, req).await {
        Ok(resp) => {
            let (parts, body) = resp.into_parts();
            let stream = BodyStream::new(body)
                .map_ok(|frame| frame.into_data().unwrap_or_default())
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e));
            let mut builder = Response::builder().status(parts.status);
            let mut had_ct = false;
            for (name, value) in parts.headers.iter() {
                if matches!(
                    name.as_str(),
                    "connection" | "transfer-encoding" | "content-length"
                ) {
                    continue;
                }
                if name == header::CONTENT_TYPE {
                    had_ct = true;
                }
                builder = builder.header(name, value);
            }
            if !had_ct {
                builder = builder.header(header::CONTENT_TYPE, "text/event-stream");
            }
            builder = builder.header("cache-control", "no-cache");
            builder
                .body(Body::from_stream(stream))
                .unwrap_or_else(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response())
        }
        Err(e) => (StatusCode::BAD_GATEWAY, format!("uds: {e}")).into_response(),
    }
}

