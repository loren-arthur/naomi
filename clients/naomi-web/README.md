# naomi-web

A focused React web frontend for naomi's knowledge engine.

Two screens:

- **Chat** — input + scrollback driven by the daemon's SSE trace stream.
  User input goes to `POST /input`; naomi's responses are extracted from
  `PlannerProposal` events (the same way the Textual client does it).
- **Memories** — file browser over `~/naomi/memories/*.md` with
  frontmatter chips (`type`, `description`) and a markdown render pane.

## Architecture

```
        ┌─────────────────────────────────────┐
        │            naomi-web SPA            │  Vite + React + Radix
        │       (browser, /healthz, /events,  │  Themes + Tailwind v4
        │        /input, /api/memories)       │
        └────────────────┬────────────────────┘
                         │ HTTP (TCP, loopback)
        ┌────────────────▼────────────────────┐
        │         naomi-web-bridge            │  Rust (axum)
        │  - proxies /healthz /events /input  │
        │    to the UDS                       │
        │  - serves /api/memories from disk   │
        │  - serves the SPA bundle (prod)     │
        └────────────────┬────────────────────┘
                         │ HTTP (UDS)
        ┌────────────────▼────────────────────┐
        │       naomi daemon (existing)       │
        │            naomid.sock              │
        └─────────────────────────────────────┘
```

The bridge is a separate process. It is loopback-only and there's no
auth — same trust boundary as the daemon's UDS. **Don't expose it on a
public interface.**

## Running

### Production build

```sh
# 1. Build the SPA
cd clients/naomi-web/web
npm install
npm run build         # → clients/naomi-web/web/dist

# 2. Build the bridge
cd ../../..
cargo build -p naomi-web-bridge --release

# 3. Run with both wired up
./target/release/naomi-web-bridge \
    --socket   naomi-data/naomid.sock \
    --workspace ~/naomi \
    --static-dir clients/naomi-web/web/dist \
    --bind     127.0.0.1:8765
```

Open <http://127.0.0.1:8765>.

### Dev

Two terminals:

```sh
# T1: bridge (no static-dir; let Vite serve the SPA)
cargo run -p naomi-web-bridge -- --bind 127.0.0.1:8765

# T2: vite dev server, proxies /api /events /input to the bridge
cd clients/naomi-web/web
npm run dev
```

Open <http://localhost:5173>.

## Bridge CLI

| flag           | default                       | meaning                                     |
| -------------- | ----------------------------- | ------------------------------------------- |
| `--socket`     | `naomi-data/naomid.sock`      | path to the daemon's UDS socket             |
| `--workspace`  | `~/naomi`                     | workspace whose `memories/` is served       |
| `--bind`       | `127.0.0.1:8765`              | TCP listen address (loopback only)          |
| `--static-dir` | _unset_                       | serve a built SPA bundle at `/`             |

## Bridge HTTP surface

- `GET /healthz` — proxied to the daemon
- `GET /events?follow=true&backfill=N` — SSE proxy of the trace stream
- `POST /input` `{ "text": "..." }` — proxied to the daemon
- `GET /api/memories` — list of `{ name, title, description, type, size, mtime }`
- `GET /api/memories/{name}` — `{ name, body, frontmatter }` (frontmatter parsed YAML)
- `GET /` — SPA (when `--static-dir` is set)

## Mobile

The SPA is responsive — chat takes the full screen on phones with a
sticky composer; the memory browser swaps between list and document
views with a back button.
