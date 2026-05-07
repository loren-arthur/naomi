# naomi-textual

A Textual-based TUI client for the Naomi agent daemon. Built as a parallel-exploration
alternative to the existing Rust `ratatui` TUI so the two can be compared side-by-side.

## What it does

Connects to the daemon's local Unix-domain-socket IPC (`naomi-data/naomid.sock`),
streams the trace event firehose over SSE, and renders three screens:

- **Main** (default): chat scrollback on the left, current goal + active plan steps
  on the right, status header (mode / arousal / context_pressure), input bar.
- **Debug**: a 2x2 grid of neuromod / current plan / executor log / amygdala
  signals, plus a "last episode" panel.
- **Thinking** (Ctrl-T): a full-screen scrollback of model reasoning, derived from
  `PlannerProposal.reasoning_text` and `Reflection.reasoning_text`.

## Install

Requires Python 3.11. Uses [`uv`](https://github.com/astral-sh/uv) for the venv.

```sh
cd clients/naomi-textual
uv venv --python 3.11
uv pip install -e .
```

## Run

The daemon must be running and binding `naomi-data/naomid.sock` (in the data dir).

```sh
# default: ./naomi-data
./.venv/bin/naomi-textual

# explicit data dir:
./.venv/bin/naomi-textual --data-dir /home/loren/repo/naomi/naomi-data

# explicit socket path:
./.venv/bin/naomi-textual --socket /home/loren/repo/naomi/naomi-data/naomid.sock
```

You can also run the IPC smoke-test directly:

```sh
./.venv/bin/python -m naomi_textual.ipc /home/loren/repo/naomi/naomi-data/naomid.sock
# prints `healthz: ok` then 5 decoded events
```

## Keys

- `Ctrl-T` jumps to the Thinking screen; `Esc` returns to Main.
- `F1` / `F2` / `F3` (or `Ctrl-1` / `Ctrl-2` / `Ctrl-3`) direct nav to
  Main / Debug / Thinking. (Plain `1`/`2`/`3` work when the input bar
  isn't focused — i.e. on Debug/Thinking.)
- `Ctrl-N` cycles Main → Debug → Main. Plain `Tab` cycles when no input
  is focused (it does focus-traversal otherwise).
- Vim navigation aliases on focused panes: `j` / `k`, `gg`, `G`,
  `Ctrl-d`, `Ctrl-u`. Arrows / PgUp / PgDn also scroll.
- Enter (in the input bar on Main) sends to `POST /input`.
- `Ctrl-C` quits.

## Status / known gaps

- The **Thinking** screen aggregates `PlannerProposal.reasoning_text` and
  `Reflection.reasoning_text`. The daemon does not currently emit a dedicated
  "raw model thinking" event, so this is the closest proxy. If/when a
  dedicated event lands, hook it into `screens/thinking.py`.
- Active-task cursor is heuristic: step 0 is "current" until an
  `ExecutorResult` lands for it; subsequent steps tick to current as their
  results arrive. Async-spawned steps are marked `…`.
- No backfill — the client streams from "now". Past events are visible only
  via the on-disk JSONL under `naomi-data/events/`.
- Reconnects with exponential backoff on transport errors, so daemon
  restarts are tolerated without quitting the client.
