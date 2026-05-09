# Naomi

Naomi is a personalized knowledge engine. Long-context comprehension + curation over a markdown corpus that grows with use.

> **Status: knowledge-engine pivot.** Naomi was reframed from a world-acting agent into a corpus reader/writer. Qwen3-14B Q4_K_M is not a reliable agent driver at this size, but it is a competent comprehender + curator over text. The wake loop, sleep training pipeline, hippocampus, amygdala, and personality seeder are all still here — what changed is the *tool surface* the planner sees: read, write, link, fetch, search. Bash, python, and arbitrary code execution were dropped. Tier 3 idle consolidation (trace → curated memories) just landed and isn't field-tested yet.

---

## Quick start

One binary, one config file. Naomi spawns the planner, embedder, and amygdala itself, stops them before sleep-time training so the LoRA can claim the GPU, and brings them back after.

**Set up once** (Rust workspace + three Python venvs):

```bash
# 1. Rust workspace:
cargo build --release -p naomi-orchestrator

# 2. Amygdala service (RWKV-7 trunk, FastAPI):
cd services/amygdala
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
deactivate && cd ../..

# 3. Planner + embedder (llama.cpp serving Qwen3-14B Q4_K_M and bge-m3):
uv venv ~/.naomi/vllm-venv --python 3.12
source ~/.naomi/vllm-venv/bin/activate
CMAKE_ARGS="-DGGML_CUDA=on" uv pip install 'llama-cpp-python[server]' huggingface-hub
deactivate

# 4. Trainer (Unsloth NF4 QLoRA, sleep-time subprocess):
cd services/trainer
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
deactivate && cd ../..

# 5. Personality seeder (Swiss Ephemeris, one-shot):
cd services/personality-seed
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
deactivate && cd ../..
```

The first run fetches `Qwen3-14B-Q4_K_M.gguf` (~9 GB) and `bge-m3-Q8_0.gguf` (~600 MB) into `~/.naomi/models/` if missing.

**Configure** (one TOML, in your data dir):

```bash
mkdir -p naomi-data
# Starter is auto-written on first run if no naomi.toml exists.
```

The committed `naomi-data/naomi.toml` enables planner + embedder + amygdala + trainer with `manage = true` and points the planner at `n_ctx = 16384` with `kv_quant = "q8_0"`. New sections to know about:

- `[paths] workspace = "~/naomi"` — Naomi's read+write surface (`memories/`, `inbox/`). Kept separate from `data_dir` so traces and SQLite stay loren-only.
- `[reads] allow = ["~/repo", "~/3p"]` — extra read roots beyond workspace + data_dir. Each becomes a cap-std `Dir`; the kernel refuses any escape via symlink, `..`, or race-attack file swap.
- `[worker] enabled = false` — the in-process tool surface registers everything path-scoped, so the worker subprocess is vestigial. Defaults off; flip on only for legacy python tooling.

Full schema lives in [agent/src/cfg.rs](agent/src/cfg.rs) with field-level docs.

**Run it** (one terminal):

```bash
./target/release/naomi --data-dir ./naomi-data
```

Hit `Esc` or `Ctrl+C` in the TUI to exit. Trace lands in `./naomi-data/events/`; memories grow under `~/naomi/memories/`.

**Seed a personality once** (after naomi is up):

```bash
cd services/personality-seed && source .venv/bin/activate
naomi-seed-personality \
  --lat <your_lat> --lon <your_lon> \
  --datetime "<naomi_first_boot_iso>" --tz "America/New_York" \
  --data-dir ../../naomi-data \
  --planner-url http://127.0.0.1:8000 \
  --planner-model Qwen/Qwen3-14B
```

**Sanity check without GPU:** set every `enabled` to `false` in `naomi.toml` and re-run — the loop runs end-to-end against in-process stubs (zero servers, no model load).

---

## Architecture

```
sensors ──► cycle ──► fan_out_retrieval ──► amygdala readout ──► planner
                       (hippo + corpus       (per-obs Δ                │
                        blended into                      )            │
                        wm.retrieved)                                  ▼
                                                              multi-step plan
                                                                       │
                                                                       ▼
                                                                  tools dispatch
                                                                  (cap-std-protected
                                                                   file IO + research)
                                                                       │
                          ┌────────────────────────────────────────────┤
                          ▼                                            ▼
                trace + corpus/episodes                     planner re-engages
                                                            (up to 3x for sync
                                                             sync results)
        idle 5min later
              │
              ▼
        consolidation (Tier 1: hippo labels;
                       Tier 2: reflection labels for sleep training;
                       Tier 3: trace → memories via planner)
```

The wake loop is one cycle per polled observation bundle. After the planner emits a multi-step plan it drains synchronously; if every step was sync, the planner re-engages (capped at 3) so it can react to its own tool output without waiting for the user. Async tools (`web_search`, `web_fetch`) return a JobId immediately; their result lands as a `tool_result` observation on a later cycle.

`<think>` blocks are stripped from the planner's free-text before tool-call parsing, so chain-of-thought stays in the trace but doesn't leak into `<tool_call>` JSON.

Detail in [docs/wake/overview.md](docs/wake/overview.md) and [docs/sleep/overview.md](docs/sleep/overview.md).

---

## Three-layer storage

| Layer | Lives at | Owns | Naomi can write? |
|---|---|---|---|
| **Workspace** | `~/naomi/` (configurable) | `memories/*.md` (frontmatter + body), `inbox/*` (fetched docs) | Yes, scoped by cap-std capability |
| **Data dir** | `./naomi-data/` | `events/*.jsonl` (trace), `episodes/*.jsonl` (RL tuples), `state/index.db` (SQLite), `checkpoints/`, `prompts/` | No (read-only via the read allowlist) |
| **In-memory** | RAM | `petgraph::DiGraph` link mirror loaded from SQLite at startup; powers personalized PageRank during retrieval | n/a |

The SQLite index (`state/index.db`) holds embeddings, the link mirror built from memory frontmatter, node metadata, episode index, and inbox read-progress. It is rebuildable from disk except for read-progress and source URLs, which are acceptable losses on corruption. See [corpus/src/lib.rs](corpus/src/lib.rs).

---

## Tool surface

| Tool | Kind | Scope |
|---|---|---|
| `read_file` | sync | read allowlist (workspace + data_dir + `[reads] allow`) |
| `list_files` | sync | read allowlist |
| `read_doc_chunk` | sync | read allowlist; resumes inbox docs by file via SQLite read-progress |
| `write_file` | sync | cap-std `Dir` rooted at `memories/` |
| `edit_file` | sync | cap-std `Dir` rooted at `memories/` |
| `delete_file` | sync | cap-std `Dir` rooted at `memories/` |
| `link` | sync | cap-std `Dir`; validated edge into the link graph |
| `unlink` | sync | cap-std `Dir`; removes the edge |
| `web_search` | async | net only; no corpus mutation |
| `web_fetch` | async | net + cap-std `Dir` rooted at `inbox/` |
| `take_nap` | sync | lifecycle |
| `start_sleep` | sync | lifecycle |
| `deep_recall` | sync | hippocampus query |

Bash, python, pip_install, and arbitrary-code execution are no longer registered.

---

## Safety guardrails

The planner cannot escape its sandbox by accident or via prompt injection at the tool layer.

- **Writes**: every memory-mutating tool holds a `cap_std::fs::Dir` rooted at `memories_dir`. `..` traversal, symlinks pointing out, absolute paths, and path-swap races all fail at the syscall level. Lexical normalization isn't load-bearing — the kernel does the work. See [agent/src/write_file.rs](agent/src/write_file.rs).
- **Reads**: `read_file` / `list_files` / `read_doc_chunk` go through `ReadAllowlist`, which holds one `cap_std::fs::Dir` per allowed root. Defaults: workspace, data_dir, `~/repo`, `~/3p`. Adding `~/.ssh` requires explicit user opt-in via `[reads] allow`. See [agent/src/read_allowlist.rs](agent/src/read_allowlist.rs).
- **Symlink-escape resistance**: tested directly — symlinks pointing outside the cap-std root return EPERM at open() time. Tests live alongside the cap-std-using tools.
- **No shell**: bash/python/pip are not registered. Knowledge-engine work doesn't need them; removing them removes a sandbox-escape attack surface.

---

## Three-tier consolidation

Idle consolidation runs at most once per idle window (5 min after the most recent chat input by default). Each tier is interruptible: a chat line pings `wake_notify`, the in-flight pass drops, and the human's input is processed in the very next cycle.

| Tier | What it does | Where it writes | Field-tested? |
|---|---|---|---|
| **Tier 1** | Hippocampus labeling: refined episode summaries, tags, entities, relations | `events/*.jsonl` (HippoConsolidation) + the hippocampus index | Yes |
| **Tier 2** | Reflection labels: planner-as-judge produces OutcomeLabel + PlannerPreference + JudgmentDivergence over cycles old enough to have hindsight | `events/*.jsonl` (Reflection) | Yes |
| **Tier 3** | Memory consolidation: heuristic walks the trace into "interesting windows" (thread-grouped, peak salience ≥ 0.15, capped at 3 per pass), then planner is asked to write/edit/link 0–3 memories per window | `~/naomi/memories/*.md` via the same cap-std + corpus-indexer path the wake cycle uses | **No — landed today** |

Tier 3's window-selection floor (`SALIENCE_FLOOR = 0.15`) is a handcrafted heuristic — a known training target, not a permanent fixture. See [agent/src/consolidation.rs](agent/src/consolidation.rs).

Sleep is the heavy variant: full reflection over batches with hindsight, planner DPO + amygdala head training, salience decay, deploy. See [docs/sleep/overview.md](docs/sleep/overview.md).

---

## Cross-cutting principles

1. **One loop, no special cases.** New capabilities slot in as sensors and tools. There are no modes, no stages, no "research mode" or "study mode". The wake loop covers everything.
2. **Cap-std at the tool surface, not lexical checks.** The kernel enforces what's writable and what's readable.
3. **Photographic trace.** Every observation, planner emission, tool call, and result is preserved at full fidelity in `events/*.jsonl`. Episodes are mirrored to `corpus/episodes/*.jsonl` for fast random-access RL training.
4. **Per-component RL.** The amygdala (full-param trunk) and the planner (LoRA) are both training targets. Sleep computes losses against trace-recorded predictions.
5. **Discrete training only.** All weight updates happen at sleep. No online learning during wake (RND novelty is the one scalar exception, since it's online by design).
6. **No deploy gate.** Sleep deploys unconditionally — the goal is individuality, not benchmark wins. Rollback is reserved for crashes.
7. **All numerical values are tunable.** See [docs/tunables.md](docs/tunables.md).

---

## Document map

### Foundations
- [docs/brain.md](docs/brain.md) — neuroscience reference; vocabulary anchor; not normative
- [docs/local_stack.md](docs/local_stack.md) — model + quantization + GPU footprint on the laptop
- [docs/tunables.md](docs/tunables.md) — every numerical parameter with starting guesses

### Wake (start with overview)
- [docs/wake/overview.md](docs/wake/overview.md)
- [docs/wake/trace.md](docs/wake/trace.md) — the data model everything writes into
- [docs/wake/working_memory.md](docs/wake/working_memory.md)
- [docs/wake/neuromodulator_bus.md](docs/wake/neuromodulator_bus.md)
- [docs/wake/sensor.md](docs/wake/sensor.md)
- [docs/wake/amygdala.md](docs/wake/amygdala.md)
- [docs/wake/hippocampus.md](docs/wake/hippocampus.md)
- [docs/wake/planner.md](docs/wake/planner.md)
- [docs/wake/executor.md](docs/wake/executor.md)

### Sleep (start with overview)
- [docs/sleep/overview.md](docs/sleep/overview.md)
- [docs/sleep/reflection.md](docs/sleep/reflection.md) — planner-as-reflector; biggest piece
- [docs/sleep/multi_head_trainer.md](docs/sleep/multi_head_trainer.md)
- [docs/sleep/shy_pruner.md](docs/sleep/shy_pruner.md)
- [docs/sleep/nap.md](docs/sleep/nap.md)

---

## Repo layout

```
naomi/
├── README.md                  ← this file
├── agent/                     ← wake binary, cycle, pump, tools, consolidation
├── orchestrator/              ← thin re-export crate that ships the `naomi` bin
├── corpus/                    ← knowledge-engine storage (memories, inbox, episodes,
│                                 SQLite index, link graph, retrieval)
├── inference/                 ← planner / embedder / amygdala client traits
├── trace/                     ← append-only event store
├── services/
│   ├── amygdala/              ← RWKV-7 trunk + heads (FastAPI, child of naomi)
│   ├── trainer/               ← Unsloth NF4 QLoRA sleep-time trainer (subprocess)
│   └── personality-seed/      ← Swiss-Ephemeris one-shot first-boot seeder
├── naomi-data/
│   ├── naomi.toml             ← single config file (schema in agent/src/cfg.rs)
│   ├── events/                ← trace JSONL
│   ├── episodes/              ← episode JSONL (RL training tuples)
│   ├── state/                 ← SQLite index, last_consolidation.txt stamp
│   ├── checkpoints/           ← amygdala session snapshots
│   └── prompts/               ← editable planner prompts (system_core.txt,
│                                 personality.txt, goals.txt, tool_*.txt,
│                                 system_consolidation.txt)
└── docs/
    ├── brain.md               ← neuroscience reference
    ├── local_stack.md         ← runtime topology
    ├── tunables.md            ← parameter list
    ├── wake/                  ← component / infra docs
    └── sleep/                 ← component / infra docs
```

---

## Deferred

- End-of-doc consolidation trigger (currently only idle + nap).
- WM eviction tuning (the current per-cycle decay is conservative).
- Sharper system prompts (planner + consolidation; both are first drafts).
- HNSW / sqlite-vss when the embedding row count crosses ~50k (current retrieval is a linear cosine scan).
