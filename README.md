# Naomi

A long-lived personal agent built around a single self-improving loop.

> **Status: runnable.** Wake loop is live: orchestrator + amygdala + planner + trainer + TUI + nap continuity + hippocampus writes + startup recovery + personality seeder, all driven by a single binary that supervises the planner and amygdala as child processes. Sleep training pipeline is in flight separately. The architecture in this README and [docs/](docs/) is the design map; what's built is summarized in **Quick start** below.

---

## Quick start

One binary, one config file. Naomi spawns the planner and amygdala itself, stops the planner before sleep-time training so the LoRA can claim the GPU, and brings it back after.

**Set up once** (Rust workspace + three Python venvs):

```bash
# 1. Rust workspace:
cargo build --release -p naomi-orchestrator

# 2. Amygdala service (RWKV-7 trunk, FastAPI):
cd services/amygdala
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
deactivate && cd ../..

# 3. Planner (llama.cpp serving Qwen3-14B Q4_K_M):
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

The first run also fetches the Qwen3-14B Q4_K_M GGUF (~9GB) from `Qwen/Qwen3-14B-GGUF` into `~/.naomi/models/` — naomi's planner supervisor will download it on its own if missing.

**Configure** (one TOML, in your data dir):

```bash
mkdir -p naomi-data
cp naomi-data/naomi.toml naomi-data/naomi.toml.bak 2>/dev/null  # if you already have one
```

If `naomi-data/naomi.toml` doesn't exist, the binary writes a starter on first run. The starter committed alongside this README enables planner + amygdala + trainer + TUI; flip `enabled` / `manage` flags to suit. See [agent/src/cfg.rs](agent/src/cfg.rs) for the full schema.

**Run it** (one terminal):

```bash
./target/release/naomi --data-dir ./naomi-data
```

Hit `Esc` or `Ctrl+C` in the TUI to exit. Naomi tears down its managed children on shutdown. Trace lands in `./naomi-data/events/`.

**Seed a personality once** (after naomi is running, so the planner is up):

```bash
cd services/personality-seed && source .venv/bin/activate
naomi-seed-personality \
  --lat <your_lat> --lon <your_lon> \
  --datetime "<naomi_first_boot_iso>" --tz "America/New_York" \
  --data-dir ../../naomi-data \
  --planner-url http://127.0.0.1:8000 \
  --planner-model Qwen/Qwen3-14B
```

Naomi's "first boot" timestamp is the `timestamp_wall` of the first event in your earliest trace file — `head -1 naomi-data/events/<earliest>.jsonl` and read `.timestamp_wall`. Or pick a fresh moment, nuke `naomi-data/`, and let the next run write the canonical first event.

**Sanity check without GPU:** set every `enabled` to `false` in `naomi.toml` and re-run — the loop runs end-to-end against in-process stubs (zero servers, no model load).

**Detail docs:**
- [agent/src/cfg.rs](agent/src/cfg.rs) — `naomi.toml` schema (every field documented inline)
- [services/amygdala/README.md](services/amygdala/README.md) — RWKV-7 trunk + heads + RND online training, env config
- [services/personality-seed/README.md](services/personality-seed/README.md) — natal chart + synthesis details

---

## Technical thesis

Naomi binds three things that are usually separate — **reinforcement learning, context management, and retrieval-augmented generation** — into one shared training loop.

Each piece exists today in isolation:
- **RL for agents** (RLHF, agent fine-tuning) — typically with static context and retrieval.
- **Context management** (MemGPT, summarization) — typically with hand-written eviction policies, no learning.
- **RAG** (vector search, embedding indexes) — typically with no signal back about whether retrievals helped.

The reason these aren't typically bound is that the training signal doesn't naturally cross the boundaries. RL doesn't know what was retrieved, retrieval doesn't know if it helped, eviction doesn't know if we needed what we dropped. **Naomi's substrate is an append-only trace that records every component's wake-time output alongside the eventual outcome.** A nightly reflection pass over that trace produces training labels for every component at once:

- Salience model (amygdala) — labels for what was actually important
- Retrieval re-ranker (RAG) — labels for which surfaced items helped
- Context-eviction policy — labels for what was dropped that was later needed
- Planner DPO — preference pairs from the planner's own retrospective judgment

One pass, four training streams. The bet: an agent whose retrieval, eviction, salience, and policy all improve from the *same shared signal* compounds faster than any of them improving alone.

The biological framing (amygdala, hippocampus, sleep cycles) is architectural scaffolding, not the technical justification — the brain solves this integration problem in nature, so the mapping is a working blueprint. The justification stands on its own.

---

## What this gets a user

- **Personalization that compounds.** RLHF calibrates to humans-on-average; naomi calibrates to *you* because every correction is a labeled training example.
- **Correction → weights, not correction → memory.** When you teach naomi how you like to work, the lesson updates the underlying model. No more hoping the right note got saved in a memory file.
- **Photographic memory.** Every conversation, every action, every observation preserved at full fidelity. "What did I say two weeks ago about X?" returns the exact transcript.
- **Self-supervised practice.** Naomi can read books, work leetcode problems, take graded comprehension tests — any structured practice produces dense, labeled training data without a human in the loop.

---

## Architecture in one picture

```
WAKE
                  ┌──────────────┐
   sensors ───────► thalamus     │
                  │ (route+gain) │
                  └──────┬───────┘
                         │
              ┌──────────┴────────┐
              ▼                   ▼
       hippocampus         amygdala (on input,
       (auto-retrieve)      reads working memory,
        → Tier 2)           emits valence + arousal
              │                   │
              └──────────┬────────┘
                         ▼
                    planner
        (proposes candidates with expected outcomes)
                         │
                         ▼
                amygdala (per candidate)
                         │
              interrupt → planner retries (capped),
                          or commit
                         │
                         ▼
                    executor
                  (external action)
                         │
                         ▼
              ExecutorResult ⟶ next cycle's Observation
                         │
                         ▼
              All events ⟶⟶⟶ TRACE (append-only,
                                photographic, links
                                via cycle_id + parent_id)

                         ║
                         ║  context_pressure rises
                         ▼

OFFLINE                                       NAP
   SLEEP (full)                               (light)
   ───                                        ───
   reflection (planner reads trace            compact conversation,
   batches with hindsight) →                  collapse old outcomes,
     outcome labels                           persist writes,
     schema seeds                             refresh index;
     skill seeds                              no training
     planner self-preferences
   direct labelers (mechanical truth)
   multi-head training
   schema integration / skill curation
   salience decay
   hippocampus archival (TTL → cold storage,
                         full fidelity preserved)
   validate → deploy → wake
```

---

## Three-tier memory

| Tier | Contents | In planner context? |
|---|---|---|
| 1 | Recent conversation, active plan, recent outcomes, planner notes | always |
| 2 | Promoted retrievals (sticky, decay-managed, valence-weighted) | always until evicted |
| 3 | Hippocampus full store (photographic, semantic-search) | only via explicit retrieval; results promote to Tier 2 |

Photographic = no episode is ever destroyed by archival. Hot/cold split is a retrieval optimization. SHY (when added) decays *retrieval salience*, not content. Explicit content destruction is reserved for a future user-invoked forget tool.

---

## Two offline modes

| Mode | Duration | Triggered by | Does |
|---|---|---|---|
| **Nap** | minutes | `context_pressure ∈ [0.7, 0.95)` or idle | Compact conversation buffer, persist writes, refresh index. **No training.** |
| **Sleep** | hours | `context_pressure > 0.95`, idle threshold, schedule, explicit | Reflection, multi-head training, schema/skill consolidation, hippocampus archival, validate, deploy. |

Both are managed by the scheduler; both are tracked through the same `mode` channel on the neuromod bus.

---

## Cross-cutting principles

1. **Cycle boundary = external action only.** Internal cognitive tool calls are synchronous helpers within a planning step.
2. **Amygdala is a soft interrupt, never a veto.** The planner can override; the override is itself training data.
3. **Future cognition slots in as tools, not stages.** OFC, vmPFC, cerebellum, ACC, deep recall are added as planner-callable tools — capability grows by extending the tool set, not by re-wiring the loop.
4. **Working memory is first-class shared state**, including conversation history. Multiple components read it.
5. **Photographic hippocampus.** Content is forever; only retrieval salience decays.
6. **Per-component RL.** Every component that emits a prediction or score is a training target — the trace records each so sleep can compute losses.
7. **Discrete training only.** All weight updates happen at sleep. No online learning.
8. **Deploy gate.** New weights ship only if they pass a held-out eval; otherwise rollback.
9. **All numerical values are tunable.** Architecture is committed at the structure level, not the parameter level.

---

## Document map

### Foundations
- [docs/brain.md](docs/brain.md) — neuroscience research; vocabulary anchor; not normative
- [docs/tunables.md](docs/tunables.md) — every numerical parameter with starting guesses

### Wake (start with overview)
- [docs/wake/overview.md](docs/wake/overview.md)
- [docs/wake/trace.md](docs/wake/trace.md) — the data model everything writes into
- [docs/wake/working_memory.md](docs/wake/working_memory.md)
- [docs/wake/neuromodulator_bus.md](docs/wake/neuromodulator_bus.md)
- [docs/wake/sensor.md](docs/wake/sensor.md)
- [docs/wake/thalamus.md](docs/wake/thalamus.md)
- [docs/wake/amygdala.md](docs/wake/amygdala.md)
- [docs/wake/hippocampus.md](docs/wake/hippocampus.md)
- [docs/wake/planner.md](docs/wake/planner.md)
- [docs/wake/executor.md](docs/wake/executor.md)

### Sleep (start with overview)
- [docs/sleep/overview.md](docs/sleep/overview.md)
- [docs/sleep/scheduler.md](docs/sleep/scheduler.md)
- [docs/sleep/replay_buffer.md](docs/sleep/replay_buffer.md)
- [docs/sleep/reflection.md](docs/sleep/reflection.md) — planner-as-reflector; biggest piece
- [docs/sleep/direct_labelers.md](docs/sleep/direct_labelers.md)
- [docs/sleep/multi_head_trainer.md](docs/sleep/multi_head_trainer.md)
- [docs/sleep/hippocampus_archiver.md](docs/sleep/hippocampus_archiver.md)
- [docs/sleep/nap.md](docs/sleep/nap.md)
- [docs/sleep/semantic_store.md](docs/sleep/semantic_store.md)
- [docs/sleep/skill_library.md](docs/sleep/skill_library.md)
- [docs/sleep/shy_pruner.md](docs/sleep/shy_pruner.md)

---

## Distinguishing from prior art

| Project | What it nailed | What it missed (relative to naomi) |
|---|---|---|
| MemGPT / Letta | Tiered memory + paging | No learning; tiers are static, evictions heuristic |
| Voyager | Growable skill library | No consolidation, no learning over retrieval, no cross-component signal |
| Generative Agents | Reflection as a labeling mechanism | Single-tier memory, no per-component RL, no outcome-driven training |
| RLHF agents | Policy improvement | Static context/RAG; reward signal doesn't reach memory or retrieval |
| **Naomi** | All four wired through one trace + one offline reflector | (TBD; this is the bet) |

---

## Repo layout

```
naomi/
├── README.md                  ← this file
├── agent/                     ← wake binary + supervisor + cycle + sleep
├── orchestrator/              ← thin re-export crate that ships the `naomi` bin
├── inference/                 ← planner / embedder / amygdala client traits
├── trace/                     ← append-only event store
├── services/
│   ├── amygdala/              ← RWKV-7 trunk + heads (FastAPI, child of naomi)
│   ├── trainer/               ← Unsloth NF4 QLoRA sleep-time trainer (subprocess)
│   └── personality-seed/      ← Swiss-Ephemeris one-shot first-boot seeder
├── naomi-data/
│   ├── naomi.toml             ← single config file (schema in agent/src/cfg.rs)
│   ├── events/                ← trace JSONL
│   ├── checkpoints/           ← amygdala session snapshots
│   └── prompts/               ← editable planner prompts (incl. personality.txt)
└── docs/
    ├── brain.md               ← neuroscience reference (~4500 words)
    ├── tunables.md            ← parameter list
    ├── wake/                  ← component / infra docs
    └── sleep/                 ← component / infra docs
```

---
