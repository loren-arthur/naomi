# Wake Loop — Overview

The online (wake-time) system. This is the binding doc; per-component detail lives in sibling files.

Naomi's wake loop is a serial control loop that turns external observations into corpus mutations and external research calls. A salience model (amygdala) gates the planner's posture and weighs each candidate plan; working memory holds the active plan across cycles; the corpus blends into retrieval. Future cognitive components (forward model, value head, conflict monitor, deep recall) enter the architecture as **planner-callable tools**, not as new pipeline stages.

## The cycle

```
Observation bundle (everything that arrived this tick:
  fresh sensor input + tool_results + process_status)
   │
   ▼
Per-observation fan-out
   │
   ├─► Hippocampus retrieval (top-K episode hits)
   ├─► Corpus retrieval (top-K memories blended via personalized
   │     PageRank over the link graph; surfaced in WM as
   │     `wm.retrieved` slots)
   ├─► Amygdala anchor readout, then per-obs consume + after-readout,
   │     so the planner sees Δvalence/Δarousal/Δnovelty/Δinterrupt
   │     per observation
   └─► Trace: async write
   │
   ▼
Bundle-final readout (last per-obs after-state) = input_signal
   │
   ▼
Branch on (active plan exhausted?) × (amygdala interrupt?):
   ├─ active plan + chill              → execute next planned step
   ├─ active plan + interrupt          → engage planner: continue / amend / replan
   └─ no plan / plan exhausted         → engage planner: build a plan
   │
   ▼
Planner (when engaged)
   • inputs: obs + retrieved (hippo + corpus) + amygdala signal
     + working memory + neuromod bus + system_core.txt + personality.txt
   • output: free text (kept in trace and chat) + 0..N <tool_call>
     blocks. <think>...</think> blocks are stripped before tool-call
     parsing so chain-of-thought stays in the trace but doesn't leak
     into JSON.
   │
   ▼
Multi-step plan drain (synchronous tools)
   • each <tool_call> dispatches through the ToolRegistry
   • each call's Episode is mirrored to corpus/episodes/*.jsonl
   • cap-std capabilities enforce write scope (memories/, inbox/) and
     read scope (workspace + data_dir + [reads] allow)
   │
   ▼
Planner re-engagement (capped at 3)
   • triggered only if every dispatched step was sync, the plan is
     exhausted, and the cap isn't hit
   • lets the planner react to its own tool output without waiting
     for the user to type
   • async tools (web_search, web_fetch) skip re-engagement —
     completion arrives later as a tool_result observation through
     ToolResultSensor and naturally wakes the planner on a future cycle
   │
   ▼
CycleEnd → trace fsync → next tick
```

## Components

| Component | Role | Doc |
|---|---|---|
| Sensor | Per-stream ingestor; raw events → structured `Observation`; channel-level filtering at the boundary | [sensor.md](sensor.md) |
| Amygdala | Streaming SSM trunk + scalar heads; soft interrupt at action commits; per-obs Δ surfaced to planner | [amygdala.md](amygdala.md) |
| Hippocampus | Append-only episodic store + cheap retrieval index | [hippocampus.md](hippocampus.md) |
| Corpus | Markdown memories + inbox + SQLite index + in-memory link graph; PageRank-blended retrieval | [../local_stack.md](../local_stack.md) |
| Planner | Qwen3-14B Q4_K_M; emits free text + Qwen3 `<tool_call>` blocks | [planner.md](planner.md) |
| Executor | ToolRegistry; dispatches sync calls in-cycle and async calls via the JobRegistry | [executor.md](executor.md) |

## Shared state / infra

| Piece | Role | Doc |
|---|---|---|
| Working memory | Active plan + recent trajectory + `retrieved` slots (hippo + corpus); readable by amygdala and planner | [working_memory.md](working_memory.md) |
| Neuromodulator bus | Global hyperparameters (arousal, context_pressure, mode) | [neuromodulator_bus.md](neuromodulator_bus.md) |
| Trace | Append-only event log; the substrate sleep-time training reads | [trace.md](trace.md) |
| Episodes mirror | `corpus/episodes/YYYY-MM-DD.jsonl` + SQLite — one row per planner tool choice; fast random access for sleep-time RL | (see [trace.md](trace.md)) |

## Cross-cutting principles

1. **Cycle boundary = external action only.** Sync tool calls are helpers within a cycle; only async dispatches end the cycle (the result re-enters as an observation later).
2. **Amygdala is a soft interrupt, never a veto.** The planner can override; the override is itself training data.
3. **Cap-std at the tool surface.** Writes go through a `cap_std::fs::Dir` rooted at `memories/` or `inbox/`. Reads go through a per-root `cap_std::fs::Dir` allowlist. The kernel enforces escape resistance; lexical checks are not load-bearing.
4. **Per-obs Δ in the planner prompt.** The planner sees `Δvalence/Δarousal/Δnovelty/Δinterrupt` next to each `## current observations` line — what each observation *did to* the amygdala, not just integrated state.
5. **Every planner tool choice writes an Episode.** No suppression for "internal" tools; if the planner picked it, it's trainable.
6. **Three-tier memory.** Tier 1 (hot WM: recent conversation, plan, outcomes) and Tier 2 (`wm.retrieved`: hippocampus episode hits + corpus memory hits, decay-managed) ride the planner's context every cycle. Tier 3 (full hippocampus + corpus disk) is reachable via explicit search; results promote to Tier 2.
7. **Photographic trace.** Every event is preserved at full fidelity, forever. SHY (when added) decays *retrieval salience*, not content.
8. **The trace + episodes mirror are the substrate.** Sleep-time training reads both.
9. **Per-component RL.** Amygdala (full-param trunk) and planner (LoRA) are independent training targets. The trace records each component's wake-time output alongside the eventual outcome so sleep can compute losses.
10. **All numerical values are tunable.** See [../tunables.md](../tunables.md).

## Nap vs. sleep (the offline modes wake yields to)

Both are user-invoked or idle-triggered (5 min of no chat input).

| Mode | Duration | What runs | Effect on wake |
|---|---|---|---|
| **Idle / Nap** | seconds–minutes | Three tiers of consolidation: hippocampus labeling (Tier 1), reflection labels for sleep training (Tier 2), and trace → memories curation (Tier 3 — interruptable, just landed) | Brief pause; resumes the moment a chat line lands |
| **Sleep** | hours | Full reflection over batches with hindsight, planner DPO + amygdala head training, salience decay, deploy | `mode` flips to `Sleep`; wake yields fully until done |

The neuromod bus's `context_pressure` channel is informational and lets the planner self-throttle conciseness when full; it does not auto-trigger either mode.

## Reading order

If you read these in order they form a coherent picture:

1. [trace.md](trace.md) — the data model everything else writes into
2. [working_memory.md](working_memory.md) — the small mutable state across cycles
3. [neuromodulator_bus.md](neuromodulator_bus.md) — the global hyperparameter state
4. [sensor.md](sensor.md) — input pipeline
5. [amygdala.md](amygdala.md) — the salience model
6. [hippocampus.md](hippocampus.md) — episodic store + retrieval
7. [planner.md](planner.md) — the cognitive engine
8. [executor.md](executor.md) — output pipeline + tool surface
