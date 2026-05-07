# Wake Loop — Overview

The online (wake-time) system. This is the binding doc; per-component detail lives in sibling files.

Naomi's wake loop is a serial control loop that turns external observations into external actions, with a salience model (amygdala) gating both the planner's posture and its proposed actions, and a working memory holding the active plan across cycles. Additional cognitive components (forward model, value head, conflict monitor, deep recall) enter the architecture as **planner-callable tools**, not as new pipeline stages.

## The cycle

```
Observation bundle (everything that arrived this tick:
  fresh sensor input + clock heartbeat + tool_results + process_status)
   │
   ▼
Fan-out at production (per observation in the bundle)
   │
   ├─► Hippocampus: baseline retrieval (cheap, automatic)
   ├─► Amygdala: anchor readout taken before bundle, then per-obs
   │              consume + after-readout, giving the planner Δ per obs
   │              ("which observation moved naomi the most this tick")
   └─► Trace: async write
   │
   ▼
Bundle-final readout = the last per-obs after-state (used as input_signal)
   │
   ▼
Branch on (active plan?) × (amygdala interrupt?):
   ├─ active plan + amygdala chill      → execute next planned step (skip planner)
   ├─ active plan + amygdala interrupt  → engage planner: continue / amend / replan
   └─ no active plan                    → engage planner: build a plan
   │
   ▼
Planner (when engaged)
   • inputs: obs + retrieved episodes + amygdala signal + working memory + neuromod bus
   • output: candidate Plans, each = { goal, steps: [{action, reason, expected_outcome}] }
   • amygdala scores each candidate; interrupts retry-loop the planner (capped ~2–3)
   • commits final Plan to working memory
   │
   ▼
Executor (external action only)
   │
   ▼
ExecutorResult → next cycle's Observation
```

Most cycles short-circuit. The planner is engaged at most **once per tick**, only when (a) there is no active plan, (b) the active plan is exhausted, or (c) the amygdala interrupts. The pump polls all sensors non-blocking, hands the whole bundle to one cycle, and that cycle makes one planner call max — so a heartbeat that lands alongside a chat line doesn't trigger two back-to-back planner runs over partially-overlapping context.

## Components

| Component | Role | Doc |
|---|---|---|
| Sensor | Per-stream ingestor; raw events → structured `Observation`; channel-level filtering and priority at the boundary | [sensor.md](sensor.md) |
| Amygdala | Streaming SSM trunk + scalar heads; soft interrupt at action commits | [amygdala.md](amygdala.md) |
| Hippocampus | Append-only episodic store + cheap retrieval index | [hippocampus.md](hippocampus.md) |
| Planner | Large LM; proposes plans, commits final plan to WM | [planner.md](planner.md) |
| Executor | Tool dispatcher; runs external actions | [executor.md](executor.md) |

## Shared state / infra

| Piece | Role | Doc |
|---|---|---|
| Working memory | Active plan + recent trajectory; readable by amygdala and planner | [working_memory.md](working_memory.md) |
| Neuromodulator bus | Global hyperparameters (arousal, context_pressure, mode) | [neuromodulator_bus.md](neuromodulator_bus.md) |
| Trace | Append-only event log; the substrate sleep-time training reads | [trace.md](trace.md) |

## Cross-cutting principles

1. **Cycle boundary = external action only.** Internal cognitive tool calls are synchronous helpers inside a single planning step. They do not open new cycles. The amygdala consumes them like any other state-affecting event but does not gate them as commits.
2. **Amygdala is a soft interrupt, never a veto.** The planner can override; the override decision is first-class training data. Safety lives in the planner's training on override decisions, not in an amygdala kill-switch.
3. **The amygdala feels continuously, gates at action commits.** A streaming predictor consumes every state-affecting event (observations, planner thoughts, plan changes, executor results) and maintains continuous scalar readouts (valence, arousal, novelty, interrupt_strength). Per-cycle "fires" are state readouts at decision points (on input, per candidate). `interrupt_strength` is consulted as a gate only at external action commits — internal cognition is felt but not gated.
4. **`replay_priority` is derived, not emitted.** Hippocampus computes `f(|valence|, novelty)` on write. Anything strongly good, strongly bad, or genuinely new gets tagged for sleep-time replay.
5. **Future capability slots in as sensors and tools, not modes or stages.** Cognitive components (OFC, vmPFC, cerebellum, ACC, deep recall) become planner-callable tools. New observation streams (documents, problem sets, external feeds, teacher models) become sensors. World-affecting capabilities (web access, code execution, communication) become tools. The wake loop covers everything; capability grows by extending the sensor and tool sets, not by re-wiring the loop or adding modes. Validated against reading material and practice problems — both fit the existing loop without modification.
6. **Three-tier memory.** Tier 1 (structural hot context: recent conversation, plan, outcomes) and Tier 2 (promoted retrievals: episodes/facts pulled in by hippocampus search, sticky and decay-managed) both ride in the planner's context every cycle. Tier 3 (full hippocampus, photographic) is reachable only via explicit search; results promote to Tier 2.
7. **Photographic hippocampus.** Every observation, event, and conversation turn is preserved at full fidelity, forever. Archival never destroys content — summaries are additive optimizations for the hot retrieval index. SHY (when added) decays *retrieval salience*, not content.
8. **The trace is the substrate.** Every prediction, decision, override, and outcome lands in an append-only log. Sleep-time training is a separate consumer of that log.
9. **Per-component RL.** Every component that emits a prediction or score is a future training target — not just the selector. The trace must record each component's wake-time output alongside the eventual outcome so sleep can compute losses.
10. **All numerical values are tunable.** Thresholds, budgets, decay rates, retry caps, model choices — the architecture is committed at the structure level, not the parameter level. See [../tunables.md](../tunables.md).

## Nap vs. sleep (the offline modes wake yields to)

Both are user-invoked in v1 — no automatic scheduler.

| Mode | Duration | What runs | Effect on wake |
|---|---|---|---|
| **Nap** | seconds | Inter-task reset: clear Tier 1 (active plan, recent outcomes, conversation), clear Tier 2 (promoted retrievals), reset `arousal` to baseline. Long-term stores untouched. | Brief pause, then wake resumes on a clean slate |
| **Sleep** | hours | Reflection (planner reads traces with hindsight, emits RPE / amygdala / DPO labels), training (planner DPO + amygdala heads), salience decay over hippocampus retrieval scores. | `mode` flips to `Sleep`; wake yields fully until done |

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
8. [executor.md](executor.md) — output pipeline

Each doc has its own open-questions section. Resolving those is the path to implementation.
