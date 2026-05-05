# Neuromodulator Bus

Global, slowly-varying state read by every component. Doesn't carry information; modulates *how* downstream computation runs.

> Numerical thresholds and decay rates are tunable. See [../tunables.md](../tunables.md). Inline values are starting guesses.

## Purpose

Cheap-to-copy biology (`docs/brain.md:82`). When global error rate is high, raise temperature. When recent reward is high, extend horizon. When arousal spikes, lower the amygdala's interrupt threshold. A few scalars that shift the system's posture without re-wiring the loop.

The bus is the right place for "global hyperparameters as a function of state."

## Channels

| Channel | Source | Effect on downstream |
|---|---|---|
| `arousal` | bumped by `arousal_delta` from amygdala and (future) cerebellum prediction error; decays toward baseline | planner temperature / exploration; planner engagement threshold (low arousal = short-circuit more readily); amygdala interrupt threshold |
| `tonic_reward` | EMA of realized goal-progress labels (computed at sleep time; placeholder during wake) | planner time horizon / patience; selector commitment depth |
| `context_pressure` | computed from current planner-context occupancy (WM + conversation + retrieval + overhead) ÷ planner context window | informational in v1; surfaces "we're getting full" so the planner can self-throttle conciseness; does not auto-trigger nap/sleep (those are user-invoked) |
| `mode` | `Wake \| Napping \| Sleep`; flipped when the user invokes nap or sleep | gates the wake loop; flips ACh-style encoding-vs-consolidation behavior |

`phasic_RPE` is **not** on the bus. RPE is per-event and semantic ("did this advance the goal" — a planner judgment), produced retrospectively during reflection as `OutcomeLabel { kind: GoalProgress }`. It lives in the trace, not in standing bus state. `tonic_reward` is the running aggregate of those labels — that *does* belong on the bus because the planner reads it as a continuously-meaningful baseline.

## Schema

```rust
struct NeuromodSnapshot {
    arousal: f32,
    tonic_reward: f32,
    context_pressure: f32,    // 0.0 → 1.0, fraction of planner context used
    mode: Mode,
    snapshot_id: Uuid,
    timestamp: u64,
}

enum Mode {
    Wake,
    Napping,    // inter-task reset; brief
    Sleep,      // full offline
}
```

## context_pressure thresholds

Bands are named (defaults in [../tunables.md](../tunables.md)). In v1, only the conciseness band has automatic effect; nap and sleep are user-invoked regardless of pressure.

| Band | Effect |
|---|---|
| below `CONTEXT_PRESSURE_CONCISE` | no action |
| `CONTEXT_PRESSURE_CONCISE` and above | planner prefers concise outputs |

When the user invokes a nap, WM clears (Tier 1 + Tier 2 + active plan + conversation; long-term stores untouched), and `context_pressure` drops naturally on the next render. Future automatic triggering can layer thresholds back on without changing the channel itself.

## Behavior

- The bus is a single owned struct held by the orchestrator.
- A `NeuromodSnapshot` is emitted at each cycle start and on significant changes (e.g., a large `arousal_delta`).
- Components read snapshots; they do not write directly. Writes go through a bus controller that applies decay and clipping.
- Decay rules are per-channel (see below).

## Decay rules

| Channel | Behavior |
|---|---|
| `arousal` | exponential decay toward `AROUSAL_BASELINE` with `AROUSAL_HALFLIFE`; clamped to `AROUSAL_MAX` to prevent runaway. Reset to baseline on nap. |
| `tonic_reward` | exponential moving average over reflection-emitted goal-progress labels (`TONIC_REWARD_HALFLIFE`). Reset to baseline on nap. |
| `context_pressure` | recomputed each cycle from actual planner-context occupancy; not a decay process — drops when WM is cleared at nap. |
| `mode` | discrete; flipped when the user invokes nap or sleep. |

## Who reads what

| Reader | Channels |
|---|---|
| Sensor | `mode` |
| Amygdala | none directly (it drives the bus, not the other way around) |
| Hippocampus | `mode` (write behavior may differ in sleep) |
| Planner | `arousal`, `tonic_reward`, `context_pressure` (engagement threshold + conciseness modulation) |
| Executor | none |

## Who writes what (via the bus controller)

| Writer | Channel | Trigger |
|---|---|---|
| Amygdala | `arousal_delta` → `arousal` | every firing |
| Cerebellum (future) | `arousal` | large prediction error |
| User-invoked nap/sleep | `mode`; `arousal` and `tonic_reward` reset on nap | wake ↔ napping; wake ↔ sleep |
| Reflection (sleep) | `tonic_reward` | EMA update from emitted `OutcomeLabel { kind: GoalProgress }` |

## Open questions

- **Decay time constants.** Need empirical calibration; biology says seconds to minutes for arousal. Start with arousal half-life ~30s; tune.
- **Granularity.** Single global bus, or per-domain (per active task / channel)? Default: single global bus. Revisit if naomi runs multiple parallel projects with conflicting affective states.
- **Snapshot frequency.** Every cycle is fine. If cycles get cheap (sub-100ms), throttle.

## Future

- **Automatic nap/sleep triggering** — flip `mode` based on `context_pressure`, idle detection, or queue depth (RAS analog). v1 keeps these user-invoked.
- **More channels** as components are added (e.g., a `confidence` channel from the cerebellum, a `mood` channel separate from arousal).
- **Recent-error-rate** as a derived channel if any wake-time consumer needs it; computed from a window of trace events rather than maintained as standing state.
