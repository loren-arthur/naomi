# Neuromodulator Bus

Global, slowly-varying state read by every component. Doesn't carry information; modulates *how* downstream computation runs.

> Numerical thresholds and decay rates are tunable. See [../tunables.md](../tunables.md). Inline values are starting guesses.

## Purpose

Cheap-to-copy biology (`docs/brain.md:82`). When global error rate is high, raise temperature. When recent reward is high, extend horizon. When arousal spikes, lower the amygdala's interrupt threshold. A few scalars that shift the system's posture without re-wiring the loop.

The bus is the right place for "global hyperparameters as a function of state."

## Channels

| Channel | Source | Effect on downstream |
|---|---|---|
| `arousal` | bumped by `arousal_delta` from amygdala and cerebellum prediction error; decays toward baseline | planner temperature / exploration; planner engagement threshold (low arousal = short-circuit more readily); amygdala interrupt threshold |
| `tonic_reward` | EMA of realized rewards (computed at sleep time; placeholder during wake) | planner time horizon / patience; selector commitment depth |
| `phasic_RPE` | per-event reward prediction error (computed at sleep time) | quiet during wake; consumed by sleep-time training |
| `context_pressure` | computed from current planner-context occupancy (WM + conversation + retrieval + overhead) ÷ planner context window | drives nap/sleep scheduling; modulates planner conciseness |
| `mode` | `Wake \| Napping \| Sleep`; flipped by the nap/sleep scheduler | gates the wake loop; flips ACh-style encoding-vs-consolidation behavior |

## Schema

```rust
struct NeuromodSnapshot {
    arousal: f32,
    tonic_reward: f32,
    phasic_rpe: f32,
    context_pressure: f32,    // 0.0 → 1.0, fraction of planner context used
    mode: Mode,
    snapshot_id: Uuid,
    timestamp: u64,
}

enum Mode {
    Wake,
    Napping,    // light maintenance; brief pause
    Sleep,      // full offline
}
```

## context_pressure thresholds

Bands are named (defaults in [../tunables.md](../tunables.md)):

| Band | Effect |
|---|---|
| below `CONTEXT_PRESSURE_CONCISE` | no action |
| `CONTEXT_PRESSURE_CONCISE` → `_NAP_SOFT` | planner prefers concise outputs |
| `_NAP_SOFT` → `_NAP_HARD` | schedule a nap on next quiet moment |
| `_NAP_HARD` → `_SLEEP` | force a nap; if it can't free enough, escalate to sleep |
| above `CONTEXT_PRESSURE_SLEEP` | hard yield — complete current cycle, immediately enter sleep |

A nap that successfully compacts conversation and recent_outcomes brings `context_pressure` back down; the channel updates naturally as the bus recomputes occupancy. If a nap can't free enough headroom (e.g., the active plan is itself too large), the scheduler escalates to sleep.

## Behavior

- The bus is a single owned struct held by the orchestrator.
- A `NeuromodSnapshot` is emitted at each cycle start and on significant changes (e.g., a large `arousal_delta`).
- Components read snapshots; they do not write directly. Writes go through a bus controller that applies decay and clipping.
- Decay rules are per-channel (see below).

## Decay rules

| Channel | Behavior |
|---|---|
| `arousal` | exponential decay toward `AROUSAL_BASELINE` with `AROUSAL_HALFLIFE`; clamped to `AROUSAL_MAX` to prevent runaway. |
| `tonic_reward` | exponential moving average over realized rewards (`TONIC_REWARD_HALFLIFE`). |
| `phasic_RPE` | discrete; cleared after consumption. |
| `context_pressure` | recomputed each cycle from actual planner-context occupancy; not a decay process — drops when nap/sleep frees space. |
| `mode` | discrete; flipped by the nap/sleep scheduler. |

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
| Cerebellum | `arousal` | large prediction error |
| Nap/sleep scheduler | `mode`, `context_pressure` | flip wake → napping → wake; or wake → sleep → wake |
| Outcome detector | `phasic_RPE`, `tonic_reward` | offline updates |

## Open questions

- **Decay time constants.** Need empirical calibration; biology says seconds to minutes for arousal. Start with arousal half-life ~30s; tune.
- **Granularity.** Single global bus, or per-domain (per active task / channel)? Default: single global bus. Revisit if naomi runs multiple parallel projects with conflicting affective states.
- **Snapshot frequency.** Every cycle is fine. If cycles get cheap (sub-100ms), throttle.

## Future

- **Sleep cycle scheduling** lives here (RAS analog) — flips `mode` based on time, idle detection, or queue depth.
- **More channels** as components are added (e.g., a `confidence` channel from the cerebellum, a `mood` channel separate from arousal).
- **Modulator-driven plasticity gating** at sleep time — phasic RPE marks which synapses get updated.
