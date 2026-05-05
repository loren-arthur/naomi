# SHY Pruner

Synaptic homeostasis hypothesis analog (`docs/brain.md:104`). Global proportional **salience decay** over hippocampus retrieval scores — the forgetting mechanism. Does **not** destroy content.

> Decay rate is tunable. See [../tunables.md](../tunables.md).

## Purpose

Without salience decay, the hippocampus retrieval index bloats over a long-lived agent's lifetime. Retrieval gets noisy. Stale memories surface alongside relevant ones. The system stops being able to surface new things because old patterns dominate.

**Critical: SHY decays retrieval salience, not content.** Naomi's hippocampus is photographic; raw episode content is preserved at full fidelity forever. What SHY decays is *how easily things surface in retrieval*, not whether they exist. "Forgetting" = losing easy access, not losing data. Biologically realistic and consistent with how human memory actually works.

SHY: in biology, sleep performs a global proportional renormalization — weak synapses prune, strong ones survive (`docs/brain.md:104`). naomi's analog: sleep applies a small decay to retrieval salience scores across the hippocampus index. Anything that has been reinforced (re-retrieved, re-referenced by the planner, labeled high-impact by reflection) survives; anything not reinforced gradually loses retrieval priority.

The two views of consolidation (selective replay-driven strengthening + global down-selection) coexist. Reflection-driven training is the strengthening; SHY is the down-selection.

## Inputs

- Hippocampus index (per-episode `replay_priority` and any auxiliary salience scores).
- Configuration: decay rate.

## Outputs

- Decayed retrieval scores across the hippocampus index.
- A `PruneResult` event with counts (how many episodes had their priority decayed below the surface threshold).

## Decay rule

Per sleep cycle, every episode's `replay_priority` is multiplied by `SHY_HIPPO_DECAY` (a value < 1, e.g., 0.95). Reinforcement from wake usage and reflection labels (high `GoalProgress` or high amygdala valence) is added back as a positive bump. Net effect: episodes that stay relevant retain priority; the rest fade in retrievability without losing content.

There is no threshold-based archiving — content stays in the photographic store regardless of priority. Low-priority episodes are simply harder to surface in top-K retrieval. Explicit search (`deep_recall` when added) still finds them.

## Order in the sleep cycle

```
reflection → training → SHY salience decay
```

SHY runs after reflection and training so that label-driven reinforcement (positive bumps from `GoalProgress` and amygdala labels) is applied first, and the decay then renormalizes against the freshly bumped scores.

## State

Stateless. Reads the index, writes back updated priorities.

## Schema

```rust
struct PruneResult {
    cycle_id: Uuid,
    episodes_decayed: usize,
    episodes_below_surface_threshold: usize,
}
```

## Open questions

- **Whether to run SHY in v1 at all.** Naomi's retrieval space starts small. Until retrieval gets noisy in practice, SHY may have nothing useful to do. Defer-able if the index stays manageable; the doc stays in the architecture as the named mechanism, but the job can be a no-op until needed.
- **Decay rate.** Starting guess in [../tunables.md](../tunables.md). Tune against retrieval-quality observations over many cycles.
- **Reinforcement hysteresis.** A memory that's reinforced and then ignored should decay back, but slowly. How slowly? Tune.
- **User-marked permanence.** Some episodes should never decay ("remember this forever"). Add a `pinned` flag when this is needed.

## Future

- **Adaptive decay rate** based on index size — if the index is getting noisy, decay harder.
- **Selective decay per topic cluster** — a topic naomi rarely uses gets harder decay than one it uses constantly.
- **Forgetting curve calibration:** match human-like memory decay shapes.
- **Forget tool**: explicit user-invoked content destruction (separate from SHY's salience-only effect). Best-effort cascade through hippocampus content + index + summaries + embeddings.
