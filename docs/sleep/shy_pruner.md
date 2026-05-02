# SHY Pruner

Synaptic homeostasis hypothesis analog (`docs/brain.md:104`). Global proportional **salience decay** — the forgetting mechanism. Prevents indefinite retrieval-cruft. Does **not** destroy content.

> Decay rates are tunable. See [../tunables.md](../tunables.md).

## Purpose

Without salience decay, the semantic store, skill library, and hippocampus retrieval index bloat. Retrieval gets noisy. Stale beliefs persist in retrieval. The system stops being able to surface new things because old patterns dominate.

**Critical: SHY decays retrieval salience, not content.** Naomi's hippocampus is photographic; raw episode content is preserved at full fidelity forever (see [hippocampus_archiver.md](hippocampus_archiver.md)). What SHY decays is *how easily things surface in retrieval*, not whether they exist. "Forgetting" = losing easy access, not losing data. Biologically realistic and consistent with how human memory actually works.

SHY: in biology, sleep performs a global proportional renormalization — weak synapses prune, strong ones survive (`docs/brain.md:104`). naomi's analog: sleep applies a small decay to retrieval-relevant weights in the semantic store / skill library / hippocampus index, then archives anything below a floor (still preserved, just deprioritized in retrieval).

The two views of consolidation (selective replay-driven strengthening + global down-selection) coexist. Reflection-driven training is the strengthening; SHY is the down-selection.

## Inputs

- All persistent stores: semantic store, skill library, hippocampus index.
- Configuration: per-store decay rate, prune threshold.

## Outputs

- Decayed confidence / importance scores across stores.
- Removed entries (archived, not hard-deleted, so it's reversible).
- `PruneResult` event with counts.

## Per-store rules

| Store | Score | Decay | Floor action |
|---|---|---|---|
| Semantic store | `confidence` per entry | `SHY_SEMANTIC_DECAY` per cycle | Below `SHY_FLOOR` → archive (still photographic; salience-only effect) |
| Skill library | `success_rate × recency_factor` | `SHY_SKILL_DECAY` on recency factor | Below floor → mark inactive (not removed; revivable by reinforcement or new SkillSeed) |
| Hippocampus | `replay_priority` per episode | `SHY_HIPPO_DECAY` per cycle | Hands off to [hippocampus_archiver.md](hippocampus_archiver.md), which moves to cold storage with summary; full-fidelity content preserved |

Reinforcement (from reflection / wake usage) raises the score; SHY lowers it. Net effect over time: things that stay relevant remain easy to find; things that don't fade in retrievability without losing content.

## Order in the sleep cycle

```
... reflection → labeling → training → semantic ingest → skill curation → SHY → hippo archiver ...
```

SHY runs *after* ingest and curation so that newly added entries don't immediately get decayed.

## State

Stateless. Reads stores, writes back.

## Schema

`PruneResult`:
```rust
struct PruneResult {
    cycle_id: Uuid,
    semantic_decayed: usize,
    semantic_archived: usize,
    skills_decayed: usize,
    skills_inactivated: usize,
    hippo_priority_decayed: usize,
}
```

## Open questions

- **Decay rates.** Starting guesses in [../tunables.md](../tunables.md). Tune against eval performance over many cycles — too aggressive → things get hard to find; too lenient → cruft accumulates in retrieval.
- **Reinforcement hysteresis.** A claim that's reinforced and then ignored should decay back, but slowly. How slowly? v2: configurable per-store.
- **User-marked permanence.** Some entries should never decay (user said "remember this forever"). Add a `pinned` flag.
- **Archive, never delete.** Already a commitment: SHY only affects salience. Deletion is reserved for a future explicit user-invoked forget tool.

## Future

- **Adaptive decay rates** based on store growth — if the semantic store is getting noisy, decay harder.
- **Selective decay per cluster** — a topic naomi rarely uses gets harder decay than one it uses constantly.
- **Forgetting curve calibration:** match human-like memory decay shapes for naturalness.
- **Reinforcement-learned decay:** the decay rate itself becomes a learned parameter optimized against eval performance.
