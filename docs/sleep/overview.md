# Sleep Loop — Overview

Naomi's offline mode. Runs the heavy work the wake loop holds off on: outcome attribution, training, consolidation, and forgetting. Triggered by the scheduler when `context_pressure`, idle, time, or explicit signals demand it.

This is the binding doc; per-component detail lives in sibling files.

## Two offline modes

| Mode | Duration | What runs | Effect |
|---|---|---|---|
| **Nap** | minutes | compaction + persistence; no training | wake resumes shortly |
| **Sleep** | hours | full phases below | `mode` flips; wake yields fully |

Nap is a strict subset of sleep; see [nap.md](nap.md). The rest of this doc is about full sleep.

## Phases of a sleep cycle

```
 1. Trigger          scheduler decides to sleep
 2. Checkpoint       snapshot current state (rollback target)
 3. Replay select    sample episodes by priority + diversity
 4. Reflection       planner reads episode batches with hindsight; emits
                     OutcomeLabels, SchemaSeeds, SkillSeeds, self-preferences
 5. Direct labelers  fill in mechanical labels (MSE, expected vs actual text)
 6. Multi-head train per-component training
 7. Semantic ingest  SchemaSeeds → semantic store
 8. Skill maintain   verify SkillSeeds, dedupe, prune
 9. Salience decay   global proportional downscaling of retrieval scores
10. Hippo archive    TTL + summary; full content preserved in cold storage
11. Validate         held-out eval against new weights
12. Deploy           swap into wake state, or rollback
13. Wake             scheduler flips mode back
```

## Components

| Component | Role | Doc |
|---|---|---|
| Sleep scheduler | When sleep happens; phase transitions; failure recovery | [scheduler.md](scheduler.md) |
| Replay buffer | Episode selection + ordering | [replay_buffer.md](replay_buffer.md) |
| Reflection (planner) | Outcome labeling + schema seeding + skill seeding + self-preferences | [reflection.md](reflection.md) |
| Direct labelers | Mechanical ground-truth labels (MSE, text-match, etc.) | [direct_labelers.md](direct_labelers.md) |
| Multi-head trainer | Per-component training jobs | [multi_head_trainer.md](multi_head_trainer.md) |
| Semantic store | Long-term generalized knowledge | [semantic_store.md](semantic_store.md) |
| Skill library | Composite executable tools | [skill_library.md](skill_library.md) |
| Salience decay (SHY) | Global downscaling of retrieval scores — forgetting via access, not content | [shy_pruner.md](shy_pruner.md) |
| Hippocampus archiver | Hot/cold split for retrieval; full content preserved | [hippocampus_archiver.md](hippocampus_archiver.md) |
| Nap path | Light maintenance (subset of sleep) | [nap.md](nap.md) |

## Cross-cutting principles

1. **One reflector, many roles.** The planner running in reflection mode subsumes outcome detection, schema extraction, and skill seeding. Same model, different prompt templates. See [reflection.md](reflection.md).
2. **Direct labelers for mechanical truth, planner for understanding.** Anything with a hard ground truth (cerebellum MSE, `expected_outcome_text` vs `ExecutorResult`) gets a deterministic labeler. Affective/social/long-horizon outcomes go to the planner.
3. **The amygdala is a training target at sleep, not a labeler.** Its own re-firing on past traces could in principle produce labels for itself, but the planner's reflection covers that role and avoids the bootstrap chicken-and-egg.
4. **Discrete training only.** All weight updates happen at sleep. No online learning during wake.
5. **Deploy gate.** Sleep can produce worse weights. New weights deploy only if they pass a held-out eval; otherwise rollback to checkpoint and log a sleep-failure event.
6. **Forgetting is salience-decay, not content-decay.** Naomi's hippocampus is photographic — content is preserved at full fidelity forever. Salience decay reduces how easily old material surfaces in retrieval; the source data persists. Explicit content destruction is reserved for a user-invoked forget tool.
7. **Three distinct stores, three distinct write paths:**
   - Hippocampus = full-fidelity episode store (photographic; hot/cold split is a retrieval optimization, not a fidelity loss)
   - Semantic store = generalized knowledge
   - Skill library = executable composite tools
8. **Self-improving planner via DPO data.** Reflection produces preference triples (wake choice vs reflection's better choice vs eventual outcome) used for planner fine-tuning.
9. **All numerical values are tunable.** Thresholds, budgets, decay rates, model choices — committed at the structure level, not the parameter level. See [../tunables.md](../tunables.md).

## Reading order

1. [scheduler.md](scheduler.md) — when and how sleep is entered/exited
2. [replay_buffer.md](replay_buffer.md) — what gets replayed
3. [reflection.md](reflection.md) — the planner's role in sleep (the big one)
4. [direct_labelers.md](direct_labelers.md) — the cheap mechanical labels
5. [multi_head_trainer.md](multi_head_trainer.md) — what actually gets fine-tuned
6. [hippocampus_archiver.md](hippocampus_archiver.md) — capacity recovery
7. [nap.md](nap.md) — the light-maintenance subset
8. [semantic_store.md](semantic_store.md), [skill_library.md](skill_library.md), [shy_pruner.md](shy_pruner.md) — long-term stores and forgetting
