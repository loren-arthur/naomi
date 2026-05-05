# Sleep Loop — Overview

Naomi's offline mode. Runs the heavy work the wake loop holds off on: outcome attribution, training, and salience decay.

This is the binding doc; per-component detail lives in sibling files.

## Two offline modes

| Mode | Duration | What runs | Effect |
|---|---|---|---|
| **Nap** | seconds | Inter-task reset: clear Tier 1 + Tier 2; reset `arousal` and `tonic_reward` to baseline. Long-term stores untouched. | Wake resumes on a clean slate |
| **Sleep** | hours | Phases below. | `mode` flips; wake yields fully |

Both are user-invoked. Nap is *not* a strict subset of sleep — they have disjoint jobs (nap = clear ephemeral state, sleep = train and label). See [nap.md](nap.md). The rest of this doc is about full sleep.

## Phases of a sleep cycle

```
 1. Trigger          user invokes sleep
 2. Checkpoint       snapshot current state (rollback target if training crashes)
 3. Reflection       planner reads trace batches with hindsight; emits
                     OutcomeLabels (GoalProgress / Valence / Arousal / Novelty
                     / InterruptShouldHaveBeen) and PlannerPreferences (DPO data)
 4. Train             two jobs: planner DPO from PlannerPreferences,
                     amygdala heads from matching OutcomeLabels
 5. Salience decay   global proportional downscaling of hippocampus retrieval scores
 6. Deploy            new weights swap into wake state unconditionally
                     (no eval gate — see "individuality not excellence")
 7. Wake              user resumes; mode flips back
```

There is no separate **outcome detector**, **direct labelers**, **schema extractor**, **skill seeder**, **scheduler**, **replay buffer**, or **hippocampus archiver** component. Their jobs are absorbed:

- Outcome detection / labeling = reflection (the planner judges, semantically)
- Direct (mechanical) labelers = none. RPE is a planner judgment, not a text-match
- Schema / skill seeding = deferred; not run in v1
- Scheduler = user invocation
- Replay buffer = a query over the trace ("recent + high replay_priority + diverse"), not a component with state
- Hippocampus archiver = none. Embedding happens at write (CycleEnd `HippoWrite`); content-preserving zstd compaction is disk hygiene; cold/hot retrieval split is a future optimization if retrieval ever gets slow

## Components

| Component | Role | Doc |
|---|---|---|
| Reflection (planner) | Outcome labeling + DPO data + amygdala labels for past traces | [reflection.md](reflection.md) |
| Trainer | Two training jobs (planner DPO, amygdala heads) | [multi_head_trainer.md](multi_head_trainer.md) |
| Salience decay (SHY) | Global downscaling of retrieval scores — forgetting via access, not content | [shy_pruner.md](shy_pruner.md) |
| Nap path | Inter-task ephemeral-state reset (disjoint from sleep) | [nap.md](nap.md) |

## Cross-cutting principles

1. **One reflector, many roles.** The planner running in reflection mode produces all labels — RPE per step, amygdala-supervised valence/arousal/novelty, interrupt-should-have-been, and DPO preferences. Same model, different prompt template. See [reflection.md](reflection.md).
2. **No mechanical labelers.** RPE is "did this step achieve its stated reason" — semantic, not deterministic. Anything that needs a label needs the planner.
3. **The amygdala is a training target at sleep, not a labeler.** Its own re-firing on past traces could in principle produce labels for itself, but the planner's reflection covers that role and avoids the bootstrap chicken-and-egg.
4. **Discrete training only.** All weight updates happen at sleep. No online learning during wake.
5. **No deploy gate.** New weights deploy unconditionally. Sleep can produce regressions on some tasks while improving others — that's acceptable because the goal is *individuality*, not benchmark performance. Rollback machinery is reserved for training crashes (the checkpoint exists for that), not for "we got worse at task X."
6. **Forgetting is salience-decay, not content-decay.** The hippocampus is photographic — content is preserved at full fidelity forever. Salience decay reduces how easily old material surfaces in retrieval; the source data persists. Explicit content destruction is reserved for a user-invoked forget tool.
7. **One memory store.** Hippocampus only. No semantic store (schemas, if extracted, would land as typed entries in the hippocampus); no skill library (tools are manually added in v1).
8. **Self-improving planner via DPO data.** Reflection produces preference triples over `(action + reason)` tuples — naomi learns to *justify well*, not just to act well, which is what personalization actually means.
9. **All numerical values are tunable.** Thresholds, budgets, decay rates, model choices — committed at the structure level, not the parameter level. See [../tunables.md](../tunables.md).

## Reading order

1. [reflection.md](reflection.md) — the planner's role in sleep (the big one)
2. [multi_head_trainer.md](multi_head_trainer.md) — what actually gets fine-tuned
3. [shy_pruner.md](shy_pruner.md) — salience decay
4. [nap.md](nap.md) — inter-task reset (disjoint from sleep)
