# Sleep Loop — Overview

Naomi's offline mode. Runs the heavy work the wake loop holds off on: outcome attribution, training, salience decay, and trace → memory consolidation.

This is the binding doc; per-component detail lives in sibling files.

## Two offline modes

| Mode | Duration | Triggered by | What runs | Effect |
|---|---|---|---|---|
| **Idle / Nap** | seconds–minutes | 5 min of no chat input, or explicit `take_nap` | Three tiers of consolidation (below). Interruptible: a chat line drops the in-flight pass. | Wake resumes on the same state |
| **Sleep** | hours | Explicit `start_sleep` | Reflection over batches with hindsight, training, salience decay, deploy. | `mode` flips; wake yields fully |

Both are interleaved with wake; nap doesn't reset Tier 1/2 in the knowledge-engine setup (the conversation thread is the unit of curation, not the unit of consolidation).

## Three tiers of idle consolidation

```
 last chat input + 5 min  →  pump fires run_idle_consolidation:
 ┌─────────────────────────────────────────────────────────────┐
 │ Tier 1  hippo labeling                                      │
 │   refined episode summaries, tags, entities, relations      │
 │   one planner call over the recent thread                   │
 │   improves retrieval the moment it lands                    │
 │   cancels on wake_notify                                    │
 ├─────────────────────────────────────────────────────────────┤
 │ Tier 2  reflection labels                                   │
 │   planner-as-judge over cycles old enough to have hindsight │
 │   emits OutcomeLabel + PlannerPreference + JudgmentDivergence│
 │   one batch = one planner call (heavier)                    │
 │   cancels on wake_notify (per-batch)                        │
 ├─────────────────────────────────────────────────────────────┤
 │ Tier 3  trace → memories  (just landed; not field-tested)   │
 │   heuristic walks trace into "interesting windows":         │
 │     - group contiguous cycles by thread_id                  │
 │     - drop windows whose peak salience < 0.15               │
 │     - drop windows older than last_consolidation stamp      │
 │     - keep at most 3 windows per pass, newest first         │
 │   for each window: planner is asked, with the memory-       │
 │   writing tool surface (write_file, edit_file, link,        │
 │   unlink, delete_file), to produce 0–3 edits                │
 │   each call dispatches through the same cap-std + corpus-   │
 │   indexer path the wake cycle uses                          │
 │   cancels on wake_notify                                    │
 │   advances last_consolidation stamp regardless of result    │
 └─────────────────────────────────────────────────────────────┘
```

Triggers in v1: idle (5 min after last chat input), and explicit `take_nap`. End-of-session is implicit (it's just a long idle). End-of-doc-read (consolidate immediately when an inbox doc hits EOF) is **deferred**.

Tier 3's window-selection floor is a handcrafted heuristic — a known training target per `feedback_naomi_heuristics_are_training_targets`. Long-term, window selection should ride on amygdala Δ + planner judgment. The floor is the v1 substrate.

## Phases of a full sleep cycle

```
 1. Trigger          start_sleep tool call
 2. Pause children   supervisor stops planner + embedder so the
                     trainer can claim VRAM
 3. Reflection       planner reads trace batches with hindsight;
                     emits OutcomeLabels (GoalProgress / Valence /
                     Arousal / Novelty / InterruptShouldHaveBeen)
                     and PlannerPreferences (DPO data)
 4. Train             planner DPO from PreferencePairs (LoRA);
                     amygdala trunk + heads from OutcomeLabels
                     (full-param trunk fine-tune; LoRA is the
                     planner's only)
 5. Salience decay   global proportional downscaling of hippocampus
                     retrieval scores
 6. Deploy            new weights swap into wake state unconditionally
                     (no eval gate — see "individuality not excellence")
 7. Resume children  supervisor brings planner + embedder back up
 8. Wake              mode flips back; pump resumes
```

Components no longer present as separate concerns:

- **Outcome detector** = reflection (planner judges, semantically)
- **Direct labelers** = none. RPE is a planner judgment, not a text-match
- **Schema / skill seeding** = deferred; not run in v1
- **Scheduler** = user invocation + idle timer
- **Replay buffer** = a query over the trace + corpus episodes mirror, not a stateful component
- **Hippocampus archiver** = none. Embedding happens at write; cold/hot retrieval is a future optimization

## Components

| Component | Role | Doc |
|---|---|---|
| Reflection (planner) | Outcome labeling + DPO data + amygdala labels for past traces | [reflection.md](reflection.md) |
| Trainer | Planner DPO (LoRA) + amygdala trunk + heads (full-param) | [multi_head_trainer.md](multi_head_trainer.md) |
| Salience decay (SHY) | Global downscaling of retrieval scores | [shy_pruner.md](shy_pruner.md) |
| Tier 3 consolidation | Trace → curated memories via planner; lives in [agent/src/consolidation.rs](../../agent/src/consolidation.rs) | (no per-doc page yet) |
| Nap path | Wraps the three tiers above as the user-invoked entry point | [nap.md](nap.md) |

## Cross-cutting principles

1. **One reflector, many roles.** The planner running in reflection mode produces all wake-time labels — RPE per step, amygdala-supervised valence/arousal/novelty, interrupt-should-have-been, DPO preferences, AND Tier 3 memory edits. Same model, different prompt template (`system_consolidation.txt` for Tier 3).
2. **No mechanical labelers.** RPE is "did this step achieve its stated reason" — semantic, not deterministic.
3. **The amygdala is a training target at sleep, not a labeler.**
4. **Discrete training only.** All weight updates happen at sleep. No online learning during wake (RND novelty is the one scalar exception).
5. **No deploy gate.** New weights deploy unconditionally. Sleep can produce regressions on some tasks while improving others — the goal is *individuality*, not benchmark performance.
6. **Forgetting is salience-decay, not content-decay.** The hippocampus and corpus disk are photographic.
7. **One memory store + one knowledge corpus.** Hippocampus (raw episodes) and corpus (curated memories under `~/naomi/memories/`). No separate semantic store, no skill library.
8. **Self-improving planner via DPO data.** Reflection produces preference triples over `(action + reason)` tuples — naomi learns to *justify well*, not just to act well.
9. **Tier 3 writes flow through the same path as wake writes.** No backdoor. Cap-std capability + corpus indexer + best-effort embedder. Failures log and continue.
10. **All numerical values are tunable.** See [../tunables.md](../tunables.md).

## Reading order

1. [reflection.md](reflection.md) — the planner's role in sleep (the big one)
2. [multi_head_trainer.md](multi_head_trainer.md) — what actually gets fine-tuned
3. [shy_pruner.md](shy_pruner.md) — salience decay
4. [nap.md](nap.md) — idle entry point for the three-tier consolidation
