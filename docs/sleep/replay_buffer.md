# Replay Buffer

Selects which episodes get replayed during a sleep cycle, in what order, and as part of what batches.

## Purpose

Reflection and training are expensive — we cannot reflect on every episode every cycle. The replay buffer picks the highest-leverage episodes (the ones the system can learn most from), balances them for diversity, and packages them for the consumers downstream.

Biological analog: hippocampal sharp-wave ripples replay tagged sequences during SWS (`docs/brain.md:91`). Awake SWRs already tag candidates at write time (`replay_priority` per episode); the replay buffer is the consumer of that tagging.

## Inputs

- Hippocampus episode index (with cached `replay_priority` per episode).
- Trace cursor from the scheduler: events `[last_cycle_cursor, current_cycle_cursor)`.
- Sampling configuration: batch size, diversity weighting, max cycle budget.

## Outputs

- A `ReplaySchedule`: ordered batches of episodes for the reflection pass.
- A budget hint per batch (how many tokens worth of context the planner can spend).

## Selection strategy

Three signals, weighted (see [../tunables.md](../tunables.md)):

```
sample_weight = REPLAY_PRIORITY_WEIGHT_α · replay_priority
              + AGE_INVERSE_WEIGHT_β · age_inverse
              + DIVERSITY_WEIGHT_γ · diversity_term
```

`replay_priority` was already computed by the hippocampus on write as `f(|valence|, novelty)`. Diversity is computed at sample time (penalize episodes too similar to others already in the batch).

Also include a `UNIFORM_TAIL_FRACTION` of uniform-random samples so episodes that scored low at write time still occasionally get reviewed — the wake-time amygdala may have been wrong about importance.

## Batch construction

The reflection pass takes batches, not single episodes. A batch:
- Is built around `BATCH_SIZE_PRIMARY` high-priority episode(s).
- Includes `BATCH_SIZE_CONTEXT` "context" episodes the planner can compare against (related by similarity, time, or task).
- Fits within `BATCH_TOKEN_BUDGET`.

Batches let the planner do comparative reflection: "this went well; this went badly; what's different?"

## Sampling without replacement (within a cycle)

An episode included in one batch is excluded from later batches in the same cycle. Across cycles, episodes can be replayed multiple times — high-priority episodes get rehearsed more. Each replay applies `REPLAY_COUNT_DECAY` to the episode's effective weight on subsequent cycles, so over-replayed episodes naturally fade.

## State

- Per-cycle: the current `ReplaySchedule`.
- Across cycles: per-episode `replay_count`, last-replayed-at timestamp. Lets us deprioritize over-replayed episodes.

## Schema

```rust
struct ReplaySchedule {
    cycle_id: Uuid,
    batches: Vec<Batch>,
    total_token_budget: usize,
}

struct Batch {
    primary_episode: EpisodeRef,
    context_episodes: Vec<EpisodeRef>,
    token_budget: usize,
}

struct EpisodeRef {
    cycle_id: Uuid,
    replay_priority: f32,
    summary: String,
    full_trace_pointer: TracePointer,
}
```

## Open questions

- **Batch size.** How many episodes per reflection call? Tradeoff: bigger batches see more comparisons; smaller batches stay focused. Starting guess in [../tunables.md](../tunables.md); calibrate against reflection quality.
- **Diversity metric.** Embedding distance, or task-tag-based, or both? Default: embedding distance over episode summaries.
- **Replay-count decay.** Already in tunables; calibrate against eval-set drift.
- **Cold-start.** First few sleep cycles have small history; just replay everything available?

## Future

- Curriculum learning: order batches from easiest to hardest as the cycle progresses.
- Episode synthesis: combine related episodes into a single longer narrative for reflection.
- Counterfactual replay: reflection on hypothetical alternative trajectories ("what if the planner had chosen the other candidate?").
