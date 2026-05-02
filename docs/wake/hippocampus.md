# Hippocampus

Episodic store. Append-only trace + retrieval index. Two read modes: cheap baseline auto-retrieval (every cycle) and deep recall (planner-invoked tool).

## Purpose

1. **Photographic permanent record** of every wake event for sleep-time consolidation and training. Every observation, every event, every conversation turn is preserved at full fidelity, forever (subject only to a future user-invoked forget tool). "What did I say two weeks ago?" → exact transcript retrievable.
2. **Cheap baseline retrieval** that fires on every observation; results promote to WM Tier 2.
3. **Deep recall** as a planner-callable tool when the planner explicitly wants to dig ("have I solved this before?", "when did this user last get angry?"); results also promote to WM Tier 2.

The hippocampus is Tier 3 in the three-tier memory model (see [overview.md](overview.md) and [working_memory.md](working_memory.md)). Only retrieval results enter the planner's context — never the full store.

## Inputs (write path)

- Trace events from every component (see [trace.md](trace.md) for full schema).
- Each event tagged with `cycle_id`, `timestamp`, `parent_id`.

## Inputs (read path — baseline auto-retrieval)

- Current `Observation` (every cycle).
- Top-K retrieval against the episode index. K small (e.g., 5).

## Inputs (read path — deep recall)

- Planner-issued query string.
- May involve multiple search passes, semantic chaining, larger K.
- Logged as a `ExecutorCall { kind: Internal, tool: "deep_recall" }`.

## Outputs

- **Write:** persistence ack; computed `replay_priority = f(|valence|, novelty)` cached on the episode.
- **Baseline retrieval:** top-K episode summaries with relevance scores; promoted to WM Tier 2 (refresh if already present).
- **Deep recall:** same shape, larger K, planner-driven; can request the full original episode payload (not just the summary), at the cost of more tokens. Also promotes to Tier 2.

## State

- Episode store (append-only).
- Embedding index (vector + metadata).
- Per-episode cached `replay_priority` for sleep-time selection.

## What is an "episode"

Granularity decision: an episode = a full wake cycle, indexed by its opening `Observation` and including all child events up to `CycleEnd`. This gives the retrieval a coherent unit (input → plan → outcome) and makes sleep-time replay straightforward.

## Embedder

Dedicated to the hippocampus — not shared with the amygdala (which runs a streaming SSM trunk; see [amygdala.md](amygdala.md)). The hippocampus needs single-vector encodings of episodes and queries; the amygdala needs sequence modeling. Different problems, different models.

Default: `bge-m3` or current successor — multilingual, dense + sparse + ColBERT-style multi-vector heads from one model, Apache 2.0. Q8 quantization keeps it ~350 MB resident. Strong on retrieval benchmarks. Specifics in [../local_stack.md](../local_stack.md).

## Episode summarizer

Computed by the **planner via a structured tool call at `CycleEnd`** — not a separate summarizer model and not the amygdala. Inputs: full cycle trace. Outputs: 2-3 sentence summary plus tags. Cost: a few hundred tokens of generation per cycle. Reuses the planner that's already loaded; no second LM required.

## Index structure

Generative Agents-style triple as a baseline (`docs/brain.md:209`):

```
relevance_score = RECENCY_WEIGHT_α · recency
                + IMPORTANCE_WEIGHT_β · importance
                + SIMILARITY_WEIGHT_γ · similarity

where:
  recency    = decay function over time since episode
  importance = |valence| from the cycle's amygdala outputs
  similarity = embedding distance between query and episode summary
```

`importance` falls out cleanly because the amygdala already emits `valence` — no separate importance scorer needed. Weights are tunable; see [../tunables.md](../tunables.md).

## Learned re-ranker

The hand-tuned `α / β / γ` are the v1 baseline. The score function is a per-component RL target: every retrieval is logged to the trace, and reflection emits a per-episode usefulness label (was it referenced by the planner? did the eventual outcome confirm relevance?). A small MLP

```
score_learned = MLP(query_embedding, episode_embedding, recency, |valence|, novelty)
```

trains on those labels at sleep, replacing the hand-tuned weights once it consistently beats them on held-out eval. Same multi-head trainer that handles the amygdala heads — no new sleep infrastructure.

## Behavior

**Write path:**
1. Receive trace event.
2. Append to episode store under its `cycle_id`.
3. On `CycleEnd` (or equivalent boundary), compute episode summary, embed it, add to index, compute and store `replay_priority`.
4. Affective events (`AmygdalaInput`, `AmygdalaCandidate`) update the importance score for the parent episode incrementally.

**Baseline retrieval:**
1. Embed the current observation.
2. Score candidate episodes by the weighted triple above.
3. Return `BASELINE_RETRIEVAL_K` episodes.

## Storage

- JSONL append-only log per day for raw events.
- SQLite for metadata + episode index.
- Embeddings: in-memory FAISS or sqlite-vec; switch to a dedicated vector DB if scale demands it.

## Open questions

- **Index update cadence.** Per event vs. per cycle vs. batched. Default: per cycle, on `CycleEnd`.
- **TTL / archival.** When does an episode age out of the hot index? Sleep-cycle problem; defer.
- **Query format for baseline retrieval.** Just the observation embedding, or a richer query that includes working memory? Default: observation embedding; may add WM context if recall quality is poor.
- **Re-ranker handoff criterion.** Concrete eval delta required to swap the learned re-ranker in for the hand-tuned weights. Default: hold-out improvement on a fixed eval set across two consecutive sleep cycles.

## Future

- **Deep recall as a planner-callable tool** with semantic chaining and multi-hop retrieval.
- **Sleep-time replay:** stream high-priority episodes to the multi-head trainer.
- **Schema extraction:** derive semantic-store entries from clusters of related episodes (REM-style integration).
- **Awake SWR analog:** a fast offline "tag for replay" pass that runs during quiet wake periods, not just full sleep.
