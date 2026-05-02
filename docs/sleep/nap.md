# Nap

Light maintenance. Strict subset of full sleep — no training, no consolidation, no schema work. Frees enough context that wake can keep running.

## Purpose

`context_pressure` rises during a long wake session. A nap brings it back down without paying the full cost of sleep. Wake can resume in minutes.

Biological analog: a power nap. Recovers attention and consolidates very recent material; doesn't do the heavy restorative work of full sleep.

## Trigger

Scheduler enters nap when `context_pressure` is in the [0.7, 0.95) band, on a quiet moment (no in-flight tool call). Above 0.95 escalates straight to sleep.

## Phases

```
1. Trigger          context_pressure trips threshold
2. Pause wake       finish the current cycle, hold the next
3. Compact          conversation buffer summarized; old recent_outcomes collapsed
4. Persist          flush hippocampus writes; refresh embedding index
5. Resume wake      flip mode back to Wake; context_pressure recomputes lower
```

No training, no labeling, no schema work. Anything that touches model weights is sleep, not nap.

## Compaction operations

| Target | Action |
|---|---|
| `WorkingMemory.conversation.messages` | Collapse oldest messages (above the buffer cap) into `conversation.summary` via a small-LM call |
| `WorkingMemory.recent_outcomes` | Drop oldest, summarize tail into `notes` if relevant |
| `WorkingMemory.notes` | If notes have ballooned, summarize |
| Hippocampus write queue | Flush pending writes; rebuild any cached indexes |
| Embedding index | Refresh / repack to reclaim space |

The compaction LM should be small (Haiku-class). Default summary prompt: "Compress the following messages preserving any commitments, preferences, and unresolved questions."

## Inputs / outputs

- **In:** current `WorkingMemory`, hippocampus state, `NeuromodSnapshot`.
- **Out:** updated `WorkingMemory` (compacted), updated hippocampus indexes.
- **Trace:** `WorkingMemoryUpdate` events for the compaction; a `NapDone` event at the end.

## Failure handling

Naps are simple enough that failures are rare. If summarization fails (LM error), drop oldest messages without summarizing — the trace still has them, so nothing is lost. Log a `NapFailure` event.

## State

Stateless across naps; each nap reads current state and rewrites it.

## Open questions

- **Compaction summary quality.** A bad summary loses important context. Spot-check by occasionally including the summary + recent messages in a reflection batch and asking the planner if anything was lost.
- **Backpressure.** If observations arrive while napping, queue or drop? Default: queue (bounded), drop the oldest if the queue overflows.
- **Frequency cap.** Avoid pathological nap-loops (compact, immediately re-fill, compact again). Minimum interval between naps; if pressure stays high, escalate to sleep.

## Future

- **Smart compaction:** use the planner (when context allows) to do better summarization than a small LM.
- **Hippocampus mini-replay during nap:** an "awake SWR" analog that does a tiny bit of consolidation without full sleep.
- **Per-channel compaction:** compact email-channel conversation harder than active chat conversation.
