# Nap

Inter-task ephemeral-state reset. Disjoint from sleep — different job, not a subset.

## Purpose

Between tasks, naomi should not carry over: the prior task's primed context (Tier 1), pattern-matched retrievals from the prior task (Tier 2), or elevated arousal / running reward state from the prior task. A nap clears all of those so the next task starts on a clean slate.

Long-term stores (hippocampus, trace, weights) are untouched. Nothing is lost — the trace and hippocampus still hold everything that just happened. The reset is purely ephemeral wake state.

Biological analog: not a power nap (those consolidate). Closer to "stepping out of the room and coming back" — a contextual reset between conversational or task scopes.

## Trigger

User-invoked in v1. No automatic threshold. The user signals "we're done with that task" and naomi naps before the next task begins.

Future automatic triggers (not v1): planner-emitted "task complete" signal, `context_pressure` over a threshold, or idle detection.

## Phases

```
1. Trigger          user invokes nap
2. Pause wake       finish the current cycle, hold the next observation
3. Reset             clear ephemeral state (see table below)
4. Resume wake      flip mode back to Wake
```

No training, no labeling, no compaction. Anything that touches model weights or long-term storage is sleep, not nap.

## Reset operations

| Target | Action |
|---|---|
| `WorkingMemory.active_plan` | clear |
| `WorkingMemory.cursor` | reset to 0 |
| `WorkingMemory.recent_outcomes` | clear |
| `WorkingMemory.retrieved` (Tier 2) | clear |
| `WorkingMemory.conversation` | clear |
| `WorkingMemory.current_observation` | clear |
| `NeuromodSnapshot.arousal` | reset to `AROUSAL_BASELINE` |
| `NeuromodSnapshot.tonic_reward` | reset to `TONIC_REWARD_BASELINE` |
| Hippocampus, trace, model weights | **untouched** |

## Inputs / outputs

- **In:** current `WorkingMemory`, current `NeuromodSnapshot`.
- **Out:** cleared `WorkingMemory`, reset `NeuromodSnapshot`.
- **Trace:** `WorkingMemoryUpdate` events for the resets; a `NapStart` and `NapEnd` event bracketing.

## Failure handling

Nap is mechanically trivial — a few field assignments. There's no LM call to fail, no I/O beyond the trace write. The only failure mode is a crash mid-reset; recovery on restart proceeds as normal (latest checkpoint + JSONL replay).

## State

Stateless. Each nap reads current state and rewrites it.

## Open questions

- **Conversation continuity across naps.** If the user genuinely wants to revisit the prior task, the conversation is gone from Tier 1 — the planner has to retrieve it from the hippocampus. Acceptable in v1 (the trace is photographic; retrieval works), but we should watch whether explicit "let me clear my head" feels natural to invoke.
- **Partial nap.** Should there be a finer-grained reset that clears only the active plan + recent outcomes but keeps Tier 2 retrievals warm? Probably not in v1 — adds a knob with no clear justification yet.
- **Automatic triggering signals.** Planner-emitted "task complete" is the most plausible candidate; design later, not now.

## Future

- **Automatic nap triggers** based on planner signals, idle, or pressure.
- **Pre-nap snapshot** so the user can restore the prior task's context if they say "actually, let's go back to that."
