# Sleep Scheduler

Decides when sleep happens, manages phase transitions, handles failure and recovery.

## Purpose

Sleep is expensive and disruptive — wake yields fully. The scheduler decides when the cost is justified, drives the phases in order, and provides a safe rollback if anything in the cycle fails.

## Triggers

| Trigger | Source | Notes |
|---|---|---|
| `context_pressure > 0.95` | Neuromod bus | Hard yield; nap couldn't free enough headroom |
| Idle threshold | No `Observation` for N minutes | Quiet window — good time to do heavy work |
| Time-based | Configurable schedule (e.g., daily 03:00) | Circadian analog |
| Explicit | User or admin command | Manual run |
| Trace volume | Untrained-trace event count above threshold | Backlog of events accumulating |

The scheduler picks the highest-priority trigger and starts the cycle. Multiple triggers don't queue; one cycle handles whatever has accumulated.

## Phase transitions

```
                  ┌────────────────┐
                  │     Wake       │
                  └────────┬───────┘
                           │ trigger fires
                           ▼
                  ┌────────────────┐
                  │  Checkpoint    │ ──── failure ──┐
                  └────────┬───────┘                │
                           ▼                        │
              ┌────────────────────────┐            │
              │  Phases 3–10 (work)    │ ── failure ┤
              └────────┬───────────────┘            │
                       ▼                            │
              ┌────────────────┐                    │
              │  Validate      │ ── eval fail ──────┤
              └────────┬───────┘                    │
                       ▼                            │
              ┌────────────────┐                    │
              │  Deploy        │                    │
              └────────┬───────┘                    │
                       ▼                            ▼
              ┌────────────────┐         ┌────────────────────┐
              │     Wake       │ ◄────── │  Rollback to ckpt  │
              └────────────────┘         └────────────────────┘
                                         (log SleepFailure event)
```

## Checkpoint contents

Snapshot before any destructive work:
- Current model weights for every component being trained.
- Working memory state (the wake loop should resume from this).
- Hippocampus index state (so archival is reversible).
- Semantic store / skill library snapshots.
- Trace cursor: which events have been consumed by this cycle.

Stored on disk; tagged with cycle ID and timestamp. Simple file copies are fine; incremental snapshots are an option later.

## Failure handling

Any phase can fail (OOM during training, network blip on a tool eval, malformed trace event). Policy:
- **Pre-deploy failures:** rollback to checkpoint, log a `SleepFailure` event with phase + reason, return to wake. The cycle is wasted but state is intact.
- **Validation failure:** new weights don't pass the held-out eval. Rollback weights to checkpoint, *but* keep mechanical work (hippocampus archival, label writes) since those are independent. Log `SleepValidationFailure`.
- **Deploy failure:** rare (filesystem / atomicity). Treat as pre-deploy; rollback everything.

## Wake handoff

On exit:
1. Confirm new weights / state are in place (or rolled back).
2. Flip `mode` to `Wake`.
3. Reset `context_pressure` (the bus recomputes from new occupancy).
4. Wake loop resumes from the working memory checkpoint.

## State

```rust
struct SleepCycle {
    cycle_id: Uuid,
    started_at: Instant,
    phase: Phase,
    checkpoint_path: PathBuf,
    trace_cursor: TraceCursor,    // events from..to this run
    phase_results: HashMap<Phase, PhaseResult>,
}

enum Phase {
    Triggered, Checkpointing, ReplaySelecting, Reflecting,
    DirectLabeling, Training, Archiving, Validating, Deploying, Done,
}

enum PhaseResult { Ok(Stats), Skipped(String), Failed(Error) }
```

## Open questions

- **Concurrent triggers.** If `context_pressure` fires mid-sleep (impossible — wake is paused), or right as one cycle ends? One cycle at a time; queued triggers are coalesced.
- **Partial sleep.** Can the scheduler skip phases when state allows? E.g., if no new high-priority episodes since last cycle, skip training. Useful but adds complexity.
- **Time bounds.** Should sleep have a hard timeout? Yes — `SLEEP_HARD_TIMEOUT`; if not done, save partial progress and roll back rest.
- **Multi-instance coordination.** Single-naomi assumption.

## Future

- Adaptive scheduling: learn when sleep is most productive (which times of day yield the largest evals improvements).
- Partial / incremental sleep that doesn't yield wake fully — finer-grained nap escalations.
- Predicted-cost scheduling: estimate compute cost of a cycle from queue depth before running.
