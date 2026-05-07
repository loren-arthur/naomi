# Episode refactor — vocabulary, data model, trace events

Greenfield restructuring of the wake-loop primitives so the unit Naomi
*thinks in* matches the unit she *trains on* matches the unit she
*remembers*. Locked design; sequenced surgery below.

## Motivation

Today's `Cycle` conflates three things:
- the orchestrator's loop iteration (technical primitive),
- the {stimulus, action, outcome} chain (CBT loop unit),
- the hippocampus's write granularity (one summary per loop).

Conflation hurts retrieval and training: a multi-step plan produces one
hippo episode that smears all the steps together, the planner can't
retrieve "what did I do last time on a similar step," and there's no
clean unit to attach reflection labels to.

The CBT analogy makes the right unit obvious. Each Episode is one
**stimulus → recall → thought → action → response** chain, with the
amygdala feeling its way through three points (input, candidate,
outcome). That's the unit reflection labels. That's the unit retrieval
returns. That's the unit DPO trains on.

## Vocabulary

| Concept | Today | New | Notes |
|---|---|---|---|
| Orchestrator loop iteration | `Cycle` / `CycleId` | **`Tick` / `TickId`** | Frees "cycle" for the user-facing meaning |
| {action, reason, result} chain | conflated into `HippoEpisode`-per-cycle | **`Episode` / `EpisodeId`** (new, distinct shape) | The unit Naomi thinks/trains/remembers in |
| Sequence of related episodes (task / conversation arc) | `Thread` / `ThreadId` | **`Thread` (unchanged)** | Field plumbed but currently `None`; future paged-WM/sub-thread routing |

"Episode" today exists in `HippoEpisode` but means "per-cycle summary." Under
the new model `HippoEpisode` becomes an in-store representation of an
`Episode`, one per executed step.

## The Episode struct

```rust
pub struct Episode {
    pub episode_id: EpisodeId,
    pub tick_id: TickId,                   // tick where the ExecutorResult landed
                                            // (= tick where this Episode was written)
    pub tick_id_dispatched: TickId,        // tick where the ExecutorCall was emitted;
                                            // == tick_id for sync, differs for async
    pub thread_id: Option<ThreadId>,       // which thread (None for now)

    // Plan context — ties this episode to its siblings
    pub plan_id: PlanId,                   // which plan this step belonged to
    pub step_index: u32,                   // position within the plan

    // The CBT chain
    pub stimulus_event_id: EventId,        // Observation or prior ExecutorResult
                                            // that this episode responds to
    pub action: Action,                    // tool_name + args
    pub reason: String,                    // step.reason — the planner's "why"
    pub outcome: EpisodeOutcome,           // ok|err + summary + latency

    // Amygdala readouts at three points (CBT loop)
    pub input_signal: AmygdalaSignal,      // how the stimulus felt
    pub candidate_signal: AmygdalaSignal,  // how the candidate action felt (pre-execution)
    pub outcome_signal: AmygdalaSignal,    // how the result felt (NEW — wake-time)

    // Retrieval / consolidation (back-filled at nap/sleep)
    pub summary_text: String,              // composed: "stim X → reasoned Y → did Z → got W"
    pub embedding: Vec<f32>,
    pub tags: Vec<String>,
    pub entities: Vec<EntityRef>,
    pub relations: Vec<RelationRef>,

    // Salience for replay + retrieval
    pub replay_priority: f32,              // f(|input|, |candidate|, |outcome|, novelty)

    // Sleep-derived labels (back-filled by reflection — None at write time)
    pub goal_progress: Option<f32>,        // RPE — semantic, planner-derived
    pub planner_preference: Option<f32>,
    pub redundant_alias_of: Option<EpisodeId>,

    pub original_write_event_id: Option<EventId>,
}

pub enum EpisodeOutcome {
    Ok { summary: String, latency_ms: u64 },
    Err { kind: String, message: String, latency_ms: u64 },
}
```

Three amygdala signals are **first-class fields**, not just trace events
joined post-hoc. Retrieval, training, and salience-eviction read them
directly off the Episode.

## Per-tick trace event order

Two cases now: synchronous tool dispatch (call + result + Episode in one
tick) and asynchronous tool dispatch (call on tick T, result settles on
tick T+k). The Episode lifecycle is identical — it always finalizes
when its `ExecutorResult` lands — but for async the finalization
straddles ticks.

### Sync tool tick (External / Internal kinds)

```
TickStart
Observation                           (chat / tool_result-from-prior / clock / process_status)
AmygdalaReadout(Input)
NeuromodSnapshot
HippoRetrieval
[if plan exhausted or interrupt:]
  PlannerProposal
  AmygdalaReadout(Candidate{idx})     per candidate
  PlanCommit
ExecutorCall (kind=External|Internal)
ExecutorResult                         ← lands inline
AmygdalaReadout(Outcome)               ← closes the CBT loop
EpisodeWrite                           ← carries all three readouts inline
NeuromodSnapshot                       (post-outcome bus state)
[EpisodeBoundary]                      (telemetry, may fire)
TickEnd
```

### Async dispatch tick (Async kind)

```
TickStart
Observation
AmygdalaReadout(Input)
NeuromodSnapshot
HippoRetrieval
[planner block as above]
ExecutorCall (kind=Async{step_index, job_id})  ← spawned, no result yet
                                                  StepState[i] := Pending(job_id)
                                                  Episode partially captured into PendingEpisode
NeuromodSnapshot                       (post-dispatch bus state — input/candidate only)
TickEnd
```

No outcome readout, no `EpisodeWrite` yet. The cycle continues to next
tick; multiple Async dispatches may stack up as concurrent in-flight
jobs.

### Async result-settlement tick

The `ToolResultSensor` drains a `JobCompletion` from the registry mpsc
and emits an `Observation { channel: "tool_result", raw: { job_id, … } }`.
That observation begins the next tick:

```
TickStart
Observation (channel="tool_result", raw.job_id=J)
AmygdalaReadout(Input)                 ← serves dual role: outcome_signal for the
                                          Episode that spawned J, AND input_signal
                                          for any new Episode this tick produces
NeuromodSnapshot
ExecutorResult (job_id=J)              ← reconstructed from JobCompletion.result
EpisodeWrite                           ← finalizes the PendingEpisode keyed on J:
                                          uses captured input/candidate readouts +
                                          this tick's input readout as outcome_signal
HippoRetrieval                         (now with the freshly-written Episode visible)
[planner block — may dispatch the next step or another Async job]
[ExecutorCall(External|Internal) → ExecutorResult → AmygdalaReadout(Outcome) → EpisodeWrite]
   OR
[ExecutorCall(Async) → cursor stays Pending → no EpisodeWrite this tick]
NeuromodSnapshot
[EpisodeBoundary]
TickEnd
```

Note: under async, **a single tick can write the Episode for the *prior*
async dispatch and start a new Episode for the current step** — both
within the same tick. The dual use of the input readout (closing prior
Episode + opening new one) is the only place this gets subtle; the
trace records it as one `AmygdalaReadout(Input)` event whose readout is
applied to two Episodes by ID.

Self-contained-record property still holds: every `Episode` carries its
three readouts inline at write time. There's no cross-event join during
training.

## Trace event-type changes

- `Cycle*` → `Tick*` (CycleId, CycleStart, CycleEnd; `TickStart` is new — currently we just have `CycleEnd`).
- `HippoWrite` → `EpisodeWrite`, schema replaced to match the `Episode` struct.
- `AmygdalaReadoutKind::Outcome` added (sync path) and is also implicitly served by the next tick's `Input` readout when the observation has `channel="tool_result"` (async path — see lifecycle below).
- `HippoConsolidation` → `EpisodeConsolidation` (same role: back-fill summary/tags/entities/relations).
- `HippoRetrieval` keeps its name (the *channel* it queries — the hippocampus — keeps its name).
- `HippoRetrievalAnnotation` keeps its name.
- `EpisodeBoundary` keeps its name; now means "between Episodes within a Thread."
- Sleep events untouched; they reference `episode_id`s which remain meaningful.
- `ExecutorCallKind::Async { step_index, job_id }` already landed alongside the existing `External { step_index }` and `Internal` variants; no change required here.
- `ExecutorResult.job_id: Option<JobId>` already landed; `Some(_)` means async, `None` means sync.

## WM redesign

`WorkingMemory.recent_outcomes: VecDeque<String>` →
`recent_episodes: VecDeque<RecentEpisode>` with **salience-tiered
eviction** instead of FIFO:

```rust
struct RecentEpisode {
    summary: String,
    abs_valence: f32,         // f(|input|, |candidate|, |outcome|)
    tick_age: u32,
}
// Eviction: when at cap, drop the entry minimizing
//   eviction_score = abs_valence - β * recency_bonus
// β tunable. β small → salience dominates. β large → FIFO behavior.
```

Wake-time analogue of `apply_shy_decay`: emotionally significant
episodes hold their slot longer; bland ones roll off first.

The conversation history is a separate ring (already is). Defer
salience-tiering on conversation turns; turns are usually short and
salience is captured by the per-cycle Episode anyway.

## Tool-side fixes (independent, do anytime)

`read_doc.rs::DEFAULT_MAX_BYTES` drops to ~4 KB (~1000 tokens). The
planner pages through with `offset`. The current WM-render byte cap
becomes a defense-in-depth safety net, not the primary bound.

## What this enables for training

The CBT chain becomes addressable. Each Episode is one supervised unit.
The "train every predictor" thesis becomes literal:

| Predictor | Reads | Trained from |
|---|---|---|
| Amygdala input head | Stimulus tokens | `episode.input_signal` ↔ reflection's hindsight valence |
| Amygdala candidate head | Stimulus + candidate action+reason | `episode.candidate_signal` ↔ outcome reality |
| Amygdala outcome head | Stimulus + action + result | `episode.outcome_signal` ↔ reflection's RPE |
| Planner | Stimulus + retrieval + WM | `episode.action` chosen vs. `episode.goal_progress` (DPO over PlannerProposal candidates) |
| Reason head | Stimulus + action | `episode.reason` itself, with goal_progress as weight |
| Selector / OFC | Among candidates, which one | DPO between candidate readouts and outcome reality |

## Implementation order

1. **Trace event types**: add `TickId`, rename `Cycle*`→`Tick*`, add `Episode`/`EpisodeId`,
   add `EpisodeWrite` payload, add `ReadoutKind::Outcome`. Pure type plumbing; zero
   behavior change. Tests catch any broken references.
2. **Cycle → Tick renames**: `cycle.rs::run_cycle` → `run_tick`; emit `TickStart`/`TickEnd`.
3. **Outcome readout**: add the third amygdala call between `ExecutorResult` and
   `EpisodeWrite`.
4. **EpisodeWrite + Hippocampus refactor**: `HippoEpisode` becomes Episode-shaped;
   one write per executed step.
5. **WM `recent_episodes` with salience eviction**.
6. **Recovery rewrite**: replay `EpisodeWrite`s into `recent_episodes`.
7. **Reflection updates**: rename outcome→episode in dataset builders.
8. **Tool-level read_doc_chunk cap** (parallelizable anytime).
9. **Tests**: integration test asserting the new tick-emission ordering;
   new `memory_e2e` for episode-level retrieval.
10. **Wipe `naomi-data/events/`** for greenfield restart.

Each phase is 1–3 hours of careful editing. Total ≈1 day with tests
green throughout.

## Async tool calls — landed surface

The async-tool refactor shipped before the Episode refactor; the
Episode design adapts to it. Concrete surfaces now in tree:

### `ToolKind::Async`

Third variant alongside `External` and `Internal` (`agent/src/executor.rs`).
Default for Python self-editable skills served by the worker. `External`
remains the default for built-in Rust tools that mutate the world
in-cycle; `Internal` for synchronous helpers (e.g. `deep_recall`).

### `JobRegistry`

`agent/src/job_registry.rs`. Tracks in-flight `Async` dispatches.

```rust
JobRegistry::new()                    -> (Arc<Self>, mpsc::Receiver<JobCompletion>)
spawn(tool, args, step_ref)           -> JobId        // returns immediately
kill(job_id)                           -> bool         // races a Notify; future drops
snapshot()                             -> Vec<JobSnapshot>
is_empty()                             -> bool

struct StepRef       { cycle_id: CycleId, step_index: u32 }
struct JobCompletion { job_id, step_ref, result: ExecutorResult }
```

Spawn body uses `tokio::select!` between the tool future and a `Notify`
cancellation token. Tools holding `Child` handles with
`kill_on_drop(true)` (e.g. `PythonTool`) get killed via the future's
drop on cancel.

### `ToolResultSensor`

`agent/src/sensor.rs`. Drains the registry mpsc, emits one
`Observation { channel: "tool_result", raw: { job_id, tool, output, error,
latency_ms, step_index, outcome_text }, source: "job_registry",
sensitivity: Personal }` per completion. Result-as-stimulus: the cycle's
standard observation pipeline takes care of the amygdala consume,
input readout, and (per the design here) the Episode finalization.

### `ProcessStatusSensor`

Periodic snapshot Observation when jobs are in flight. `channel:
"process_status"`, lists `[{ job_id, tool, runtime_s, step_index }]`.
Emits nothing when no jobs are running, so absence is its own signal.
Lets the planner decide whether to wait, dispatch more, or kill.

### `KillJobTool`

Planner-callable tool that takes a `job_id` and delegates to
`registry.kill(job_id)`. `External` kind so it's amygdala-gated at
commit. Intended for "this thing is taking too long / off-track."

### `WorkingMemory.step_states`

```rust
enum StepState { Ready, Pending(JobId), Done }
```

WM tracks per-step state. `apply_plan_commit` reset the vec to
`vec![Ready; plan.steps.len()]`. `next_step()` returns the first
`Ready` step (skips `Pending` and `Done`), so the cycle naturally
advances to the next ready step while async ones run in parallel.
`apply_observation` for `channel="tool_result"` finds the matching
`Pending(job_id)` slot and flips it to `Done`. Orphan completions (job
finished after a replan) are no-ops on `step_states`.

`plan_exhausted` = all states `Done` (not just cursor at end).

### `ExecutorCall.kind` + `ExecutorResult.job_id`

```rust
enum ExecutorCallKind {
    External { step_index: u32 },
    Internal,
    Async { step_index: u32, job_id: JobId },     // already landed
}

struct ExecutorResult {
    tool: String,
    output: Value,
    error: Option<ErrorInfo>,
    latency_ms: u64,
    job_id: Option<JobId>,                         // Some(_) iff this was Async
}
```

### Resolved questions from the original doc

- **Cursor advancement**: at *dispatch* (mark `Pending`), not at result.
  `next_step()` skips `Pending`, so the planner can chain dependent
  steps either by ordering them post-Pending or by relying on plan
  exhaustion.
- **Schedule next step before prior result**: yes. Multiple `Async`
  dispatches on consecutive ticks produce concurrent in-flight jobs.
- **Result ordering**: no FIFO guarantee. Completions race in based on
  whichever job finishes first. The trace's wall-clock + `parent_id`
  preserve causality; reproducibility for sleep training relies on
  trace replay order, not in-tick scheduling.
- **Replan-during-Pending**: the planner can replace the plan while
  jobs are still in flight. The orphan completion lands as a normal
  `tool_result` Observation with no matching `step_states[i]`; WM
  ignores it for step transitions but still consumes it for
  `recent_episodes` / amygdala readout.

## Episode lifecycle under async

### Sync dispatch (External / Internal)

Whole life on one tick. `Episode` is constructed and written on the
same tick as the call. `outcome_signal` comes from
`AmygdalaReadout(Outcome)` taken between `ExecutorResult` and
`EpisodeWrite`. Identical to the synchronous flow described above; the
`Outcome` readout event fires explicitly.

### Async dispatch (Async)

Life spans two ticks (or more, if other ticks pass between dispatch
and result):

**Dispatch tick (T):**
- After `PlanCommit`, the cycle calls `JobRegistry::spawn(...)` and
  emits `ExecutorCall(kind=Async{step_index, job_id})`.
- WM creates a `PendingEpisode` (new lookaside structure, see below)
  keyed by `job_id` carrying everything needed to finalize an Episode
  later: `tick_id_dispatched`, `stimulus_event_id`, `plan_id`,
  `step_index`, `action`, `reason`, `input_signal`, `candidate_signal`.
- `step_states[step_index] := Pending(job_id)`.
- No `EpisodeWrite` this tick.

**Settlement tick (T+k):**
- `ToolResultSensor` drains a `JobCompletion`, surfaces it as
  `Observation { channel: "tool_result", raw.job_id: J }`.
- The cycle's standard `AmygdalaReadout(Input)` taken on this
  observation **doubles as the outcome readout** for the async
  Episode whose dispatch produced J. Same readout, two semantic roles.
- `ExecutorResult` is emitted into the trace from the captured
  `JobCompletion.result` (with `job_id: Some(J)`).
- The cycle looks up the `PendingEpisode` keyed on J in WM, fills in
  `outcome_signal` (= this tick's input readout), composes
  `summary_text`, computes `replay_priority`, and writes the Episode.
- `step_states[J's step] := Done`.
- The same input readout *also* serves as `input_signal` of any new
  Episode that this tick begins (the planner sees the result, may
  dispatch the next step, that new step opens a new Episode).
- `PendingEpisode` for J is dropped.

The dual-role input readout is the one place async breaks the
tidy "every Episode has its own three readouts" model: T+k's input
readout populates the prior Episode's `outcome_signal` *and* the new
Episode's `input_signal`. Same numerical signal, used twice. Acceptable
because the readout is taken on the same observation that semantically
*is* both the outcome of one and the stimulus of the next.

### `PendingEpisode` (new in WM)

```rust
struct PendingEpisode {
    tick_id_dispatched: TickId,
    stimulus_event_id:  EventId,
    plan_id:            PlanId,
    step_index:         u32,
    action:             Action,
    reason:             String,
    input_signal:       AmygdalaSignal,
    candidate_signal:   AmygdalaSignal,
}

WorkingMemory.pending_episodes: HashMap<JobId, PendingEpisode>
```

Capture happens at `Async` dispatch, finalize at result settlement.
Survives nap (in-flight jobs aren't cancelled by nap clearing). Cleared
on plan replacement only if the planner explicitly cancels via
`KillJobTool`, otherwise orphan completions still write Episodes (just
without a `step_states` transition).

`recent_episodes` (the salience-tiered ring discussed above) only ever
holds *finalized* Episodes — `PendingEpisode` is the in-flight
lookaside, kept separate so eviction policy doesn't have to reason
about partial Episodes.

### `EpisodeWrite` payload changes (vs. the original draft)

Add to the `Episode` struct:

```rust
pub tick_id_dispatched: TickId,        // tick where ExecutorCall was emitted
// pub tick_id is now: tick where ExecutorResult landed (= EpisodeWrite tick)
```

For sync, `tick_id_dispatched == tick_id`. For async, they differ; the
gap is informative — it's the wall-clock latency between dispatch and
settlement, useful for training the amygdala to predict job duration.

### Edge cases

- **Job killed by `KillJobTool`** before completion: `JobCompletion`
  still lands with `error = Some({kind: "tool_failed", message:
  "cancelled"})`. Episode is written normally with the cancellation as
  outcome; `outcome_signal` reflects how the amygdala feels about
  cancellation in context. Useful training signal — "I learned to
  abandon this kind of task."
- **Daemon dies with jobs in flight**: tasks are aborted on tokio
  shutdown; PendingEpisodes are lost; no Episode written. The trace
  has the `ExecutorCall(Async)` but no matching `ExecutorResult`. On
  next start, recovery sees the orphan call and emits a synthetic
  Episode marked `error: "abandoned across restart"`. Trade-off:
  recovery rule needs to watch for unmatched async calls.
- **Multiple concurrent results in one tick**: `ToolResultSensor.poll()`
  returns at most one observation per call; the cycle takes one
  observation per tick; remaining completions stay queued in the mpsc
  for subsequent ticks. So even if 5 jobs finish simultaneously, they
  surface one per tick. Fine for v1; pump cadence is plenty for the
  expected job volume.

## Implementation order (revised)

The async tool surface is already in place, so phases collapse:

1. **Trace event types**: add `TickId`, rename `Cycle*`→`Tick*`, add
   `Episode`/`EpisodeId`, add `EpisodeWrite` payload, add
   `ReadoutKind::Outcome`. Pure type plumbing.
2. **Cycle → Tick renames**.
3. **Sync `Outcome` readout**: between `ExecutorResult` and `EpisodeWrite`
   on the External path.
4. **`PendingEpisode` capture at Async dispatch** in cycle.rs and WM;
   `WorkingMemory.pending_episodes: HashMap<JobId, PendingEpisode>`.
5. **`EpisodeWrite` finalization on tool_result observation**: lookup
   PendingEpisode by `raw.job_id`, use this tick's input readout as
   `outcome_signal`, compose, write, drop PendingEpisode.
6. **Hippocampus refactor**: `HippoEpisode` → Episode-shaped; one entry
   per Episode (per executed step or per async settlement, never per
   tick).
7. **WM `recent_episodes` with salience eviction** (replaces
   `recent_outcomes`).
8. **Recovery rewrite**: replay `EpisodeWrite`s; emit synthetic
   "abandoned" Episodes for unmatched `ExecutorCall(Async)` events.
9. **Reflection updates**: rename outcome→episode in dataset builders.
10. **Tool-level read_doc_chunk cap** (parallelizable anytime).
11. **Tests**: new ordering tests for both sync and async ticks; e2e
    test that async dispatch + result-via-sensor + EpisodeWrite produce
    a consistent Episode.
12. **Wipe `naomi-data/events/`** for greenfield restart.
