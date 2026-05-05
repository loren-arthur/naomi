# Trace

Append-only event log. The substrate everything depends on — wake components consume events in-process as they happen, sleep-time training jobs scan the durable log to compute losses.

## Purpose

Every component's predictions, decisions, and outcomes land in the trace, linked by IDs. The trace is the *only* place ground truth and predictions coexist; all training jobs are consumers of this log.

A component's wake-time output that is not logged here cannot be trained on at sleep time. Therefore: **if it has a learnable signal, it goes in the trace.**

## Production flow

When an event is produced, it fans out: in-process consumers run synchronously in the same call frame; durability writes happen asynchronously off the hot path.

```
event produced
   ├─→ amygdala.consume(event)         [sync, in-process: render → tokenize → trunk forward]
   ├─→ working_memory.update(event)    [sync, in-process]
   ├─→ trace_writer.write(event)       [async, bounded queue → JSONL]
   └─→ at CycleEnd:
         hippocampus.write(summary, embedding, metadata)   [vector store + summary]
         trace_writer.fsync()                              [durability frontier]
```

The trace is not an IPC mechanism between live components — components consume events directly through function calls. The JSONL is durability. The vector store is retrieval. There is no centralized in-memory trace buffer; the runtime state of consumers (the amygdala's hidden state, working memory's plan, etc.) collectively *is* the live trace.

## Durability frontier

`fsync` happens at `CycleEnd`, not on every event. Cycles are the natural durability boundary: intermediate events within a cycle (planner thoughts, retrievals, candidate evaluations) live only in memory until the cycle commits; on commit, the JSONL flush makes the cycle durable as a unit.

Implications:

- **Clean shutdown / nap / sleep:** flushes everything; nothing lost.
- **Hard crash mid-cycle:** that cycle's events may not all be durable. The cycle never closed and is partial.
- **Recovery on startup:** walk the JSONL backwards, find the last complete `CycleEnd`; if a partial cycle follows, mark it `incomplete` and skip. Components rebuild in-memory state from there.

For the amygdala's hidden state specifically: periodic checkpoints (each nap) save the trunk state. On restart, load the latest checkpoint, then replay events from JSONL between checkpoint-time and current to bring state up to date.

## Common envelope

```rust
struct Event {
    event_id: Uuid,
    schema_version: u32,
    timestamp_mono_ns: u64,    // monotonic, for ordering
    timestamp_wall_ms: u64,    // wall-clock, for human queries
    cycle_id: Uuid,            // groups all events in one wake cycle
    parent_id: Option<Uuid>,   // links events that respond to others
    thread_id: Option<Uuid>,   // conversation/task continuity across cycles
    event_type: EventType,
    payload: Payload,
}
```

`schema_version` is required from day one. Naomi's trace will outlive any single schema; readers tolerate multiple versions, old events are never rewritten.

`thread_id` groups cycles that belong to one continuous task or conversation. Set at observation time by the planner via the cycle summarizer (see [hippocampus.md](hippocampus.md)).

## Event types

Wake-emitted:

| Type | Payload (sketch) | parent_id points to | Notes |
|---|---|---|---|
| `Observation` | `{ channel, raw, structured, source?, sensitivity }` | (none — opens a cycle) OR prior `ExecutorResult` | first event of a cycle |
| `NeuromodSnapshot` | `{ arousal, tonic_reward, mode, context_pressure }` | (none) | cycle start + on significant changes |
| `WorkingMemoryUpdate` | `{ diff, plan_id }` | (none) | every change to WM |
| `HippoRetrieval` | `{ query, episode_ids[], scores[] }` | `Observation` | baseline auto-retrieval |
| `AmygdalaReadout` | `{ readout_kind: Input \| Candidate(idx), valence, arousal, novelty, interrupt_strength, rnd_loss, state_hash }` | `Observation` (input) or `PlannerProposal` (candidate) | scalar readout from continuously-running trunk |
| `PlannerProposal` | `{ iteration_n, candidates: Vec<Plan>, reasoning_text }` | `Observation` (first) or prior `PlannerProposal` (retry) | one per planner pass; each candidate is a full structured Plan |
| `Interrupt` | `{ candidate_idx, strength }` | `AmygdalaReadout` | only when interrupt_strength > threshold at action commit |
| `Override` | `{ candidate_idx, justification }` | `Interrupt` | planner proceeded anyway |
| `PlanCommit` | `{ plan: Plan, source_proposal_id }` | `PlannerProposal` | closes planning phase; full Plan with goal + per-step reasons |
| `ExecutorCall` | `{ tool, args, kind: External(step_index: u32) \| Internal }` | `PlanCommit` (external, with step_index) or `PlannerProposal` (internal tool call inside a planning step) | one per dispatch |
| `ExecutorResult` | `{ output, error?, latency_ms }` | `ExecutorCall` | becomes next cycle's `Observation` parent |
| `HippoWrite` | `{ summary_text, summary_embedding_ref, tags, thread_id, replay_priority, bulk_ingested }` | `Observation` (cycle opener) | one per CycleEnd |
| `CycleEnd` | `{ terminal_status }` | `Observation` (cycle opener) | durability boundary |
| `AmygdalaStateCheckpoint` | `{ state_blob_ref }` | (none) | written at each nap |

The `Plan` struct (defined in `working_memory.md`) is `{ goal: String, steps: Vec<Step> }` where `Step = { action: Action, reason: String, expected_outcome: String }`. Goal and per-step reasons are first-class — they make reflection-time RPE per-step (against each step's reason) and answer user-facing "why did you do X" by lookup against `PlanCommit` referenced by an `ExecutorCall.kind = External(step_index)`.

`phasic_RPE` is **not** a NeuromodSnapshot field. RPE is a planner judgment ("did this advance the goal"), produced retrospectively at sleep as a `ReflectionLabel`, not maintained as wake-time bus state.

Sleep-emitted (reflection and training jobs write back to the trace):

| Type | Payload (sketch) | parent_id points to | Notes |
|---|---|---|---|
| `SleepCycleStart` | `{ trigger_reason, checkpoint_ref }` | (none) | structural marker |
| `Reflection` | `{ episodes: Vec<CycleId>, reasoning_text }` | `SleepCycleStart` | one per reflection batch |
| `OutcomeLabel` | `{ subject_event_id, label_kind, value, rationale }` | the event being labeled | reflector emits these; `label_kind` covers per-step `GoalProgress` (RPE), `Valence`, `Arousal`, `Novelty`, `InterruptShouldHaveBeen` |
| `PlannerPreference` | `{ chosen_event_id, rejected_event_id, rationale }` | `Reflection` | DPO data; preference is over (action + reason) tuples, not bare actions |
| `TrainingRun` | `{ component, checkpoint_before, checkpoint_after }` | `SleepCycleStart` | one per training job; new weights deploy unconditionally — no eval gate (see "individuality not excellence") |
| `SleepCycleEnd` | `{ status, checkpoint_ref }` | `SleepCycleStart` | structural marker |

## Annotation events (the back-fill pattern)

Some fields are knowable only after the cycle progresses past the originating event — e.g., `HippoRetrieval.used_by_planner` (which retrieved episodes the planner actually referenced) is determined at `PlanCommit`, after `HippoRetrieval` has already been written.

JSONL is append-only; in-place mutation is not allowed. Instead, emit a new annotation event:

```rust
HippoRetrievalAnnotation {
    used_by_planner: Vec<EpisodeId>,
}  // parent_id → original HippoRetrieval
```

Readers join the annotation to the original by `parent_id`. Same pattern for any other case where a learnable signal is determined post-hoc relative to its subject event. This preserves append-only purity; readers do the join.

## Storage

Two persistent artifacts plus periodic state checkpoints. No metadata index.

```
trace/
  events/
    YYYY-MM-DD.jsonl              ← the log; written async, fsynced at CycleEnd
hippocampus.db                    ← vector store (sqlite-vec or hnswlib): embeddings + summaries
checkpoints/
  amygdala_state_<ts>.bin         ← trunk hidden state snapshots
  <other component states>.bin
```

JSONL fits because:

- **Sleep-time access** is sequential full-replay; scans are fast at this scale (~MB/day at heavy use).
- **Wake-time access** is in-process and doesn't go through disk at all (components consume events synchronously at production time).
- **deep_recall access** is rare and OK to be slow (the planner invokes it deliberately, costs more tokens, expects latency).

Cycle_id queries are served by JSONL scan with cycle filter. If profiling ever shows scan cost mattering, a sidecar `cycle_id → byte offset` map is a one-pass build from the JSONL — but don't add it preemptively.

The vector store is *not* a trace mirror. It holds episode summaries + embeddings keyed by cycle_id, written once at CycleEnd. Hippocampus retrieval queries it; nothing else does.

## Canonical text rendering

The amygdala trunk consumes events as text → tokens. Each `EventType` has a stable canonical text rendering — schema-aware, deterministic. Renders are computed at consumption time (in-process, microseconds of overhead per event); no separate persisted "amygdala stream" artifact exists.

When the trunk's tokenizer changes (base swap, RWKV-7 → Mamba2), nothing in the trace changes; the new tokenizer just tokenizes from JSONL during the next training run.

## Cross-cycle linkage

`ExecutorResult` of cycle N becomes the `Observation` of cycle N+1. The new `Observation`'s `parent_id` points back to cycle N's `ExecutorResult`. This links cycles into trajectories that the reflector walks.

`thread_id` groups related cycles into conversations or task spans, set at observation time by the planner-driven cycle summarizer. A user starting a new conversation begins a new thread; cycles within the conversation share the thread_id.

## Reconstructibility

The schema lets sleep-time training reconstruct training pairs unambiguously. What each training job reads:

| Training target | Inputs from trace | Outcome label source |
|---|---|---|
| Amygdala trunk | tokens rendered from full event stream | next-token prediction (self-supervised) |
| RND predictor (online) | tokens rendered from each new event | frozen RND target outputs |
| Arousal / Valence / Novelty heads | trunk hidden state at `AmygdalaReadout` | matching `OutcomeLabel { kind }` from reflection |
| Interrupt head | trunk hidden state at `AmygdalaReadout` (Candidate readouts) | `OutcomeLabel { kind: InterruptShouldHaveBeen }` from reflection |
| Hippocampus re-ranker | `HippoRetrieval` + back-fill annotation | `used_by_planner` + downstream outcome chain |
| Planner DPO | `PlannerPreference` triples (over action + reason tuples) | (label is intrinsic to the preference) |
| Planner override training | `Interrupt` + `Override` pairs | `OutcomeLabel { kind: GoalProgress }` on the resulting trajectory |

Every component that emits a prediction is a future training target — see `wake/overview.md` principle 9.

## Schema evolution

Rules:
- Every schema change bumps `schema_version`.
- Old events are never rewritten — readers must tolerate multiple versions.
- Adding fields with defaults = minor bump; removing or changing field semantics = major bump.
- Sleep-time training jobs declare which schema versions they understand and skip events outside that range.
- A schema-version registry lives alongside the trace, mapping each version to a description of what changed.

## Privacy

`Observation.sensitivity: Public | Personal | Secret` is set at sensor time. The tag flows through derivative events via `parent_id` — anything derived from a `Secret` observation is itself treated as `Secret` for retrieval and reflection purposes.

At-rest encryption on the JSONL files is the deployment-level concern; AES with a key Naomi controls. Cross-instance access control is forever out of scope.

## Compaction

Cold-tier compaction at sleep: events older than a threshold, in cycles with `replay_priority` below a floor, get compressed (zstd over JSONL). Content-preserving — no events lost — only disk format changes. Recent events stay uncompressed for fast access.

There is no separate "hippocampus archiver" component. Embedding happens at write (CycleEnd `HippoWrite` produces summary + embedding inline). Retrieval-score decay is handled by SHY at sleep. Cold/hot split, if it ever becomes necessary for retrieval speed, is a future optimization on the vector store; not a v1 concern.

## Open questions

- **State-blob storage layout.** `AmygdalaStateCheckpoint` references a state blob. Where exactly do those blobs live, and how are they GC'd when superseded? Default: `checkpoints/` directory, content-addressed by hash, retained until two newer checkpoints exist.
- **Token-level logging in `PlannerProposal.reasoning_text`.** Keep raw tokens (deduped via prefix-sharing for storage) or only structured semantics? Default: keep tokens — the planner's reasoning is high-leverage SFT/DPO data and the amygdala consumes it.
- **`StructuredFeatures` schema for `Observation`.** Typed enum keyed on channel, vs untyped JSON. See [sensor.md](sensor.md). Default: typed enum.
- **Latency discipline.** The async write queue has a bounded size; on saturation, the wake loop blocks rather than dropping events. Never drop. The bound is tunable; size for worst-case event burst (rare) without backpressure stalls (common case).
- **Cycle granularity for very long cycles.** A planner cycle that runs many internal tool calls could produce thousands of events. Open question whether such cycles need internal sub-checkpoints (durability inside a cycle) or whether all-or-nothing at CycleEnd is fine. Default: all-or-nothing; revisit if observed cycle event counts grow large.

## Future

- **Outcome detector and direct labelers** are both subsumed: outcome judgment is a planner-as-reflector job (RPE = "did this advance the goal" is semantic, not a text-match), so no deterministic labeler component exists. Reflection emits `OutcomeLabel` events that downstream training jobs consume.
- **Trainer** reads the trace + outcome labels to compute per-component losses. In v1 this means two jobs (planner DPO, amygdala heads); the framework is reused as future predictors (cerebellum, vmPFC, OFC, ACC) come online as planner-callable tools.
- **Hierarchical and parallel plans.** The current `Plan` is single-level and singular. Future extensions: a `parent: Option<PlanRef>` field for sub-plans of larger goals, and working memory holding a set of active plans rather than one. Trace events should not bake in "exactly one active plan" assumptions; `WorkingMemoryUpdate.plan_id` already supports multiple via the diff payload.
- **Skill library and semantic store.** Both deferred. Tools are manually added in v1; schema extraction is not run. If revived, they would land as new event types (`SkillSeed`, `SchemaSeed`) emitted by reflection — the schema-evolution rules permit this without breaking older readers.
