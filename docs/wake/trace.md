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
| `NeuromodSnapshot` | `{ arousal, tonic_reward, phasic_rpe, mode, context_pressure }` | (none) | cycle start + on significant changes |
| `WorkingMemoryUpdate` | `{ diff, plan_id }` | (none) | every change to WM |
| `HippoRetrieval` | `{ query, episode_ids[], scores[] }` | `Observation` | baseline auto-retrieval |
| `AmygdalaReadout` | `{ readout_kind: Input \| Candidate(idx), valence, arousal, novelty, interrupt_strength, rnd_loss, state_hash }` | `Observation` (input) or `PlannerProposal` (candidate) | scalar readout from continuously-running trunk |
| `PlannerProposal` | `{ iteration_n, candidates[], reasoning_text }` | `Observation` (first) or prior `PlannerProposal` (retry) | one per planner pass |
| `Interrupt` | `{ candidate_idx, strength }` | `AmygdalaReadout` | only when interrupt_strength > threshold at action commit |
| `Override` | `{ candidate_idx, justification }` | `Interrupt` | planner proceeded anyway |
| `PlanCommit` | `{ chosen_candidate_idx, source_proposal_id }` | `PlannerProposal` | closes planning phase |
| `ExecutorCall` | `{ tool, args, kind: External \| Internal }` | `PlanCommit` (external) or planner step (internal) | one per dispatch |
| `ExecutorResult` | `{ output, error?, latency_ms }` | `ExecutorCall` | becomes next cycle's `Observation` parent |
| `HippoWrite` | `{ summary_text, summary_embedding_ref, tags, thread_id, replay_priority, bulk_ingested }` | `Observation` (cycle opener) | one per CycleEnd |
| `CycleEnd` | `{ terminal_status }` | `Observation` (cycle opener) | durability boundary |
| `AmygdalaStateCheckpoint` | `{ state_blob_ref }` | (none) | written at each nap |

Sleep-emitted (reflection and training jobs write back to the trace):

| Type | Payload (sketch) | parent_id points to | Notes |
|---|---|---|---|
| `SleepCycleStart` | `{ trigger_reason, checkpoint_ref }` | (none) | structural marker |
| `Reflection` | `{ episodes: Vec<CycleId>, reasoning_text }` | `SleepCycleStart` | one per reflection batch |
| `OutcomeLabel` | `{ subject_event_id, label_kind, value }` | the event being labeled | reflector emits these for downstream training |
| `PlannerPreference` | `{ chosen_event_id, rejected_event_id, rationale }` | `Reflection` | DPO data |
| `SchemaSeed` | `{ pattern, evidence_event_ids[] }` | `Reflection` | for semantic store |
| `SkillSeed` | `{ procedure, evidence_event_ids[] }` | `Reflection` | for skill library |
| `TrainingRun` | `{ component, checkpoint_before, checkpoint_after, eval_delta, deployed: bool }` | `SleepCycleStart` | one per training job |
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
| Arousal head | trunk hidden state at `AmygdalaReadout` | `OutcomeLabel { kind: Arousal }` from reflection |
| Valence head | trunk hidden state at `AmygdalaReadout` | `OutcomeLabel { kind: Valence }` from reflection |
| Hippocampus re-ranker | `HippoRetrieval` + back-fill annotation | `used_by_planner` + outcome usefulness |
| Planner LoRA (SFT) | full cycles | `OutcomeLabel { kind: Success }` |
| Planner DPO | `PlannerPreference` triples | (label is intrinsic to the preference) |
| Planner override training | `Interrupt` + `Override` | downstream outcome chain |
| Cerebellum (forward model) | `ExecutorCall { tool: "predict_outcome" }` + result | next external `ExecutorResult` |
| Skill library extraction | successful trajectories | `SkillSeed` evidence chains |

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

Hot index for retrieval (the vector store) is bounded independently by the hippocampus archiver; that's a separate concern.

## Open questions

- **State-blob storage layout.** `AmygdalaStateCheckpoint` references a state blob. Where exactly do those blobs live, and how are they GC'd when superseded? Default: `checkpoints/` directory, content-addressed by hash, retained until two newer checkpoints exist.
- **Token-level logging in `PlannerProposal.reasoning_text`.** Keep raw tokens (deduped via prefix-sharing for storage) or only structured semantics? Default: keep tokens — the planner's reasoning is high-leverage SFT/DPO data and the amygdala consumes it.
- **`StructuredFeatures` schema for `Observation`.** Typed enum keyed on channel, vs untyped JSON. See [sensor.md](sensor.md). Default: typed enum.
- **Latency discipline.** The async write queue has a bounded size; on saturation, the wake loop blocks rather than dropping events. Never drop. The bound is tunable; size for worst-case event burst (rare) without backpressure stalls (common case).
- **Cycle granularity for very long cycles.** A planner cycle that runs many internal tool calls could produce thousands of events. Open question whether such cycles need internal sub-checkpoints (durability inside a cycle) or whether all-or-nothing at CycleEnd is fine. Default: all-or-nothing; revisit if observed cycle event counts grow large.

## Future

- **Outcome detector** is subsumed by the planner-as-reflector — no separate module. Reflection emits `OutcomeLabel` events that downstream training jobs consume.
- **Multi-head trainer** reads the trace + outcome labels to compute per-component losses across all training targets above.
- **Schema extraction** reads clusters of related episodes via `Reflection.episodes` chains, emits `SchemaSeed` events for the semantic store.
- **Skill library extraction** reads successful trajectories, emits `SkillSeed` events.
