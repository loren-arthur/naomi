# Working Memory

Small mutable state held across wake cycles. The planner's input context for each cycle. Reactive — content arrives via observations and retrieval, falls off via valence-modulated decay. Not actively managed by the planner.

> Numerical values are tunable. See [../tunables.md](../tunables.md). Inline values are starting guesses.

## What's in it

```rust
struct WorkingMemory {
    current_observation: Option<Observation>,
    pending: VecDeque<ToolCall>,           // the plan = a queue of tool calls
    recent_outcomes: VecDeque<String>,     // bounded ring of outcome text
    retrieved: Vec<RetrievedSlot>,         // what hippocampus surfaced
    conversation: VecDeque<Message>,       // sliding window
}

struct Message {
    role: Role,                            // User | Naomi | System
    text: String,
}

struct ToolCall {
    tool_name: String,
    args: Value,
}

// Internal — the planner sees only `content`.
struct RetrievedSlot {
    content: String,
    score: f32,
}
```

No IDs, no timestamps in the struct. The trace has those if anything ever needs them. WM holds content the planner reads and a single private score the orchestrator uses to evict.

## The plan

A plan is `VecDeque<ToolCall>`. Often one element (`message(text)`) for typical chat cycles. Multi-step plans are just longer queues. There is no separate `Plan` struct, no `step_index`, no `expected_outcome_text` carried in WM — expected outcomes live in trace's `PlannerProposal` events at the moment the planner emitted them.

Empty queue + new observation = next cycle.

## Update rules

WM is updated by the orchestrator in response to events. The planner does not write to WM directly; it produces tool calls via `PlanCommit`, which the orchestrator translates into `pending` updates.

| Trigger | Effect |
|---|---|
| `Observation` arrives | `current_observation` set; baseline retrieval inserts new `RetrievedSlot`s; new turn appended to `conversation` |
| `PlanCommit` | `pending` populated from the chosen candidate's tool calls |
| `ExecutorResult` | front of `pending` popped; outcome text appended to `recent_outcomes` |
| Cycle tick | `retrieved` scores updated (see below); sub-floor slots dropped; bounded buffers trim |

Every change emits a `WorkingMemoryUpdate` trace event with the diff. The amygdala's trunk consumes those events like any other, so WM evolution is implicit in the amygdala's continuous state.

## Retrieval slot scoring

`score` exists for one purpose: deciding which retrieved slots stay in WM. The planner never reads it.

```
on insert from hippocampus retrieval:
    score = INITIAL_SCORE_BASE * (1 + RETRIEVAL_VALENCE_BOOST * |amygdala.valence|)

each cycle tick:
    score *= DECAY_BASE
    if similarity(slot.content, current_observation) > RELEVANCE_THRESHOLD:
        score = max(score, RELEVANCE_BOOST)

retain slots where score > FLOOR; drop the rest
```

The amygdala's valence at the moment of insertion seeds the score — items surfacing during high-valence moments live longer. Items relevant to the current observation get refreshed. Everything else decays.

## What the planner sees

When the planner composes its context, the orchestrator renders WM into text:

- `current_observation.text` (or full structured form per channel)
- `pending` rendered as a plan summary
- `recent_outcomes` joined as recent-history text
- `retrieved[*].content` joined as retrieved-context text — `score` is not rendered
- `conversation` rendered as role-tagged messages

The planner's input is text. WM's internal numbers stay internal.

## Persistence

WM lives in process memory during wake. At each nap, a checkpoint blob is written alongside the amygdala state in `checkpoints/`.

Recovery on restart: load the latest checkpoint; replay `WorkingMemoryUpdate` events from JSONL between checkpoint-time and present. Same recovery discipline as the amygdala trunk.

## Pressure contribution

WM is the dominant contributor to `context_pressure` on the neuromod bus, which drives nap/sleep scheduling. The bus controller computes:

```
context_pressure = render(WorkingMemory).token_count / planner_context_window
```

When pressure crosses the soft-nap threshold, a nap compacts the conversation buffer (oldest messages collapse into a summary line; originals remain in trace + hippocampus).

## Open questions

- **Conversation overflow handling.** Hard drop oldest vs. summarize-into-a-leading-line at nap. Default: summarize at nap; hard drop only as a fallback if pressure spikes between naps.
- **Multiple parallel plans.** One plan, one queue, one conversation for now. Multi-channel concurrency generalizes to a `HashMap<ChannelId, _>` once it earns its keep.
- **Persistence backing.** Checkpoint blob format — JSON, MessagePack, or Rust-native serde+bincode. Default: bincode for speed; JSON for debug builds.
