# Working Memory

Small mutable state held across wake cycles. The planner's input context for each cycle. Reactive — content arrives via observations and retrieval, falls off via valence-modulated decay. Not actively managed by the planner.

> Numerical values are tunable. See [../tunables.md](../tunables.md). Inline values are starting guesses.

## What's in it

```rust
struct WorkingMemory {
    current_observations: Vec<Observation>,  // bundle for the current tick
    active_plan: Option<Plan>,             // structured: goal + steps with reasons
    cursor: usize,                         // index of the next step to execute
    recent_outcomes: VecDeque<String>,     // bounded ring of outcome text
    retrieved: Vec<RetrievedSlot>,         // what hippocampus surfaced
    conversation: VecDeque<Message>,       // sliding window
}

struct Plan {
    goal: String,                          // why this plan exists
    steps: Vec<Step>,
    parent: Option<PlanRef>,               // reserved for future hierarchical plans
}

struct Step {
    action: Action,                        // (tool_name, args)
    reason: String,                        // why this step, in service of the goal
    expected_outcome: String,              // what we predict happens
}

struct Action {
    tool_name: String,
    args: Value,
}

struct Message {
    role: Role,                            // User | Naomi | System
    text: String,
}

// Internal — the planner sees only `content`.
struct RetrievedSlot {
    content: String,
    score: f32,
}
```

No IDs, no timestamps in the struct. The trace has those if anything ever needs them. WM holds content the planner reads and a single private score the orchestrator uses to evict.

`retrieved` is fed by **both** retrieval paths during `fan_out_retrieval`:
- Hippocampus episode hits (top-K via cheap baseline retrieval).
- Corpus memory hits (top-K from `Corpus::retrieve` — cosine similarity blended with personalized PageRank over the link graph; trace and inbox kinds are filtered out for v1, only memories surface inline).

Both land in the same `Vec<RetrievedSlot>` and render together under the planner's `## retrieved` block. The corpus path goes through `WorkingMemory::set_corpus_retrieval`, called from `cycle::fan_out_retrieval`. Memory bodies are truncated to ~800 bytes with a `# memory: <node_id> (sim=..., pr=...)` header so the planner sees attribution alongside content.

## The plan

The active plan is a structured `Plan` object: a goal, a list of steps, and a cursor pointing at the next step to execute. Each step carries the action, its reason (why this step toward the goal), and an expected outcome.

Goal and per-step reasons are first-class because (a) reflection-time RPE is computed per-step against the step's stated reason, (b) "why did you do X?" is answered by retrieving the executed step and returning its reason — no separate explanation generator. Without these fields, both jobs become much harder.

A "plan" can be a single step (a routine `message(text)` cycle) or many. The cursor advances as steps execute; cursor at end + new observation = the planner is engaged to build the next plan.

`parent: Option<PlanRef>` is reserved for future hierarchical plans (sub-plans nested under a longer-running goal). v1 leaves it `None` and treats the field as forward-compatibility.

v1 holds at most one active plan. Working memory's API does not bake "exactly one" assumptions into method signatures — extending to a `Vec<Plan>` for parallel goals is intended to be additive, not a rewrite.

## Update rules

WM is updated by the orchestrator in response to events. The planner does not write to WM directly; it produces tool calls via `PlanCommit`, which the orchestrator translates into `pending` updates.

| Trigger | Effect |
|---|---|
| Tick begins | `current_observations` cleared; the cycle pushes every observation in this tick's bundle (chat lines, clock heartbeats, tool results, process-status snapshots) |
| `Observation` arrives | appended to `current_observations`; baseline retrieval inserts new `RetrievedSlot`s; chat-channel turns append to `conversation` |
| `PlanCommit` | `active_plan` set to the committed Plan; `cursor` reset to 0 |
| `ExecutorResult` | `cursor` incremented; outcome text appended to `recent_outcomes`; if `cursor == active_plan.steps.len()`, plan is exhausted (next observation engages the planner) |
| `Nap` | `active_plan` cleared, `retrieved` cleared, `recent_outcomes` cleared, `conversation` cleared. `current_observations` cleared. Long-term stores (hippocampus, trace) untouched. |
| Cycle tick | `retrieved` scores updated (see below); sub-floor slots dropped; bounded buffers trim |

Every change emits a `WorkingMemoryUpdate` trace event with the diff. The amygdala's trunk consumes those events like any other, so WM evolution is implicit in the amygdala's continuous state.

## Retrieval slot scoring

`score` exists for one purpose: deciding which retrieved slots stay in WM. The planner never reads it.

```
on insert from hippocampus retrieval:
    score = INITIAL_SCORE_BASE * (1 + RETRIEVAL_VALENCE_BOOST * |amygdala.valence|)

each cycle tick:
    score *= DECAY_BASE
    if any obs in current_observations: similarity(slot.content, obs) > RELEVANCE_THRESHOLD:
        score = max(score, RELEVANCE_BOOST)

retain slots where score > FLOOR; drop the rest
```

The amygdala's valence at the moment of insertion seeds the score — items surfacing during high-valence moments live longer. Items relevant to the current observation get refreshed. Everything else decays.

## What the planner sees

When the planner composes its context, the orchestrator renders WM into text:

- `current_observations` rendered as a list — one line per observation in this tick's bundle, with channel and text/outcome (the planner sees the whole bundle in a single call, not one call per observation)
- `active_plan` rendered as: goal + numbered steps with reason + expected outcome each, with the cursor marked
- `recent_outcomes` joined as recent-history text
- `retrieved[*].content` joined as retrieved-context text — `score` is not rendered
- `conversation` rendered as role-tagged messages

The planner's input is text. WM's internal numbers stay internal.

## Persistence

WM lives in process memory during wake. At each nap, a checkpoint blob is written alongside the amygdala state in `checkpoints/`.

Recovery on restart: load the latest checkpoint; replay `WorkingMemoryUpdate` events from JSONL between checkpoint-time and present. Same recovery discipline as the amygdala trunk.

## Pressure contribution

WM is the dominant contributor to `context_pressure` on the neuromod bus. The bus controller computes:

```
context_pressure = render(WorkingMemory).token_count / planner_context_window
```

`context_pressure` is informational in v1 — it surfaces "we're getting full" but doesn't auto-trigger a nap or sleep. Both modes are user-invoked. When the user triggers a nap, WM clears as described above and `context_pressure` drops naturally on the next render.

## Open questions

- **Multiple parallel plans.** One plan for now. Multi-channel / multi-goal concurrency generalizes to `Vec<Plan>` (or `HashMap<ChannelId, Plan>`) once it earns its keep; the API tries not to bake in single-plan assumptions.
- **Persistence backing.** Checkpoint blob format — JSON, MessagePack, or Rust-native serde+bincode. Default: bincode for speed; JSON for debug builds.
- **Conversation overflow between naps.** With nap user-triggered, a long conversation can fill WM before a nap is invoked. Soft option: planner sees `context_pressure` in its bus snapshot and self-throttles (more concise outputs); hard option: a configurable drop-oldest fallback. Default: soft.
