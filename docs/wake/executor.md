# Executor (Motor / Premotor)

Tool dispatcher. Runs the chosen external action. Stateless.

## Purpose

Stateless dispatch of `(tool, args)` to whatever real-world API actually runs it. Returns the result as a structured `ExecutorResult` that re-enters the wake loop as the next cycle's `Observation` (via the sensor pipeline, channel = `"executor_result"`).

## Inputs

- `PlanCommit` from the planner — a structured `Plan` (steps, where each step is a tool call carrying its own `reason`). Goal context lives in `prompts/goals.txt` (rendered into the system prompt every cycle) and is captured per-episode as `goals_snapshot` on `EpisodeWrite`.
- A `step_index: u32` from the orchestrator naming which step to dispatch this cycle (the working memory cursor).
- Tool registry (which tool name maps to which implementation).

## Outputs

```
ExecutorResult {
    tool: String,
    output: Value,
    error: Option<ErrorInfo>,
    latency_ms: u64,
}
```

The `ExecutorResult` is logged to the trace and posted back as a fresh `Observation` to start the next cycle.

## State

- Tool registry (configured at startup; can be amended by a meta-tool action).

## Behavior

1. Read step `i = working_memory.cursor` from the active plan's `steps`.
2. Emit `ExecutorCall { tool: step.action.tool_name, args: step.action.args, kind: External(step_index: i) }`. The `step_index` lets the trace link this dispatch back to its committed step in `PlanCommit.plan` — that is the chain "why did you do X?" walks.
3. Look up tool implementation by name.
4. Dispatch (sync or async; single-threaded → async-but-awaited).
5. Wrap the result in `ExecutorResult`, log to trace.
6. The orchestrator pushes the result through the sensor pipeline as the next `Observation`.

## Tool registry

Hand-configured. Each tool entry:

```
ToolDef {
    name: String,
    description: String,        // planner-readable
    args_schema: JsonSchema,
    kind: ToolKind,             // External | Internal
    impl: Box<dyn ToolImpl>,
}

enum ToolKind {
    Sync,        // dispatched in-cycle; result lands in WM but doesn't open a new cycle
    Async,       // dispatched via JobRegistry; returns JobId immediately, result re-enters
                 // as a tool_result observation on a later cycle
}
// Note: the source enum is currently `{ External, Internal, Async }`; the
// External/Internal split exists for an amygdala-veto-at-commit gate that
// the knowledge engine doesn't use (cap-std covers containment, planner
// judgment covers intent). Collapse to {Sync, Async} is queued — this doc
// anticipates the post-collapse shape since the gate is already inert.
```

**Currently registered tool surface** (knowledge-engine setup; see [agent/src/main.rs](../../agent/src/main.rs)):

| Tool | Kind | Scope / capability |
|---|---|---|
| `read_file` | Sync | `ReadAllowlist` (one cap-std `Dir` per allowed root) |
| `list_files` | Sync | `ReadAllowlist` |
| `read_doc_chunk` | Sync | `ReadAllowlist`; resumes inbox docs by file via SQLite read-progress |
| `write_file` | Sync | `cap_std::fs::Dir` rooted at `memories/` |
| `edit_file` | Sync | `cap_std::fs::Dir` rooted at `memories/` |
| `delete_file` | Sync | `cap_std::fs::Dir` rooted at `memories/` |
| `link` / `unlink` | Sync | `cap_std::fs::Dir`; validated edge into the link graph |
| `web_search` | Async | Net only; no corpus mutation |
| `web_fetch` | Async | Net + `cap_std::fs::Dir` rooted at `inbox/` |
| `take_nap` / `start_sleep` | Sync | Lifecycle |
| `deep_recall` | Sync | Hippocampus query |

`bash`, `python`, `pip_install`, `kill_job` were dropped at the knowledge-engine pivot. The tool worker subprocess still exists in the codebase but its remote-tool enumeration is intentionally not registered — `[worker] enabled` defaults to `false`.

## Sync vs async distinction

The `kind` flag determines lifecycle:
- **Sync:** the cycle dispatches in-thread. The result lands in WM and (if the plan is exhausted and we're under the re-engagement cap) the planner re-engages so it can react to its own tool output without waiting for the user. Up to `MAX_PLANNER_REENGAGE = 3` consecutive re-engagements per cycle.
- **Async:** dispatch returns a JobId immediately, the cycle ends, and the result re-enters as a `tool_result` observation through `ToolResultSensor` on a later cycle — naturally waking the planner.

## Sandboxing

Cap-std capabilities at construction time, not lexical post-checks. Each write-side tool holds a `cap_std::fs::Dir` rooted at the directory it's allowed to mutate; each read-side tool holds a `ReadAllowlist` (a vec of `cap_std::fs::Dir` handles, one per allowed root). The kernel refuses any path that escapes — `..` traversal, symlinks pointing out, absolute paths, race-attack swaps. There is no `bwrap` and no per-tool allowlist string-matching.

The amygdala soft-interrupt is the calibration layer; cap-std is the floor.

## Permission model for destructive actions

The amygdala can interrupt and the planner can override. That handles "this looks scary" calibration over time. For irreversible destructive actions on shared systems (e.g., production database writes, force pushes, mass deletes), an additional hard confirmation step is required that the planner cannot override autonomously. This lives in the executor / tool registry, not in the amygdala.

## Open questions

- **Hard-confirmation list.** Which tools require user confirmation regardless of planner / amygdala state? At minimum: anything that hits production, anything irreversible at scale. Define a list before adding such tools. Cap-std handles the *containment* boundary; this is the *intent* boundary on top.
- **Concurrency.** Multiple in-flight async dispatches concurrently are supported by JobRegistry; plan-level parallelism (independent steps fanning out) is not. Today the cycle drains plan steps serially.
- **Idempotency.** External tools can fail mid-execution. Retry policy is per-tool; default is no auto-retry, surface the error and let the planner handle it.

## Future

- **Skill library:** planner-defined composite tools that get added to the registry at sleep time after Voyager-style verification. Deferred — v1 has manually added tools only.
- **Tool lookup tool:** when the registry grows past the system-prompt budget, a meta-tool that searches the registry by description so the planner only has to know about a tool when it needs one.
- **Per-tool cost & latency profiling**, fed to the planner for cost-aware action selection (vmPFC-as-tool reads this).
- **Async / parallel dispatch** for independent steps in a plan.
