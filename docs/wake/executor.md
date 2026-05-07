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
    External,    // mutates world; result triggers new cycle; amygdala-gated on candidate
    Internal,    // synchronous helper inside planner step; no cycle, no gating on return
}
```

External tools include: file ops (read/write/list with sandboxing), shell exec (sandboxed), HTTP fetch, message-send. Internal tools include the cognitive helpers (`predict_outcome`, `deep_recall`, etc.) when added.

## Internal vs external distinction

The `kind` flag determines lifecycle:
- **External:** `ExecutorResult` becomes next cycle's `Observation`. Amygdala fires on the result. Subject to candidate-step gating before dispatch.
- **Internal:** Synchronous return to the planner mid-step. No new cycle. Not gated on return (gated only at the next external candidate downstream).

## Sandboxing

Shell exec and file ops run sandboxed by default:
- `bwrap` (Linux) or equivalent for filesystem isolation.
- Allowlist of paths the tool can touch.
- No raw filesystem write outside an explicit working directory.

The amygdala soft-interrupt is the calibration layer; the sandbox is the floor. Different concerns.

## Permission model for destructive actions

The amygdala can interrupt and the planner can override. That handles "this looks scary" calibration over time. For irreversible destructive actions on shared systems (e.g., production database writes, force pushes, mass deletes), an additional hard confirmation step is required that the planner cannot override autonomously. This lives in the executor / tool registry, not in the amygdala.

## Open questions

- **Sandbox tech.** `bwrap`, `firejail`, or just trust? Default: bwrap-by-default for shell tools.
- **Concurrency.** Multiple in-flight external actions, or strictly serial? Default: serial. Multi-action plans run one step at a time per cycle.
- **Hard-confirmation list.** Which tools require user confirmation regardless of planner / amygdala state? At minimum: anything that hits production, anything irreversible at scale. Define a list before adding such tools.
- **Idempotency.** External tools can fail mid-execution. Retry policy is per-tool; default is no auto-retry, surface the error and let the planner handle it.

## Future

- **Skill library:** planner-defined composite tools that get added to the registry at sleep time after Voyager-style verification. Deferred — v1 has manually added tools only.
- **Tool lookup tool:** when the registry grows past the system-prompt budget, a meta-tool that searches the registry by description so the planner only has to know about a tool when it needs one.
- **Per-tool cost & latency profiling**, fed to the planner for cost-aware action selection (vmPFC-as-tool reads this).
- **Async / parallel dispatch** for independent steps in a plan.
