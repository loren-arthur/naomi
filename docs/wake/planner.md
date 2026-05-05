# Planner (dlPFC)

The cognitive engine. Large LM. Engaged when there is no active plan, when the active plan is exhausted, or when the amygdala interrupts. Owns the contents of working memory.

## Purpose

The slow, expensive, smart component. Produces candidate actions, selects among them under amygdala gating, and commits a multi-step plan to working memory. Most cycles do not engage the planner — the executor advances the existing plan and the cycle short-circuits.

## When the planner is engaged

| Condition | Behavior |
|---|---|
| No active plan in WM | Build a new plan from scratch |
| Active plan exhausted | Build a new plan; recent outcomes inform it |
| Active plan + amygdala interrupt on input | Continue / amend / replan based on the interrupt's `reason` |
| Active plan + amygdala interrupt on candidate | Retry the proposal with the interrupt as forced context (capped) |

## Inputs

- Current `Observation`.
- `WorkingMemory` (active plan, recent trajectory, planner self-notes).
- Retrieved episodes from hippocampus (baseline auto-retrieval, top-K).
- `AmygdalaSignal` on input (with arousal conditioning).
- `NeuromodSnapshot` (`arousal` → temperature; `tonic_reward` → time horizon).
- On retry: prior `PlannerProposal` + `Interrupt` events from this same cycle.

## Outputs

```
PlannerProposal {
    iteration_n: u32,
    candidates: Vec<Plan>,            // each candidate is a full structured Plan
    reasoning_text: String,
}

Plan {
    goal: String,                     // why this plan exists
    steps: Vec<Step>,
    parent: Option<PlanRef>,          // None in v1; reserved for hierarchical plans
}

Step {
    action: Action,                   // (tool_name, args)
    reason: String,                   // why this step, in service of the goal
    expected_outcome: String,         // what we predict happens
}
```

After the amygdala-gating retry loop terminates, the planner emits `PlanCommit { plan: Plan, source_proposal_id }` and writes the resulting Plan to working memory.

All three of `goal`, per-step `reason`, and per-step `expected_outcome` are mandatory:

- `expected_outcome` is what the amygdala compares against on subsequent cycles to detect divergence ("the actual result doesn't match what the planner expected").
- `reason` is what reflection compares against at sleep ("did this step achieve what its reason said it would?") — RPE is per-step against the reason. It's also what the user sees when asking "why did you do X."
- `goal` is what reflection rolls per-step RPE up to ("did the plan as a whole advance the goal?") and what gives steps their context.

A "plan" can be a single step (a routine `message(text)` reply with reason "answer the user's question") or many. Single-step plans are not a special case.

## State

- Active plan in `WorkingMemory` (persists across cycles between planner engagements).
- No internal state beyond the LM's context window per call.

## Behavior (per engagement)

1. Build prompt from inputs.
2. Generate candidate actions, each with its expected outcome and brief reasoning.
3. Submit candidates to the amygdala for per-candidate gating.
4. On interrupt(s): receive `reason`, retry with that as additional context. Either change candidate (heeded) or justify same candidate (overrode). Cap retries at 2–3; on cap, proceed under protest and log it.
5. On final commit: write the plan (one or more steps) to working memory, emit `PlanCommit`.

## Plan amendment vs. replan

When engaged on a mid-plan interrupt, the planner has three levels of revision available, distinguishable in the trace:

- **Revise the reason.** Same action, better justification (e.g., "I'm doing this for X" → "I'm doing this for Y, which is the actual reason given the new info").
- **Revise the step.** Different action, same goal — keep some prior steps, replace others.
- **Revise the goal.** Discard the plan entirely; the goal itself was wrong (escalate to user, abandon, pivot).

A pure **continue** (override the interrupt, justify why) is a special case of "revise the reason" where the new reason is the override justification.

The choice is the planner's. The trace records which level of revision happened via the new `Plan` versus the prior one — same goal + overlapping steps with revised reasons = revise-the-reason; same goal + replaced steps = revise-the-step; new goal = revise-the-goal.

## Internal-tool support

When `predict_outcome`, `deep_recall`, `estimate_value`, `check_conflict` are added, they are called from inside step 2 above. The planner emits an internal tool call (`ExecutorCall { kind: Internal }`), gets a synchronous result, and refines its candidates. None of these calls leave the planning step or trigger a wake cycle, and none are amygdala-gated on return.

## Model shape

- Large LM, default Opus-class. Choice is a tunable; downscale-or-upscale based on observed quality vs. cost.
- Long context: trace excerpts + working memory + retrieved episodes + amygdala signals can be sizable.
- Streaming output is fine; the gating step happens on the structured candidates after the proposal completes.

## Open questions

- **Reasoning text granularity.** Single blob per proposal, or structured chain-of-thought (each step its own logged event)? Default: single blob; promote to structured if sleep-time training needs it.
- **Token logging.** Keep raw prompts/completions for replay-style fine-tuning, or only structured semantics? Default: keep tokens with prefix deduplication for cost.
- **Plan length cap.** Open-ended is risky (long plans drift); cap at `PLAN_LENGTH_CAP` (see [../tunables.md](../tunables.md)) and let the planner extend on next engagement.
- **Concurrency with amygdala.** Strictly serial: planner finishes its proposal, then amygdala scores, then retry. No streaming gating. Revisit if proposal latency dominates.

## Future

- **Internal cognitive tools** (`predict_outcome`, `deep_recall`, `estimate_value`, `check_conflict`) — see overview.
- **Hierarchical planning** — sub-plans nested under longer-running goals (`Plan.parent` becomes `Some`). Reflection then has multi-level RPE: did the step advance the sub-goal, did the sub-goal advance the parent goal?
- **Parallel plans** — multiple active plans at once (e.g., a long-running research goal alongside a short conversational reply). Working memory holds `Vec<Plan>`; the planner picks which to advance per cycle.
- **Distilled fast planner** for routine cases (the "habit" path; biological analog is dorsolateral striatum taking over from PFC).
