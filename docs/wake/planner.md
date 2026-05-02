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
    candidates: Vec<Candidate>,
    reasoning_text: String,
}

Candidate {
    action: Action,
    expected_outcome_text: String,    // required — gives the amygdala
}                                     // something to compare against later
```

After the amygdala-gating retry loop terminates, the planner emits a `PlanCommit { chosen_candidate_idx, source_proposal_id }` and writes the resulting plan to working memory.

`expected_outcome_text` is mandatory. The amygdala uses it on subsequent cycles to detect divergence ("the actual result doesn't match what the planner expected"). Without it, the "no progress" signal is uncomputable.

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

When engaged on a mid-plan interrupt, the planner can:
- **Continue** unchanged (override the interrupt, justify why).
- **Amend** — keep some steps, revise others.
- **Replan** — discard the current plan and build a fresh one.

The choice is the planner's. The trace records which one happened via the `WorkingMemoryUpdate` diff (kept steps vs. replaced steps).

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

- **Internal cognitive tools** — see overview.
- **Distilled fast planner** for routine cases (the "habit" path; biological analog is dorsolateral striatum taking over from PFC).
- **Hierarchical planning** — subgoals, plan trees, plan caching.
