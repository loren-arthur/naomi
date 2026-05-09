# Reflection (Planner at Sleep Time)

The planner — same model and weights as wake — running over batches of past episodes with downstream consequences visible. This single component subsumes all sleep-time labeling. The biggest piece of the sleep cycle.

> Hindsight horizon, model choice, and priority floor are tunable. See [../tunables.md](../tunables.md).

## Purpose

Sit down and think about what happened. For each replayed episode, with full hindsight:
- **Did each step achieve what its reason said it would?** (per-step `GoalProgress` labels — RPE — for trainer)
- **Were the amygdala's predictions right?** (`Valence`, `Arousal`, `Novelty`, `InterruptShouldHaveBeen` labels for the amygdala heads)
- **What should wake-me have done differently?** (`PlannerPreference` triples over `(action + reason)` tuples for planner DPO)

Same model as wake-time planning, in a different prompt template. Biologically PFC + DMN doing autobiographical reflection (`docs/brain.md:60`).

Schema extraction and skill seeding are **not** run in v1. If they revive, they layer on as additional output streams from this same component.

> **Note (Tier 3 just landed):** alongside the labeling streams above, idle/nap now also runs a third tier — [agent/src/consolidation.rs](../../agent/src/consolidation.rs) — that asks the planner to write/edit/link 0–3 memories under `~/naomi/memories/` per "interesting window" of recent trace. Same model, different prompt template (`system_consolidation.txt`), different tool surface (`write_file`, `edit_file`, `link`, `unlink`, `delete_file`). It does not produce labels — it produces curated long-term memory. See [overview.md](overview.md) for how the three tiers chain.

## Inputs

- A `Batch` from the replay buffer: `BATCH_SIZE_PRIMARY` primary episode(s) + `BATCH_SIZE_CONTEXT` context episodes.
- Each episode includes its full trace — observations, amygdala outputs, planner proposals + reasoning, override decisions, executor calls + results.
- The downstream chain: subsequent cycles linked via `parent_id` until `HINDSIGHT_HORIZON` is reached or the trail goes cold.

## Outputs

A single reflection call emits two output streams:

```rust
struct Reflection {
    cycle_id: Uuid,                          // sleep cycle
    primary_episode: Uuid,                   // the wake cycle being reflected on
    outcome_labels: Vec<OutcomeLabel>,
    self_preferences: Vec<PreferencePair>,
}

struct OutcomeLabel {
    target_event_id: Uuid,                   // the predictive event being labeled
    label_kind: LabelKind,                   // see below
    value: LabelValue,                       // structured label
    rationale: String,                       // planner's reasoning
}

enum LabelKind {
    GoalProgress,              // per-step RPE: did the action achieve its stated reason?
    Valence,                   // what the amygdala's valence head should have output
    Arousal,                   // what arousal it should have predicted
    Novelty,                   // what novelty it should have predicted
    InterruptShouldHaveBeen,   // should the amygdala have interrupted at this candidate?
}

struct PreferencePair {
    context: TraceExcerpt,                   // the wake-time situation
    chosen: PlanWithReasoning,               // the wake-time committed Plan (goal + steps + reasons)
    preferred: PlanWithReasoning,            // what reflection thinks was better
    eventual_outcome: OutcomeSummary,
}
```

Both go into the trace as `Reflection` events for downstream consumers — outcome labels feed the trainer's amygdala-head and planner-override jobs; self-preferences feed planner DPO.

The preference pair is over **whole Plans** (goal + steps + reasons), not bare actions. This is what trains the planner to *justify well*: a preferred Plan with a better reason for the same action is a valid preference. Naomi learns reasons, not just moves.

## Prompt template (sketch)

The reflection prompt has the planner adopt a meta-perspective:

```
You are reviewing a past wake cycle of yours. You have access to:
- The original observation and your then-current working memory.
- Your prior amygdala signal and the candidate Plans you proposed.
- Any interrupts and your override decisions with justifications.
- The Plan you committed to (goal + steps with per-step reasons) and
  the actual outcome of each step.
- The downstream cycles that followed, including the user's reactions.

For this episode, produce:
1. OUTCOME LABELS for each predictive event:
   - For each executed step: GoalProgress in [-1, 1] — did this step
     achieve what its reason said it would? Roll up to the plan's goal.
   - For each amygdala firing: what should valence, arousal, novelty
     have been in hindsight? Should it have interrupted?
   Each label includes a rationale.
2. SELF-PREFERENCES — if you would now choose differently, write a
   preference pair: (the situation, the committed Plan, the better Plan
   you'd choose now, the eventual outcome). The preferred Plan can
   differ in action, in reason, in goal, or any combination — including
   "same action, better reason."

Be honest. If the wake decision was right, say so — don't manufacture
regret.
```

This template is provisional. Tuning the prompt is itself a design lever.

## Cost & batching

Reflection calls the planner model over batches sized by `BATCH_TOKEN_BUDGET`. Each cycle replays N batches. Total cost per sleep cycle scales with batch count × batch size.

Cost mitigations:
- Only reflect on episodes with `replay_priority > REPLAY_PRIORITY_FLOOR`.
- Batch multiple episodes per call so the planner does comparative work in one shot.
- Use a cheaper model (Haiku-class) for reflection if Opus is overkill — start at the wake-planner tier to establish quality, downscale once known.

## State

- Stateless across calls.
- Each call's outputs are persisted as trace events; multi-head trainer reads them downstream.

## Open questions

- **Honesty calibration.** Will the planner produce manufactured regrets to look thorough, or be too charitable to itself? Monitor self-preference rate; if reflection always finds fault (or never does), prompt-tune.
- **Prompt template versioning.** When we change the prompt, old reflection events become slightly different beasts. Version the template in the event payload so downstream consumers can filter.
- **Hindsight horizon.** How many downstream cycles does the planner see? Long horizons give better outcome attribution but cost more context. `HINDSIGHT_HORIZON` is the knob; tune empirically.
- **Cheaper model for reflection.** Worth trying Haiku/Sonnet for cost. Likely tradeoff: similar outcome labels, less nuanced preference rationales. Start at the wake-planner tier; downscale once known.
- **Reason-quality vs action-quality preferences.** When the wake action was correct but the reason was bad, the preference pair is "same action, better reason." Calibrate that the planner will write these — early prompts may bias toward action changes only.

## Future

- **Schema seeding** could revive as an additional output stream (`schema_seeds: Vec<SchemaSeed>`) emitted by the same call when a semantic store exists to consume them.
- **Skill seeding** likewise — would emit `skill_seeds` for a verifier/skill-library pipeline.
- **Counterfactual reflection:** "what if the planner had chosen candidate B instead?" Generate alternative trajectories and label them too.
- **Reflection-of-reflection:** at higher cycle counts, reflect on whether prior reflections were correct.
