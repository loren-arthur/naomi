# Reflection (Planner at Sleep Time)

The planner — same model and weights as wake — running over batches of past episodes with downstream consequences visible. This single component subsumes outcome detection, schema extraction, and skill seeding. The biggest piece of the sleep cycle.

> Hindsight horizon, model choice, and priority floor are tunable. See [../tunables.md](../tunables.md).

## Purpose

Sit down and think about what happened. For each replayed episode, with full hindsight:
- **Was the outcome good or bad?** (per-prediction labels for the multi-head trainer)
- **What pattern is this an instance of?** (candidate generalized knowledge for the semantic store)
- **Was there a reusable procedure here?** (candidate composite skills for the skill library)
- **What should wake-me have done differently?** (preference data for planner self-improvement)

Same model as wake-time planning, in a different prompt template. Biologically PFC + DMN doing autobiographical reflection (`docs/brain.md:60`).

## Inputs

- A `Batch` from the replay buffer: `BATCH_SIZE_PRIMARY` primary episode(s) + `BATCH_SIZE_CONTEXT` context episodes.
- Each episode includes its full trace — observations, amygdala outputs, planner proposals + reasoning, override decisions, executor calls + results.
- The downstream chain: subsequent cycles linked via `parent_id` until `HINDSIGHT_HORIZON` is reached or the trail goes cold.

## Outputs

A single reflection call emits four output streams:

```rust
struct Reflection {
    cycle_id: Uuid,                          // sleep cycle
    primary_episode: Uuid,                   // the wake cycle being reflected on
    outcome_labels: Vec<OutcomeLabel>,
    schema_seeds: Vec<SchemaSeed>,
    skill_seeds: Vec<SkillSeed>,
    self_preferences: Vec<PreferencePair>,
}

struct OutcomeLabel {
    target_event_id: Uuid,                   // the predictive event being labeled
    label_kind: LabelKind,                   // per prediction type
    value: LabelValue,                       // structured label
    rationale: String,                       // planner's reasoning
}

struct SchemaSeed {
    pattern_text: String,                    // "when X, Y usually follows"
    supporting_episodes: Vec<Uuid>,
    confidence: f32,
}

struct SkillSeed {
    description: String,
    code_or_procedure: String,
    supporting_episodes: Vec<Uuid>,
    estimated_value: f32,
}

struct PreferencePair {
    context: TraceExcerpt,                   // the wake-time situation
    chosen: ActionWithReasoning,             // what wake-planner did
    preferred: ActionWithReasoning,          // what reflection thinks was better
    eventual_outcome: OutcomeSummary,
}
```

All four go into the trace as `Reflection` events for downstream consumers — outcome labels feed the multi-head trainer; schema seeds feed the semantic store; skill seeds feed the skill library; self-preferences feed planner DPO.

## Prompt template (sketch)

The reflection prompt has the planner adopt a meta-perspective:

```
You are reviewing a past wake cycle of yours. You have access to:
- The original observation and your then-current working memory.
- Your prior amygdala signal and the candidates you proposed.
- Any interrupts and your override decisions with justifications.
- The action you committed to and its actual outcome.
- The downstream cycles that followed, including the user's reactions.

For this episode, produce:
1. OUTCOME LABELS — for each predictive event in the trace (amygdala
   firings, override decisions, planner expected outcomes), say whether
   it was right or wrong, with rationale.
2. SCHEMA SEEDS — any generalized pattern this episode exemplifies
   ("when X happens, Y tends to follow"). Be conservative; require
   supporting evidence in the context episodes.
3. SKILL SEEDS — any reusable procedure that worked (or that you wish
   you had). Frame as a tool description + procedure.
4. SELF-PREFERENCES — if you would now choose differently, write a
   preference pair: (the situation, what you chose, what you'd choose
   now, the eventual outcome).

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

- **Honesty calibration.** Will the planner produce manufactured regrets to look thorough, or be too charitable to itself? Monitor self-preference rate against an eval set; if reflection always finds fault (or never does), prompt-tune.
- **Schema-seed dedup.** Many episodes will yield similar schema seeds. Collect freely; dedup at ingest time when the semantic store consumes them.
- **Prompt template versioning.** When we change the prompt, old reflection events become slightly different beasts. Version the template in the event payload so downstream consumers can filter.
- **Hindsight horizon.** How many downstream cycles does the planner see? Long horizons give better outcome attribution but cost more context. `HINDSIGHT_HORIZON` is the knob; tune empirically.
- **Cheaper model for reflection.** Worth trying Haiku/Sonnet for cost. Likely tradeoff: less nuanced schema seeds, similar outcome labels. The model choice is itself a tunable.

## Future

- **Planner DPO training** consumes `self_preferences`. The reflection itself improves at predicting better choices.
- **Schema ingest** pipeline: dedupe schema seeds, score by frequency × valence, write to semantic store with confidence decay.
- **Skill verification:** sandbox-execute skill seeds, dedupe against existing skills, promote to skill library on success.
- **Counterfactual reflection:** "what if the planner had chosen candidate B instead?" Generate alternative trajectories and label them too.
- **Reflection-of-reflection:** at higher cycle counts, reflect on whether prior reflections were correct.
