# Tunable Parameters

All numerical values in the architecture are calibration knobs, not architectural commitments. Starting guesses below are anchors for first implementation; every one of these should be revisited once we have wake-loop telemetry, and many are sensitive to model selection (e.g., a Haiku-class amygdala has different latency / retry-budget tradeoffs than an Opus-class one).

This doc is the authoritative list. Per-component docs reference parameters by name; do not edit numbers in component docs without updating here.

## Working memory ([working_memory.md](wake/working_memory.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `CONV_WINDOW_MESSAGES` | 20–40 | Bounded ring on `conversation` |
| `RECENT_OUTCOMES_N` | 5–10 | Ring buffer size for recent outcome strings |
| `RETRIEVED_CAPACITY` | 10–20 | Hard cap on `retrieved` slots regardless of score |
| `INITIAL_SCORE_BASE` | 1.0 | Starting score for a new retrieved slot |
| `RETRIEVAL_VALENCE_BOOST` | 0.5 | Multiplier weight on `\|valence\|` at insertion |
| `DECAY_BASE` | 0.85 | Per-cycle multiplicative decay on retrieved scores |
| `RELEVANCE_THRESHOLD` | 0.6 | Cosine similarity threshold for current-obs refresh |
| `RELEVANCE_BOOST` | 1.0 | Score floor when a slot is relevant to current obs |
| `FLOOR` | 0.1 | Drop slots whose score falls below this |

## Hippocampus ([hippocampus.md](wake/hippocampus.md), [hippocampus_archiver.md](sleep/hippocampus_archiver.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `BASELINE_RETRIEVAL_K` | 5 | Top-K episodes returned per auto-retrieval |
| `DEEP_RECALL_K` | 20 | Top-K for planner-invoked recall |
| `HOT_INDEX_CAP` | 10K episodes | Hot retrieval index size; archiver enforces |
| `SUMMARIZE_THRESHOLD` | mid-tier score | Episodes below this get summary-only in hot index |
| `RECENCY_WEIGHT_α` | 0.3 | Weight of recency in baseline score |
| `IMPORTANCE_WEIGHT_β` | 0.4 | Weight of `\|valence\|` in baseline score |
| `SIMILARITY_WEIGHT_γ` | 0.3 | Weight of embedding distance in baseline score |
| `HIPPO_EMBEDDER` | bge-m3 (or current successor) | Single-vector encoder; Q8 ~350 MB resident |
| `RERANKER_HANDOFF_DELTA` | small positive | Eval improvement required to swap learned re-ranker for hand-tuned weights |

## Amygdala ([amygdala.md](wake/amygdala.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `INTERRUPT_THRESHOLD` | 0.5 | `interrupt_strength` above this fires the protocol at action commit |
| `RETRY_CAP` | 3 | Max retries before "proceed under protest" |
| `AMYGDALA_TRUNK` | RWKV-7 ~0.19B (or Mamba2 ~130M) | Streaming SSM; pretrained, sleep-fine-tuned |
| `AMYGDALA_TRUNK_QUANT` | Q8 | Quality / VRAM tradeoff at ~150-190 MB resident |
| `RND_PREDICTOR_SIZE` | ~5-10M params | Online novelty predictor; trains continuously during wake |
| `RND_TARGET_SIZE` | matches predictor | Frozen random target |
| `INTERRUPT_W_VALENCE` | 0.5 | Weight on `max(0, -valence)` in the derived `interrupt_strength` |
| `INTERRUPT_W_AROUSAL` | 0.3 | Weight on `arousal` |
| `INTERRUPT_W_NOVELTY` | 0.2 | Weight on `novelty` |
| `TRUNK_FT_CADENCE` | every N sleep cycles | How often to fine-tune the trunk (vs. heads-only updates) |
| `TRUNK_SHRINK_PERTURB_RATE` | small | Fraction of weights reset toward zero + Gaussian noise during periodic re-init |
| `STATE_CHECKPOINT_GRANULARITY` | every nap | When the trunk hidden state is persisted |

## Neuromodulator bus ([neuromodulator_bus.md](wake/neuromodulator_bus.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `AROUSAL_BASELINE` | 1.0 | Decay target |
| `AROUSAL_HALFLIFE` | seconds-to-minutes | Decay time constant; calibrate empirically |
| `AROUSAL_MAX` | 5.0 | Clamp to prevent runaway |
| `CONTEXT_PRESSURE_CONCISE` | 0.5 | Above: planner prefers concise outputs |
| `CONTEXT_PRESSURE_NAP_SOFT` | 0.7 | Schedule a nap on next quiet moment |
| `CONTEXT_PRESSURE_NAP_HARD` | 0.85 | Force nap; escalate to sleep if insufficient |
| `CONTEXT_PRESSURE_SLEEP` | 0.95 | Hard yield to sleep |
| `TONIC_REWARD_HALFLIFE` | hours | EMA constant |

## Planner ([planner.md](wake/planner.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `PLAN_LENGTH_CAP` | 5–10 steps | Per-engagement maximum |
| Planner model | Opus-class default | revisit on cost |
| Reasoning logging | text + tokens, prefix-deduped | Storage tradeoff |

## Replay buffer ([replay_buffer.md](sleep/replay_buffer.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `BATCH_SIZE_PRIMARY` | 1 | Episodes per batch as primary |
| `BATCH_SIZE_CONTEXT` | 2–5 | Context episodes per batch |
| `BATCH_TOKEN_BUDGET` | ~100K | Per-batch context budget |
| `REPLAY_PRIORITY_WEIGHT_α` | 0.5 | Weight of `replay_priority` in sample weight |
| `AGE_INVERSE_WEIGHT_β` | 0.3 | Recency weight |
| `DIVERSITY_WEIGHT_γ` | 0.2 | Anti-cluster weight |
| `UNIFORM_TAIL_FRACTION` | 0.1 | Fraction of batches sampled uniformly |
| `REPLAY_COUNT_DECAY` | 0.7 | Per-replay multiplicative discount |

## Reflection ([reflection.md](sleep/reflection.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `HINDSIGHT_HORIZON` | 5 cycles | Downstream cycles included in reflection context |
| Reflection model | Opus-class initially | Try Haiku-class for cost once a quality bar is established |
| `REPLAY_PRIORITY_FLOOR` | mid-tier | Skip episodes with `replay_priority` below this |

## Multi-head trainer ([multi_head_trainer.md](sleep/multi_head_trainer.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| Method (amygdala trunk) | LoRA fine-tune on replay-mixed batches | with periodic shrink-perturb |
| Method (arousal/valence heads) | supervised regression on reflector labels | small MLPs |
| Method (RND predictor) | continuous online SGD vs. frozen target | runs during wake, not sleep |
| Method (hippo re-ranker) | supervised regression on retrieval-usefulness labels | small MLP |
| Held-out eval size | ~50 episodes | Initial; expand thereafter |
| Rehearsal fraction per batch | 0.2 | Older labeled examples mixed in to prevent catastrophic forgetting |
| Eval-pass threshold for deploy | small positive delta vs. previous | Tune to balance progress vs. stability |

## Sleep scheduler ([scheduler.md](sleep/scheduler.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `IDLE_THRESHOLD` | minutes | No-observation window that triggers sleep |
| `SLEEP_HARD_TIMEOUT` | several hours | Cap; save partial progress and roll back rest |
| `TRIGGER_TRACE_VOLUME` | event count | Backlog threshold |

## SHY pruner ([shy_pruner.md](sleep/shy_pruner.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `SHY_SEMANTIC_DECAY` | 0.95 | Per-cycle salience multiplier on semantic store entries |
| `SHY_SKILL_DECAY` | 0.95 | On skill recency factor |
| `SHY_HIPPO_DECAY` | 0.9 | On hippocampus episode `replay_priority` |
| `SHY_FLOOR` | small | Below floor → archive (still photographic; salience-only effect) |

## Nap ([nap.md](sleep/nap.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `MIN_NAP_INTERVAL` | minutes | Frequency cap to avoid pathological loops |
| Compaction model | Haiku-class | Small LM for summarization |

## Calibration approach

1. **Bootstrap with starting guesses.** Don't block on calibration; ship and observe.
2. **Telemetry first.** Track per-cycle metrics (latency, retries, override rate, retrieval-useful rate, eval delta per sleep cycle) — these are the data SHY-equivalent decisions are made against.
3. **One knob at a time.** When tuning, change one parameter and run a fixed eval set; record the delta.
4. **Model-dependent.** A planner upgrade (Opus → Sonnet, or vice versa) invalidates several budgets. Revisit after any model change.
5. **Don't over-tune.** Many parameters interact non-linearly. Aim for "good enough", not optimal.
