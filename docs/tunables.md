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

## Hippocampus ([hippocampus.md](wake/hippocampus.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `BASELINE_RETRIEVAL_K` | 5 | Top-K episodes returned per auto-retrieval |
| `DEEP_RECALL_K` | 20 | Top-K for planner-invoked recall (when `deep_recall` tool exists) |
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

## Planner ([planner.md](wake/planner.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `PLAN_LENGTH_CAP` | 5–10 steps | Per-engagement maximum |
| Planner model | Opus-class default | revisit on cost |
| Reasoning logging | text + tokens, prefix-deduped | Storage tradeoff |

## Replay sampling (function over the trace, not a component)

| Parameter | Starting guess | Notes |
|---|---|---|
| `BATCH_SIZE_PRIMARY` | 1 | Episodes per reflection batch as primary |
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

## Trainer ([multi_head_trainer.md](sleep/multi_head_trainer.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| Method (planner DPO) | DPO over `PreferencePair` events on a LoRA adapter | preferences are over whole `Plan` objects |
| Method (amygdala trunk + heads) | LoRA fine-tune on replay-mixed batches | with periodic shrink-perturb |
| Method (RND predictor) | continuous online SGD vs. frozen target | runs during wake, not sleep |
| Method (hippo re-ranker) | supervised regression on retrieval-usefulness labels | small MLP |
| Rehearsal fraction per batch | 0.2 | Older labeled examples mixed in to slow catastrophic drift |

No deploy gate, no held-out eval set in v1. New weights deploy unconditionally — see "individuality not excellence."

## SHY pruner ([shy_pruner.md](sleep/shy_pruner.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `SHY_HIPPO_DECAY` | 0.95 | Per-cycle multiplier on hippocampus episode `replay_priority` |
| `SHY_REINFORCE_BUMP` | 0.1 | Score added when an episode is reinforced (re-retrieved or labeled high-impact) |

## Nap ([nap.md](sleep/nap.md))

| Parameter | Starting guess | Notes |
|---|---|---|
| `AROUSAL_BASELINE` | 1.0 | Reset target for `arousal` (also defined under Neuromod bus) |

## Paths and IO scope ([../agent/src/cfg.rs](../agent/src/cfg.rs))

Config-file knobs that shape Naomi's filesystem reach. All `~`-prefixed values are expanded against `$HOME`.

| Parameter | Starting value | Effect |
|---|---|---|
| `[paths] workspace` | `~/naomi` | Where naomi's read+write surface lives. `memories/` and `inbox/` hang off this. Held as a `cap_std::fs::Dir` capability — kernel refuses any escape via `..`, symlinks, or path swap |
| `[reads] allow` | `["~/repo", "~/3p"]` | Extra read roots beyond the always-implicit workspace + data_dir. Each is opened as a separate `cap_std::fs::Dir`. Non-existent roots are skipped at boot (info log) rather than fail startup |

## Worker subprocess ([../agent/src/cfg.rs](../agent/src/cfg.rs))

| Parameter | Starting value | Effect |
|---|---|---|
| `[worker] enabled` | `false` | Whether to spawn the legacy tool worker subprocess. The knowledge-engine tool surface registers everything in-process (cap-std-protected), so the worker is vestigial. Set `true` only for legacy python tooling |
| `[worker] run_as` | unset | Unix user the worker drops to via `sudo -n -u <user>` when spawned. No effect when `enabled = false` |

## Planner serving ([../agent/src/cfg.rs](../agent/src/cfg.rs))

| Parameter | Starting value | Effect |
|---|---|---|
| `[planner] n_ctx` | `16384` | llama.cpp `--n_ctx`. Hard wall on prompt + output tokens. KV scales linearly |
| `[planner] kv_quant` | `"q8_0"` | KV cache element type. `q8_0` halves KV memory vs fp16 default and auto-enables `--flash_attn true` (required for quantized KV) |
| `[embedder] n_ctx` | `8192` | bge-m3's max input; no benefit going higher |

## Idle consolidation (Tier 3) ([../agent/src/consolidation.rs](../agent/src/consolidation.rs))

| Parameter | Starting value | Notes |
|---|---|---|
| `MAX_WINDOW_RENDER_CHARS` | `3000` | Cap on rendered trace per window. Holds the prompt under a 16K context with system prompt + tool defs + reply budget |
| `SALIENCE_FLOOR` | `0.15` | Minimum `\|valence\|` or `arousal` in any cycle for a window to be consolidated. Handcrafted heuristic — known training target |
| `MAX_WINDOWS_PER_PASS` | `3` | Bounds planner cost on a long backlog |
| `idle_consolidation_interval_ms` | 5 min | Idle window after the last chat input before consolidation fires |
| Allowed tools | `write_file`, `edit_file`, `delete_file`, `link`, `unlink` | Tier 3 deliberately doesn't expose research / lifecycle tools |

## Calibration approach

1. **Bootstrap with starting guesses.** Don't block on calibration; ship and observe.
2. **Telemetry first.** Track per-cycle metrics (latency, retries, override rate, retrieval-useful rate, eval delta per sleep cycle) — these are the data SHY-equivalent decisions are made against.
3. **One knob at a time.** When tuning, change one parameter and run a fixed eval set; record the delta.
4. **Model-dependent.** A planner upgrade (Opus → Sonnet, or vice versa) invalidates several budgets. Revisit after any model change.
5. **Don't over-tune.** Many parameters interact non-linearly. Aim for "good enough", not optimal.
