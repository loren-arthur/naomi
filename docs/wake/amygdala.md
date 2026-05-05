# Amygdala

Continuously-running affective scalar predictor. Soft interrupt at action commits, never veto. Always feeling, never explaining.

> Thresholds, model size, and channel parameters are tunable. See [../tunables.md](../tunables.md).

## Purpose

Provide the affective signal the rest of the system uses to:

1. Condition the planner's posture (low arousal → routine; high → be careful).
2. Gate proposed external actions (raise interrupt on scary candidates).
3. Generate labels that make all other components trainable at sleep time. The amygdala is Naomi's reward function.
4. Eventually serve as the offline re-evaluator at sleep time (same weights, slower inference, with downstream consequences visible — the "walking-home cringe" pass).

The amygdala is *feeling*, not explanation. It emits scalars; the planner reads them alongside the world it shares with the amygdala and constructs reasons of its own when needed. Asking the amygdala for natural-language justification was importing a property the gating mechanism doesn't need.

## Continuous stream, not snapshot fires

The amygdala is **always running**. Its trunk consumes every state-affecting event in token order as it happens — observations, planner intermediate outputs, plan commits, executor results, retrieved memories, internal tool returns. The hidden state updates token-by-token; current scalar readouts are available at any moment.

Per-cycle "fires" are **state readouts at decision points**, not separate forward passes:

| Readout | When | Used for |
|---|---|---|
| **Input readout** | After the cycle's `Observation` tokens have been ingested | Sets `arousal` for this cycle; feeds the planner; can interrupt mid-plan when the trajectory is diverging |
| **Candidate readout** | After each proposed `(action, expected_outcome)` is fed as a hypothetical continuation | Per-candidate interrupt scalar; gates the planner's commit |

Same model, same state, two query points. The continuous-state design lets the amygdala detect "no progress" / "trajectory drifting from plan" naturally — state accumulates over cycles, so divergence shows up as latent-state drift without needing a special working-memory snapshot input.

## Consumes everything, interrupts at action commits

The amygdala's trunk consumes the **entire** state-affecting stream — including the planner's own internal reasoning. Naomi can be alarmed by her own thoughts before they become external actions, which is biologically accurate: the amygdala fires on imagined scenarios, not just sensory input.

But action-gating still happens at the **world boundary**:

- **Always:** the four scalars are continuously updated and readable by any component.
- **Always:** internal tool returns and planner thoughts feed the trunk and update the state.
- **Only at external action commits:** `interrupt_strength` is consulted as a gate; if it exceeds threshold, the soft-interrupt protocol fires.

This preserves both the biological accuracy ("scared by your own thoughts is a real phenomenon") and the safety property ("internal cognition isn't gated; only the planner's external commits are"). Rumination raises arousal; only commitment-to-action triggers an interrupt.

## Output

```
AmygdalaSignal {
    valence: f32,            // [-1, 1], signed; positive good, negative bad
    arousal: f32,            // [0, 1]
    novelty: f32,            // [0, 1]
    interrupt_strength: f32, // [0, 1]
}
```

Pure scalars. No string. The planner reads the bare signal and reads the same world the amygdala saw to construct any justification it needs for an override decision.

`replay_priority` is **not** emitted. Hippocampus computes `f(|valence|, novelty)` on write.

## Three-channel architecture

```
                  full state-affecting stream
                                │
                                ▼
            ┌───────────────────────────────────────┐
            │   Trunk: small SSM (RWKV-7 ~30-80M)   │
            │   pretrained, sleep-fine-tuned;        │
            │   continuous hidden state              │
            └───────────────────────────────────────┘
                                │
                       hidden state h_t
                                │
              ┌─────────────────┼─────────────────┐
              ▼                 ▼                 ▼
        novelty (RND)      arousal head      valence head
        fixed random       small MLP         small MLP
        target + online    on h_t            trained on
        predictor                            outcome labels
                                │
                                ▼
                  interrupt_strength = g(novelty, arousal, valence)
```

Three channels, three different training stories:

**Trunk.** Pretrained SSM (RWKV-7 0.19B-class or Mamba2 130M, quantized to Q8 for ~150-190 MB resident). Provides immediate competence — no months-long silent boot period. Sleep-time fine-tunes the trunk on replay-mixed batches of trace data, with periodic shrink-and-perturb to avoid drift.

**Novelty head — Random Network Distillation (RND).** A small fixed randomly-initialized "target" network plus a small trainable "predictor" network, both running on the trunk's hidden state. Predictor error = novelty. RND's two key properties:

- *Cold-start curve is correct.* High error everywhere on day one (predictor hasn't seen anything), differentiating as the predictor trains on real inputs. This is the "everything is new at first, settles over time" property.
- *Immune to aleatoric noise.* The target is deterministic, so high-entropy inputs (timestamps, IDs, formatting) become familiar after one exposure rather than permanently triggering "novelty." Avoids the noisy-TV failure mode that kills naive prediction-error novelty signals.

The RND predictor trains continuously online during wake against the frozen target. No labels needed. This channel runs unsupervised — true to the "Naomi-as-baby calibrates on her own stream" intent.

**Arousal head.** Small MLP on the trunk's hidden state. Outputs scalar in `[0, 1]`. Trained at sleep on reflector-emitted labels (high-arousal events as judged in hindsight by the planner-as-reflector). May incorporate latent-state-jump magnitude as an auxiliary input.

**Valence head.** Small MLP on the trunk's hidden state. Outputs scalar in `[-1, 1]`. Trained at sleep on outcome labels — was this state on a good or bad trajectory in retrospect? Valence is *not* derivable from prediction error; surprises can be good or bad. It requires supervised signal from reflection.

**Interrupt scalar** is a derived combination, not its own learned head:

```
interrupt_strength = clamp(
    w_v · max(0, -valence)        // negative-valence amplifies
  + w_a · arousal                  // raw arousal
  + w_n · novelty,                 // structural novelty
    0, 1
)
```

Weights tunable.

## Soft-interrupt protocol

When `interrupt_strength` exceeds `INTERRUPT_THRESHOLD` at an external action commit:

1. Trace logs an `Interrupt` event with `parent_id` → the candidate's trace event, including the raw scalars and a snapshot of the planner-visible context (working memory, recent observations).
2. Planner is invoked with the interrupt block as forced context. The planner constructs its own reason from the visible state — the amygdala does not provide one.
3. Planner produces either:
   - a different candidate (heeded), or
   - the same candidate + a justification (overrode) → logged as an `Override` event.
4. Retry capped at `RETRY_CAP` iterations. On cap, "proceed under protest" — most recent commit goes through with all interrupt context preserved in the trace.

The override decision is first-class training data. At sleep, `(Interrupt, Override?, eventual outcome)` produces training pairs for the arousal head (was the alarm calibrated?), valence head (did the trajectory actually go bad?), and the planner's preference dataset (was the override correct?).

## State

- Trunk hidden state (continuous, persisted across cycles).
- RND predictor weights (updated online during wake; checkpointed at nap/sleep).
- Trunk weights, head weights (frozen during wake, updated at sleep).

Hidden state checkpoints with the rest of the agent at nap/sleep. Wake resumes with the previous mood — a property the prior stateless design didn't have.

## Training

| Component | When | Signal | Method |
|---|---|---|---|
| Trunk | Sleep, periodic | Replay-mixed trace batches; next-token prediction | LoRA or small full-tune; shrink-and-perturb every N cycles |
| RND predictor | **Online during wake** | Frozen target's outputs on live trunk states | SGD step per token, no labels |
| Arousal head | Sleep | Reflector-emitted arousal labels | Supervised regression |
| Valence head | Sleep | Reflector-emitted outcome valence | Supervised regression |

The RND online update is the only weight change during wake, and it does not affect the planner's loop — it's a side process feeding the novelty scalar. This does not violate the "discrete training only" principle, which scopes to *agent-policy* weight updates; the RND predictor is a passive novelty scorer, not part of the policy.

## Tokenization

The trunk uses its pretrained tokenizer (RWKV-7 or Mamba2 BPE) extended with reserved special tokens for trace event types: `<obs>`, `<plan>`, `<exec>`, `<retrieval>`, `<tool>`, `<reflect>`, etc. Atomic event-type tokens prevent the structured-event boundaries from being split across BPE subwords. Specifics in `local_stack.md`.

Scalars from prior states (e.g., previous `arousal`) are *not* tokenized into the stream — they are concatenated as auxiliary inputs to the head MLPs, following DreamerV3's reward/discount handling pattern.

## Replay sampling for trunk fine-tune

Trunk fine-tune at sleep uses replay-mixed batches: recent trace tokens biased by recency, with a uniform tail sampled from the full historical trace. This is structurally similar to but distinct from the planner's reflection sampling (which composes episode batches for reflection prompts); they share the underlying trace but compose batches differently. Replay sampling is a query function over the trace, not a separate component.

## Why RND alone for novelty (rejected: Plan2Explore-style ensemble disagreement)

The single-trunk + RND design is committed. An ensemble of trunks providing a second epistemic-novelty axis (Plan2Explore / Exploration-by-Disagreement) was considered and rejected. Reasons:

1. RLeXplore (NeurIPS 2024) ranks RND ahead of Disagreement on average; it is not a weaker baseline.
2. RND already controls for aleatoric noise via its fixed random target — the property that motivates ensembles in noisy-TV settings.
3. Empirical separation between epistemic and structural-novelty estimators is rank-correlated ~0.8 (Mucsányi et al.), so a second epistemic signal adds less discriminative power than its theoretical distinctness suggests.
4. A shared-backbone ensemble at 30-80M trunk scale suffers documented diversity collapse (Epistemic Uncertainty Collapse, NeurIPS 2024); a full multi-trunk ensemble triples streaming state and sleep-finetune complexity.
5. If RND is observed to under-discriminate in operation, the cheaper next addition is the **trunk's own next-token prediction loss** as an ICM-style surprise signal — free, since the trunk is already computing it. Add a second epistemic model only if both RND and trunk-loss prove insufficient.

## Open questions

- **Trunk model selection.** RWKV-7 0.19B vs Mamba2 130M. RWKV-7's RNN-mode inference is purpose-built for streaming; Mamba2's tooling is broader. Prefer RWKV-7 unless tooling argues otherwise.
- **State persistence granularity.** Is the trunk's hidden state checkpointed every cycle, every nap, or only at sleep? Current default: every nap (cheap, frequent enough).
- **Channel-aware priors.** Does the same observation in different channels (e.g., terminal vs chat) need different baseline arousal? Default: handled implicitly via channel tokens in the stream; revisit if calibration is poor.

## Future

- Same model runs at sleep time as a re-evaluator alongside the planner-as-reflector ("walking-home cringe" pass).
- Multi-head amygdala beyond v1: separate heads for fear / reward / novelty / disgust dimensions sharing the trunk.
- Possible integration with cerebellum (forward model, v2+) — both are streaming predictors; they may share the trunk if architecturally compatible.
