# Trainer

Sleep-time training. Reads `OutcomeLabel` and `PlannerPreference` events from the trace (produced by reflection) and runs per-head training jobs.

> Per-head training config is tunable. See [../tunables.md](../tunables.md).

## Purpose

The training step. Every component with a learnable signal has a training job here. In v1 that's two: the planner (DPO) and the amygdala (heads + trunk). The framework is shaped to take more jobs as future predictors come online (cerebellum, vmPFC, OFC, ACC) — they all read the same trace and emit similarly-shaped labels.

## Inputs

- Trace events from the sleep cycle's range, including all `OutcomeLabel` and `PlannerPreference` events from reflection.
- Current model weights for each component being trained.
- Per-head training config (batch size, learning rate, LoRA params, etc.).

## Outputs

- New weights for each trained component (LoRA adapters or full weights, depending on the head).
- A `TrainingRun` event in the trace per job: which head ran, before/after checkpoint refs.

There is **no validate-and-deploy gate**. New weights deploy unconditionally. Sleep is allowed to regress on some tasks if it improves on others — the goal is *individuality*, not benchmark performance. The before-checkpoint exists for crash recovery (if training itself errors), not for "we got worse."

## Per-head jobs (v1)

| Head | Loss | Data | Method |
|---|---|---|---|
| **Planner DPO** | Direct preference optimization over `PreferencePair` events from reflection — preferences are over assistant-turn emissions (sequences of `<tool_call>` blocks with their per-step `reason` arguments, plus the model's pre-tool-call `<think>` text), so the planner learns to *justify well*, not only to act well | `self_preferences` from this cycle's reflections | DPO on a LoRA adapter; full base-model fine-tune is too expensive |
| **Amygdala heads** | Cross-entropy on `(Valence, Novelty, InterruptShouldHaveBeen)` predictions vs reflection-labeled truth; regression on `Arousal` | All `AmygdalaReadout` events (Input + Candidate) with their matching `OutcomeLabel` events | LoRA fine-tune of the amygdala small-LM trunk; supervised heads on top |

## Per-head jobs (deferred)

These come online when the corresponding wake-time predictor is added as a planner-callable tool:

| Head | Triggered when |
|---|---|
| **Cerebellum** (forward model) | `predict_outcome` tool exists; trains on `predict_outcome` calls + downstream `ExecutorResult` |
| **vmPFC** (value head) | `estimate_value` tool exists; trains on plan-level value predictions + realized goal-progress chains |
| **OFC** (state-delta predictor) | OFC tool exists; trains on state-delta predictions vs actuals |
| **ACC** (conflict monitor) | `check_conflict` tool exists; trains on conflict predictions vs realized override outcomes |

The trainer framework is the same for all of these — read trace events of the right kind, pair with labels, run the job. Adding a head = adding a row, not rebuilding the trainer.

## Amygdala training in detail

Inputs to the amygdala at wake: `(Observation, WorkingMemory snapshot)` for input firing; `(Candidate Plan, WorkingMemory)` for candidate firing.

Outputs: `(valence, arousal, novelty, interrupt_strength)`.

Training data per cycle:
- Pull every `AmygdalaReadout` event with at least one matching `OutcomeLabel` (Valence / Arousal / Novelty / InterruptShouldHaveBeen).
- Each becomes a supervised example: `(input, wake-output, sleep-label) → minimize divergence(output, label)`.
- The trunk is updated jointly with the heads via LoRA. Full fine-tune is overkill at the amygdala's scale.

## State

- Per-head LoRA adapters / weight files on disk.
- Training metrics history (loss curves, sample predictions). No held-out eval set in v1 — there's no gate to feed.

## Behavior

For each enabled head:
1. Pull labeled events from the trace cursor range.
2. Construct training batches.
3. Run training loop (configurable epochs).
4. Save new weights with cycle ID.
5. Emit `TrainingRun` event with before/after checkpoint refs.

## Compute

- Single GPU on the orchestrator host suffices for the amygdala alone.
- Planner DPO on a LoRA adapter is feasible on the same GPU for small base-model classes; large base models (Opus-class) require external compute.
- Heads are independent and can run in parallel when compute permits.

## Open questions

- **Amygdala backbone choice.** A 1B-class open model fine-tuned with LoRA is plausible. Calibrate after we have wake data flowing.
- **Catastrophic forgetting.** Repeated fine-tuning on recent data drifts the model away from earlier capabilities. The "individuality not excellence" principle accepts some of this — a personalized agent is supposed to drift. If drift goes too far (e.g., loses tool-call format), include a small "rehearsal" set of older labeled examples in every batch.
- **Adapter merging vs swapping.** When more heads land, do we keep separate LoRA adapters or merge into base weights periodically? Adapters are reversible; lean adapters until merging earns its keep.
- **DPO data size.** A single sleep cycle may produce few `PreferencePair` events (reflection is conservative about manufacturing regret). May need multi-cycle accumulation before each training run.

## Future

- **Curriculum:** order training examples from easy to hard within a cycle.
- **Cross-head shared losses:** if two heads are correlated (vmPFC and OFC), share gradient updates.
- **Online distillation:** at deploy time, distill multiple LoRA adapters into a single set of weights.
