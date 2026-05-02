# Multi-Head Trainer

Per-component fine-tuning jobs. Reads `OutcomeLabel` events from the trace (produced by reflection + direct labelers), runs training, produces new candidate weights for each component.

## Purpose

The training step. Every component with a learnable signal — amygdala, planner, cerebellum, OFC, vmPFC, selector — has its own training job here.

## Inputs

- Trace events from the sleep cycle's range, including all `OutcomeLabel` events from prior phases.
- Current model weights for each component being trained.
- Per-head training config (batch size, learning rate, LoRA params if used, etc.).

## Outputs

- Candidate new weights for each trained component (LoRA adapters or full weights, depending on the head).
- Training metrics per head (loss curves, eval scores, sample predictions).
- A `TrainingResult` event in the trace: which heads ran, what their eval deltas were.

The candidate weights are not deployed by the trainer — that's the validate/deploy phase's job.

## Per-head jobs

| Head | Loss | Data | Method |
|---|---|---|---|
| **Amygdala** | Cross-entropy on `(valence, novelty, interrupt?)` predictions vs reflection-labeled truth; regression on `arousal_delta` | All `AmygdalaInput` + `AmygdalaCandidate` events with their labels | LoRA fine-tune of the amygdala small-LM; supervised on the wake-output → sleep-verdict delta |
| **Planner DPO** | Direct preference optimization over `PreferencePair` events from reflection | All `self_preferences` from this cycle's reflections | DPO on a LoRA adapter; full base-model fine-tune is too expensive |
| **Cerebellum** | MSE on predicted vs actual observation embeddings | `predict_outcome` calls + their downstream `ExecutorResult`s | Standard regression head training |
| **OFC** | L2 on state-delta predictions | OFC tool calls + actual deltas | Standard regression |
| **vmPFC** | Regression on realized returns | Plan-level value predictions + outcome chains | Standard regression |
| **Selector** | Policy gradient on phasic RPE labels | Candidate sets + chosen index + realized returns | REINFORCE / PPO-lite |

## Amygdala training in detail

Inputs to the amygdala at wake: `(Observation, WorkingMemory snapshot)` for input firing; `(Candidate, expected_outcome, WorkingMemory)` for candidate firing.

Outputs: `(valence, arousal_delta, novelty, interrupt?)`.

Training data per cycle:
- Pull every `AmygdalaInput` and `AmygdalaCandidate` event with at least one matching `OutcomeLabel`.
- Each becomes a supervised example: `(input, wake-output, sleep-label) → minimize divergence(output, label)`.
- LoRA on the amygdala small-LM is the default approach. Full fine-tune is overkill.

Held-out eval: a fixed set of past episodes with known outcomes, kept out of training. Used by the validate phase to gate deployment.

## State

- Per-head LoRA adapters / weight files on disk.
- Training metrics history (track eval-score over many cycles to detect regressions or plateaus).
- Held-out eval set (constructed once, augmented periodically).

## Behavior

For each enabled head:
1. Pull labeled events from the trace cursor range.
2. Construct training batches.
3. Run training loop (configurable epochs, early stopping on eval).
4. Save candidate weights with cycle ID.
5. Emit `TrainingResult` event with metrics.

## Compute

- Single GPU on the orchestrator host suffices for the amygdala alone.
- Multi-head training across more components may need scheduling; some heads are independent and can run in parallel.

## Open questions

- **Amygdala backbone choice.** A 1B-class open model fine-tuned with LoRA is plausible. Calibrate after we have wake data flowing.
- **Adapter merging vs swapping.** When v2 lands more heads, do we keep separate LoRA adapters or merge into base weights periodically? Adapters are reversible and deploy-gateable; lean adapters.
- **Held-out eval construction.** Hand-built initially? Bootstrapped from early reflections? Hand-build a small set before the first training run; expand thereafter.
- **Catastrophic forgetting.** Repeated fine-tuning on recent data drifts the model away from earlier capabilities. Mitigate by including a "rehearsal" set of older labeled examples in every batch.

## Future

- **Curriculum:** order training examples from easy to hard within a cycle.
- **Cross-head shared losses:** if two heads are correlated (vmPFC and OFC), share gradient updates.
- **Online distillation:** at deploy time, distill multiple LoRA adapters into a single set of weights.
