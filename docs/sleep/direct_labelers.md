# Direct Labelers

Deterministic, cheap label generators for predictions with hard ground truth. The other half of the labeling pass; the planner's reflection covers everything that needs understanding.

## Purpose

Some predictions have unambiguous ground truth available in the trace itself — no LLM needed. These should be labeled mechanically because:
- LLM labeling is expensive; mechanical labeling is free.
- Mechanical labels are more consistent than LLM labels.
- They produce strong supervision signals (numerical errors, exact matches) that LLM labels can't.

## Labelers

| Labeler | Predicts | Ground truth | Loss / label |
|---|---|---|---|
| `expected_outcome_match` | Planner's `expected_outcome_text` per step | The actual `ExecutorResult` of that step | LLM-judge similarity score (single cheap call) OR exact pattern match per tool |
| `executor_success` | Did the chosen tool call succeed? | `ExecutorResult.error.is_some()` | Boolean |
| `retry_count` | Did the same tool need to be retried? | Trace pattern | Integer |
| `cerebellum_mse` | Cerebellum's predicted next observation | Actual next `Observation` | MSE on embeddings |
| `ofc_state_delta` | OFC's predicted state delta | Diff between pre- and post-action working memory | L2 / structured diff |
| `vmpfc_value` | vmPFC's predicted return | Realized return computed from outcome chain | Regression target |
| `selector_rpe` | Selector's chosen-candidate value | Realized return − value baseline | Phasic RPE label |

## Inputs

- Trace events from the cycle's range.
- For each predictive event, the chain of subsequent events (via `parent_id` walks).

## Outputs

`OutcomeLabel` events written to the trace, same shape as those produced by reflection. The multi-head trainer doesn't distinguish between source labelers — it just reads `OutcomeLabel` events targeting its component.

## Behavior

For each labeler, scan the trace cursor's range, find target events, walk the outcome chain, compute the label, emit an `OutcomeLabel` event.

Order: direct labelers run *before* reflection so the planner sees direct labels in its context (it can avoid relabeling the same things).

## `expected_outcome_match` — the most useful labeler

The planner committed each step with `expected_outcome_text`. The executor returned an actual result. Did they match? Three implementations from cheap to expensive:
1. **Exact pattern match per tool** (e.g., `git push` succeeds → "pushed N commits"). Hand-written matchers per tool.
2. **Cheap LLM judge** (Haiku-class, single call): "did this output match this expectation? yes/no/partial."
3. **Embedding similarity** between expected and actual.

Default mixes (1) and (2): hand-written matchers for the most common tools, LLM-judge fallback. Cost is bounded because the judge is small.

## State

Stateless. Reads trace, writes labels.

## Open questions

- **LLM-judge cost.** If `expected_outcome_match` calls an LLM per step, cost adds up. Mitigate by only labeling steps where the planner expressed strong expectation (long `expected_outcome_text`); skip routine ones.
- **What counts as a "match"?** A tool can succeed but produce surprising output. Boolean is too coarse; use a 3-class label (match / partial / mismatch).
- **Calibrating the LLM judge.** A judge that always says "match" is useless. Periodically eval the judge against human-labeled spot checks.

## Future

- **Per-tool labelers** as the tool registry grows. Each tool can ship with a labeler that knows its semantics.
- **Calibration loops:** the judge itself becomes a small fine-tuned model trained on planner-reflection-derived labels.
- **Online direct labeling:** some labels (executor success, retry count) could even be computed during wake, written immediately. Default: keep all labeling at sleep for simplicity.
