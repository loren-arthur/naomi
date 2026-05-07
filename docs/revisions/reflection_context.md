# Reflection-time context management

Two coordinated changes to how the sleep-time reflector consumes the trace, plus a wake-side defaults nudge that does most of the work.

Today, `render_prompt` (`agent/src/sleep/reflection.rs:542`) hard-truncates every tool result and observation to 200 chars regardless of importance, and the documented `BATCH_TOKEN_BUDGET` is not enforced anywhere. That's fine while wake activity is short conversational turns; it falls over for content-heavy episodes (reading a long chunk, reviewing a long user message) because the reflector never sees the content it's grading.

The fix is *not* a sleep-time priority system that decides which event kinds matter. The hierarchy of "what counts as content" should emerge from learning, not be assigned. The right lever is the input distribution: keep wake-time output small enough that a uniform per-event truncation captures the meaningful content. With that, the reflector needs only an honest budget contract and a uniform char ceiling.

The architectural commitments hold: planner-as-reflector, no mechanical labelers, photographic Tier 3, the loop covers everything (no kind-based special cases at sleep).

---

## 1. Shrink wake-time cycles so flat truncation suffices

**Problem.** The 200-char truncation in `payload_detail` is fine when an `Observation` or `ExecutorResult` carries ~200 chars of meaningful content. It's catastrophic when one carries 8 KB (e.g. a `read_doc_chunk` result). Today's wake-side defaults assume the former and produce the latter.

**Change.** Bring wake-side defaults down so that the dominant content-bearing events fit, mostly, inside a uniform truncation. Then raise that uniform truncation to a single moderate value (no per-kind tiers).

**Mechanism.**

1. Lower `read_doc_chunk`'s `DEFAULT_MAX_BYTES` from 8000 to ~1500. Keep the cap (`MAX_MAX_BYTES`) at 32k for cases where the planner explicitly wants more, but the default a content-cycle produces is small. More chunks per book; each chunk reflectable in full.
2. Raise the uniform per-event truncation in `payload_detail` from the current 80–200 char patchwork to a single value (e.g. 1600 chars) applied to every payload that has free-form text content — `Observation.raw`, `ExecutorResult.output`, `Override.justification`, `PlannerProposal.reasoning_text`, `PlanCommit.goal`. Scalar events (`AmygdalaReadout`, `NeuromodSnapshot`) keep their structured-format renderers; they're tiny anyway.
3. Document the contract: a wake-side tool that produces output should target ≤ `EVENT_TRUNCATION_CHARS` per call. The default for `read_doc_chunk` enforces this naturally; future content-emitting tools should follow the same convention.

**What this preserves.**

- No event-kind tiers at sleep. The reflector treats every event the same; what differs is how much wake-side work the planner did in one cycle.
- The planner can still explicitly request a larger `max_bytes` from `read_doc_chunk` when it has a reason to (e.g. wanting a whole short page in one shot). It just no longer happens by default.
- More cycles per book = more reflection batches = more granular outcome attribution. That's a feature: the reflector can grade "did Naomi understand paragraph N" rather than "did Naomi understand pages 1-5."

**Doc deltas.**

- `docs/sleep/reflection.md`: under "Cost & batching", state that per-event truncation is uniform at `EVENT_TRUNCATION_CHARS`. Drop the implicit assumption that observations are short.
- `docs/wake/tools.md` (when written) / `docs/revisions/teaching_cycle.md`: note the smaller default chunk size for `read_doc_chunk` and the convention that content-emitting tools should target the truncation size.
- `docs/tunables.md`: add `EVENT_TRUNCATION_CHARS` and `READ_DOC_DEFAULT_BYTES`.

**Risks / gotchas.**

- More cycles = more trace volume. At 1.5 KB/chunk vs 8 KB/chunk you have ~5× more cycles for the same book. Trace storage isn't the constraint (zstd compaction handles it), but reflection cost scales with episode count. With #2 below enforcing a token budget, this is bounded.
- A long user message (multi-paragraph correction, pasted log) still blows past the truncation. Acceptable: such events are rare and the reflector still sees the first 1600 chars, which is far more than today's 200. If they become frequent, the wake side can chunk user input the same way `read_doc_chunk` does; same convention.
- `EVENT_TRUNCATION_CHARS` is a single tunable that affects every event kind. Pick it conservatively (1600 is ~400 tokens) and tune up if reflection quality is content-bound after #2 lands.

---

## 2. Enforce a real per-batch token budget

**Problem.** `BATCH_TOKEN_BUDGET ~100K` is documented in `tunables.md:75` and ignored by `render_prompt`. The actual prompt size is determined by `(batch_size_primary + batch_size_context) × hindsight_horizon × per-event truncation` and can drift well above or below the budget depending on episode density. There's no honest contract with the underlying model.

This becomes more important after #1: more cycles means more episodes per batch in the worst case.

**Change.** `render_prompt` becomes budget-aware: assemble, measure, evict if over budget, in priority order.

**Mechanism.**

1. Add a token-count approximation (`char_count / 4` for English-heavy traces; if a real tokenizer is cheap to call, use it). Doesn't need to be exact — `BATCH_TOKEN_BUDGET` is already a soft target.
2. Build the prompt as today (with #1's uniform truncation), then check size against `BATCH_TOKEN_BUDGET`.
3. Eviction order, in increasing severity:
   - Drop `CONTEXT` episodes from the tail (most distal first) until under budget.
   - Drop `HINDSIGHT` chain entries from the tail (most distal-from-primary first).
   - Reduce `EVENT_TRUNCATION_CHARS` for this batch only, uniformly across remaining events, until under budget.
   - Last resort: split the primary across multiple reflection calls and merge results — but record this in the trace as `ReflectionSplit` so we know when it happened.
4. Emit a `ReflectionPromptStats` event per call: `{ tokens_in, tokens_budget, episodes_dropped, truncation_used }`. Visibility for tuning.

**What this preserves.**

- Eviction operates on episode count and uniform truncation only. No per-event-kind decisions enter the reflector's context shaping.
- The split-primary fallback is honest about itself via `ReflectionSplit`; downstream consumers can choose to be skeptical of split-batch labels.

**Doc deltas.**

- `docs/sleep/reflection.md`: under "Cost & batching", replace "Reflection calls the planner model over batches sized by `BATCH_TOKEN_BUDGET`" with the actual mechanism (build → measure → evict).
- `docs/wake/trace.md`: add `ReflectionPromptStats` and `ReflectionSplit` to sleep-emitted events.
- `docs/tunables.md`: keep `BATCH_TOKEN_BUDGET`; document the eviction priority.

**Risks / gotchas.**

- Token counting that's too cheap (char/4) under-counts code-heavy or non-English traces. Watch the eviction stats; if the budget is rarely hit, the approximation is conservative enough; if it's often hit, switch to a real tokenizer.
- Reducing `EVENT_TRUNCATION_CHARS` mid-batch is a degradation but it's uniform — every event takes the same hit. Acceptable; the alternative (drop more episodes) loses outcome attribution entirely.
- Splitting a primary across calls means a single primary's labels come from multiple reflector states. Acceptable as a fallback; the `ReflectionSplit` event tags this so downstream consumers can be skeptical.

---

## What we're explicitly *not* doing

- **No event-kind tiers** ("Tier A vs Tier B"). The hierarchy of what counts as content should emerge from amygdala salience and the reflector's own judgment, not be assigned by the architect. The wake-side fix above means we don't need such a hierarchy at sleep.
- **No salience-weighted per-event budgets.** Same principle. Also: the amygdala isn't calibrated until many sleep cycles in, and once it is, it should be feeding training, not priority tables.
- **No two-pass reflection.** With cycles small enough that one pass sees content in full, there's nothing to dig deeper into. If pathological cycles emerge after #1 lands, revisit.

---

## Application order

1. **#1 (shrink wake-side defaults, raise uniform truncation).** Smallest risk, biggest leverage. Most of the problem disappears here.
2. **#2 (token-budget enforcement).** Foundation for honesty about reflection cost; matters more after #1 because cycle count goes up. Has value standalone — even with today's truncations, an enforced batch budget is more honest than the current contract.

These two together turn reflection-time context management into something honest: bounded, uniform, and fed by wake-time output that's already the right size to grade.

## What I'd like your read on before applying

- `EVENT_TRUNCATION_CHARS = 1600` and `READ_DOC_DEFAULT_BYTES = 1500` as starting points. Conservative would be 1000 / 1000; bold would be 3200 / 3000. I have no prior to tune from.
- Whether the user-message path needs the same chunking convention now or later. If user messages routinely exceed 1600 chars in your usage, it's now; if not, it's later.
