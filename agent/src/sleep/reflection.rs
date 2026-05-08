//! Sleep-time reflection — the planner running with hindsight.
//!
//! Reads a `Batch` from the replay sampler, renders it into a prompt
//! the [`ReflectionJudge`] can answer, parses the structured response,
//! and emits `Reflection`, `OutcomeLabel`, and `PlannerPreference`
//! events back into the trace.
//!
//! The judge is parameterized so a sleep cycle can run against the
//! local planner (default) or a cloud judge (Claude with caching). The
//! prompt template is the same — backends differ only in latency, cost,
//! and prompt-cache behavior.

use std::collections::HashMap;

use naomi_inference::{
    ChatCompletionRequest, ChatMessage, NaomiId, ReflectionJudge, SamplingConfig,
};
use naomi_trace::{
    AmygdalaReadout, AmygdalaReadoutKind, CycleId, Event, EventId,
    JudgmentDivergence as JudgmentDivergenceEvent, OutcomeLabel as OutcomeLabelEvent,
    OutcomeLabelKind, Payload, PlannerPreference as PlannerPreferenceEvent,
    Reflection as ReflectionEvent, ReflectionPromptStats as ReflectionPromptStatsEvent,
    SleepProgress as SleepProgressEvent, ThreadId, TraceWriter, event::Clock,
};
use serde::Deserialize;
use thiserror::Error;
use tracing::warn;

use crate::sleep::replay::{Batch, Episode};

#[derive(Debug, Error)]
pub enum ReflectionError {
    #[error("inference error: {0}")]
    Inference(#[from] naomi_inference::InferenceError),
    #[error("trace write error: {0}")]
    Trace(#[from] naomi_trace::WriteError),
    #[error("reflection response did not parse as JSON: {0}")]
    Parse(String),
}

/// Per-batch summary of what reflection emitted.
#[derive(Debug, Default)]
pub struct ReflectionStats {
    pub batches: usize,
    /// Batches that errored mid-flight (inference timeout, malformed
    /// model JSON, etc.) and were skipped. Sleep continues with whatever
    /// labels the surviving batches produced.
    pub failed_batches: usize,
    pub outcome_labels: usize,
    pub preferences: usize,
    /// Subset of `outcome_labels` that cleared the training-eligibility
    /// floor (revision #5).
    pub training_eligible_labels: usize,
    /// Number of `JudgmentDivergence` events emitted (revision #3).
    pub judgment_divergences: usize,
    /// Sum of `|divergence|` across all emitted divergence events;
    /// the mean is `judgment_divergence_abs_sum / judgment_divergences`.
    pub judgment_divergence_abs_sum: f32,
}

impl ReflectionStats {
    pub fn eligibility_ratio(&self) -> Option<f32> {
        if self.outcome_labels == 0 {
            None
        } else {
            Some(self.training_eligible_labels as f32 / self.outcome_labels as f32)
        }
    }

    pub fn mean_abs_divergence(&self) -> Option<f32> {
        if self.judgment_divergences == 0 {
            None
        } else {
            Some(self.judgment_divergence_abs_sum / self.judgment_divergences as f32)
        }
    }
}

/// JSON shape returned by the reflection prompt. Matches the prompt's
/// instructions in `prompt_template`.
#[derive(Debug, Deserialize)]
struct JudgeOutput {
    #[serde(default)]
    summary: String,
    #[serde(default)]
    outcome_labels: Vec<JudgeOutcomeLabel>,
    #[serde(default)]
    preferences: Vec<JudgePreference>,
}

#[derive(Debug, Deserialize)]
struct JudgeOutcomeLabel {
    /// String form of the target event UUID. The judge is told to copy
    /// these verbatim from the prompt's event listing.
    target_event_id: String,
    label_kind: String,
    value: f32,
    #[serde(default)]
    rationale: String,
}

#[derive(Debug, Deserialize)]
struct JudgePreference {
    /// UUID of the wake-time committed proposal/plan event.
    chosen_event_id: String,
    /// UUID of the alternative — either another candidate from the same
    /// proposal or, when the judge constructs a counterfactual, any
    /// reference event the prompt provided.
    rejected_event_id: String,
    #[serde(default)]
    rationale: String,
}

pub struct Reflector<'a, J: ?Sized> {
    pub naomi_id: NaomiId,
    pub clock: &'a Clock,
    pub trace: &'a TraceWriter,
    pub judge: &'a J,
    pub thread_id: Option<ThreadId>,
    /// Floor on `|GoalProgress|` for a label to clear the RPE half of
    /// the training-eligibility AND rule (revision #5).
    pub rpe_train_floor: f32,
    /// Floor on `|wake amygdala valence|` for a cycle to clear the
    /// salience half of the AND rule.
    pub valence_train_floor: f32,
    /// Per-event truncation + per-batch token budget for prompt assembly.
    /// Eviction (context → hindsight → truncation) keeps a single batch
    /// under `budget.token_budget` when possible.
    pub budget: BudgetPolicy,
    /// Naomi's personality, prepended to the reflection system prompt
    /// so hindsight valence/arousal labels reflect *this* Naomi's
    /// reactivity rather than a generic stance. Empty string when no
    /// personality is configured.
    pub personality: &'a str,
    /// Parent sleep cycle id. Per-batch `SleepProgress` markers are
    /// emitted under this id so the TUI groups them with the
    /// surrounding `SleepPhase` start/end pair.
    pub sleep_cycle_id: CycleId,
}

impl<'a, J> Reflector<'a, J>
where
    J: ReflectionJudge + ?Sized,
{
    pub async fn run(&self, batches: Vec<Batch>) -> Result<ReflectionStats, ReflectionError> {
        let mut stats = ReflectionStats::default();
        let total = batches.len() as u32;
        for (i, batch) in batches.into_iter().enumerate() {
            // Emit progress *before* the batch so the TUI shows
            // "batch i/N starting" while the judge call is in flight,
            // not just after it completes.
            self.emit_batch_progress(i as u32 + 1, total).await;
            // Per-batch resilience: a transient backend or parse failure on
            // one batch must not throw away the labels we've already
            // committed from earlier batches. We log the failure, count it,
            // and continue. Trace-write failures still bubble up because
            // they indicate a system-level problem (disk full, db gone)
            // that won't fix itself by skipping a batch.
            match self.run_batch(&batch, &mut stats).await {
                Ok(()) => stats.batches += 1,
                Err(ReflectionError::Trace(e)) => return Err(ReflectionError::Trace(e)),
                Err(e) => {
                    warn!(
                        batch_index = i + 1,
                        total = total,
                        error = %e,
                        "reflection batch failed; skipping and continuing",
                    );
                    stats.failed_batches += 1;
                }
            }
        }
        Ok(stats)
    }

    async fn emit_batch_progress(&self, step: u32, total: u32) {
        let ev = Event::new(
            self.clock,
            self.sleep_cycle_id,
            None,
            self.thread_id,
            Payload::SleepProgress(SleepProgressEvent {
                phase: "reflection".to_string(),
                head: None,
                step: Some(step),
                total: Some(total),
                metrics: Default::default(),
                message: None,
            }),
        );
        if let Err(e) = self.trace.write(ev).await {
            warn!(error = %e, "reflection: failed to write SleepProgress event");
        }
    }

    async fn run_batch(
        &self,
        batch: &Batch,
        stats: &mut ReflectionStats,
    ) -> Result<(), ReflectionError> {
        let (prompt, report) = render_prompt_with_budget(batch, &self.budget);
        if report.over_budget {
            warn!(
                tokens_in = report.tokens_in,
                tokens_budget = report.tokens_budget,
                truncation = report.truncation_used,
                "reflection batch over budget at truncation floor; sending anyway",
            );
        }
        // We pass the JSON schema so backends that support grammar-enforced
        // output (llama.cpp/llama-cpp-python via `response_format: json_schema`,
        // vLLM via `guided_json`) cannot emit unbalanced braces or stop
        // mid-object. We still parse the prose form as a fallback for backends
        // that ignore the schema and return free-form text.
        // `/no_think` is a Qwen3 chat-template directive that disables
        // the `<think>...</think>` reasoning block. Reflection produces a
        // structured JSON object; the chain-of-thought overhead burns
        // tokens and frequently exhausts the budget before the model
        // reaches the JSON. Other model families ignore the token.
        let req = ChatCompletionRequest {
            naomi_id: self.naomi_id,
            adapter_id: None,
            system: build_system_prompt(self.personality),
            messages: vec![ChatMessage::user(format!("{prompt}\n\n/no_think"))],
            response_schema: Some(response_schema()),
            tools: Vec::new(),
            sampling: SamplingConfig {
                temperature: 0.2,
                top_p: 0.9,
                max_tokens: 4096,
                stop: Vec::new(),
            },
        };

        let resp = self.judge.judge(req).await?;
        let parsed: JudgeOutput = parse_response(&resp.text, resp.structured.as_ref())?;

        let primary_cycles: Vec<CycleId> = batch.primaries.iter().map(|p| p.cycle_id).collect();
        let valid_event_ids = collect_event_ids(batch);
        let event_index = collect_event_index(batch);
        let cycle_max_abs_valence = collect_cycle_max_abs_valence(batch);

        // Sleep cycle id for these reflection events. We mint a fresh
        // cycle id per batch so the reflection events for one primary
        // are easy to filter together downstream.
        let sleep_cycle = CycleId::new();

        let prompt_stats = Event::new(
            self.clock,
            sleep_cycle,
            None,
            self.thread_id,
            Payload::ReflectionPromptStats(ReflectionPromptStatsEvent {
                tokens_in: report.tokens_in,
                tokens_budget: report.tokens_budget,
                context_episodes_dropped: report.context_episodes_dropped,
                hindsight_cycles_dropped: report.hindsight_cycles_dropped,
                truncation_used: report.truncation_used,
                over_budget: report.over_budget,
            }),
        );
        self.trace.write(prompt_stats).await?;

        let reflection = Event::new(
            self.clock,
            sleep_cycle,
            None,
            self.thread_id,
            Payload::Reflection(ReflectionEvent {
                episodes: primary_cycles,
                reasoning_text: parsed.summary,
            }),
        );
        let reflection_id = reflection.event_id;
        self.trace.write(reflection).await?;

        for label in parsed.outcome_labels {
            let Some(target) = parse_event_id(&label.target_event_id, &valid_event_ids) else {
                warn!(
                    target = %label.target_event_id,
                    "reflection label references unknown event; dropping"
                );
                continue;
            };
            let Some(kind) = parse_label_kind(&label.label_kind) else {
                warn!(kind = %label.label_kind, "unknown label kind; dropping");
                continue;
            };

            let target_event = event_index.get(&target).copied();
            // Strict target typing: prevents the trainer from feeding e.g.
            // a goal_progress label on an AmygdalaReadout into the
            // valence head's loss (or vice versa). Mismatches are a
            // judge-side prompt error, not data we want to keep.
            if !label_target_matches(kind, target_event) {
                warn!(
                    kind = %label.label_kind,
                    target = %label.target_event_id,
                    "reflection label target type mismatched kind; dropping"
                );
                continue;
            }
            let training_eligible = self.compute_eligibility(
                kind,
                label.value,
                target_event,
                &cycle_max_abs_valence,
            );

            let label_event = Event::new(
                self.clock,
                sleep_cycle,
                Some(reflection_id),
                self.thread_id,
                Payload::OutcomeLabel(OutcomeLabelEvent {
                    subject_event_id: target,
                    label_kind: kind,
                    value: label.value,
                    rationale: label.rationale,
                    training_eligible,
                }),
            );
            let label_event_id = label_event.event_id;
            self.trace.write(label_event).await?;
            stats.outcome_labels += 1;
            if training_eligible {
                stats.training_eligible_labels += 1;
            }

            // Cross-check (revision #3): emit `JudgmentDivergence` when
            // a Valence label targets an `AmygdalaReadout` event we can
            // pair with. Other label kinds either do not have a wake
            // counterpart on the readout (GoalProgress targets plan
            // events) or are themselves the predictor's training
            // signal.
            if matches!(kind, OutcomeLabelKind::Valence) {
                if let Some(target_ev) = target_event {
                    if let Payload::AmygdalaReadout(readout) = &target_ev.payload {
                        let wake = readout.signal.valence;
                        let divergence = label.value - wake;
                        let div_event = Event::new(
                            self.clock,
                            sleep_cycle,
                            Some(reflection_id),
                            self.thread_id,
                            Payload::JudgmentDivergence(JudgmentDivergenceEvent {
                                subject_event_id: target,
                                label_event_id,
                                wake_value: wake,
                                hindsight_value: label.value,
                                divergence,
                            }),
                        );
                        self.trace.write(div_event).await?;
                        stats.judgment_divergences += 1;
                        stats.judgment_divergence_abs_sum += divergence.abs();
                    }
                }
            }
        }

        for pref in parsed.preferences {
            let Some(chosen) = parse_event_id(&pref.chosen_event_id, &valid_event_ids) else {
                warn!(chosen = %pref.chosen_event_id, "preference chosen_event_id unknown; dropping");
                continue;
            };
            let Some(rejected) = parse_event_id(&pref.rejected_event_id, &valid_event_ids) else {
                warn!(rejected = %pref.rejected_event_id, "preference rejected_event_id unknown; dropping");
                continue;
            };
            let ev = Event::new(
                self.clock,
                sleep_cycle,
                Some(reflection_id),
                self.thread_id,
                Payload::PlannerPreference(PlannerPreferenceEvent {
                    chosen_event_id: chosen,
                    rejected_event_id: rejected,
                    rationale: pref.rationale,
                }),
            );
            self.trace.write(ev).await?;
            stats.preferences += 1;
        }

        Ok(())
    }
}

impl<'a, J> Reflector<'a, J>
where
    J: ReflectionJudge + ?Sized,
{
    /// Apply the AND rule from revision #5: a label is training-eligible
    /// when both its hindsight value and the wake-time amygdala salience
    /// for its cycle clear their respective floors. Behavior depends on
    /// label kind:
    ///
    /// - `GoalProgress`: `|value| > rpe_train_floor` AND
    ///   `max |valence| in the labeled event's cycle > valence_train_floor`.
    /// - `Valence`/`Arousal`/`Novelty`/`InterruptShouldHaveBeen`:
    ///   `|value| > valence_train_floor` (these labels train the
    ///   amygdala directly; the salience signal *is* the value).
    fn compute_eligibility(
        &self,
        kind: OutcomeLabelKind,
        value: f32,
        target_event: Option<&Event>,
        cycle_max_abs_valence: &HashMap<CycleId, f32>,
    ) -> bool {
        match kind {
            OutcomeLabelKind::GoalProgress => {
                if value.abs() < self.rpe_train_floor {
                    return false;
                }
                let Some(ev) = target_event else { return false };
                let salience = cycle_max_abs_valence
                    .get(&ev.cycle_id)
                    .copied()
                    .unwrap_or(0.0);
                salience > self.valence_train_floor
            }
            OutcomeLabelKind::Valence
            | OutcomeLabelKind::Arousal
            | OutcomeLabelKind::Novelty
            | OutcomeLabelKind::InterruptShouldHaveBeen => {
                value.abs() > self.valence_train_floor
            }
        }
    }
}

/// Build a `EventId -> &Event` index over everything in the batch.
/// Used by the eligibility / divergence pass to look up the targeted
/// event without walking the batch each time.
fn collect_event_index(batch: &Batch) -> HashMap<EventId, &Event> {
    let mut out = HashMap::new();
    for ep in batch
        .primaries
        .iter()
        .chain(batch.context.iter())
        .chain(batch.hindsight.iter().flatten())
    {
        for ev in &ep.events {
            out.insert(ev.event_id, ev);
        }
    }
    out
}

/// Collect the maximum `|valence|` from `AmygdalaReadout` events per
/// cycle in the batch. Used by `compute_eligibility` to decide whether
/// a `GoalProgress` label clears the amygdala salience half of the AND
/// rule.
fn collect_cycle_max_abs_valence(batch: &Batch) -> HashMap<CycleId, f32> {
    let mut out: HashMap<CycleId, f32> = HashMap::new();
    for ep in batch
        .primaries
        .iter()
        .chain(batch.context.iter())
        .chain(batch.hindsight.iter().flatten())
    {
        for ev in &ep.events {
            if let Payload::AmygdalaReadout(AmygdalaReadout {
                readout_kind: AmygdalaReadoutKind::Input,
                signal,
                ..
            }) = &ev.payload
            {
                let v = signal.valence.abs();
                let entry = out.entry(ev.cycle_id).or_insert(0.0);
                if v > *entry {
                    *entry = v;
                }
            }
        }
    }
    out
}

fn collect_event_ids(batch: &Batch) -> HashMap<String, EventId> {
    let mut out = HashMap::new();
    let mut push = |ep: &Episode| {
        for ev in &ep.events {
            out.insert(ev.event_id.to_string(), ev.event_id);
        }
    };
    for ep in &batch.primaries {
        push(ep);
    }
    for ep in &batch.context {
        push(ep);
    }
    for chain in &batch.hindsight {
        for ep in chain {
            push(ep);
        }
    }
    out
}

fn parse_event_id(raw: &str, valid: &HashMap<String, EventId>) -> Option<EventId> {
    valid.get(raw.trim()).copied()
}

/// Verify the target event's payload type is the one this label kind is
/// supposed to train. Returns `false` (drop) when the target is missing
/// from the batch index — without an event we can't validate it.
fn label_target_matches(kind: OutcomeLabelKind, target: Option<&Event>) -> bool {
    let Some(ev) = target else { return false };
    match kind {
        OutcomeLabelKind::GoalProgress => matches!(ev.payload, Payload::ExecutorResult(_)),
        OutcomeLabelKind::Valence
        | OutcomeLabelKind::Arousal
        | OutcomeLabelKind::Novelty
        | OutcomeLabelKind::InterruptShouldHaveBeen => {
            matches!(ev.payload, Payload::AmygdalaReadout(_))
        }
    }
}

fn parse_label_kind(raw: &str) -> Option<OutcomeLabelKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "goal_progress" | "goalprogress" => Some(OutcomeLabelKind::GoalProgress),
        "valence" => Some(OutcomeLabelKind::Valence),
        "arousal" => Some(OutcomeLabelKind::Arousal),
        "novelty" => Some(OutcomeLabelKind::Novelty),
        "interrupt_should_have_been" | "interruptshouldhavebeen" => {
            Some(OutcomeLabelKind::InterruptShouldHaveBeen)
        }
        _ => None,
    }
}

fn parse_response(
    text: &str,
    structured: Option<&serde_json::Value>,
) -> Result<JudgeOutput, ReflectionError> {
    if let Some(value) = structured {
        return serde_json::from_value(value.clone())
            .map_err(|e| ReflectionError::Parse(format!("structured: {e}")));
    }
    // Backends that don't honor `response_schema` (llama.cpp's
    // OpenAI-compat server, plus models like Qwen3 that prefix output
    // with `<think>...</think>` reasoning) return JSON inside arbitrary
    // surrounding prose. Locate the outermost `{...}` block and parse
    // that.
    let body = match extract_json_object(text) {
        Some(b) => b,
        None => {
            // Log the full response so we can tell whether the model ran
            // out of tokens mid-object, never opened one, or emitted
            // unbalanced braces. The error itself only carries a preview.
            warn!(response = %text, "reflection: no balanced `{{...}}` found in response");
            return Err(ReflectionError::Parse(format!(
                "no `{{...}}` JSON object in response: {}",
                preview(text)
            )));
        }
    };
    serde_json::from_str(&body).map_err(|e| {
        warn!(body = %body, error = %e, "reflection: extracted JSON failed to deserialize");
        ReflectionError::Parse(format!("text: {e}"))
    })
}

fn preview(s: &str) -> String {
    let snippet: String = s.chars().take(160).collect();
    if s.chars().count() > 160 {
        format!("{snippet}…")
    } else {
        snippet
    }
}

/// Find the first balanced `{...}` block in `text`. Tolerates
/// reasoning prose, `<think>` tags, code fences, and trailing text
/// after the JSON ends. Honors string boundaries so braces inside
/// quoted strings don't throw off the depth count.
fn extract_json_object(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth: usize = 0;
    let mut in_str = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if escape {
            escape = false;
            continue;
        }
        match b {
            b'\\' if in_str => escape = true,
            b'"' => in_str = !in_str,
            b'{' if !in_str => depth += 1,
            b'}' if !in_str => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[start..=i].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

const REFLECTION_SYSTEM: &str = "You are reviewing a past wake cycle with full hindsight. \
You are NOT continuing any user task or producing assistance — you are scoring history. \
Your job is twofold: (1) for each predictive event, write down what should have happened \
with the benefit of hindsight (OUTCOME LABELS), and (2) when a different plan would have \
been better, record that as a preference. Be honest. If the wake decision was right, say \
so — do not manufacture regret. Sparse, well-evidenced labels beat dense templated ones; \
empty arrays are acceptable for label kinds where hindsight has nothing to add. \
Output a single JSON object and NOTHING ELSE — no prose, no commentary, no `<think>` blocks. \
Begin your reply with `{`.";

/// Build the reflection system prompt. Reflection output is metadata-only
/// (no rationales, no summary), so personality has no surface to color and
/// is intentionally not appended.
fn build_system_prompt(_personality: &str) -> String {
    REFLECTION_SYSTEM.to_string()
}

fn response_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "outcome_labels": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "target_event_id": {"type": "string"},
                        "label_kind": {"type": "string"},
                        "value": {"type": "number"}
                    },
                    "required": ["target_event_id", "label_kind", "value"]
                }
            },
            "preferences": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "chosen_event_id": {"type": "string"},
                        "rejected_event_id": {"type": "string"}
                    },
                    "required": ["chosen_event_id", "rejected_event_id"]
                }
            }
        },
        "required": ["outcome_labels"]
    })
}

/// View into a `Batch` for prompt rendering. Eviction reduces these
/// counts; full render uses the batch's natural sizes.
#[derive(Copy, Clone, Debug)]
struct PromptView {
    /// How many context episodes to include from the front of `batch.context`.
    context_take: usize,
    /// How many hindsight cycles to include per primary chain (front-loaded).
    hindsight_take_per_primary: usize,
    /// Per-event truncation in chars.
    truncation_chars: usize,
}

impl PromptView {
    fn full(batch: &Batch, truncation_chars: usize) -> Self {
        let max_hindsight = batch.hindsight.iter().map(|c| c.len()).max().unwrap_or(0);
        Self {
            context_take: batch.context.len(),
            hindsight_take_per_primary: max_hindsight,
            truncation_chars,
        }
    }
}

/// Render the batch into a Markdown-ish prompt body. Each episode is a
/// section; predictive events (planner proposals, amygdala readouts,
/// executor calls) are listed with their event_id so the judge can
/// reference them in its labels.
fn render_prompt(batch: &Batch, view: PromptView) -> String {
    let mut s = String::new();
    s.push_str("# Reflection batch\n\n");
    s.push_str("Below: one or more PRIMARY episodes (the cycles you are \
        reflecting on), CONTEXT episodes (nearby cycles for situational \
        context), and HINDSIGHT chains (downstream cycles per primary, \
        showing what actually happened next).\n\n");
    s.push_str("## Output format\n\nMETADATA ONLY. Do NOT restate, summarize, or quote the trace — \
        it is already in the prompt above. Emit one compact JSON object:\n\n```json\n{\n  \
        \"outcome_labels\": [\n    {\"target_event_id\": uuid, \
        \"label_kind\": one of \\\"goal_progress\\\"|\\\"valence\\\"|\\\"arousal\\\"|\\\"novelty\\\"|\\\"interrupt_should_have_been\\\", \
        \"value\": number}\n  ],\n  \"preferences\": [\n    \
        {\"chosen_event_id\": uuid, \"rejected_event_id\": uuid}\n  ]\n}\n```\n\n\
        No `summary` field. No `rationale` field. The judgment is the (target_event_id, \
        label_kind, value) triple — the rationale lives in the trace evidence itself, \
        not in your reply.\n\n");
    s.push_str("`target_event_id` MUST be a uuid that appears in the listings \
        below. Target types are strict — mismatched labels are discarded by the system:\n");
    s.push_str("- `goal_progress` MUST target an `ExecutorResult` event. Range [-1, 1]: did the step advance the cycle's `goals` and the `reason` recorded on the call. If `goals` is empty, leave near zero unless the outcome was clearly good or bad on its own terms.\n");
    s.push_str("- `valence`, `arousal`, `novelty`, `interrupt_should_have_been` MUST target an `AmygdalaReadout` event — these train the amygdala's predictive heads.\n");
    s.push_str("- `valence` ∈ [-1, 1]: aversion-learning is load-bearing. If downstream cycles show this cycle went wrong (failed step, harm, regret, wasted effort), label readouts on inputs that pattern-match the failure with NEGATIVE valence — even if the input felt neutral at the time. Symmetrically POSITIVE for inputs preceding good outcomes. If genuinely neutral, leave near zero. Only emit negative valence when a specific downstream event in the trace evidences the harm; if you cannot point to a concrete failure/regret event, drop the label rather than emit unsupported negativity.\n");
    s.push_str("- `arousal`, `novelty`, `interrupt_should_have_been`: only emit when hindsight reveals the wake-time readout was meaningfully off. Do NOT label every readout for completeness — empty arrays are fine.\n");
    s.push_str("- Sparsity: when many sequential plans/calls fail for the same root cause, label only the FIRST representative event in the chain. One root cause = one label. Don't stamp -1.0 on every PlanCommit and ExecutorCall in a stuck loop.\n");
    s.push_str("- Environmental obstacles: if a step failed because of an external constraint (permission denied, missing file, tool unavailable, network error) and the plan was reasonable given what Naomi knew at the time, leave `goal_progress` near 0. Reserve -1.0 for plans that were poor on their own terms.\n\n");

    for (i, primary) in batch.primaries.iter().enumerate() {
        s.push_str(&format!("## PRIMARY {i}\n"));
        render_episode(&mut s, primary, view.truncation_chars);
        s.push_str(&format!("\n### Hindsight for PRIMARY {i}\n"));
        let chain = batch.hindsight.get(i);
        let take = view.hindsight_take_per_primary;
        match chain {
            None => s.push_str("(no downstream cycles in window)\n"),
            Some(chain) if chain.is_empty() || take == 0 => {
                s.push_str("(no downstream cycles in window)\n");
            }
            Some(chain) => {
                for (j, ep) in chain.iter().take(take).enumerate() {
                    s.push_str(&format!("\n#### Downstream +{} (cycle {})\n", j + 1, ep.cycle_id));
                    render_episode(&mut s, ep, view.truncation_chars);
                }
            }
        }
        s.push('\n');
    }

    if view.context_take > 0 && !batch.context.is_empty() {
        s.push_str("## CONTEXT\n");
        for (i, ep) in batch.context.iter().take(view.context_take).enumerate() {
            s.push_str(&format!("\n### Context {i} (cycle {})\n", ep.cycle_id));
            render_episode(&mut s, ep, view.truncation_chars);
        }
    }
    s
}

fn render_episode(s: &mut String, ep: &Episode, truncation_chars: usize) {
    s.push_str(&format!("cycle_id: {}\n", ep.cycle_id));
    if !ep.goals_snapshot.is_empty() {
        // Goals at episode-finalize time. The supervisory unit for
        // `goal_progress` labels — what the cycle was "for". Truncated to
        // the same per-event budget so it can't dominate a tight prompt.
        s.push_str(&format!(
            "goals: {}\n",
            truncate_str(ep.goals_snapshot.trim(), truncation_chars)
        ));
    }
    if let Some(summary) = &ep.summary {
        s.push_str(&format!("summary: {summary}\n"));
    }
    s.push_str("events:\n");
    for ev in &ep.events {
        let kind = payload_kind(&ev.payload);
        let detail = payload_detail(&ev.payload, truncation_chars);
        s.push_str(&format!("- {} [{}]", ev.event_id, kind));
        if !detail.is_empty() {
            s.push_str(&format!(" {detail}"));
        }
        s.push('\n');
    }
}

/// Approximate token count: `chars / 4`. Coarse but consistent with how
/// `context_pressure` is computed elsewhere; good enough for budget
/// decisions where the budget is itself a soft target.
fn estimate_tokens(s: &str) -> usize {
    s.chars().count() / 4
}

/// Build the prompt under the budget defined by the policy. Eviction order:
/// context episodes from the tail, then hindsight cycles from the tail,
/// then halve truncation down to the floor. If still over, send anyway and
/// flag `over_budget`.
fn render_prompt_with_budget(batch: &Batch, policy: &BudgetPolicy) -> (String, BudgetReport) {
    let mut view = PromptView::full(batch, policy.truncation_chars);
    let initial_context = view.context_take;
    let initial_hindsight: usize = batch.hindsight.iter().map(|c| c.len()).sum();

    // 1. Drop context episodes from the tail.
    let mut prompt = render_prompt(batch, view);
    while estimate_tokens(&prompt) > policy.token_budget && view.context_take > 0 {
        view.context_take -= 1;
        prompt = render_prompt(batch, view);
    }

    // 2. Drop hindsight cycles from the tail (uniformly).
    while estimate_tokens(&prompt) > policy.token_budget && view.hindsight_take_per_primary > 0 {
        view.hindsight_take_per_primary -= 1;
        prompt = render_prompt(batch, view);
    }

    // 3. Halve truncation toward the floor.
    while estimate_tokens(&prompt) > policy.token_budget
        && view.truncation_chars > policy.truncation_min_chars
    {
        view.truncation_chars =
            (view.truncation_chars / 2).max(policy.truncation_min_chars);
        prompt = render_prompt(batch, view);
    }

    let tokens = estimate_tokens(&prompt);
    let dropped_context = initial_context.saturating_sub(view.context_take);
    let total_remaining_hindsight: usize = batch
        .hindsight
        .iter()
        .map(|c| c.len().min(view.hindsight_take_per_primary))
        .sum();
    let dropped_hindsight = initial_hindsight.saturating_sub(total_remaining_hindsight);

    let report = BudgetReport {
        tokens_in: tokens as u32,
        tokens_budget: policy.token_budget as u32,
        context_episodes_dropped: dropped_context as u32,
        hindsight_cycles_dropped: dropped_hindsight as u32,
        truncation_used: view.truncation_chars as u32,
        over_budget: tokens > policy.token_budget,
    };
    (prompt, report)
}

#[derive(Copy, Clone, Debug)]
pub struct BudgetPolicy {
    pub token_budget: usize,
    pub truncation_chars: usize,
    pub truncation_min_chars: usize,
}

#[derive(Copy, Clone, Debug)]
struct BudgetReport {
    tokens_in: u32,
    tokens_budget: u32,
    context_episodes_dropped: u32,
    hindsight_cycles_dropped: u32,
    truncation_used: u32,
    over_budget: bool,
}

fn payload_kind(p: &Payload) -> &'static str {
    match p {
        Payload::Observation(_) => "Observation",
        Payload::NeuromodSnapshot(_) => "NeuromodSnapshot",
        Payload::WorkingMemoryUpdate(_) => "WorkingMemoryUpdate",
        Payload::HippoRetrieval(_) => "HippoRetrieval",
        Payload::HippoRetrievalAnnotation(_) => "HippoRetrievalAnnotation",
        Payload::AmygdalaReadout(_) => "AmygdalaReadout",
        Payload::PlannerProposal(_) => "PlannerProposal",
        Payload::Interrupt(_) => "Interrupt",
        Payload::Override(_) => "Override",
        Payload::PlanCommit(_) => "PlanCommit",
        Payload::ExecutorCall(_) => "ExecutorCall",
        Payload::ExecutorResult(_) => "ExecutorResult",
        Payload::HippoWrite(_) => "HippoWrite",
        Payload::EpisodeWrite(_) => "EpisodeWrite",
        Payload::CycleEnd(_) => "CycleEnd",
        Payload::AmygdalaStateCheckpoint(_) => "AmygdalaStateCheckpoint",
        Payload::NapStart(_) => "NapStart",
        Payload::NapEnd(_) => "NapEnd",
        Payload::HippoConsolidation(_) => "HippoConsolidation",
        Payload::EpisodeBoundary(_) => "EpisodeBoundary",
        Payload::JudgmentDivergence(_) => "JudgmentDivergence",
        Payload::ReflectionPromptStats(_) => "ReflectionPromptStats",
        Payload::SleepCycleStart(_) => "SleepCycleStart",
        Payload::Reflection(_) => "Reflection",
        Payload::OutcomeLabel(_) => "OutcomeLabel",
        Payload::PlannerPreference(_) => "PlannerPreference",
        Payload::TrainingRun(_) => "TrainingRun",
        Payload::TrunkSwap(_) => "TrunkSwap",
        Payload::SleepCycleEnd(_) => "SleepCycleEnd",
        Payload::SleepPhase(_) => "SleepPhase",
        Payload::SleepProgress(_) => "SleepProgress",
    }
}

/// Per-event detail rendering. Free-form text fields are uniformly
/// truncated to `n` chars; scalar/structured payloads (amygdala readout,
/// interrupt strength, cycle terminal status) ignore `n` because they're
/// already small. No per-kind tiers.
fn payload_detail(p: &Payload, n: usize) -> String {
    match p {
        Payload::Observation(o) => format!("channel={} raw={}", o.channel, truncate_json(&o.raw, n)),
        Payload::AmygdalaReadout(r) => format!(
            "valence={:+.2} arousal={:.2} novelty={:.2} interrupt={:.2}",
            r.signal.valence, r.signal.arousal, r.signal.novelty, r.signal.interrupt_strength
        ),
        Payload::PlannerProposal(p) => format!(
            "iter={} candidates={} thinking={}",
            p.iteration_n,
            p.candidates.len(),
            truncate_str(&p.reasoning_text, n)
        ),
        Payload::PlanCommit(c) => format!("steps={}", c.plan.steps.len()),
        Payload::ExecutorCall(c) => format!("tool={} args={}", c.tool, truncate_json(&c.args, n)),
        Payload::ExecutorResult(r) => match &r.error {
            Some(e) => format!("tool={} error={}", r.tool, e.kind),
            None => format!("tool={} output={}", r.tool, truncate_json(&r.output, n)),
        },
        Payload::Interrupt(i) => format!("strength={:.2}", i.strength),
        Payload::Override(o) => format!("just={}", truncate_str(&o.justification, n)),
        Payload::CycleEnd(e) => format!("status={:?}", e.terminal_status),
        _ => String::new(),
    }
}

fn truncate_str(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(n).collect();
        out.push('…');
        out
    }
}

fn truncate_json(v: &serde_json::Value, n: usize) -> String {
    truncate_str(&v.to_string(), n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sleep::replay::Episode;
    use chrono::Utc;
    use naomi_trace::{ExecutorResult as ExecutorResultPayload, event::Clock};
    use serde_json::json;

    #[test]
    fn parse_response_strips_markdown_fences() {
        let raw = "```json\n{\"outcome_labels\":[]}\n```";
        let parsed = parse_response(raw, None).unwrap();
        assert!(parsed.outcome_labels.is_empty());
    }

    #[test]
    fn parse_label_kind_handles_camel_and_snake() {
        assert!(matches!(
            parse_label_kind("goal_progress"),
            Some(OutcomeLabelKind::GoalProgress)
        ));
        assert!(matches!(
            parse_label_kind("GoalProgress"),
            Some(OutcomeLabelKind::GoalProgress)
        ));
        assert!(parse_label_kind("nonsense").is_none());
    }

    #[test]
    fn label_target_matches_enforces_payload_types() {
        let clock = Clock::new();
        let cycle_id = CycleId::new();
        let exec_event = Event::new(
            &clock,
            cycle_id,
            None,
            None,
            Payload::ExecutorResult(ExecutorResultPayload {
                tool: "noop".into(),
                output: json!({}),
                error: None,
                latency_ms: 1,
                job_id: None,
            }),
        );
        let readout_event = Event::new(
            &clock,
            cycle_id,
            None,
            None,
            Payload::AmygdalaReadout(naomi_trace::AmygdalaReadout {
                readout_kind: naomi_trace::AmygdalaReadoutKind::Input,
                signal: naomi_trace::AmygdalaSignal {
                    valence: 0.0,
                    arousal: 0.0,
                    novelty: 0.0,
                    interrupt_strength: 0.0,
                },
                rnd_loss: 0.0,
                state_hash: String::new(),
            }),
        );

        // goal_progress on ExecutorResult → kept; on AmygdalaReadout → dropped.
        assert!(label_target_matches(
            OutcomeLabelKind::GoalProgress,
            Some(&exec_event)
        ));
        assert!(!label_target_matches(
            OutcomeLabelKind::GoalProgress,
            Some(&readout_event)
        ));
        // valence on AmygdalaReadout → kept; on ExecutorResult → dropped.
        assert!(label_target_matches(
            OutcomeLabelKind::Valence,
            Some(&readout_event)
        ));
        assert!(!label_target_matches(
            OutcomeLabelKind::Valence,
            Some(&exec_event)
        ));
        // Missing target → dropped.
        assert!(!label_target_matches(OutcomeLabelKind::Valence, None));
    }

    #[test]
    fn truncate_str_handles_multibyte_chars() {
        let s = "abc—def—ghi";
        let truncated = truncate_str(s, 4);
        // Should land on a char boundary; "abc—" is 4 chars (— is one
        // char, three bytes).
        assert_eq!(truncated, "abc—…");
    }

    #[test]
    fn payload_detail_uses_uniform_truncation() {
        let big = "x".repeat(5000);
        let payload = Payload::ExecutorResult(ExecutorResultPayload {
            tool: "read_doc_chunk".into(),
            output: json!({ "content": big }),
            error: None,
            latency_ms: 1,
            job_id: None,
        });
        let small_budget = payload_detail(&payload, 100);
        let large_budget = payload_detail(&payload, 2000);
        // Budget directly controls how much survives.
        assert!(small_budget.chars().count() < 200);
        assert!(large_budget.chars().count() > 1500);
        assert!(small_budget.contains("read_doc_chunk"));
    }

    fn make_episode(label: &str, payload_size: usize) -> Episode {
        let clock = Clock::new();
        let cycle_id = CycleId::new();
        let event = Event::new(
            &clock,
            cycle_id,
            None,
            None,
            Payload::ExecutorResult(ExecutorResultPayload {
                tool: "read_doc_chunk".into(),
                output: json!({ "label": label, "content": "x".repeat(payload_size) }),
                error: None,
                latency_ms: 1,
                job_id: None,
            }),
        );
        Episode {
            cycle_id,
            started_at: Utc::now(),
            replay_priority: 0.5,
            summary: None,
            goals_snapshot: String::new(),
            events: vec![event],
        }
    }

    #[test]
    fn budget_drops_context_first() {
        let primary = make_episode("primary", 200);
        let context: Vec<Episode> = (0..6).map(|i| make_episode(&format!("c{i}"), 1500)).collect();
        let batch = crate::sleep::replay::Batch {
            primaries: vec![primary],
            context,
            hindsight: vec![vec![]],
        };
        let policy = BudgetPolicy {
            // Tight budget that forces context eviction but not truncation.
            token_budget: 1500,
            truncation_chars: 1600,
            truncation_min_chars: 200,
        };
        let (_prompt, report) = render_prompt_with_budget(&batch, &policy);
        assert!(
            report.context_episodes_dropped > 0,
            "should have dropped some context"
        );
        // Truncation should remain at the headline value — eviction happens
        // before halving.
        assert_eq!(report.truncation_used, 1600);
    }

    #[test]
    fn budget_reports_over_when_floor_insufficient() {
        let primary = make_episode("primary", 80_000);
        let batch = crate::sleep::replay::Batch {
            primaries: vec![primary],
            context: vec![],
            hindsight: vec![vec![]],
        };
        let policy = BudgetPolicy {
            token_budget: 100, // ~400 chars: a single primary's payload alone exceeds this
            truncation_chars: 1600,
            truncation_min_chars: 200,
        };
        let (_prompt, report) = render_prompt_with_budget(&batch, &policy);
        assert!(report.over_budget, "primary alone exceeds floor");
        assert_eq!(report.truncation_used, 200);
    }

    #[test]
    fn budget_passes_through_when_under_budget() {
        let primary = make_episode("primary", 100);
        let batch = crate::sleep::replay::Batch {
            primaries: vec![primary],
            context: vec![make_episode("c0", 100)],
            hindsight: vec![vec![]],
        };
        let policy = BudgetPolicy {
            token_budget: 100_000,
            truncation_chars: 1600,
            truncation_min_chars: 200,
        };
        let (_prompt, report) = render_prompt_with_budget(&batch, &policy);
        assert!(!report.over_budget);
        assert_eq!(report.context_episodes_dropped, 0);
        assert_eq!(report.hindsight_cycles_dropped, 0);
        assert_eq!(report.truncation_used, 1600);
    }
}
