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
    ChatCompletionRequest, ChatMessage, ChatRole, NaomiId, ReflectionJudge, SamplingConfig,
};
use naomi_trace::{
    CycleId, Event, EventId, OutcomeLabel as OutcomeLabelEvent, OutcomeLabelKind, Payload,
    PlannerPreference as PlannerPreferenceEvent, Reflection as ReflectionEvent, ThreadId,
    TraceWriter, event::Clock,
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
    pub outcome_labels: usize,
    pub preferences: usize,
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
}

impl<'a, J> Reflector<'a, J>
where
    J: ReflectionJudge + ?Sized,
{
    pub async fn run(&self, batches: Vec<Batch>) -> Result<ReflectionStats, ReflectionError> {
        let mut stats = ReflectionStats::default();
        for batch in batches {
            self.run_batch(&batch, &mut stats).await?;
            stats.batches += 1;
        }
        Ok(stats)
    }

    async fn run_batch(
        &self,
        batch: &Batch,
        stats: &mut ReflectionStats,
    ) -> Result<(), ReflectionError> {
        let prompt = render_prompt(batch);
        let req = ChatCompletionRequest {
            naomi_id: self.naomi_id,
            adapter_id: None,
            system: REFLECTION_SYSTEM.to_string(),
            messages: vec![ChatMessage {
                role: ChatRole::User,
                content: prompt,
            }],
            response_schema: Some(response_schema()),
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

        // Sleep cycle id for these reflection events. We mint a fresh
        // cycle id per batch so the reflection events for one primary
        // are easy to filter together downstream.
        let sleep_cycle = CycleId::new();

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
            let ev = Event::new(
                self.clock,
                sleep_cycle,
                Some(reflection_id),
                self.thread_id,
                Payload::OutcomeLabel(OutcomeLabelEvent {
                    subject_event_id: target,
                    label_kind: kind,
                    value: label.value,
                    rationale: label.rationale,
                }),
            );
            self.trace.write(ev).await?;
            stats.outcome_labels += 1;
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
    // Backends that don't honor `response_schema` return JSON in `text`.
    // Strip a ```json fence if present, then parse.
    let trimmed = text.trim();
    let body = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|s| s.trim())
        .unwrap_or(trimmed);
    let body = body.strip_suffix("```").map(|s| s.trim()).unwrap_or(body);
    serde_json::from_str(body).map_err(|e| ReflectionError::Parse(format!("text: {e}")))
}

const REFLECTION_SYSTEM: &str = "You are Naomi, reviewing a past wake cycle of yours with full \
hindsight. Your job is twofold: (1) for each predictive event, write down what should have \
happened with the benefit of hindsight (OUTCOME LABELS), and (2) when a different plan would \
have been better, record that as a preference. Be honest. If the wake decision was right, say \
so — do not manufacture regret. Output JSON only, no prose around it.";

fn response_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "outcome_labels": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "target_event_id": {"type": "string"},
                        "label_kind": {"type": "string"},
                        "value": {"type": "number"},
                        "rationale": {"type": "string"}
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
                        "rejected_event_id": {"type": "string"},
                        "rationale": {"type": "string"}
                    },
                    "required": ["chosen_event_id", "rejected_event_id"]
                }
            }
        },
        "required": ["outcome_labels"]
    })
}

/// Render the batch into a Markdown-ish prompt body. Each episode is a
/// section; predictive events (planner proposals, amygdala readouts,
/// executor calls) are listed with their event_id so the judge can
/// reference them in its labels.
fn render_prompt(batch: &Batch) -> String {
    let mut s = String::new();
    s.push_str("# Reflection batch\n\n");
    s.push_str("Below: one or more PRIMARY episodes (the cycles you are \
        reflecting on), CONTEXT episodes (nearby cycles for situational \
        context), and HINDSIGHT chains (downstream cycles per primary, \
        showing what actually happened next).\n\n");
    s.push_str("## Output format\n\n```json\n{\n  \"summary\": string,\n  \
        \"outcome_labels\": [\n    {\"target_event_id\": uuid, \
        \"label_kind\": one of \\\"goal_progress\\\"|\\\"valence\\\"|\\\"arousal\\\"|\\\"novelty\\\"|\\\"interrupt_should_have_been\\\", \
        \"value\": number, \"rationale\": string}\n  ],\n  \"preferences\": [\n    \
        {\"chosen_event_id\": uuid, \"rejected_event_id\": uuid, \"rationale\": string}\n  ]\n}\n```\n\n");
    s.push_str("`target_event_id` MUST be a uuid that appears in the listings \
        below. `label_kind` semantics:\n");
    s.push_str("- `goal_progress` ∈ [-1, 1] on a `PlanCommit` or `ExecutorResult` event — did the step achieve what its `reason` said.\n");
    s.push_str("- `valence`, `arousal`, `novelty` on an `AmygdalaReadout` event — what hindsight says it should have predicted.\n");
    s.push_str("- `interrupt_should_have_been` ∈ {0, 1} on an `AmygdalaReadout` event — should the amygdala have interrupted.\n\n");

    for (i, primary) in batch.primaries.iter().enumerate() {
        s.push_str(&format!("## PRIMARY {i}\n"));
        render_episode(&mut s, primary);
        s.push_str(&format!("\n### Hindsight for PRIMARY {i}\n"));
        if let Some(chain) = batch.hindsight.get(i) {
            if chain.is_empty() {
                s.push_str("(no downstream cycles in window)\n");
            }
            for (j, ep) in chain.iter().enumerate() {
                s.push_str(&format!("\n#### Downstream +{} (cycle {})\n", j + 1, ep.cycle_id));
                render_episode(&mut s, ep);
            }
        }
        s.push('\n');
    }

    if !batch.context.is_empty() {
        s.push_str("## CONTEXT\n");
        for (i, ep) in batch.context.iter().enumerate() {
            s.push_str(&format!("\n### Context {i} (cycle {})\n", ep.cycle_id));
            render_episode(&mut s, ep);
        }
    }
    s
}

fn render_episode(s: &mut String, ep: &Episode) {
    s.push_str(&format!("cycle_id: {}\n", ep.cycle_id));
    if let Some(summary) = &ep.summary {
        s.push_str(&format!("summary: {summary}\n"));
    }
    s.push_str("events:\n");
    for ev in &ep.events {
        let kind = payload_kind(&ev.payload);
        let detail = payload_detail(&ev.payload);
        s.push_str(&format!("- {} [{}]", ev.event_id, kind));
        if !detail.is_empty() {
            s.push_str(&format!(" {detail}"));
        }
        s.push('\n');
    }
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
        Payload::CycleEnd(_) => "CycleEnd",
        Payload::AmygdalaStateCheckpoint(_) => "AmygdalaStateCheckpoint",
        Payload::NapStart(_) => "NapStart",
        Payload::NapEnd(_) => "NapEnd",
        Payload::SleepCycleStart(_) => "SleepCycleStart",
        Payload::Reflection(_) => "Reflection",
        Payload::OutcomeLabel(_) => "OutcomeLabel",
        Payload::PlannerPreference(_) => "PlannerPreference",
        Payload::TrainingRun(_) => "TrainingRun",
        Payload::SleepCycleEnd(_) => "SleepCycleEnd",
    }
}

fn payload_detail(p: &Payload) -> String {
    match p {
        Payload::Observation(o) => format!("channel={} raw={}", o.channel, truncate_json(&o.raw)),
        Payload::AmygdalaReadout(r) => format!(
            "valence={:+.2} arousal={:.2} novelty={:.2} interrupt={:.2}",
            r.signal.valence, r.signal.arousal, r.signal.novelty, r.signal.interrupt_strength
        ),
        Payload::PlannerProposal(p) => format!(
            "iter={} candidates={} thinking={}",
            p.iteration_n,
            p.candidates.len(),
            truncate_str(&p.reasoning_text, 160)
        ),
        Payload::PlanCommit(c) => format!(
            "goal={:?} steps={}",
            truncate_str(&c.plan.goal, 80),
            c.plan.steps.len()
        ),
        Payload::ExecutorCall(c) => format!("tool={} args={}", c.tool, truncate_json(&c.args)),
        Payload::ExecutorResult(r) => match &r.error {
            Some(e) => format!("tool={} error={}", r.tool, e.kind),
            None => format!("tool={} output={}", r.tool, truncate_json(&r.output)),
        },
        Payload::Interrupt(i) => format!("strength={:.2}", i.strength),
        Payload::Override(o) => format!("just={}", truncate_str(&o.justification, 120)),
        Payload::CycleEnd(e) => format!("status={:?}", e.terminal_status),
        _ => String::new(),
    }
}

fn truncate_str(s: &str, n: usize) -> String {
    if s.len() <= n {
        s.to_string()
    } else {
        let mut out = s[..n].to_string();
        out.push('…');
        out
    }
}

fn truncate_json(v: &serde_json::Value) -> String {
    truncate_str(&v.to_string(), 200)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
