//! Canonical text rendering for the amygdala trunk.
//!
//! Every event the trunk consumes is rendered to text here. The rendering
//! must be deterministic — same render at wake-time consumption and at
//! sleep-time replay — so this module is intentionally bare. No
//! pretty-printing, no whitespace normalization, no environment-dependent
//! formatting.
//!
//! Events the amygdala does *not* consume (its own readouts, structural
//! markers, accounting events) return `None`.

use naomi_inference::RenderedEvent;
use naomi_trace::{
    Event, ExecutorCall, ExecutorResult, HippoRetrieval, Interrupt, Observation, Override, Payload,
    PlanCommit, PlannerProposal,
};

pub fn render_for_amygdala(event: &Event) -> Option<RenderedEvent> {
    let (kind, text) = match &event.payload {
        Payload::Observation(o) => ("obs", render_observation(o)),
        Payload::HippoRetrieval(r) => ("retrieval", render_retrieval(r)),
        Payload::PlannerProposal(p) => ("plan", render_proposal(p)),
        Payload::PlanCommit(c) => ("commit", render_commit(c)),
        Payload::ExecutorCall(c) => ("exec", render_exec_call(c)),
        Payload::ExecutorResult(r) => ("result", render_exec_result(r)),
        Payload::Interrupt(i) => ("interrupt", render_interrupt(i)),
        Payload::Override(o) => ("override", render_override(o)),
        // Skip the amygdala's own scalar readouts, structural markers,
        // and pure-accounting events.
        Payload::AmygdalaReadout(_)
        | Payload::AmygdalaStateCheckpoint(_)
        | Payload::NeuromodSnapshot(_)
        | Payload::WorkingMemoryUpdate(_)
        | Payload::HippoWrite(_)
        | Payload::EpisodeWrite(_)
        | Payload::HippoRetrievalAnnotation(_)
        | Payload::CycleEnd(_)
        | Payload::NapStart(_)
        | Payload::NapEnd(_)
        | Payload::SleepCycleStart(_)
        | Payload::Reflection(_)
        | Payload::OutcomeLabel(_)
        | Payload::PlannerPreference(_)
        | Payload::TrainingRun(_)
        | Payload::TrunkSwap(_)
        | Payload::SleepCycleEnd(_)
        | Payload::HippoConsolidation(_)
        | Payload::EpisodeBoundary(_)
        | Payload::JudgmentDivergence(_)
        | Payload::ReflectionPromptStats(_)
        | Payload::SleepPhase(_)
        | Payload::SleepProgress(_) => return None,
    };
    Some(RenderedEvent {
        kind: kind.to_string(),
        text,
    })
}

fn render_observation(o: &Observation) -> String {
    let mut s = format!("channel: {}\n", o.channel);
    if let Some(text) = o.raw.get("text").and_then(|v| v.as_str()) {
        s.push_str(&format!("text: {text}\n"));
    } else {
        s.push_str(&format!("raw: {}\n", o.raw));
    }
    s
}

fn render_retrieval(r: &HippoRetrieval) -> String {
    let mut s = format!("query: {}\n", r.query);
    for (id, score) in r.episode_ids.iter().zip(r.scores.iter()) {
        s.push_str(&format!("hit {id} score={score:.4}\n"));
    }
    s
}

fn render_proposal(p: &PlannerProposal) -> String {
    let mut s = format!("iteration: {}\n", p.iteration_n);
    s.push_str("thinking:\n");
    s.push_str(&p.reasoning_text);
    s.push('\n');
    for (i, plan) in p.candidates.iter().enumerate() {
        s.push_str(&format!("candidate {i}:\n"));
        for (j, step) in plan.steps.iter().enumerate() {
            s.push_str(&format!(
                "  step {j}: {}({}) because: {}\n",
                step.action.tool_name, step.action.args, step.reason
            ));
        }
    }
    s
}

fn render_commit(c: &PlanCommit) -> String {
    let mut s = String::new();
    for (i, step) in c.plan.steps.iter().enumerate() {
        s.push_str(&format!(
            "step {i}: {}({}) because: {}\n",
            step.action.tool_name, step.action.args, step.reason
        ));
    }
    s
}

fn render_exec_call(c: &ExecutorCall) -> String {
    format!("tool: {}\nargs: {}\n", c.tool, c.args)
}

fn render_exec_result(r: &ExecutorResult) -> String {
    let mut s = format!("tool: {}\noutput: {}\n", r.tool, r.output);
    if let Some(err) = &r.error {
        s.push_str(&format!("error: {} - {}\n", err.kind, err.message));
    }
    s.push_str(&format!("latency_ms: {}\n", r.latency_ms));
    s
}

fn render_interrupt(i: &Interrupt) -> String {
    format!(
        "candidate_idx: {}\nstrength: {}\n",
        i.candidate_idx, i.strength
    )
}

fn render_override(o: &Override) -> String {
    format!(
        "candidate_idx: {}\njustification: {}\n",
        o.candidate_idx, o.justification
    )
}
