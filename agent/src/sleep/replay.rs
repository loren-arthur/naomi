//! Sleep-time replay sampler.
//!
//! "Replay buffer" in the architecture is a query over the trace, not a
//! component with state. This module reads the JSONL event log, groups
//! events by `cycle_id`, scores each cycle, filters by
//! `replay_priority_floor`, and assembles `(primary, context)` batches
//! ready for reflection.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use naomi_trace::{
    CycleId, EpisodeWrite, Event, EventId, HippoWrite, OutcomeLabelKind, Payload,
};
use thiserror::Error;
use tokio::fs;

#[derive(Debug, Error)]
pub enum ReplayError {
    #[error("trace dir missing: {0}")]
    Missing(PathBuf),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("malformed JSONL line in {path}: {err}")]
    Parse {
        path: PathBuf,
        err: serde_json::Error,
    },
}

/// One cycle's worth of events, plus the fields that score it for replay.
#[derive(Clone, Debug)]
pub struct Episode {
    pub cycle_id: CycleId,
    /// Timestamp of the cycle's first observed event — used for recency.
    pub started_at: DateTime<Utc>,
    /// `HippoWrite::replay_priority` if the cycle wrote one; otherwise a
    /// uniform fallback so the cycle is still eligible for replay.
    pub replay_priority: f32,
    /// Optional summary text from the cycle's `HippoWrite`. `None` when
    /// the cycle did not write to the hippocampus.
    pub summary: Option<String>,
    /// Snapshot of `prompts/goals.txt` as it stood when the cycle's
    /// `EpisodeWrite` was emitted. The supervisory unit for reflection:
    /// `goal_progress` labels score the cycle's outcome against this text.
    /// Empty when the cycle didn't emit an `EpisodeWrite` (older traces or
    /// idle cycles) — reflection treats that as "score on novelty /
    /// curiosity instead of goal-progress."
    pub goals_snapshot: String,
    /// All trace events emitted during the cycle, in arrival order.
    pub events: Vec<Event>,
}

impl Episode {
    pub fn first_event_id(&self) -> Option<EventId> {
        self.events.first().map(|e| e.event_id)
    }
}

/// One reflection-ready slice of the trace.
#[derive(Clone, Debug)]
pub struct Batch {
    pub primaries: Vec<Episode>,
    pub context: Vec<Episode>,
    /// Per-primary downstream cycles up to `hindsight_horizon`, walking
    /// `parent_id` chains. Outer index aligns with `primaries`.
    pub hindsight: Vec<Vec<Episode>>,
}

/// Configuration knobs the sampler reads. Mirrors the relevant
/// `Tunables` fields but kept disjoint so `replay::sample` can be unit
/// tested without standing up a full `Config`.
#[derive(Copy, Clone, Debug)]
pub struct SamplerConfig {
    pub batch_size_primary: usize,
    pub batch_size_context: usize,
    pub replay_priority_floor: f32,
    pub hindsight_horizon: usize,
    pub batch_cap: usize,
}

impl SamplerConfig {
    pub fn from_tunables(t: &crate::config::Tunables) -> Self {
        // `reflection_batch_cap` is retained on Tunables for on-disk
        // compat but no longer drives the sampler — the sweep lifts
        // the cap so each eligible cycle yields a primary, and the
        // label-once filter ensures bounded total work.
        Self {
            batch_size_primary: t.batch_size_primary,
            batch_size_context: t.batch_size_context,
            replay_priority_floor: t.replay_priority_floor,
            hindsight_horizon: t.hindsight_horizon,
            batch_cap: usize::MAX,
        }
    }
}

/// Read every `*.jsonl` file under `<dir>/events/`, sorted by filename so
/// daily files concatenate in chronological order. One malformed line
/// errors the whole load — corruption in the append-only log is a real
/// problem we want surfaced, not silently skipped.
pub async fn load_events(dir: &Path) -> Result<Vec<Event>, ReplayError> {
    let events_dir = dir.join("events");
    if !events_dir.exists() {
        return Err(ReplayError::Missing(events_dir));
    }

    let mut paths: Vec<PathBuf> = Vec::new();
    let mut rd = fs::read_dir(&events_dir).await?;
    while let Some(entry) = rd.next_entry().await? {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            paths.push(path);
        }
    }
    paths.sort();

    let mut out = Vec::new();
    for path in paths {
        let body = fs::read_to_string(&path).await?;
        for line in body.lines() {
            if line.is_empty() {
                continue;
            }
            let ev: Event = serde_json::from_str(line).map_err(|err| ReplayError::Parse {
                path: path.clone(),
                err,
            })?;
            out.push(ev);
        }
    }
    Ok(out)
}

/// Walk raw events for the wall-clock timestamp of the most recent
/// `SleepCycleStart`. `None` when no prior sleep has run.
pub fn last_sleep_cutoff(events: &[Event]) -> Option<DateTime<Utc>> {
    events
        .iter()
        .filter_map(|e| match &e.payload {
            Payload::SleepCycleStart(_) => Some(e.timestamp_wall),
            _ => None,
        })
        .max()
}

/// Set of cycle ids that already have a `GoalProgress` `OutcomeLabel`
/// in the trace. Used by both idle and sleep reflection to avoid
/// re-labeling cycles that have already been judged.
///
/// Why `GoalProgress` specifically: the reflector emits multiple
/// `OutcomeLabel`s per primary cycle (`GoalProgress`, `Valence`,
/// `Arousal`, `Novelty`), but `GoalProgress` is the always-present
/// per-cycle RPE label. Treating *any* `OutcomeLabel` as the marker
/// would incorrectly count a cycle as labeled when only its
/// `AmygdalaReadout`-targeted Valence/Arousal labels exist (which the
/// reflector emits one-per-readout, not one-per-cycle).
pub fn cycles_labeled_for_reflection(events: &[Event]) -> HashSet<CycleId> {
    // Build event_id → cycle_id once so the per-label lookup is O(1).
    let event_to_cycle: HashMap<EventId, CycleId> =
        events.iter().map(|e| (e.event_id, e.cycle_id)).collect();
    let mut labeled = HashSet::new();
    for ev in events {
        if let Payload::OutcomeLabel(label) = &ev.payload {
            if matches!(label.label_kind, OutcomeLabelKind::GoalProgress) {
                if let Some(&subject_cycle) = event_to_cycle.get(&label.subject_event_id) {
                    labeled.insert(subject_cycle);
                }
            }
        }
    }
    labeled
}

/// Filter episodes down to those that are reflection-eligible:
/// 1. Old enough to have hindsight available — at least `horizon`
///    substantive episodes follow them in the trace. The most-recent
///    `horizon` episodes are dropped because their hindsight chain
///    would be shorter than the configured horizon and any label
///    written now would have to be re-labeled later anyway.
/// 2. Not already in `labeled_cycles`. Both idle and sleep reflection
///    use this so labels are written once and only once per cycle.
///
/// Episode order is the trace-arrival order produced by
/// `build_episodes`. Returns the kept episodes in the same order.
pub fn eligibility_filter(
    episodes: Vec<Episode>,
    horizon: usize,
    labeled_cycles: &HashSet<CycleId>,
) -> Vec<Episode> {
    if episodes.len() <= horizon {
        return Vec::new();
    }
    let cutoff = episodes.len() - horizon;
    episodes
        .into_iter()
        .take(cutoff)
        .filter(|ep| !labeled_cycles.contains(&ep.cycle_id))
        .collect()
}

/// Drop episodes that started at or before `cutoff`. Retained for the
/// legacy `ReflectionMode::IncrementalOnly` path; new code should use
/// `eligibility_filter` which gates on horizon + label-presence
/// instead of a sleep-cutoff timestamp.
pub fn filter_since(episodes: Vec<Episode>, cutoff: Option<DateTime<Utc>>) -> Vec<Episode> {
    let Some(cutoff) = cutoff else {
        return episodes;
    };
    episodes
        .into_iter()
        .filter(|ep| ep.started_at > cutoff)
        .collect()
}

/// Group events by `cycle_id` preserving arrival order; pull
/// `HippoWrite::replay_priority` as the cycle's score when present.
/// Cycles with neither a `HippoWrite` nor any external work are filtered
/// out — those are pure-clock heartbeats with no replay value.
pub fn build_episodes(events: Vec<Event>) -> Vec<Episode> {
    let mut by_cycle: BTreeMap<CycleId, Vec<Event>> = BTreeMap::new();
    let mut order: Vec<CycleId> = Vec::new();

    for ev in events {
        if !by_cycle.contains_key(&ev.cycle_id) {
            order.push(ev.cycle_id);
        }
        by_cycle.entry(ev.cycle_id).or_default().push(ev);
    }

    let mut episodes = Vec::with_capacity(order.len());
    for cid in order {
        let evs = by_cycle.remove(&cid).expect("inserted above");
        let started_at = evs.first().map(|e| e.timestamp_wall).unwrap_or_else(Utc::now);

        // Prefer EpisodeWrite (the new per-step write); fall back to
        // legacy HippoWrite for older traces. Take the maximum priority
        // across all Episodes in the cycle so multi-step cycles are
        // ranked by their most-salient step. Also pull the goal snapshot
        // off whichever EpisodeWrite we end up taking — `goals.txt`
        // doesn't change inside a cycle, so any EpisodeWrite carries the
        // same text, but tying it to the chosen one keeps the bookkeeping
        // simple.
        let mut priority: Option<f32> = None;
        let mut summary: Option<String> = None;
        let mut goals_snapshot = String::new();
        for ev in &evs {
            match &ev.payload {
                Payload::EpisodeWrite(EpisodeWrite {
                    replay_priority,
                    summary_text,
                    goals_snapshot: g,
                    ..
                }) => {
                    let take = priority.map(|p| *replay_priority > p).unwrap_or(true);
                    if take {
                        priority = Some(*replay_priority);
                        summary = Some(summary_text.clone());
                        goals_snapshot = g.clone();
                    }
                }
                Payload::HippoWrite(HippoWrite {
                    replay_priority,
                    summary_text,
                    ..
                }) if priority.is_none() => {
                    priority = Some(*replay_priority);
                    summary = Some(summary_text.clone());
                }
                _ => {}
            }
        }

        // Sleep/nap-only cycles aren't worth reflecting on — they have
        // no wake-time decisions to evaluate. Skip them as candidate
        // episodes. Wake cycles always include at least an Observation
        // and CycleEnd; we additionally require some indicator of
        // substantive activity (a planner proposal, plan commit,
        // executor call, or amygdala readout) to filter out trivial
        // clock-tick cycles too.
        let is_lifecycle_only = evs.iter().any(|e| {
            matches!(
                e.payload,
                Payload::SleepCycleStart(_)
                    | Payload::SleepCycleEnd(_)
                    | Payload::NapStart(_)
                    | Payload::NapEnd(_)
            )
        });
        let has_substance = evs.iter().any(|e| {
            matches!(
                e.payload,
                Payload::PlanCommit(_)
                    | Payload::PlannerProposal(_)
                    | Payload::ExecutorCall(_)
                    | Payload::AmygdalaReadout(_)
            )
        });
        if is_lifecycle_only || !has_substance {
            continue;
        }

        episodes.push(Episode {
            cycle_id: cid,
            started_at,
            // Cycles that didn't write a HippoWrite still get replayed —
            // their priority falls to the floor unless the floor is
            // configured high enough to drop them. 0.5 is a deliberate
            // mid-tier so unwritten cycles don't dominate the queue.
            replay_priority: priority.unwrap_or(0.5),
            summary,
            goals_snapshot,
            events: evs,
        });
    }
    episodes
}

/// Walk `parent_id` forward to collect downstream cycles up to
/// `horizon`. The chain "goes cold" when no event in the corpus claims
/// the previous cycle's terminal event as a parent.
fn hindsight_chain(
    primary: &Episode,
    by_cycle: &HashMap<CycleId, Episode>,
    by_parent: &HashMap<EventId, CycleId>,
    horizon: usize,
) -> Vec<Episode> {
    let mut chain = Vec::new();
    let mut current_cycle = primary.cycle_id;
    for _ in 0..horizon {
        // Find any event in the corpus whose parent_id points into the
        // current cycle. The trace's CycleEnd carries the cycle's
        // terminal parent reference; downstream cycles' first
        // observation tends to point back through ExecutorResult parent
        // chains. We accept any forward link rather than encoding the
        // exact one — the planner is robust to a slightly imprecise
        // chain.
        let next = current_cycle_followers(current_cycle, by_cycle, by_parent);
        let Some(next_cycle) = next else {
            break;
        };
        if let Some(ep) = by_cycle.get(&next_cycle) {
            chain.push(ep.clone());
            current_cycle = next_cycle;
        } else {
            break;
        }
    }
    chain
}

fn current_cycle_followers(
    current: CycleId,
    by_cycle: &HashMap<CycleId, Episode>,
    by_parent: &HashMap<EventId, CycleId>,
) -> Option<CycleId> {
    let cur = by_cycle.get(&current)?;
    for ev in &cur.events {
        if let Some(child) = by_parent.get(&ev.event_id) {
            if *child != current {
                return Some(*child);
            }
        }
    }
    None
}

/// Sample reflection batches.
///
/// Greedy ordering: highest `replay_priority` first; ties broken by
/// recency (newer last). Context episodes for a given primary come from
/// neighbouring (in time) episodes that haven't already been pulled.
/// This is a stand-in for the doc's three-term weighted score
/// (`replay_priority`, recency, diversity). Calibration lives later;
/// the structural commitment is "primary + context, with hindsight,
/// capped per cycle."
pub fn sample(episodes: Vec<Episode>, cfg: SamplerConfig) -> Vec<Batch> {
    let mut by_cycle: HashMap<CycleId, Episode> = HashMap::new();
    let mut by_parent: HashMap<EventId, CycleId> = HashMap::new();
    for ep in &episodes {
        by_cycle.insert(ep.cycle_id, ep.clone());
        for ev in &ep.events {
            if let Some(parent) = ev.parent_id {
                // Only record cross-cycle links (skip intra-cycle parents).
                if let Some(parent_cycle) = lookup_cycle(parent, &episodes) {
                    if parent_cycle != ep.cycle_id {
                        by_parent.insert(parent, ep.cycle_id);
                    }
                }
            }
        }
    }

    let mut eligible: Vec<Episode> = episodes
        .into_iter()
        .filter(|ep| ep.replay_priority >= cfg.replay_priority_floor)
        .collect();
    eligible.sort_by(|a, b| {
        b.replay_priority
            .partial_cmp(&a.replay_priority)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(b.started_at.cmp(&a.started_at))
    });

    // Track only primaries — a cycle can appear as primary in one batch
    // and as context in another. That's fine: the judge sees it labeled
    // distinctly.
    let mut batches = Vec::new();
    let mut primaried: std::collections::HashSet<CycleId> = std::collections::HashSet::new();

    for primary in eligible {
        if batches.len() >= cfg.batch_cap {
            break;
        }
        if primaried.contains(&primary.cycle_id) {
            continue;
        }

        let primaries = vec![primary.clone()];
        primaried.insert(primary.cycle_id);

        // Context: nearest neighbours in time among non-primary cycles.
        // Order by absolute distance to the primary's start so the judge
        // sees a temporally coherent window rather than top-priority
        // outliers from other parts of history.
        let primary_t = primary.started_at;
        let mut candidates: Vec<&Episode> = by_cycle
            .values()
            .filter(|ep| {
                ep.cycle_id != primary.cycle_id
                    && ep.replay_priority >= cfg.replay_priority_floor
            })
            .collect();
        candidates.sort_by_key(|ep| (ep.started_at - primary_t).num_milliseconds().abs());
        let context: Vec<Episode> = candidates
            .into_iter()
            .take(cfg.batch_size_context)
            .cloned()
            .collect();

        let hindsight: Vec<Vec<Episode>> = primaries
            .iter()
            .map(|p| hindsight_chain(p, &by_cycle, &by_parent, cfg.hindsight_horizon))
            .collect();

        batches.push(Batch {
            primaries,
            context,
            hindsight,
        });
    }
    batches
}

fn lookup_cycle(event_id: EventId, episodes: &[Episode]) -> Option<CycleId> {
    for ep in episodes {
        for ev in &ep.events {
            if ev.event_id == event_id {
                return Some(ep.cycle_id);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use naomi_trace::{
        AmygdalaReadout, AmygdalaReadoutKind, AmygdalaSignal, CycleEnd, EpisodeId, Event,
        HippoWrite, Observation, Payload, Sensitivity, TerminalStatus,
    };
    use serde_json::json;

    fn ts(secs: i64) -> chrono::DateTime<chrono::Utc> {
        chrono::Utc.timestamp_opt(secs, 0).unwrap()
    }

    fn cycle_with_priority(priority: f32, secs: i64) -> Vec<Event> {
        let cycle = CycleId::new();
        let obs = Event {
            event_id: EventId::new(),
            schema_version: 1,
            timestamp_mono_ns: secs as u64 * 1_000_000_000,
            timestamp_wall: ts(secs),
            cycle_id: cycle,
            parent_id: None,
            thread_id: None,
            payload: Payload::Observation(Observation {
                channel: "chat".into(),
                raw: json!({"text": "hi"}),
                structured: None,
                source: None,
                sensitivity: Sensitivity::Public,
            }),
        };
        // Real wake cycles always include an AmygdalaReadout; without
        // one the cycle is filtered out as a non-substantive heartbeat.
        let readout = Event {
            event_id: EventId::new(),
            schema_version: 1,
            timestamp_mono_ns: (secs as u64 * 1_000_000_000) + 1,
            timestamp_wall: ts(secs),
            cycle_id: cycle,
            parent_id: Some(obs.event_id),
            thread_id: None,
            payload: Payload::AmygdalaReadout(AmygdalaReadout {
                readout_kind: AmygdalaReadoutKind::Input,
                signal: AmygdalaSignal {
                    valence: 0.0,
                    arousal: 0.0,
                    novelty: 0.0,
                    interrupt_strength: 0.0,
                },
                rnd_loss: 0.0,
                state_hash: "stub".into(),
            }),
        };
        let hw = Event {
            event_id: EventId::new(),
            schema_version: 1,
            timestamp_mono_ns: (secs as u64 * 1_000_000_000) + 2,
            timestamp_wall: ts(secs),
            cycle_id: cycle,
            parent_id: Some(obs.event_id),
            thread_id: None,
            payload: Payload::HippoWrite(HippoWrite {
                episode_id: EpisodeId::new(),
                summary_text: format!("episode at {secs}s"),
                summary_embedding_ref: "stub".into(),
                tags: vec![],
                thread_id: None,
                replay_priority: priority,
                bulk_ingested: false,
                entities: vec![],
                relations: vec![],
            }),
        };
        let end = Event {
            event_id: EventId::new(),
            schema_version: 1,
            timestamp_mono_ns: (secs as u64 * 1_000_000_000) + 3,
            timestamp_wall: ts(secs),
            cycle_id: cycle,
            parent_id: Some(obs.event_id),
            thread_id: None,
            payload: Payload::CycleEnd(CycleEnd {
                terminal_status: TerminalStatus::Ok,
            }),
        };
        vec![obs, readout, hw, end]
    }

    #[test]
    fn build_episodes_groups_by_cycle_and_picks_priority() {
        let mut events = Vec::new();
        events.extend(cycle_with_priority(0.7, 100));
        events.extend(cycle_with_priority(0.3, 200));
        let eps = build_episodes(events);
        assert_eq!(eps.len(), 2);
        assert_eq!(eps[0].replay_priority, 0.7);
        assert_eq!(eps[1].replay_priority, 0.3);
        assert!(eps[0].summary.as_deref().unwrap().contains("100s"));
    }

    #[test]
    fn sample_respects_floor_and_cap() {
        let mut events = Vec::new();
        for i in 0..5 {
            events.extend(cycle_with_priority(0.1 * (i + 1) as f32, 100 + i as i64 * 10));
        }
        let eps = build_episodes(events);
        let cfg = SamplerConfig {
            batch_size_primary: 1,
            batch_size_context: 1,
            replay_priority_floor: 0.25,
            hindsight_horizon: 2,
            batch_cap: 2,
        };
        let batches = sample(eps, cfg);
        assert_eq!(batches.len(), 2);
        // Top priority (0.5) primary first, second batch primary 0.4.
        assert_eq!(batches[0].primaries[0].replay_priority, 0.5);
        assert_eq!(batches[1].primaries[0].replay_priority, 0.4);
    }

    #[test]
    fn eligibility_filter_drops_recent_horizon_and_already_labeled() {
        // 6 substantive cycles in chronological order. With horizon=2,
        // the most-recent 2 cycles are too fresh to label (no full
        // hindsight); the oldest 4 are eligible. Then mark cycle 1 as
        // already labeled — the filter should keep cycles 0, 2, 3.
        let mut events = Vec::new();
        for i in 0..6 {
            events.extend(cycle_with_priority(0.5, 100 + i as i64 * 10));
        }
        let eps = build_episodes(events);
        assert_eq!(eps.len(), 6);
        let already_labeled: HashSet<CycleId> = [eps[1].cycle_id].into_iter().collect();
        let kept = eligibility_filter(eps.clone(), 2, &already_labeled);
        let kept_ids: Vec<CycleId> = kept.iter().map(|e| e.cycle_id).collect();
        assert_eq!(
            kept_ids,
            vec![eps[0].cycle_id, eps[2].cycle_id, eps[3].cycle_id],
            "kept = oldest 4 minus the labeled one"
        );
    }

    #[test]
    fn eligibility_filter_returns_empty_when_too_few_cycles() {
        let mut events = Vec::new();
        for i in 0..3 {
            events.extend(cycle_with_priority(0.5, 100 + i as i64 * 10));
        }
        let eps = build_episodes(events);
        // horizon=5 is greater than total cycles → nothing is old enough.
        let kept = eligibility_filter(eps, 5, &HashSet::new());
        assert!(kept.is_empty());
    }

    #[test]
    fn cycles_labeled_for_reflection_finds_only_goalprogress_subjects() {
        // Build one cycle, then synthesize an OutcomeLabel with kind
        // GoalProgress targeting one of its events. The function should
        // return a set containing the cycle's id.
        let cycle_events = cycle_with_priority(0.5, 100);
        let target_event_id = cycle_events[0].event_id;
        let cycle_id = cycle_events[0].cycle_id;

        // A second cycle, labeled only with Valence — should NOT appear
        // in the labeled set (Valence is per-readout, not per-cycle).
        let other_cycle_events = cycle_with_priority(0.5, 200);
        let other_target = other_cycle_events[0].event_id;

        let label_event = Event {
            event_id: EventId::new(),
            schema_version: 1,
            timestamp_mono_ns: 0,
            timestamp_wall: ts(300),
            cycle_id: CycleId::new(),
            parent_id: None,
            thread_id: None,
            payload: Payload::OutcomeLabel(naomi_trace::OutcomeLabel {
                subject_event_id: target_event_id,
                label_kind: OutcomeLabelKind::GoalProgress,
                value: 0.5,
                rationale: "test".into(),
                training_eligible: true,
            }),
        };
        let valence_label = Event {
            event_id: EventId::new(),
            schema_version: 1,
            timestamp_mono_ns: 1,
            timestamp_wall: ts(301),
            cycle_id: CycleId::new(),
            parent_id: None,
            thread_id: None,
            payload: Payload::OutcomeLabel(naomi_trace::OutcomeLabel {
                subject_event_id: other_target,
                label_kind: OutcomeLabelKind::Valence,
                value: 0.3,
                rationale: "test".into(),
                training_eligible: true,
            }),
        };
        let mut all = cycle_events;
        all.extend(other_cycle_events);
        all.push(label_event);
        all.push(valence_label);

        let labeled = cycles_labeled_for_reflection(&all);
        assert_eq!(labeled.len(), 1, "only the GoalProgress-targeted cycle counts");
        assert!(labeled.contains(&cycle_id));
    }

    #[tokio::test]
    async fn load_events_reads_real_trace() {
        // Smoke-test the loader against the captured trace, if present.
        // Skip if the events dir is missing or empty — wiping it for a
        // fresh-start run is a normal operational state.
        let dir = Path::new("/home/loren/repo/naomi/naomi-data");
        let events_dir = dir.join("events");
        if !events_dir.exists() {
            return;
        }
        let has_files = std::fs::read_dir(&events_dir)
            .map(|mut rd| rd.next().is_some())
            .unwrap_or(false);
        if !has_files {
            return;
        }
        let evs = load_events(dir).await.expect("load");
        assert!(!evs.is_empty(), "captured trace should have events");
        let eps = build_episodes(evs);
        assert!(!eps.is_empty(), "captured trace should produce episodes");
    }
}
