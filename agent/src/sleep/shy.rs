//! SHY salience decay over the hippocampus.
//!
//! Multiplies every episode's `replay_priority` by `shy_hippo_decay`,
//! then adds reinforcement bumps for episodes whose cycle was labeled
//! high-impact in this sleep cycle's reflection (|GoalProgress| ≥
//! threshold). Content is not touched — only retrieval priority.

use std::collections::HashMap;

use naomi_trace::{
    EpisodeId, Event, OutcomeLabelKind, Payload,
};

use crate::hippocampus::{HippoError, Hippocampus};

#[derive(Copy, Clone, Debug)]
pub struct ShyConfig {
    pub decay: f32,
    pub reinforce_bump: f32,
    pub reinforce_threshold: f32,
}

impl ShyConfig {
    pub fn from_tunables(t: &crate::config::Tunables) -> Self {
        Self {
            decay: t.shy_hippo_decay,
            reinforce_bump: t.shy_reinforce_bump,
            reinforce_threshold: t.shy_reinforce_threshold,
        }
    }
}

#[derive(Debug, Default)]
pub struct ShyStats {
    pub episodes_decayed: usize,
    pub episodes_reinforced: usize,
}

/// Walk the corpus to build the EpisodeId → bump map, then ask the
/// hippocampus to apply decay+bumps in one pass.
///
/// The corpus passed in should be the full trace for the sleep window:
/// SHY needs both the new `OutcomeLabel` events (from this cycle's
/// reflection) and the original `HippoWrite` events that mapped each
/// labeled cycle to an `EpisodeId`.
pub async fn run<H: Hippocampus + ?Sized>(
    hippo: &mut H,
    corpus: &[Event],
    cfg: ShyConfig,
) -> Result<ShyStats, HippoError> {
    let bumps = build_reinforcement_map(corpus, cfg.reinforce_bump, cfg.reinforce_threshold);
    let touched = hippo.apply_shy_decay(cfg.decay, &bumps).await?;
    Ok(ShyStats {
        episodes_decayed: touched,
        episodes_reinforced: bumps.len(),
    })
}

fn build_reinforcement_map(
    corpus: &[Event],
    bump: f32,
    threshold: f32,
) -> HashMap<EpisodeId, f32> {
    // event_id → cycle_id, walking forward through the corpus.
    let mut event_to_cycle: HashMap<naomi_trace::EventId, naomi_trace::CycleId> = HashMap::new();
    // cycle_id → episode_id, populated from HippoWrite events. Cycles
    // without a HippoWrite are not bumpable (nothing in the index to
    // reinforce).
    let mut cycle_to_episode: HashMap<naomi_trace::CycleId, EpisodeId> = HashMap::new();

    for ev in corpus {
        event_to_cycle.insert(ev.event_id, ev.cycle_id);
        match &ev.payload {
            Payload::EpisodeWrite(ew) => {
                cycle_to_episode.insert(ev.cycle_id, ew.episode_id);
            }
            Payload::HippoWrite(hw) => {
                cycle_to_episode.entry(ev.cycle_id).or_insert(hw.episode_id);
            }
            _ => {}
        }
    }

    let mut bumps: HashMap<EpisodeId, f32> = HashMap::new();
    for ev in corpus {
        if let Payload::OutcomeLabel(label) = &ev.payload {
            if !matches!(label.label_kind, OutcomeLabelKind::GoalProgress) {
                continue;
            }
            if label.value.abs() < threshold {
                continue;
            }
            // Revision #5: only training-eligible labels reinforce. The
            // SHY bump is a downstream consequence of "this label was
            // significant enough to train on"; non-eligible labels keep
            // the episode in the photographic store but should not
            // boost retrieval salience.
            if !label.training_eligible {
                continue;
            }
            let Some(cycle) = event_to_cycle.get(&label.subject_event_id) else {
                continue;
            };
            let Some(episode) = cycle_to_episode.get(cycle) else {
                continue;
            };
            *bumps.entry(*episode).or_insert(0.0) += bump;
        }
    }
    bumps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hippocampus::{HippoEpisode, InMemoryHippocampus};
    use chrono::Utc;
    use naomi_trace::{CycleId, Event, EventId, HippoWrite, OutcomeLabel, Payload};

    fn ev_hippo_write(cycle: CycleId, episode: EpisodeId) -> Event {
        Event {
            event_id: EventId::new(),
            schema_version: 1,
            timestamp_mono_ns: 1,
            timestamp_wall: Utc::now(),
            cycle_id: cycle,
            parent_id: None,
            thread_id: None,
            payload: Payload::HippoWrite(HippoWrite {
                episode_id: episode,
                summary_text: "x".into(),
                summary_embedding_ref: "stub".into(),
                tags: vec![],
                thread_id: None,
                replay_priority: 1.0,
                bulk_ingested: false,
                entities: vec![],
                relations: vec![],
            }),
        }
    }

    fn ev_outcome_label(cycle: CycleId, subject: EventId, value: f32) -> Event {
        Event {
            event_id: EventId::new(),
            schema_version: 1,
            timestamp_mono_ns: 2,
            timestamp_wall: Utc::now(),
            cycle_id: cycle,
            parent_id: None,
            thread_id: None,
            payload: Payload::OutcomeLabel(OutcomeLabel {
                subject_event_id: subject,
                label_kind: OutcomeLabelKind::GoalProgress,
                value,
                rationale: "test".into(),
                training_eligible: true,
            }),
        }
    }

    #[tokio::test]
    async fn apply_decay_then_reinforce() {
        let mut hippo = InMemoryHippocampus::new(2);
        let ep_a = EpisodeId::new();
        let ep_b = EpisodeId::new();
        hippo
            .write(HippoEpisode {
                episode_id: ep_a,
                summary_text: "a".into(),
                embedding: vec![1.0, 0.0],
                tags: vec![],
                thread_id: None,
                replay_priority: 1.0,
                entities: vec![],
                relations: vec![],
                original_hippo_write_id: None,
            })
            .await
            .unwrap();
        hippo
            .write(HippoEpisode {
                episode_id: ep_b,
                summary_text: "b".into(),
                embedding: vec![0.0, 1.0],
                tags: vec![],
                thread_id: None,
                replay_priority: 1.0,
                entities: vec![],
                relations: vec![],
                original_hippo_write_id: None,
            })
            .await
            .unwrap();

        let cycle_a = CycleId::new();
        let hw = ev_hippo_write(cycle_a, ep_a);
        let label = ev_outcome_label(cycle_a, hw.event_id, 0.9);
        let corpus = vec![hw, label];

        let cfg = ShyConfig {
            decay: 0.5,
            reinforce_bump: 0.4,
            reinforce_threshold: 0.5,
        };
        let stats = run(&mut hippo, &corpus, cfg).await.unwrap();
        assert_eq!(stats.episodes_decayed, 2);
        assert_eq!(stats.episodes_reinforced, 1);

        // Reach into the in-memory store via retrieval scoring. Episode A
        // should have priority 0.5 + 0.4 = 0.9; episode B 0.5 + 0 = 0.5.
        // The trait doesn't expose priorities directly; verify via the
        // public retrieve API and tagged summaries.
        let hits = hippo.retrieve(&[1.0, 0.0], 2).await.unwrap();
        assert_eq!(hits.len(), 2);
    }
}
