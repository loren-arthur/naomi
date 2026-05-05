//! Neuromodulator bus: four global hyperparameters readable by every
//! component, written by the orchestrator. See
//! `docs/wake/neuromodulator_bus.md`.

use naomi_trace::{Mode, NeuromodSnapshot};

#[derive(Clone, Debug)]
pub struct NeuromodBus {
    pub arousal: f32,
    pub tonic_reward: f32,
    pub mode: Mode,
    pub context_pressure: f32,
}

impl Default for NeuromodBus {
    fn default() -> Self {
        Self {
            arousal: 0.0,
            tonic_reward: 0.0,
            mode: Mode::Wake,
            context_pressure: 0.0,
        }
    }
}

impl NeuromodBus {
    pub fn snapshot(&self) -> NeuromodSnapshot {
        NeuromodSnapshot {
            arousal: self.arousal,
            tonic_reward: self.tonic_reward,
            mode: self.mode,
            context_pressure: self.context_pressure,
        }
    }

    /// Reset arousal and tonic_reward to baseline; called at nap.
    pub fn reset_to_baseline(&mut self) {
        self.arousal = 0.0;
        self.tonic_reward = 0.0;
    }
}
