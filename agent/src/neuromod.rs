//! Neuromodulator bus: four global hyperparameters readable by every
//! component, written by the orchestrator. See
//! `docs/wake/neuromodulator_bus.md`.

use naomi_trace::{Mode, NeuromodSnapshot};

#[derive(Clone, Debug)]
pub struct NeuromodBus {
    pub arousal: f32,
    pub mode: Mode,
}

impl Default for NeuromodBus {
    fn default() -> Self {
        Self {
            arousal: 0.0,
            mode: Mode::Wake,
        }
    }
}

impl NeuromodBus {
    pub fn snapshot(&self) -> NeuromodSnapshot {
        // `context_pressure` stays in the trace schema for backwards
        // compat with old traces, but is no longer driven from WM size.
        // Context management is mechanical (shed-to-fit at request
        // build time) and does not surface to the planner.
        NeuromodSnapshot {
            arousal: self.arousal,
            mode: self.mode,
            context_pressure: 0.0,
        }
    }

    /// Reset arousal to baseline; called at nap.
    pub fn reset_to_baseline(&mut self) {
        self.arousal = 0.0;
    }
}
