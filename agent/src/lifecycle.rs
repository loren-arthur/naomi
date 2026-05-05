//! Lifecycle signal — the channel by which lifecycle tools (take_nap,
//! start_sleep, shutdown) tell the pump to leave the wake loop.
//!
//! Tools can't change return type to express "the planner decided to nap" —
//! they all return `Result<Value, ToolError>`. Instead the lifecycle tool
//! holds an `Arc<LifecycleHandle>` and writes the requested transition
//! into it. The pump reads the handle after each cycle and acts on it.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LifecycleSignal {
    Continue = 0,
    RequestNap = 1,
    RequestSleep = 2,
    Shutdown = 3,
}

impl LifecycleSignal {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::RequestNap,
            2 => Self::RequestSleep,
            3 => Self::Shutdown,
            _ => Self::Continue,
        }
    }
}

/// Shared handle. Cheap to clone; the inner atomic is the source of truth.
#[derive(Clone, Debug, Default)]
pub struct LifecycleHandle {
    inner: Arc<AtomicU8>,
}

impl LifecycleHandle {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(AtomicU8::new(LifecycleSignal::Continue as u8)),
        }
    }

    pub fn request(&self, signal: LifecycleSignal) {
        self.inner.store(signal as u8, Ordering::SeqCst);
    }

    /// Read and reset to `Continue` in one step.
    pub fn take(&self) -> LifecycleSignal {
        let raw = self.inner.swap(LifecycleSignal::Continue as u8, Ordering::SeqCst);
        LifecycleSignal::from_u8(raw)
    }

    pub fn peek(&self) -> LifecycleSignal {
        LifecycleSignal::from_u8(self.inner.load(Ordering::SeqCst))
    }
}
