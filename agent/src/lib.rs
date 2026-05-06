//! Naomi's wake-time orchestrator.
//!
//! Binds the trace, inference clients, working memory, and tool execution
//! into a continuous wake pump. See `docs/wake/overview.md` for the
//! architectural picture this implements.
//!
//! The structure mirrors the doc's components: each module that has a
//! pluggable backend is a trait + at least one reference implementation.
//! Memory format, hippocampus storage, sensor sources, and tool set can
//! all be iterated by adding new trait impls without touching the cycle
//! or the pump.

pub mod config;
pub mod cycle;
pub mod dev_stubs;
pub mod executor;
pub mod hippocampus;
pub mod lifecycle;
pub mod lifecycle_tools;
pub mod neuromod;
pub mod parser;
pub mod prompts;
pub mod pump;
pub mod read_doc;
pub mod recovery;
pub mod render;
pub mod sensor;
pub mod cfg;
pub mod sleep;
pub mod supervisor;
pub mod tui;
pub mod working_memory;

pub use config::{Config, OrchestratorError, Tunables};
pub use cycle::{CycleCtx, run_cycle};
pub use executor::{Tool, ToolError, ToolKind, ToolRegistry, UserMessageTool};
pub use hippocampus::{Hippocampus, HippoEpisode, HippoHit, InMemoryHippocampus};
pub use lifecycle::{LifecycleHandle, LifecycleSignal};
pub use lifecycle_tools::{StartSleepTool, TakeNapTool, WaitTool};
pub use neuromod::NeuromodBus;
pub use prompts::Prompts;
pub use pump::{PumpCtx, run_pump};
pub use read_doc::ReadDocChunkTool;
pub use sensor::{ClockSensor, Sensor, SensorError, StdinChat};
pub use tui::{
    AmygdalaEntry, BusUserMessageTool, ExecutorEntry, PlanSnapshot, TappedPlanner, TuiBus,
    TuiSensor, run_tui, tui_layer,
};
pub use working_memory::{Conversation, RetrievedSlot, WorkingMemory};
