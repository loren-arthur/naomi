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

pub mod bash;
pub mod config;
pub mod consolidation;
pub mod cycle;
pub mod deep_recall;
pub mod dev_stubs;
pub mod edit_file;
pub mod executor;
pub mod hippocampus;
pub mod ipc;
pub mod job_registry;
pub mod lifecycle;
pub mod lifecycle_tools;
pub mod list_files;
pub mod corpus_tools;
pub mod read_allowlist;
pub mod neuromod;
pub mod pip_install;
pub mod prompts;
pub mod pump;
pub mod python_tool;
pub mod read_doc;
pub mod read_file;
pub mod research_tools;
pub mod recovery;
pub mod render;
pub mod sensor;
pub mod cfg;
pub mod corpus_embedder;
pub mod sleep;
pub mod supervisor;
pub mod tui;
pub mod tui_client;
pub mod worker;
pub mod working_memory;
pub mod write_file;

pub use bash::BashTool;
pub use config::{Config, OrchestratorError, Tunables};
pub use consolidation::consolidate_to_memories;
pub use corpus_embedder::{CorpusEmbedError, CorpusEmbedder};
pub use cycle::{CycleCtx, SpeechSink, run_cycle};
pub use deep_recall::DeepRecallTool;
pub use edit_file::EditFileTool;
pub use executor::{
    KillJobTool, Tool, ToolError, ToolKind, ToolRegistry, extract_reason, tool_def_for,
};
pub use hippocampus::{Hippocampus, HippoEpisode, HippoHit, InMemoryHippocampus};
pub use ipc::{IpcSensor, NotifyingInputSender};
pub use job_registry::{JobCompletion, JobRegistry, JobSnapshot, StepRef};
pub use lifecycle::{LifecycleHandle, LifecycleSignal};
pub use lifecycle_tools::{StartSleepTool, TakeNapTool};
pub use list_files::ListFilesTool;
pub use corpus_tools::{DeleteFileTool, LinkTool, UnlinkTool};
pub use read_allowlist::{AllowedRead, ReadAllowlist, ReadRoot};
pub use research_tools::{WebFetchTool, WebSearchTool};
pub use pip_install::PipInstallTool;
pub use neuromod::NeuromodBus;
pub use prompts::Prompts;
pub use pump::{PumpCtx, run_pump};
pub use python_tool::PythonTool;
pub use read_doc::ReadDocChunkTool;
pub use read_file::ReadFileTool;
pub use sensor::{ProcessStatusSensor, Sensor, SensorError, StdinChat, ToolResultSensor};
pub use tui::{
    AmygdalaEntry, ExecutorEntry, PlanSnapshot, TappedPlanner, TuiBus, TuiSensor, run_tui,
    tui_layer,
};
pub use worker::{
    PythonRemoteTool, RemoteTool, RemoteToolDescriptor, WorkerHandle, default_worker_socket_path,
    run_worker,
};
pub use working_memory::{Conversation, RetrievedSlot, StepState, WorkingMemory};
pub use write_file::{MemoryIndexer, WriteFileTool};
