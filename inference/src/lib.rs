//! Naomi's inference boundary.
//!
//! Wake-time and sleep-time both call into this crate to talk to the model
//! stack. The orchestrator never loads model weights itself — it picks
//! backends per trait and dispatches HTTP (or, eventually, FFI) calls.
//!
//! Three primary traits, all tagged with `naomi_id` so a single inference
//! host can serve multiple instances:
//!
//! - [`Planner`] — wake-time candidate generation, bit-locked to Qwen3-14B.
//! - [`Embedder`] — bge-m3 single-vector encoding for the hippocampus index.
//! - [`AmygdalaTrunk`] — RWKV-7 streaming SSM with sticky session state.
//!
//! Plus [`ReflectionJudge`] for sleep-only preference labeling (default
//! local planner; optional cloud judge with prompt caching).
//!
//! `naomi_id` is the unit of identity — one trace is one naomi, but one
//! inference host can serve many.

pub mod amygdala;
pub mod common;
pub mod embedder;
pub mod fallback;
pub mod http;
pub mod planner;
pub mod reflection;

pub use amygdala::*;
pub use common::*;
pub use embedder::*;
pub use fallback::*;
pub use planner::*;
pub use reflection::*;
