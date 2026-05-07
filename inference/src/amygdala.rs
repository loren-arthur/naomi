//! Amygdala trunk: a streaming SSM with continuous hidden state.
//!
//! Unlike the planner and embedder, the trunk has session state that the
//! server must retain between calls. The protocol is sticky-session:
//!
//! 1. Client opens a session for a naomi (or restores from a prior blob).
//! 2. Client batches state-affecting events per cycle and `consume`s them.
//! 3. Client requests scalar readouts at decision points (input, candidate).
//! 4. Client periodically pulls a `checkpoint` blob and stores it locally
//!    (alongside the trace) so the session survives a server restart.
//!
//! Trunk weights and state are per-naomi; the same server can host many
//! sessions. Cloud-vendor backends do not exist for this trait — there is
//! no commodity API exposing RWKV-7 hidden state.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::common::{InferenceError, NaomiId};
use naomi_trace::AmygdalaSignal;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SessionId(pub Uuid);

impl SessionId {
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }
}

impl Default for SessionId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for SessionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// Pre-rendered trace event the trunk consumes. Rendering happens client-side
/// so the same canonical text is fed to the trunk at wake time and to the
/// reflector at sleep time. The server is naive — tokenize and forward.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RenderedEvent {
    /// Marker for the originating event type (e.g. `"obs"`, `"plan"`).
    /// Mapped server-side to a reserved special token so event boundaries
    /// don't get split across BPE subwords.
    pub kind: String,
    pub text: String,
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReadoutKind {
    /// After ingesting the cycle's `Observation` tokens.
    Input,
    /// After feeding a hypothetical `(action, expected_outcome)` continuation.
    Candidate { idx: u32 },
    /// After ingesting an `ExecutorResult`. Closes the CBT loop; recorded
    /// inline on the resulting `EpisodeWrite`.
    Outcome,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReadoutResponse {
    #[serde(flatten)]
    pub signal: AmygdalaSignal,
    pub rnd_loss: f32,
    pub state_hash: String,
}

#[async_trait]
pub trait AmygdalaTrunk: Send + Sync {
    /// Open a fresh session. Trunk weights are loaded for this naomi if not
    /// already resident; hidden state starts at the trunk's pretrained zero.
    async fn open_session(&self, naomi_id: NaomiId) -> Result<SessionId, InferenceError>;

    /// Restore a session from a checkpoint blob. The blob must come from a
    /// prior `checkpoint` call for the same naomi.
    async fn restore_session(
        &self,
        naomi_id: NaomiId,
        blob: Vec<u8>,
    ) -> Result<SessionId, InferenceError>;

    /// Feed a batch of rendered events into the trunk. State advances; no
    /// readout is produced (call `readout` separately at decision points).
    /// Batching per-cycle keeps HTTP chatter bounded on the wake hot path.
    async fn consume(
        &self,
        naomi_id: NaomiId,
        session: SessionId,
        events: Vec<RenderedEvent>,
    ) -> Result<(), InferenceError>;

    /// Read the four scalars at the current state.
    async fn readout(
        &self,
        naomi_id: NaomiId,
        session: SessionId,
        kind: ReadoutKind,
    ) -> Result<ReadoutResponse, InferenceError>;

    /// Snapshot the hidden state for client-side persistence.
    async fn checkpoint(
        &self,
        naomi_id: NaomiId,
        session: SessionId,
    ) -> Result<Vec<u8>, InferenceError>;

    /// Drop a session server-side. Clients call this at nap to free memory;
    /// the next wake reopens via `restore_session` from the persisted blob.
    async fn close_session(
        &self,
        naomi_id: NaomiId,
        session: SessionId,
    ) -> Result<(), InferenceError>;
}
