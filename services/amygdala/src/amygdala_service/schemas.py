"""Wire schemas. JSON in/out, mirrors the Rust trait shapes.

`AmygdalaSignal` flattens into the readout response, matching the Rust
side's `#[serde(flatten)]` attribute.
"""

from __future__ import annotations

from typing import List, Literal, Optional, Union
from uuid import UUID

from pydantic import BaseModel, Field


class OpenSessionRequest(BaseModel):
    """Body intentionally empty — naomi_id rides on the X-Naomi-Id header."""

    pass


class OpenSessionResponse(BaseModel):
    session_id: UUID


class RestoreSessionRequest(BaseModel):
    # Hidden state blob, base64-encoded. Matches what `checkpoint` returns.
    blob_b64: str


class RestoreSessionResponse(BaseModel):
    session_id: UUID


class RenderedEvent(BaseModel):
    kind: str
    text: str


class ConsumeRequest(BaseModel):
    events: List[RenderedEvent]


class ConsumeResponse(BaseModel):
    consumed: int


# Tagged union matching `ReadoutKind` in inference/src/amygdala.rs.
class ReadoutInput(BaseModel):
    kind: Literal["input"]


class ReadoutCandidate(BaseModel):
    kind: Literal["candidate"]
    idx: int = Field(..., ge=0)


class ReadoutOutcome(BaseModel):
    """After ingesting an ExecutorResult. Closes the CBT loop; recorded
    inline on the resulting EpisodeWrite."""

    kind: Literal["outcome"]


ReadoutKind = Union[ReadoutInput, ReadoutCandidate, ReadoutOutcome]


class ReadoutRequest(BaseModel):
    kind: ReadoutKind = Field(..., discriminator="kind")


class AmygdalaSignal(BaseModel):
    valence: float = Field(..., ge=-1.0, le=1.0)
    arousal: float = Field(..., ge=0.0, le=1.0)
    novelty: float = Field(..., ge=0.0, le=1.0)
    interrupt_strength: float = Field(..., ge=0.0, le=1.0)


class ReadoutResponse(BaseModel):
    """Mirrors `inference::amygdala::ReadoutResponse` with `signal` flattened."""

    valence: float
    arousal: float
    novelty: float
    interrupt_strength: float
    rnd_loss: float
    state_hash: str


class CheckpointResponse(BaseModel):
    blob_b64: str
    blob_ref: str
    state_hash: str


class CloseResponse(BaseModel):
    closed: bool


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None


# ---------------------------------------------------------------------------
# Training (`/v1/train`)
# ---------------------------------------------------------------------------


class TrainSample(BaseModel):
    """One labeled training example posted by the trainer.

    `window` is the rendered token stream the wake-time amygdala consumed
    immediately before the readout — the trainer's truncated-BPTT view.
    The service forwards this window through the trunk (from initial state),
    runs the head named by `label_kind` on the resulting hidden, and steps
    against `label_value`. Same renderer that wake's `/v1/consume` uses.

    `anchor_event_id` is carried for logging/correlation only — pairs each
    sample back to its `AmygdalaReadout` event in the trace.
    """

    anchor_event_id: str
    window: List[RenderedEvent]
    readout_kind: Literal["input", "candidate", "outcome"]
    candidate_idx: Optional[int] = None
    wake_signal: dict
    label_kind: Literal["valence", "arousal", "novelty", "interrupt_should_have_been"]
    label_value: float
    rationale: Optional[str] = None


class ReplaySample(BaseModel):
    """One unsupervised replay window — random history sample used to
    compute next-token CE on the trunk. Forgetting protection: keeps the
    trunk's general feature distribution intact while labeled samples
    pull it toward affective targets."""

    window: List[RenderedEvent]


class TrainRequest(BaseModel):
    samples: List[TrainSample]
    replay_samples: List[ReplaySample] = Field(default_factory=list)
    learning_rate: Optional[float] = None
    epochs: int = Field(default=1, ge=1, le=10)


class TrainResponse(BaseModel):
    samples_received: int
    samples_trained: int
    replay_samples_received: int
    replay_samples_trained: int
    epochs: int
    loss_final: float
    replay_loss_final: float
    checkpoint_ref: str
    # `True` when this call updated trunk weights — the caller (sleep
    # orchestrator) emits a `TrunkSwap` trace event so the next wake's
    # planner-as-reflector can see when the substrate moved. `False` for
    # heads-only calls (mock trunk, frozen trunk).
    trunk_swapped: bool = False
    # `True` when shrink-and-perturb fired this cycle. Conservative
    # plasticity recovery; logged so reflection can correlate any abrupt
    # behavioral change with the perturbation event.
    shrink_perturb_fired: bool = False
    # Number of naomis whose RND predictor was reset after the swap.
    rnd_predictors_reset: int = 0
