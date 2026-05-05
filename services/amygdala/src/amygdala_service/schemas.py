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


ReadoutKind = Union[ReadoutInput, ReadoutCandidate]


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
