"""Per-session state cache.

Sessions are keyed by `(naomi_id, session_id)`. Each session holds a single
`TrunkState` plus an `asyncio.Lock` so concurrent requests for the same
session serialize cleanly. The trunk and head bundle are shared across
sessions — they're stateless w.r.t. the per-session hidden state.

Candidate readouts must NOT mutate the session state (per docs/wake/
amygdala.md they are hypothetical continuations). For simplicity we treat
readouts as pure: they read the current hidden state, run the heads, and
return; only `consume` advances the state.

Checkpoint blobs are a small wrapper: a 16-byte magic header + a
`torch.save`'d dict carrying both the trunk hidden-state payload and an
optional per-naomi RND payload. Pre-RND blobs lack the magic and are
loaded via the legacy path.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import io
from typing import Dict, Optional, Tuple
from uuid import UUID

import torch

from .trunk import Trunk, TrunkState

# Magic marker for the v2 (RND-aware) blob layout. v1 blobs were a raw
# `torch.save` of the trunk payload; we sniff the magic on restore.
_BLOB_MAGIC = b"NAOMI_AMYG_BLOBv2"  # 17 bytes, distinct from torch's "PK..." zip header.


@dataclasses.dataclass
class Session:
    naomi_id: UUID
    session_id: UUID
    state: TrunkState
    lock: asyncio.Lock = dataclasses.field(default_factory=asyncio.Lock)


class SessionManager:
    def __init__(self, trunk: Trunk) -> None:
        self.trunk = trunk
        self._sessions: Dict[Tuple[UUID, UUID], Session] = {}
        self._registry_lock = asyncio.Lock()

    async def open(self, naomi_id: UUID, session_id: UUID) -> Session:
        async with self._registry_lock:
            key = (naomi_id, session_id)
            if key in self._sessions:
                return self._sessions[key]
            session = Session(
                naomi_id=naomi_id,
                session_id=session_id,
                state=self.trunk.initial_state(),
            )
            self._sessions[key] = session
            return session

    async def restore(
        self, naomi_id: UUID, session_id: UUID, blob: bytes
    ) -> Tuple[Session, bytes]:
        """Restore session trunk state.

        Returns `(session, rnd_blob)`. `rnd_blob` is `b""` for legacy
        (v1) checkpoints; callers should pass it to `RndStore.restore`.
        """
        trunk_blob, rnd_blob = _split_blob(blob)
        async with self._registry_lock:
            key = (naomi_id, session_id)
            state = self.trunk.deserialize(trunk_blob)
            session = Session(
                naomi_id=naomi_id,
                session_id=session_id,
                state=state,
            )
            self._sessions[key] = session
            return session, rnd_blob

    def get(self, naomi_id: UUID, session_id: UUID) -> Optional[Session]:
        return self._sessions.get((naomi_id, session_id))

    async def close(self, naomi_id: UUID, session_id: UUID) -> bool:
        async with self._registry_lock:
            return self._sessions.pop((naomi_id, session_id), None) is not None

    def serialize_state(self, state: TrunkState) -> bytes:
        return self.trunk.serialize(state)

    def serialize_bundle(self, state: TrunkState, rnd_blob: bytes) -> bytes:
        """Pack trunk + RND state into a single versioned blob.

        Layout: `_BLOB_MAGIC || torch.save({"trunk": <bytes>, "rnd": <bytes>})`.
        """
        trunk_bytes = self.trunk.serialize(state)
        buf = io.BytesIO()
        torch.save({"trunk": trunk_bytes, "rnd": rnd_blob or b""}, buf)
        return _BLOB_MAGIC + buf.getvalue()

    @staticmethod
    def state_hash(blob: bytes) -> str:
        return hashlib.sha256(blob).hexdigest()


def _split_blob(blob: bytes) -> Tuple[bytes, bytes]:
    """Split a v2 wrapper into (trunk_blob, rnd_blob); pass through v1."""
    if blob.startswith(_BLOB_MAGIC):
        body = blob[len(_BLOB_MAGIC):]
        payload = torch.load(io.BytesIO(body), map_location="cpu", weights_only=False)
        return payload["trunk"], payload.get("rnd", b"") or b""
    # Legacy: whole blob is the trunk payload.
    return blob, b""
