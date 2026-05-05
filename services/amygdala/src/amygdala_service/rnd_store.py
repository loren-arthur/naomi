"""Per-naomi RND predictor store.

The RND novelty head is the *only* head that updates online during wake
(see `docs/wake/amygdala.md` § Training). Training scope is **per-naomi**:
each Naomi has her own predictor weights that adapt to her own stream of
experience. Sessions for the same Naomi share predictor weights and pool
experience — natural for the per-naomi adapters story already in flight
for the planner.

Each entry holds:

* an `RndNovelty` module (target frozen, predictor trainable);
* an Adam optimizer over the predictor params;
* an `asyncio.Lock` to serialize concurrent consume calls for that naomi.

Cross-naomi traffic still runs in parallel; only same-naomi consume calls
serialize on this lock plus their own per-session lock. The session lock
guards trunk state; this lock guards predictor weights.
"""

from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass, field
from typing import Dict
from uuid import UUID

import torch
import torch.optim as optim

from .heads import RndNovelty


@dataclass
class NaomiRnd:
    rnd: RndNovelty
    optimizer: optim.Optimizer
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class RndStore:
    """Per-naomi RND state, lazily instantiated on first touch."""

    def __init__(
        self,
        hidden_dim: int,
        device: str = "cpu",
        lr: float = 1e-4,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.device = torch.device(device)
        self.lr = lr
        self._by_naomi: Dict[UUID, NaomiRnd] = {}
        self._registry_lock = asyncio.Lock()

    def _build(self) -> NaomiRnd:
        rnd = RndNovelty(self.hidden_dim).to(self.device)
        # Optimize *only* the predictor; target stays frozen.
        params = [p for p in rnd.predictor.parameters() if p.requires_grad]
        optimizer = optim.Adam(params, lr=self.lr)
        return NaomiRnd(rnd=rnd, optimizer=optimizer)

    async def get_or_create(self, naomi_id: UUID) -> NaomiRnd:
        async with self._registry_lock:
            entry = self._by_naomi.get(naomi_id)
            if entry is None:
                entry = self._build()
                self._by_naomi[naomi_id] = entry
            return entry

    def get(self, naomi_id: UUID):
        return self._by_naomi.get(naomi_id)

    # ------------------------------------------------------------------
    # (de)serialization for checkpoints
    # ------------------------------------------------------------------

    def serialize(self, naomi_id: UUID) -> bytes:
        """Snapshot RND module state + optimizer state for `naomi_id`.

        Returns an empty `b""` if the naomi has no entry yet (i.e. a
        checkpoint was requested before any consume). The caller should
        treat `b""` as "no RND state to persist" and skip it on restore.
        """
        entry = self._by_naomi.get(naomi_id)
        if entry is None:
            return b""
        buf = io.BytesIO()
        torch.save(
            {
                "rnd": entry.rnd.state_dict(),
                "optimizer": entry.optimizer.state_dict(),
            },
            buf,
        )
        return buf.getvalue()

    async def restore(self, naomi_id: UUID, blob: bytes) -> None:
        if not blob:
            return
        entry = await self.get_or_create(naomi_id)
        async with entry.lock:
            buf = io.BytesIO(blob)
            payload = torch.load(buf, map_location=self.device, weights_only=False)
            entry.rnd.load_state_dict(payload["rnd"])
            entry.optimizer.load_state_dict(payload["optimizer"])
