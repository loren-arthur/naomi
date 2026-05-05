"""Scalar heads on top of the trunk's hidden state.

Random-init only. Training pipeline is a separate later concern; the goal
here is shape-correct outputs and the right activation per channel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, out_dim),
    )


class ValenceHead(nn.Module):
    """Scalar in [-1, 1]."""

    def __init__(self, hidden_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.mlp = _mlp(hidden_dim, hidden, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mlp(h)).squeeze(-1)


class ArousalHead(nn.Module):
    """Scalar in [0, 1]."""

    def __init__(self, hidden_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.mlp = _mlp(hidden_dim, hidden, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.mlp(h)).squeeze(-1)


class InterruptHead(nn.Module):
    """Scalar in [0, 1]. Independent learned channel.

    Note: docs/wake/amygdala.md describes interrupt_strength as a *derived*
    linear combination of (valence, arousal, novelty). The trait however
    asks for a single response. We compute *both*: this learned head plus
    the design-doc derivation, and combine them with a 0.5 weight at
    inference. Heads are random-init so this is just shape-correct; sleep
    training will calibrate.
    """

    def __init__(self, hidden_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.mlp = _mlp(hidden_dim, hidden, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.mlp(h)).squeeze(-1)


class RndNovelty(nn.Module):
    """Random Network Distillation novelty channel.

    Fixed `target` net + trainable `predictor` net. Novelty is the MSE
    between their outputs on the trunk hidden state. We expose both the raw
    MSE (`rnd_loss`) and a normalized scalar in [0, 1] suitable for the
    `novelty` field.

    Normalization: running-stats z-score then sigmoid. Good cold-start
    behavior — early outputs sit near 0.5+ until the predictor narrows the
    gap, naturally producing the "everything-is-new at first" property.
    """

    def __init__(
        self,
        hidden_dim: int,
        proj_dim: int = 128,
        running_momentum: float = 0.99,
    ) -> None:
        super().__init__()
        self.target = _mlp(hidden_dim, proj_dim, proj_dim)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = _mlp(hidden_dim, proj_dim, proj_dim)

        # Running stats for normalization. Buffers persist with state_dict.
        self.register_buffer("loss_mean", torch.tensor(0.0))
        self.register_buffer("loss_var", torch.tensor(1.0))
        self.register_buffer("count", torch.tensor(0.0))
        self.momentum = running_momentum

    @torch.no_grad()
    def update_stats(self, loss_value: float) -> None:
        c = float(self.count.item())
        if c < 1.0:
            self.loss_mean.fill_(loss_value)
            self.loss_var.fill_(1.0)
        else:
            m = self.momentum
            mean = float(self.loss_mean.item())
            var = float(self.loss_var.item())
            new_mean = m * mean + (1 - m) * loss_value
            new_var = m * var + (1 - m) * (loss_value - new_mean) ** 2
            self.loss_mean.fill_(new_mean)
            self.loss_var.fill_(max(new_var, 1e-6))
        self.count.fill_(c + 1.0)

    def forward(self, h: torch.Tensor) -> "RndOutput":
        # Target is frozen; detach defensively even though parameters are
        # `requires_grad=False`, so callers can backprop through `loss`
        # without sneaking gradients into the target.
        tgt = self.target(h).detach()
        pred = self.predictor(h)
        loss = torch.mean((pred - tgt) ** 2)
        loss_val = float(loss.detach().item())
        # Z-score using running stats, then sigmoid into [0, 1].
        std = math.sqrt(max(float(self.loss_var.item()), 1e-6))
        z = (loss_val - float(self.loss_mean.item())) / std
        novelty = 1.0 / (1.0 + math.exp(-z))
        return RndOutput(loss=loss, novelty=novelty, raw_loss=loss_val)


@dataclass
class RndOutput:
    loss: torch.Tensor
    novelty: float
    raw_loss: float


class HeadBundle(nn.Module):
    """All heads composed together, on a single device.

    The RND head here is an *unused fallback* — actual RND inference and
    online training happen through the per-naomi `RndStore`, so each Naomi
    has its own predictor weights that adapt to its own stream. The bundle
    still owns valence/arousal/interrupt because those train at sleep and
    are shared across naomis until per-naomi adapters land.
    """

    def __init__(self, hidden_dim: int, device: str = "cpu") -> None:
        super().__init__()
        self.valence = ValenceHead(hidden_dim)
        self.arousal = ArousalHead(hidden_dim)
        self.interrupt = InterruptHead(hidden_dim)
        # Kept for shape/API compat; per-naomi store provides the active RND.
        self.rnd = RndNovelty(hidden_dim)
        self.device = torch.device(device)
        self.to(self.device)

    def readout(
        self,
        hidden: torch.Tensor,
        rnd: "RndNovelty",
        w_valence: float,
        w_arousal: float,
        w_novelty: float,
    ) -> "ReadoutBundle":
        h = hidden.to(self.device)
        with torch.no_grad():
            valence = float(self.valence(h).item())
            arousal = float(self.arousal(h).item())
            interrupt_learned = float(self.interrupt(h).item())
            rnd_out = rnd(h)
        novelty = float(rnd_out.novelty)

        # Derived interrupt per design doc.
        derived = (
            w_valence * max(0.0, -valence)
            + w_arousal * arousal
            + w_novelty * novelty
        )
        derived = max(0.0, min(1.0, derived))
        # Blend learned + derived equally; both are shape-correct only at
        # init time.
        interrupt_strength = max(0.0, min(1.0, 0.5 * interrupt_learned + 0.5 * derived))
        return ReadoutBundle(
            valence=valence,
            arousal=arousal,
            novelty=novelty,
            interrupt_strength=interrupt_strength,
            rnd_loss=rnd_out.raw_loss,
        )


@dataclass
class ReadoutBundle:
    valence: float
    arousal: float
    novelty: float
    interrupt_strength: float
    rnd_loss: float
