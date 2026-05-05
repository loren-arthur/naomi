"""Trunk abstraction.

Two implementations live here:

* `MockTrunk`  — a deterministic placeholder that produces a fixed-shape
  hidden state by hashing tokens; useful for tests and for environments
  where downloading the RWKV-7 weights is not practical.
* `Rwkv7Trunk` — wraps a Hugging Face RWKV-7-World checkpoint and runs it
  in token-by-token mode, holding the SSM state as a Python object that we
  serialize to bytes for checkpointing.

Both expose the same minimal interface: `step(state, text) -> new_state`,
`hidden(state) -> tensor[hidden_dim]`, `serialize`/`deserialize`.

The trunk does not own per-session bookkeeping; the SessionManager handles
that. The trunk is stateless across calls and pure with respect to its
inputs.
"""

from __future__ import annotations

import hashlib
import io
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Tuple

import torch

logger = logging.getLogger(__name__)


# Special tokens for trace event kinds. Mapped to a per-kind deterministic
# string injected at the head of the rendered text. With a real tokenizer we
# would extend the vocab; for now we lean on rare unicode markers so we don't
# split across BPE subwords in the surrounding text.
_KIND_MARKERS = {
    "obs": "<obs>",
    "plan": "<plan>",
    "exec": "<exec>",
    "retrieval": "<retrieval>",
    "tool": "<tool>",
    "reflect": "<reflect>",
}


def render_event(kind: str, text: str) -> str:
    marker = _KIND_MARKERS.get(kind, f"<{kind}>")
    return f"{marker}{text}"


@dataclass
class TrunkState:
    """Opaque hidden-state container.

    Held by the SessionManager and passed back into `step`. Real trunks
    stash a dict of tensors here; the mock trunk stashes a single tensor.
    """

    hidden: torch.Tensor
    extra: Any = None

    def clone(self) -> "TrunkState":
        new_extra = _clone_extra(self.extra)
        return TrunkState(hidden=self.hidden.detach().clone(), extra=new_extra)


def _clone_extra(extra: Any) -> Any:
    if extra is None:
        return None
    if isinstance(extra, torch.Tensor):
        return extra.detach().clone()
    if isinstance(extra, dict):
        return {k: _clone_extra(v) for k, v in extra.items()}
    if isinstance(extra, (list, tuple)):
        cloned = [_clone_extra(v) for v in extra]
        return type(extra)(cloned)
    return extra


class Trunk(ABC):
    hidden_dim: int
    device: torch.device

    @abstractmethod
    def initial_state(self) -> TrunkState: ...

    @abstractmethod
    def step(self, state: TrunkState, text: str) -> TrunkState: ...

    def hidden(self, state: TrunkState) -> torch.Tensor:
        return state.hidden

    def serialize(self, state: TrunkState) -> bytes:
        buf = io.BytesIO()
        torch.save(
            {"hidden": state.hidden.cpu(), "extra": _to_cpu(state.extra)},
            buf,
        )
        return buf.getvalue()

    def deserialize(self, blob: bytes) -> TrunkState:
        buf = io.BytesIO(blob)
        payload = torch.load(buf, map_location=self.device, weights_only=False)
        return TrunkState(
            hidden=payload["hidden"].to(self.device),
            extra=_to_device(payload.get("extra"), self.device),
        )


def _to_cpu(extra: Any) -> Any:
    if extra is None:
        return None
    if isinstance(extra, torch.Tensor):
        return extra.detach().cpu()
    if isinstance(extra, dict):
        return {k: _to_cpu(v) for k, v in extra.items()}
    if isinstance(extra, (list, tuple)):
        cloned = [_to_cpu(v) for v in extra]
        return type(extra)(cloned)
    return extra


def _to_device(extra: Any, device: torch.device) -> Any:
    if extra is None:
        return None
    if isinstance(extra, torch.Tensor):
        return extra.to(device)
    if isinstance(extra, dict):
        return {k: _to_device(v, device) for k, v in extra.items()}
    if isinstance(extra, (list, tuple)):
        cloned = [_to_device(v, device) for v in extra]
        return type(extra)(cloned)
    return extra


# ---------------------------------------------------------------------------
# Mock trunk
# ---------------------------------------------------------------------------


class MockTrunk(Trunk):
    """Deterministic placeholder trunk.

    Hashes incoming text and folds the hash into the running hidden state via
    a simple recurrent update. The state has the configured hidden dim so the
    downstream heads work unchanged when a real trunk slots in.
    """

    def __init__(self, hidden_dim: int, device: str = "cpu") -> None:
        self.hidden_dim = hidden_dim
        self.device = torch.device(device)
        # Random-ish but seeded mixing matrix so the mock is deterministic.
        gen = torch.Generator(device="cpu").manual_seed(0xA31D6A1A)
        self._mix = torch.randn(hidden_dim, hidden_dim, generator=gen) / (hidden_dim**0.5)
        self._mix = self._mix.to(self.device)

    def initial_state(self) -> TrunkState:
        return TrunkState(
            hidden=torch.zeros(self.hidden_dim, device=self.device),
        )

    def step(self, state: TrunkState, text: str) -> TrunkState:
        # Hash text into a fixed-length seed vector.
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=64).digest()
        seed = torch.frombuffer(bytearray(digest), dtype=torch.uint8).float() / 255.0 - 0.5
        # Tile / truncate to hidden_dim.
        if seed.numel() < self.hidden_dim:
            reps = (self.hidden_dim + seed.numel() - 1) // seed.numel()
            seed = seed.repeat(reps)
        seed = seed[: self.hidden_dim].to(self.device)

        # Recurrent update: leaky integrator + nonlinearity.
        new_hidden = torch.tanh(0.9 * state.hidden + 0.1 * (self._mix @ seed))
        return TrunkState(hidden=new_hidden)


# ---------------------------------------------------------------------------
# RWKV-7 trunk
# ---------------------------------------------------------------------------


class Rwkv7Trunk(Trunk):
    """RWKV-7-World trunk.

    Uses Hugging Face transformers' RWKV-7 implementation. We feed text by
    tokenizing it and running the model with `use_cache=True`, returning the
    final hidden state of the last token plus the model's internal state.
    """

    def __init__(self, repo_id: str, device: str = "cpu") -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("loading RWKV-7 trunk from %s", repo_id)
        self.tokenizer = AutoTokenizer.from_pretrained(
            repo_id, trust_remote_code=True
        )
        # bf16 if cuda, else fp32. We're inference-only here.
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            trust_remote_code=True,
            torch_dtype=dtype,
        )
        self.model.eval()
        self.device = torch.device(device)
        self.model.to(self.device)
        self.hidden_dim = int(self.model.config.hidden_size)

    def initial_state(self) -> TrunkState:
        zero_hidden = torch.zeros(self.hidden_dim, device=self.device)
        return TrunkState(hidden=zero_hidden, extra=None)

    # `no_grad` not `inference_mode`: the returned hidden state flows into
    # the RND predictor which trains online during wake. Inference-mode
    # tensors are permanently flagged and can't participate in autograd
    # even after exiting the inference-mode block, raising
    # "Inference tensors cannot be saved for backward".
    @torch.no_grad()
    def step(self, state: TrunkState, text: str) -> TrunkState:
        if not text:
            return state
        tokens = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        input_ids = tokens["input_ids"].to(self.device)
        if input_ids.shape[1] == 0:
            return state

        # FLA's RWKV-7 wraps state through the standard transformers
        # `past_key_values` Cache mechanism, NOT a `state=` kwarg. Passing
        # `state=` collides with each layer's own `state` parameter and
        # raises "multiple values for argument 'state'".
        outputs = self.model(
            input_ids=input_ids,
            past_key_values=state.extra,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        new_extra = getattr(outputs, "past_key_values", None)
        last_hidden = outputs.hidden_states[-1][0, -1].to(torch.float32)
        return TrunkState(hidden=last_hidden.detach(), extra=new_extra)


def load_trunk(use_mock: bool, repo_id: str, hidden_dim: int, device: str) -> Trunk:
    if use_mock:
        logger.warning(
            "loading mock trunk (hidden_dim=%d). Set NAOMI_AMYG_MOCK_TRUNK=0 "
            "to use the real RWKV-7 trunk.",
            hidden_dim,
        )
        return MockTrunk(hidden_dim=hidden_dim, device=device)
    return Rwkv7Trunk(repo_id=repo_id, device=device)
