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
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)


# Trace-event kinds the amygdala perceives. Each kind is rendered as a
# `<kind>` marker prepended to the event text; on the real trunk these
# markers are registered as atomic special tokens (see
# `Rwkv7Trunk.__init__`) so they never fragment across BPE subwords.
# This list MUST cover every `kind` that
# `agent/src/render.rs::render_for_amygdala` emits — drift means the
# trunk's tokenizer would split unknown markers back into BPE pieces
# and lose the structural signal.
_SPECIAL_KINDS = (
    "obs",
    "plan",
    "commit",
    "exec",
    "result",
    "retrieval",
    "tool",
    "reflect",
    "interrupt",
    "override",
)
SPECIAL_TOKENS = tuple(f"<{k}>" for k in _SPECIAL_KINDS)


def render_event(kind: str, text: str) -> str:
    return f"<{kind}>{text}"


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

    def forward_window(self, events: Sequence[Tuple[str, str]]) -> torch.Tensor:
        """Run a window of (kind, text) events from initial state and return
        the final hidden tensor. Used by `/v1/train` for truncated-BPTT-style
        forward over the wake-time stream preceding a labeled readout. The
        default implementation walks `step` so any Trunk subclass works
        without overriding; override when a fused single-pass forward is
        cheaper (e.g. RWKV-7 sequence mode) or when grad must flow through
        the trunk parameters."""
        state = self.initial_state()
        for kind, text in events:
            state = self.step(state, render_event(kind, text))
        return self.hidden(state)

    def parameters(self) -> "Iterable[torch.nn.Parameter]":
        """Trainable parameters of the trunk. Empty for trunks with no
        learnable weights (e.g. `MockTrunk`)."""
        return iter(())

    def set_train_mode(self, train: bool) -> None:
        """Toggle dropout / batchnorm-style train-vs-eval state on the
        underlying model. No-op for trunks without an `nn.Module`."""
        return None

    def forward_window_lm_loss(
        self, events: Sequence[Tuple[str, str]]
    ) -> Optional[torch.Tensor]:
        """Replay-loss next-token CE over a window. Default is `None`
        (no LM loss available); real-trunk subclasses override."""
        return None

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
        # FLA's `L2Wrap.backward` does a scatter with a dtype mismatch
        # between `glogits` (bf16) and `maxx` (fp32) that crashes the
        # backward pass. The l2-warp regularization only fires when the
        # `labels` argument is passed during the LM-loss path; disabling
        # it on the config skips the call entirely. Cost: lose a small
        # confidence-suppressing penalty on the lm_head logits, which we
        # don't need at sleep-time training.
        if hasattr(self.model.config, "use_l2warp"):
            self.model.config.use_l2warp = False
        self.model.eval()
        self.device = torch.device(device)
        self.model.to(self.device)
        self.hidden_dim = int(self.model.config.hidden_size)

        # Extend the tokenizer with atomic trace-event markers so
        # `<obs>`, `<plan>`, etc. tokenize as single IDs instead of
        # fragmenting into BPE subwords. Initialize the new embedding
        # rows from the mean of the existing vocab so the trunk starts
        # with a reasonable prior on the new tokens (random init would
        # produce useless features for the first many sleeps).
        # `add_special_tokens` is idempotent on tokens already present;
        # subsequent restarts after we've trained the trunk are no-ops.
        n_added = self.tokenizer.add_special_tokens(
            {"additional_special_tokens": list(SPECIAL_TOKENS)}
        )
        self._special_token_ids: List[int] = [
            int(self.tokenizer.convert_tokens_to_ids(t)) for t in SPECIAL_TOKENS
        ]
        if n_added > 0:
            old_size = self.model.get_input_embeddings().weight.shape[0]
            self.model.resize_token_embeddings(len(self.tokenizer))
            embed = self.model.get_input_embeddings().weight
            with torch.no_grad():
                # Use the pretrained-vocab mean as the init for new rows.
                # Picking the mean (vs. random) gives the new tokens a
                # neutral starting representation; full-param fine-tune
                # then carves out their distinctive features from labels
                # and replay loss.
                mean_row = embed.data[:old_size].mean(dim=0)
                for tok_id in self._special_token_ids:
                    if tok_id >= old_size:
                        embed.data[tok_id] = mean_row
            logger.info(
                "extended tokenizer: %d new special tokens, embedding "
                "resized %d → %d",
                n_added,
                old_size,
                embed.shape[0],
            )

        # Higher LR on the special-token embedding rows. The rest of the
        # vocab has billions of pretraining steps behind it; the new
        # rows are starting from cold and need to learn fast or trace
        # structure stays invisible to the trunk. 5× is conservative;
        # tunable via env if early sleeps show special tokens lagging.
        special_lr_mult = float(os.environ.get("NAOMI_AMYG_SPECIAL_LR_MULT", "5.0"))
        if special_lr_mult != 1.0 and self._special_token_ids:
            self._install_special_token_grad_hook(special_lr_mult)

    def _install_special_token_grad_hook(self, scale: float) -> None:
        """Scale gradients of the special-token embedding rows by `scale`
        on backward. Implements per-row LR multiplication without
        splitting the embedding into a separate parameter (which would
        complicate the forward pass)."""
        embed = self.model.get_input_embeddings().weight
        token_ids = torch.tensor(self._special_token_ids, dtype=torch.long)

        def hook(grad: torch.Tensor) -> torch.Tensor:
            # `grad` shape: (vocab_size, hidden_dim). Scale just the
            # special-token rows. Index ops on a clone to avoid
            # mutating the original gradient buffer.
            ids = token_ids.to(grad.device)
            scaled = grad.clone()
            scaled[ids] = scaled[ids] * scale
            return scaled

        embed.register_hook(hook)

    def initial_state(self) -> TrunkState:
        zero_hidden = torch.zeros(self.hidden_dim, device=self.device)
        return TrunkState(hidden=zero_hidden, extra=None)

    def parameters(self) -> Iterable[torch.nn.Parameter]:
        return self.model.parameters()

    def set_train_mode(self, train: bool) -> None:
        self.model.train(mode=train)

    def forward_window(self, events: Sequence[Tuple[str, str]]) -> torch.Tensor:
        """Sequence-mode forward over a window of events. Returns the
        final hidden tensor with autograd enabled if the model is in
        training mode (caller controls via `set_train_mode`).

        Calls the backbone (`self.model.model`) directly instead of the
        full `RWKV7ForCausalLM`, bypassing `lm_head`. Two reasons: head
        training only needs the backbone's last hidden state (no logits
        required), and FLA's L2-warp regularization wraps logits in a
        custom autograd function whose backward has a dtype-mismatch bug
        that crashes the joint-training path. Skipping the lm_head also
        saves a sizeable matmul against the 65k-row output projection.
        """
        if not events:
            return torch.zeros(self.hidden_dim, device=self.device, dtype=torch.float32)
        text = "".join(render_event(kind, body) for kind, body in events)
        tokens = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        input_ids = tokens["input_ids"].to(self.device)
        if input_ids.shape[1] == 0:
            return torch.zeros(self.hidden_dim, device=self.device, dtype=torch.float32)
        backbone_outputs = self.model.model(
            input_ids=input_ids,
            use_cache=False,
            output_hidden_states=False,
            return_dict=True,
        )
        # `last_hidden_state` is `(1, seq_len, hidden_dim)`. Take the
        # final token's representation as the cycle's state readout.
        last_hidden = backbone_outputs.last_hidden_state[0, -1].to(torch.float32)
        return last_hidden

    def forward_window_lm_loss(
        self, events: Sequence[Tuple[str, str]]
    ) -> Optional[torch.Tensor]:
        """Sequence-mode forward computing next-token CE loss over the
        window. Returns the loss tensor with autograd enabled when
        in train mode, or `None` when the window is empty / produces no
        tokens (caller skips the backward step). Used for the replay
        loss term — uniform-sampled windows from history that exist to
        keep the trunk's general feature distribution intact while
        labeled samples shift it.
        """
        if not events:
            return None
        text = "".join(render_event(kind, body) for kind, body in events)
        tokens = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        input_ids = tokens["input_ids"].to(self.device)
        # CE loss requires at least 2 tokens (one prediction target).
        if input_ids.shape[1] < 2:
            return None
        outputs = self.model(
            input_ids=input_ids,
            labels=input_ids,
            use_cache=False,
            return_dict=True,
        )
        return outputs.loss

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
        #
        # `logits_to_keep=1`: we never use logits — only `hidden_states`.
        # Without this hint the LM head materializes a `(1, N, vocab)`
        # tensor for every token in the input, which on Qwen-class
        # vocabs (~150k) reaches gigabytes and OOMs the 4090 alongside
        # the planner. Limiting to the last position drops the head's
        # output to `(1, 1, vocab)` — a few MB.
        outputs = self.model(
            input_ids=input_ids,
            past_key_values=state.extra,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
            logits_to_keep=1,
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
