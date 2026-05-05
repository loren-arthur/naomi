"""Regression tests for tensor-mode interactions between trunk and RND.

The real RWKV-7 trunk runs `step()` under `@torch.no_grad()` (was
`@torch.inference_mode()` until that was found to poison downstream
autograd). The hidden state it returns flows into the RND predictor
which *does* need to backprop.

These tests pin down that contract directly, without requiring a model
download. They would have caught the inference-mode bug.
"""

from __future__ import annotations

import pytest
import torch

from amygdala_service.heads import RndNovelty


def test_rnd_backprop_through_no_grad_tensor() -> None:
    rnd = RndNovelty(hidden_dim=64, proj_dim=32)
    with torch.no_grad():
        h = torch.randn(64)
    out = rnd(h)
    # Predictor must be trainable through this hidden state.
    out.loss.backward()
    has_grads = any(p.grad is not None for p in rnd.predictor.parameters())
    assert has_grads, "predictor parameters got no gradients"


def test_rnd_backprop_through_inference_mode_tensor_with_clone() -> None:
    """The consume handler clones+detaches before passing to RND.

    This test pins down that defense-in-depth: even if the trunk
    accidentally returns an inference-mode tensor, the clone strips the
    flag and training proceeds.
    """
    rnd = RndNovelty(hidden_dim=64, proj_dim=32)
    with torch.inference_mode():
        h_inference = torch.randn(64)
    h = h_inference.detach().clone()  # mirrors app.py consume
    out = rnd(h)
    out.loss.backward()
    has_grads = any(p.grad is not None for p in rnd.predictor.parameters())
    assert has_grads, "predictor parameters got no gradients"


def test_rnd_raises_on_raw_inference_tensor() -> None:
    """Sanity: without the clone defense, an inference tensor DOES break.

    Locks the failure mode so we notice if PyTorch ever changes the
    behavior of inference-mode tensors and our defensive clone becomes
    unnecessary (in which case this test starts passing-when-not-marked,
    and the clone in app.py can be reconsidered).
    """
    rnd = RndNovelty(hidden_dim=64, proj_dim=32)
    with torch.inference_mode():
        h = torch.randn(64)
    # Modern PyTorch raises during forward (not deferred to backward) when
    # an inference tensor flows into a module with autograd-required params.
    with pytest.raises(RuntimeError, match="Inference tensors"):
        out = rnd(h)
        out.loss.backward()
