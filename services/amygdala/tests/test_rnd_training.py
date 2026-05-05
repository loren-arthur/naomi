"""RND online-training tests.

Verifies:

* With training enabled (default), repeated identical consumes drive the
  reported novelty down — the predictor is learning the pattern.
* With `NAOMI_AMYG_RND_TRAIN=0`, novelty stays roughly flat across
  repeated identical consumes — disable flag works.
* Checkpoint round-trip preserves the trained predictor: a restored
  session sees the same low novelty on the trained input.

All tests use the mock trunk so no model load is required.
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient


def _fresh_app(rnd_train: str = "1") -> TestClient:
    """Build a TestClient with mock trunk + chosen RND_TRAIN setting.

    Re-imports `amygdala_service.app` so each test gets its own app
    instance (per-naomi RND state lives on the app, and we want a clean
    slate per test).
    """
    os.environ["NAOMI_AMYG_MOCK_TRUNK"] = "1"
    os.environ["NAOMI_AMYG_HIDDEN_DIM"] = "128"
    os.environ["NAOMI_AMYG_RND_TRAIN"] = rnd_train
    # Higher LR for the test so adaptation is visible within ~50 steps.
    os.environ["NAOMI_AMYG_RND_LR"] = "1e-2"
    tmp = tempfile.mkdtemp(prefix="naomi-amyg-rnd-test-")
    os.environ["NAOMI_AMYG_CHECKPOINT_DIR"] = tmp

    # Force re-import so settings are re-read.
    for mod in list(sys.modules):
        if mod.startswith("amygdala_service"):
            del sys.modules[mod]
    from amygdala_service.app import create_app
    from amygdala_service.config import Settings

    app = create_app(Settings.from_env())
    return TestClient(app)


def _hdr(naomi_id=None) -> dict:
    return {"X-Naomi-Id": str(naomi_id or uuid4())}


def _open(client: TestClient, headers: dict) -> str:
    r = client.post("/v1/sessions/open", json={}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def _consume_text(client: TestClient, sid: str, headers: dict, text: str) -> None:
    r = client.post(
        f"/v1/sessions/{sid}/consume",
        json={"events": [{"kind": "obs", "text": text}]},
        headers=headers,
    )
    assert r.status_code == 200, r.text


def _readout_novelty(client: TestClient, sid: str, headers: dict) -> tuple[float, float]:
    r = client.post(
        f"/v1/sessions/{sid}/readout",
        json={"kind": {"kind": "input"}},
        headers=headers,
    )
    assert r.status_code == 200, r.text
    body = r.json()
    return body["rnd_loss"], body["novelty"]


def test_rnd_loss_decreases_with_training():
    """Predictor narrows the gap on repeated identical input."""
    with _fresh_app(rnd_train="1") as client:
        headers = _hdr()
        sid = _open(client, headers)

        text = "the user said hello world"

        # Prime: do one consume so per-naomi RND exists, then snapshot
        # the surprise on this input.
        _consume_text(client, sid, headers, text)
        loss_start, _ = _readout_novelty(client, sid, headers)

        # Repeat-consume the same text 50 times.
        for _ in range(50):
            _consume_text(client, sid, headers, text)

        loss_end, _ = _readout_novelty(client, sid, headers)

        # The MockTrunk hidden state isn't strictly stationary under
        # repeated identical input (leaky integrator), so the predictor
        # is chasing a moving target — but it should still meaningfully
        # close the gap. Require at least a 5x reduction.
        assert loss_end < loss_start / 5.0, (
            f"expected loss_end ({loss_end}) << loss_start ({loss_start}); "
            "predictor not adapting"
        )


def test_rnd_loss_does_not_decrease_when_training_disabled():
    """With training off, surprise stays elevated across iterations."""
    with _fresh_app(rnd_train="0") as client:
        headers = _hdr()
        sid = _open(client, headers)

        text = "the user said hello world"

        _consume_text(client, sid, headers, text)
        loss_start, _ = _readout_novelty(client, sid, headers)

        for _ in range(50):
            _consume_text(client, sid, headers, text)

        loss_end, _ = _readout_novelty(client, sid, headers)

        # Without training we don't expect monotone decrease either; the
        # contract is just "no learning is happening". Loss may drift a
        # little because the trunk's hidden state itself drifts; but it
        # should NOT collapse the way the trained version does.
        assert loss_end >= loss_start * 0.5, (
            f"loss_end ({loss_end}) collapsed despite training disabled "
            f"(start {loss_start})"
        )


def test_rnd_state_persists_through_checkpoint_restore():
    """After train -> checkpoint -> restore, predictor is still trained."""
    with _fresh_app(rnd_train="1") as client:
        headers = _hdr()
        sid = _open(client, headers)
        text = "predictable repeated observation"

        # Train.
        for _ in range(50):
            _consume_text(client, sid, headers, text)
        loss_trained, _ = _readout_novelty(client, sid, headers)

        # Checkpoint.
        r = client.post(f"/v1/sessions/{sid}/checkpoint", headers=headers)
        assert r.status_code == 200, r.text
        blob_b64 = r.json()["blob_b64"]

        # Close.
        r = client.post(f"/v1/sessions/{sid}/close", headers=headers)
        assert r.status_code == 200

        # Restore into a fresh session id (same naomi_id so the per-naomi
        # RND state is what gets refreshed from the blob).
        new_sid = str(uuid4())
        r = client.post(
            f"/v1/sessions/{new_sid}/restore",
            json={"blob_b64": blob_b64},
            headers=headers,
        )
        assert r.status_code == 200, r.text

        loss_restored, _ = _readout_novelty(client, new_sid, headers)

        # Restored predictor should report similar surprise to the
        # trained one (within a small factor — the trunk hidden state is
        # bit-identical via checkpoint, so loss should be very close).
        assert abs(loss_restored - loss_trained) < max(1e-3, loss_trained * 0.1), (
            f"restored loss {loss_restored} differs from trained {loss_trained}; "
            "checkpoint did not preserve predictor state"
        )


def test_rnd_is_per_naomi_not_global():
    """Two naomis training on the same input should have independent
    predictors — naomi B does not benefit from naomi A's training."""
    with _fresh_app(rnd_train="1") as client:
        headers_a = _hdr()
        headers_b = _hdr()
        sid_a = _open(client, headers_a)
        sid_b = _open(client, headers_b)

        text = "shared content across naomis"

        # Train naomi A heavily.
        for _ in range(50):
            _consume_text(client, sid_a, headers_a, text)

        # Naomi B sees the same text for the first time; one consume so
        # its RND exists.
        _consume_text(client, sid_b, headers_b, text)

        loss_a, _ = _readout_novelty(client, sid_a, headers_a)
        loss_b, _ = _readout_novelty(client, sid_b, headers_b)

        # Naomi B has only seen the input once (and hasn't even taken the
        # gradient step on the readout-time forward), so its predictor
        # should still be way more surprised than naomi A's.
        assert loss_b > loss_a * 2.0, (
            f"naomi B loss {loss_b} should be much larger than naomi A loss "
            f"{loss_a}; per-naomi isolation broken"
        )
