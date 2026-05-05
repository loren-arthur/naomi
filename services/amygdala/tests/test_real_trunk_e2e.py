"""End-to-end smoke against the *real* RWKV-7 trunk.

The mock-trunk tests cover wire format, session lifecycle, and RND
training math. They DON'T exercise the real model's interaction with
the surrounding code — quirks like:

* FLA's RWKV-7 expects state via `past_key_values=`, not `state=`
* `@torch.inference_mode()` poisons tensors for downstream autograd
* dtype/device mismatches between trunk output and head buffers

Both bugs above shipped to a user before they had real-trunk coverage.
This test loads the actual model (one-time ~2GB download) and runs the
same smoke flow against it.

Skipped by default. To run:

    NAOMI_AMYG_E2E=1 pytest tests/test_real_trunk_e2e.py -v

The test loads on CPU by default (`NAOMI_AMYG_DEVICE=cpu`) so it works
on machines without CUDA. Override via env if you want GPU.
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient


pytestmark = pytest.mark.skipif(
    os.environ.get("NAOMI_AMYG_E2E") != "1",
    reason="real-trunk e2e disabled; set NAOMI_AMYG_E2E=1 to enable (downloads model)",
)


@pytest.fixture(scope="module")
def real_client() -> TestClient:
    """Boot the service with the real RWKV-7 trunk.

    Model load is slow (~30s on CPU after first download), so we share
    one client across all tests in this file via module scope.
    """
    os.environ["NAOMI_AMYG_MOCK_TRUNK"] = "0"
    os.environ.setdefault("NAOMI_AMYG_DEVICE", "cpu")
    os.environ.setdefault("NAOMI_AMYG_RND_LR", "1e-3")
    tmp = tempfile.mkdtemp(prefix="naomi-amyg-e2e-")
    os.environ["NAOMI_AMYG_CHECKPOINT_DIR"] = tmp

    # Force fresh import so settings take effect.
    for mod in list(sys.modules):
        if mod.startswith("amygdala_service"):
            del sys.modules[mod]
    app_module = importlib.import_module("amygdala_service.app")
    return TestClient(app_module.create_app())


def _open_session(client: TestClient, naomi: str) -> str:
    r = client.post("/v1/sessions/open", headers={"X-Naomi-Id": naomi}, json={})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def _consume(client: TestClient, naomi: str, sid: str, text: str, kind: str = "obs"):
    r = client.post(
        f"/v1/sessions/{sid}/consume",
        headers={"X-Naomi-Id": naomi},
        json={"events": [{"kind": kind, "text": text}]},
    )
    assert r.status_code == 200, r.text
    return r.json()


def _readout(client: TestClient, naomi: str, sid: str, kind: str = "input", idx: int = 0):
    body = {"kind": {"kind": kind}}
    if kind == "candidate":
        body["kind"]["idx"] = idx
    r = client.post(
        f"/v1/sessions/{sid}/readout",
        headers={"X-Naomi-Id": naomi},
        json=body,
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_real_trunk_full_lifecycle(real_client: TestClient) -> None:
    """Open → consume → readout (input + candidate) → checkpoint → close.

    Pinpointing this end-to-end against the real model catches FLA /
    transformers integration breaks.
    """
    naomi = str(uuid4())
    sid = _open_session(real_client, naomi)

    consume_resp = _consume(real_client, naomi, sid, "hello world, this is naomi waking up")
    assert consume_resp["consumed"] == 1

    input_ro = _readout(real_client, naomi, sid, "input")
    candidate_ro = _readout(real_client, naomi, sid, "candidate", 0)

    # Shape contract.
    for ro in (input_ro, candidate_ro):
        assert -1.0 <= ro["valence"] <= 1.0
        assert 0.0 <= ro["arousal"] <= 1.0
        assert 0.0 <= ro["novelty"] <= 1.0
        assert 0.0 <= ro["interrupt_strength"] <= 1.0
        assert ro["state_hash"]
        assert isinstance(ro["rnd_loss"], float)

    # Candidate readout must NOT mutate state — same hash as input.
    assert candidate_ro["state_hash"] == input_ro["state_hash"], (
        "candidate readout mutated session state"
    )

    # Checkpoint round-trips: restore should give us back a usable session
    # whose readout matches the checkpointed hash.
    cp = real_client.post(
        f"/v1/sessions/{sid}/checkpoint",
        headers={"X-Naomi-Id": naomi},
    )
    assert cp.status_code == 200, cp.text
    checkpoint = cp.json()
    assert checkpoint["state_hash"] == input_ro["state_hash"]

    new_sid = str(uuid4())
    rs = real_client.post(
        f"/v1/sessions/{new_sid}/restore",
        headers={"X-Naomi-Id": naomi},
        json={"blob_b64": checkpoint["blob_b64"]},
    )
    assert rs.status_code == 200, rs.text

    restored_ro = _readout(real_client, naomi, rs.json()["session_id"], "input")
    assert restored_ro["state_hash"] == input_ro["state_hash"]

    close = real_client.post(
        f"/v1/sessions/{sid}/close",
        headers={"X-Naomi-Id": naomi},
    )
    assert close.status_code == 200


def test_real_trunk_rnd_actually_trains(real_client: TestClient) -> None:
    """Repeated identical consumes should drive RND novelty down.

    Catches: trunk produces tensors that RND's predictor can backprop
    through. (This is the test that would have caught the inference-mode
    poisoning bug end-to-end.)
    """
    naomi = str(uuid4())
    sid = _open_session(real_client, naomi)

    text = "the quick brown fox jumps over the lazy dog"
    novelties = []
    for _ in range(20):
        _consume(real_client, naomi, sid, text)
        ro = _readout(real_client, naomi, sid, "input")
        novelties.append(ro["novelty"])

    # Late novelty should be lower than early novelty by a non-trivial
    # margin. Use mean-of-bands rather than first/last to dodge noise.
    early = sum(novelties[:5]) / 5
    late = sum(novelties[-5:]) / 5
    assert late < early - 0.05, (
        f"RND failed to adapt: early={early:.3f} late={late:.3f} (need late < early - 0.05)"
    )
