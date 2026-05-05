"""End-to-end smoke test of every endpoint via FastAPI's TestClient.

Forces the mock trunk so the test runs without downloading model weights.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    # Force mock trunk + a throwaway checkpoint dir before importing the app.
    os.environ["NAOMI_AMYG_MOCK_TRUNK"] = "1"
    tmp = tempfile.mkdtemp(prefix="naomi-amyg-test-")
    os.environ["NAOMI_AMYG_CHECKPOINT_DIR"] = tmp
    os.environ["NAOMI_AMYG_HIDDEN_DIM"] = "128"

    # Import lazily so env vars are observed.
    from amygdala_service.app import create_app
    from amygdala_service.config import Settings

    app = create_app(Settings.from_env())
    with TestClient(app) as c:
        yield c


def _hdr() -> dict:
    return {"X-Naomi-Id": str(uuid4())}


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["mock_trunk"] is True


def test_full_session_lifecycle(client):
    headers = _hdr()

    # Open
    r = client.post("/v1/sessions/open", json={}, headers=headers)
    assert r.status_code == 200, r.text
    session_id = r.json()["session_id"]

    # Consume some events
    consume_body = {
        "events": [
            {"kind": "obs", "text": "user opened the terminal"},
            {"kind": "plan", "text": "respond to the user"},
            {"kind": "exec", "text": "tool returned 42"},
        ]
    }
    r = client.post(
        f"/v1/sessions/{session_id}/consume", json=consume_body, headers=headers
    )
    assert r.status_code == 200, r.text
    assert r.json()["consumed"] == 3

    # Input readout
    r = client.post(
        f"/v1/sessions/{session_id}/readout",
        json={"kind": {"kind": "input"}},
        headers=headers,
    )
    assert r.status_code == 200, r.text
    body = r.json()
    for k in ("valence", "arousal", "novelty", "interrupt_strength", "rnd_loss", "state_hash"):
        assert k in body
    assert -1.0 <= body["valence"] <= 1.0
    assert 0.0 <= body["arousal"] <= 1.0
    assert 0.0 <= body["novelty"] <= 1.0
    assert 0.0 <= body["interrupt_strength"] <= 1.0
    assert isinstance(body["state_hash"], str) and len(body["state_hash"]) == 64
    input_hash = body["state_hash"]

    # Candidate readout — must NOT mutate state.
    r = client.post(
        f"/v1/sessions/{session_id}/readout",
        json={"kind": {"kind": "candidate", "idx": 0}},
        headers=headers,
    )
    assert r.status_code == 200, r.text
    cand_hash = r.json()["state_hash"]
    assert cand_hash == input_hash, "candidate readout must not mutate session state"

    # Checkpoint
    r = client.post(
        f"/v1/sessions/{session_id}/checkpoint", headers=headers
    )
    assert r.status_code == 200, r.text
    ckpt = r.json()
    assert ckpt["state_hash"] == input_hash
    assert Path(ckpt["blob_ref"]).is_file()
    blob_b64 = ckpt["blob_b64"]

    # Close
    r = client.post(f"/v1/sessions/{session_id}/close", headers=headers)
    assert r.status_code == 200
    assert r.json()["closed"] is True

    # Closing again should report False
    r = client.post(f"/v1/sessions/{session_id}/close", headers=headers)
    assert r.status_code == 200
    assert r.json()["closed"] is False

    # Restore from blob
    new_session = str(uuid4())
    r = client.post(
        f"/v1/sessions/{new_session}/restore",
        json={"blob_b64": blob_b64},
        headers=headers,
    )
    assert r.status_code == 200, r.text

    # Readout on the restored session matches the prior hash.
    r = client.post(
        f"/v1/sessions/{new_session}/readout",
        json={"kind": {"kind": "input"}},
        headers=headers,
    )
    assert r.status_code == 200, r.text
    assert r.json()["state_hash"] == input_hash


def test_consume_changes_state_hash(client):
    headers = _hdr()
    r = client.post("/v1/sessions/open", json={}, headers=headers)
    session_id = r.json()["session_id"]

    r = client.post(
        f"/v1/sessions/{session_id}/readout",
        json={"kind": {"kind": "input"}},
        headers=headers,
    )
    h0 = r.json()["state_hash"]

    client.post(
        f"/v1/sessions/{session_id}/consume",
        json={"events": [{"kind": "obs", "text": "something new"}]},
        headers=headers,
    )

    r = client.post(
        f"/v1/sessions/{session_id}/readout",
        json={"kind": {"kind": "input"}},
        headers=headers,
    )
    h1 = r.json()["state_hash"]
    assert h0 != h1


def test_missing_naomi_id_header_400(client):
    r = client.post("/v1/sessions/open", json={})
    assert r.status_code == 400


def test_unknown_session_404(client):
    r = client.post(
        f"/v1/sessions/{uuid4()}/consume",
        json={"events": []},
        headers=_hdr(),
    )
    assert r.status_code == 404
