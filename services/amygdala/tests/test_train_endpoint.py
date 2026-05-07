"""Verify the /v1/train endpoint:

- Accepts (anchor_event_id, window, label) triples.
- Forwards the window through the trunk from initial state.
- Trains the matching head and mutates weights in place (next readout reflects).
- Skips `novelty` labels (those train RND online during wake).
"""

from __future__ import annotations

import os
import tempfile
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    os.environ["NAOMI_AMYG_MOCK_TRUNK"] = "1"
    tmp = tempfile.mkdtemp(prefix="naomi-amyg-train-test-")
    os.environ["NAOMI_AMYG_CHECKPOINT_DIR"] = tmp
    os.environ["NAOMI_AMYG_HIDDEN_DIM"] = "128"
    # Higher LR than default so a single test step moves a measurable amount.
    os.environ["NAOMI_AMYG_HEADS_LR"] = "5e-2"

    from amygdala_service.app import create_app
    from amygdala_service.config import Settings

    app = create_app(Settings.from_env())
    with TestClient(app) as c:
        yield c


def _open_session(client: TestClient, naomi_id: str) -> str:
    headers = {"X-Naomi-Id": naomi_id}
    r = client.post("/v1/sessions/open", json={}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def _readout(client: TestClient, naomi_id: str, sid: str) -> dict:
    headers = {"X-Naomi-Id": naomi_id}
    r = client.post(
        f"/v1/sessions/{sid}/readout",
        json={"kind": {"kind": "input"}},
        headers=headers,
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_train_moves_valence_toward_label(client):
    naomi_id = str(uuid4())
    sid = _open_session(client, naomi_id)

    # Drive the trunk on the same window we'll later replay through
    # /v1/train. After consume + readout we have a baseline valence to
    # compare against.
    headers = {"X-Naomi-Id": naomi_id}
    window = [{"kind": "obs", "text": "smoke test input"}]
    r = client.post(
        f"/v1/sessions/{sid}/consume", json={"events": window}, headers=headers,
    )
    assert r.status_code == 200
    valence_before = _readout(client, naomi_id, sid)["valence"]

    body = {
        "samples": [
            {
                "anchor_event_id": "anchor-1",
                "window": window,
                "readout_kind": "input",
                "candidate_idx": None,
                "wake_signal": {
                    "valence": valence_before,
                    "arousal": 0.5,
                    "novelty": 0.5,
                    "interrupt_strength": 0.0,
                },
                "label_kind": "valence",
                "label_value": 1.0,
                "rationale": "test",
            }
        ],
        "epochs": 5,
    }
    r = client.post("/v1/train", json=body, headers=headers)
    assert r.status_code == 200, r.text
    resp = r.json()
    assert resp["samples_received"] == 1
    assert resp["samples_trained"] == 5  # 1 sample × 5 epochs
    assert resp["checkpoint_ref"]

    after = _readout(client, naomi_id, sid)
    assert after["valence"] > valence_before, (
        f"expected valence to increase from {valence_before} toward 1.0, "
        f"got {after['valence']}"
    )


def test_train_skips_novelty_label(client):
    """`novelty` labels would train RND, but RND trains online during wake.
    The endpoint silently skips them rather than fighting the online updates."""
    naomi_id = str(uuid4())
    headers = {"X-Naomi-Id": naomi_id}

    body = {
        "samples": [
            {
                "anchor_event_id": "anchor-1",
                "window": [{"kind": "obs", "text": "anything"}],
                "readout_kind": "input",
                "candidate_idx": None,
                "wake_signal": {
                    "valence": 0.0,
                    "arousal": 0.0,
                    "novelty": 0.0,
                    "interrupt_strength": 0.0,
                },
                "label_kind": "novelty",
                "label_value": 0.9,
            }
        ]
    }
    r = client.post("/v1/train", json=body, headers=headers)
    assert r.status_code == 200, r.text
    resp = r.json()
    assert resp["samples_received"] == 1
    assert resp["samples_trained"] == 0


def test_train_empty_payload(client):
    headers = {"X-Naomi-Id": str(uuid4())}
    r = client.post("/v1/train", json={"samples": []}, headers=headers)
    assert r.status_code == 200, r.text
    resp = r.json()
    assert resp["samples_received"] == 0
    assert resp["samples_trained"] == 0
    assert resp["replay_samples_received"] == 0
    assert resp["replay_samples_trained"] == 0
    assert resp["epochs"] == 0


def test_train_accepts_replay_samples(client):
    """Replay samples are received but trained=0 against the mock trunk
    (mock has no LM-loss path). Confirms the schema and serial dispatch
    don't break when both labeled and replay samples are present."""
    naomi_id = str(uuid4())
    headers = {"X-Naomi-Id": naomi_id}
    body = {
        "samples": [
            {
                "anchor_event_id": "anchor-1",
                "window": [{"kind": "obs", "text": "hello"}],
                "readout_kind": "input",
                "candidate_idx": None,
                "wake_signal": {
                    "valence": 0.0, "arousal": 0.0, "novelty": 0.0,
                    "interrupt_strength": 0.0,
                },
                "label_kind": "valence",
                "label_value": 0.5,
            }
        ],
        "replay_samples": [
            {"window": [{"kind": "obs", "text": "history sample"}]},
            {"window": [{"kind": "obs", "text": "another"}]},
        ],
        "epochs": 1,
    }
    r = client.post("/v1/train", json=body, headers=headers)
    assert r.status_code == 200, r.text
    resp = r.json()
    assert resp["samples_received"] == 1
    assert resp["samples_trained"] == 1
    assert resp["replay_samples_received"] == 2
    # Mock trunk returns None from forward_window_lm_loss, so no replay
    # steps fire — that's the expected behavior on mock and confirms
    # the service skips them cleanly.
    assert resp["replay_samples_trained"] == 0
