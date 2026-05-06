"""Dataset builder tests against the captured trace."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from naomi_trainer.dataset import build_amygdala_dataset, build_dpo_dataset


CAPTURED = Path("/home/loren/repo/naomi/naomi-data")


@pytest.mark.skipif(
    not (CAPTURED / "events").exists(),
    reason="captured trace missing",
)
def test_build_amygdala_dataset_runs_against_capture():
    # The capture has no OutcomeLabel events yet (nothing has slept on
    # it), so the dataset is empty — we only check the function runs.
    samples = build_amygdala_dataset(CAPTURED)
    assert isinstance(samples, list)


@pytest.mark.skipif(
    not (CAPTURED / "events").exists(),
    reason="captured trace missing",
)
def test_build_dpo_dataset_runs_against_capture():
    samples = build_dpo_dataset(CAPTURED)
    assert isinstance(samples, list)


def test_dataset_picks_up_synthetic_label(tmp_path: Path):
    """End-to-end on a tiny hand-rolled trace.

    Confirms `OutcomeLabel(valence)` on an `AmygdalaReadout` produces a
    sample with the right wake_signal and label_value.
    """
    events_dir = tmp_path / "events"
    events_dir.mkdir(parents=True)

    readout = {
        "event_id": "00000000-0000-0000-0000-000000000001",
        "schema_version": 1,
        "timestamp_mono_ns": 1,
        "timestamp_wall": "2026-05-05T20:00:00Z",
        "cycle_id": "00000000-0000-0000-0000-0000000000aa",
        "type": "AmygdalaReadout",
        "data": {
            "kind": "input",
            "valence": 0.1,
            "arousal": 0.2,
            "novelty": 0.3,
            "interrupt_strength": 0.4,
            "rnd_loss": 0.5,
            "state_hash": "deadbeef",
        },
    }
    label = {
        "event_id": "00000000-0000-0000-0000-000000000002",
        "schema_version": 1,
        "timestamp_mono_ns": 2,
        "timestamp_wall": "2026-05-05T20:00:01Z",
        "cycle_id": "00000000-0000-0000-0000-0000000000bb",
        "type": "OutcomeLabel",
        "data": {
            "subject_event_id": "00000000-0000-0000-0000-000000000001",
            "label_kind": "valence",
            "value": 0.7,
            "rationale": "synthetic",
        },
    }

    with (events_dir / "2026-05-05.jsonl").open("w") as f:
        f.write(json.dumps(readout) + "\n")
        f.write(json.dumps(label) + "\n")

    samples = build_amygdala_dataset(tmp_path)
    assert len(samples) == 1
    s = samples[0]
    assert s.state_hash == "deadbeef"
    assert s.readout_kind == "input"
    assert s.label_kind == "valence"
    assert s.label_value == pytest.approx(0.7)
    assert s.wake_signal["valence"] == pytest.approx(0.1)
