"""Dataset builder tests against the captured trace."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from naomi_trainer.dataset import (
    build_amygdala_dataset,
    build_dpo_dataset,
    build_replay_samples,
)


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
    assert s.anchor_event_id == "00000000-0000-0000-0000-000000000001"
    assert s.readout_kind == "input"
    assert s.label_kind == "valence"
    assert s.label_value == pytest.approx(0.7)
    assert s.wake_signal["valence"] == pytest.approx(0.1)
    # Window has no preceding consumed events in this synthetic trace
    # (the only earlier event is the readout itself, which doesn't render).
    assert s.window == []


def test_amygdala_dataset_dedupes_relabel_keeps_most_recent(tmp_path: Path):
    """Re-reflection produces multiple OutcomeLabel events for the same
    (subject_event_id, label_kind). The trainer dedupes and keeps the
    most recent (current-Naomi's judgment of her past)."""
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
    older_label = {
        "event_id": "00000000-0000-0000-0000-000000000002",
        "schema_version": 1,
        "timestamp_mono_ns": 2,
        "timestamp_wall": "2026-05-05T20:00:01Z",
        "cycle_id": "00000000-0000-0000-0000-0000000000bb",
        "type": "OutcomeLabel",
        "data": {
            "subject_event_id": "00000000-0000-0000-0000-000000000001",
            "label_kind": "valence",
            "value": 0.2,
            "rationale": "first sleep",
        },
    }
    newer_label = {
        "event_id": "00000000-0000-0000-0000-000000000003",
        "schema_version": 1,
        "timestamp_mono_ns": 3,
        "timestamp_wall": "2026-05-06T20:00:00Z",
        "cycle_id": "00000000-0000-0000-0000-0000000000cc",
        "type": "OutcomeLabel",
        "data": {
            "subject_event_id": "00000000-0000-0000-0000-000000000001",
            "label_kind": "valence",
            "value": 0.9,
            "rationale": "re-reflection later",
        },
    }

    # Older label in earlier file; newer in later (filename sort = chronological).
    (events_dir / "2026-05-05.jsonl").write_text(
        json.dumps(readout) + "\n" + json.dumps(older_label) + "\n"
    )
    (events_dir / "2026-05-06.jsonl").write_text(
        json.dumps(newer_label) + "\n"
    )

    samples = build_amygdala_dataset(tmp_path)
    assert len(samples) == 1
    assert samples[0].label_value == pytest.approx(0.9)
    assert samples[0].rationale == "re-reflection later"


def test_amygdala_dataset_window_collects_preceding_consumed_events(tmp_path: Path):
    """Window for a labeled readout includes the rendered events that
    preceded it in trace order, in chronological order, capped by char
    budget."""
    events_dir = tmp_path / "events"
    events_dir.mkdir(parents=True)

    obs1 = {
        "event_id": "00000000-0000-0000-0000-000000000001",
        "schema_version": 1,
        "timestamp_mono_ns": 1,
        "timestamp_wall": "2026-05-05T20:00:00Z",
        "cycle_id": "00000000-0000-0000-0000-0000000000aa",
        "type": "Observation",
        "data": {"channel": "chat", "raw": {"text": "hello"}},
    }
    obs2 = {
        "event_id": "00000000-0000-0000-0000-000000000002",
        "schema_version": 1,
        "timestamp_mono_ns": 2,
        "timestamp_wall": "2026-05-05T20:00:01Z",
        "cycle_id": "00000000-0000-0000-0000-0000000000aa",
        "type": "Observation",
        "data": {"channel": "chat", "raw": {"text": "world"}},
    }
    readout = {
        "event_id": "00000000-0000-0000-0000-000000000003",
        "schema_version": 1,
        "timestamp_mono_ns": 3,
        "timestamp_wall": "2026-05-05T20:00:02Z",
        "cycle_id": "00000000-0000-0000-0000-0000000000aa",
        "type": "AmygdalaReadout",
        "data": {
            "kind": "input",
            "valence": 0.0,
            "arousal": 0.0,
            "novelty": 0.0,
            "interrupt_strength": 0.0,
            "rnd_loss": 0.0,
            "state_hash": "abc",
        },
    }
    label = {
        "event_id": "00000000-0000-0000-0000-000000000004",
        "schema_version": 1,
        "timestamp_mono_ns": 4,
        "timestamp_wall": "2026-05-05T20:00:03Z",
        "cycle_id": "00000000-0000-0000-0000-0000000000bb",
        "type": "OutcomeLabel",
        "data": {
            "subject_event_id": "00000000-0000-0000-0000-000000000003",
            "label_kind": "valence",
            "value": 0.5,
            "rationale": "",
        },
    }
    (events_dir / "2026-05-05.jsonl").write_text(
        "\n".join(json.dumps(e) for e in [obs1, obs2, readout, label]) + "\n"
    )

    samples = build_amygdala_dataset(tmp_path)
    assert len(samples) == 1
    s = samples[0]
    assert len(s.window) == 2
    assert s.window[0]["kind"] == "obs"
    assert "hello" in s.window[0]["text"]
    assert s.window[1]["kind"] == "obs"
    assert "world" in s.window[1]["text"]


def test_replay_samples_are_drawn_from_consumed_history(tmp_path: Path):
    """Replay sampler picks anchors uniformly across consumed events
    and builds the same kind of windows labeled samples use."""
    events_dir = tmp_path / "events"
    events_dir.mkdir(parents=True)

    def obs(i: int, text: str) -> dict:
        return {
            "event_id": f"00000000-0000-0000-0000-{i:012d}",
            "schema_version": 1,
            "timestamp_mono_ns": i,
            "timestamp_wall": "2026-05-05T20:00:00Z",
            "cycle_id": "00000000-0000-0000-0000-0000000000aa",
            "type": "Observation",
            "data": {"channel": "chat", "raw": {"text": text}},
        }

    events = [obs(i, f"event {i}") for i in range(1, 11)]
    (events_dir / "2026-05-05.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n"
    )

    rs = build_replay_samples(tmp_path, n_samples=5, rng_seed=42)
    assert len(rs) == 5
    for sample in rs:
        assert sample.window  # non-empty
        for ev in sample.window:
            assert ev["kind"] == "obs"
            # The anchor event contains "event N"; the window includes
            # it so at least one entry should match the pattern.


def test_replay_samples_empty_on_empty_trace(tmp_path: Path):
    events_dir = tmp_path / "events"
    events_dir.mkdir(parents=True)
    (events_dir / "2026-05-05.jsonl").write_text("")
    assert build_replay_samples(tmp_path, n_samples=5) == []


def test_amygdala_dataset_window_respects_char_budget(tmp_path: Path):
    """Tight char budget drops oldest events from the window."""
    events_dir = tmp_path / "events"
    events_dir.mkdir(parents=True)

    def obs(i: int, text: str) -> dict:
        return {
            "event_id": f"00000000-0000-0000-0000-{i:012d}",
            "schema_version": 1,
            "timestamp_mono_ns": i,
            "timestamp_wall": "2026-05-05T20:00:00Z",
            "cycle_id": "00000000-0000-0000-0000-0000000000aa",
            "type": "Observation",
            "data": {"channel": "chat", "raw": {"text": text}},
        }

    events = [obs(i, "x" * 100) for i in range(1, 6)]
    readout = {
        "event_id": "00000000-0000-0000-0000-000000000099",
        "schema_version": 1,
        "timestamp_mono_ns": 99,
        "timestamp_wall": "2026-05-05T20:00:10Z",
        "cycle_id": "00000000-0000-0000-0000-0000000000aa",
        "type": "AmygdalaReadout",
        "data": {
            "kind": "input",
            "valence": 0.0,
            "arousal": 0.0,
            "novelty": 0.0,
            "interrupt_strength": 0.0,
            "rnd_loss": 0.0,
            "state_hash": "abc",
        },
    }
    label = {
        "event_id": "00000000-0000-0000-0000-000000000100",
        "schema_version": 1,
        "timestamp_mono_ns": 100,
        "timestamp_wall": "2026-05-05T20:00:11Z",
        "cycle_id": "00000000-0000-0000-0000-0000000000bb",
        "type": "OutcomeLabel",
        "data": {
            "subject_event_id": "00000000-0000-0000-0000-000000000099",
            "label_kind": "valence",
            "value": 0.5,
            "rationale": "",
        },
    }
    (events_dir / "2026-05-05.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events + [readout, label]) + "\n"
    )

    # Each rendered observation is ~120 chars (100 of x + framing).
    # Budget for ~2 events.
    samples = build_amygdala_dataset(tmp_path, window_chars=260)
    assert len(samples) == 1
    # Newest events kept; oldest dropped.
    assert 1 <= len(samples[0].window) <= 3
    last_text = samples[0].window[-1]["text"]
    # Most recent observation was index 5 — its rendered text contains 100 x's.
    assert "x" * 100 in last_text
