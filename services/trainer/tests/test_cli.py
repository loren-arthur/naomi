"""Smoke-test the CLI's mock train path produces the expected directory shape."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _run(argv: list[str]) -> dict:
    out = subprocess.check_output(
        [sys.executable, "-m", "naomi_trainer.cli", *argv],
        text=True,
    )
    return json.loads(out)


def test_train_mock_amygdala(tmp_path: Path):
    # Empty trace — the mock trainer still emits a checkpoint dir.
    (tmp_path / "events").mkdir()

    result = _run(
        [
            "train",
            "--component",
            "amygdala_heads",
            "--trace-dir",
            str(tmp_path),
            "--naomi-id",
            "11111111-1111-1111-1111-111111111111",
            "--sleep-cycle-id",
            "22222222-2222-2222-2222-222222222222",
            "--mode",
            "mock",
        ]
    )

    out_dir = Path(result["checkpoint_dir"])
    assert out_dir.exists()
    assert (out_dir / "meta.json").exists()
    meta = json.loads((out_dir / "meta.json").read_text())
    assert meta["component"] == "amygdala_heads"
    assert meta["mode"] == "mock"
    assert result["samples"] == 0


def test_train_mock_planner_dpo(tmp_path: Path):
    (tmp_path / "events").mkdir()

    result = _run(
        [
            "train",
            "--component",
            "planner_dpo",
            "--trace-dir",
            str(tmp_path),
            "--naomi-id",
            "11111111-1111-1111-1111-111111111111",
            "--sleep-cycle-id",
            "33333333-3333-3333-3333-333333333333",
            "--mode",
            "mock",
        ]
    )

    out_dir = Path(result["checkpoint_dir"])
    assert (out_dir / "meta.json").exists()
    assert (out_dir / "mock.txt").exists()
