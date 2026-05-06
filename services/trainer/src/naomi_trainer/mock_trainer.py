"""Mock trainer.

Produces a checkpoint directory shaped like the real one — same files,
trivial contents — so the orchestrator can exercise its end of the
pipeline (subprocess invocation, JSON output parsing, TrainingRun
checkpoint_ref stamping) without a GPU or model downloads.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from naomi_trainer.checkpoint import (
    CheckpointMeta,
    checkpoint_dir,
    emit_orchestrator_result,
    write_meta,
)


def train_dpo_mock(
    trace_dir: Path,
    naomi_id: str,
    sleep_cycle_id: str,
    samples: list[Any],
    base_model: str = "Qwen/Qwen3-14B",
) -> dict[str, Any]:
    out = checkpoint_dir(trace_dir, "planner_dpo", naomi_id, sleep_cycle_id)
    meta = CheckpointMeta(
        component="planner_dpo",
        naomi_id=naomi_id,
        sleep_cycle_id=sleep_cycle_id,
        base_model=base_model,
        samples=len(samples),
        mode="mock",
        notes="No real adapter weights produced. Use --mode unsloth for a real run.",
    )
    write_meta(out, meta)
    (out / "mock.txt").write_text("placeholder for adapter_model.safetensors\n")
    return emit_orchestrator_result(out, len(samples))


def train_amygdala_mock(
    trace_dir: Path,
    naomi_id: str,
    sleep_cycle_id: str,
    samples: list[Any],
    base_model: str = "RWKV/RWKV7-Goose-World2.9-0.4B-HF",
) -> dict[str, Any]:
    out = checkpoint_dir(trace_dir, "amygdala_heads", naomi_id, sleep_cycle_id)
    meta = CheckpointMeta(
        component="amygdala_heads",
        naomi_id=naomi_id,
        sleep_cycle_id=sleep_cycle_id,
        base_model=base_model,
        samples=len(samples),
        mode="mock",
    )
    write_meta(out, meta)
    (out / "mock.txt").write_text("placeholder for amygdala-heads adapter\n")

    # Capture per-head label counts to make the mock output useful for
    # downstream consumers that want a quick "did reflection actually
    # produce balanced supervision?" check.
    counts: dict[str, int] = {}
    for s in samples:
        kind = getattr(s, "label_kind", None) or s.get("label_kind") if isinstance(s, dict) else None
        if kind:
            counts[kind] = counts.get(kind, 0) + 1
    (out / "head_counts.json").write_text(json.dumps(counts, indent=2))

    return emit_orchestrator_result(out, len(samples))
