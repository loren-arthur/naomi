"""Adapter checkpoint conventions.

Every training run emits a directory the orchestrator can stamp into
the trace's `TrainingRun.checkpoint_after`:

    <trace_dir>/checkpoints/<component>/<naomi_id>/<sleep_cycle_id>/
        adapter_config.json
        adapter_model.safetensors  (real run)
        mock.txt                   (mock run only)
        meta.json                  (always)

`meta.json` carries the manifest the orchestrator needs to resolve the
ref back to a deployable artifact: model name, base, samples count.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class CheckpointMeta:
    component: str
    naomi_id: str
    sleep_cycle_id: str
    base_model: str
    samples: int
    mode: str  # "mock" | "unsloth"
    notes: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def checkpoint_dir(
    trace_dir: Path, component: str, naomi_id: str, sleep_cycle_id: str
) -> Path:
    return (
        trace_dir
        / "checkpoints"
        / component
        / naomi_id
        / sleep_cycle_id
    )


def write_meta(out_dir: Path, meta: CheckpointMeta) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "meta.json"
    path.write_text(meta.to_json())
    return path


def emit_orchestrator_result(
    out_dir: Path,
    samples: int,
    *,
    trunk_swapped: bool = False,
    shrink_perturb_fired: bool = False,
    rnd_predictors_reset: int = 0,
) -> dict[str, Any]:
    """Shape printed to stdout for the orchestrator subprocess wrapper to parse.

    Always emits an absolute path so the `checkpoint_after` ref the
    orchestrator stamps into the trace stays valid regardless of where
    a future consumer process runs from.

    `trunk_swapped` and the related flags surface to the Rust
    orchestrator so it can emit a `TrunkSwap` trace event when the
    amygdala service updated trunk weights this cycle.
    """
    return {
        "checkpoint_dir": str(out_dir.resolve()),
        "samples": samples,
        "trunk_swapped": bool(trunk_swapped),
        "shrink_perturb_fired": bool(shrink_perturb_fired),
        "rnd_predictors_reset": int(rnd_predictors_reset),
    }
