"""Merge a planner DPO LoRA into the base and re-quantize to Q4_K_M GGUF.

This is the bridge between Unsloth NF4 training and llama.cpp Q4_K_M
serving — the only available path on a 16GB laptop where vLLM bnb-NF4
won't fit. Each sleep produces a fresh GGUF; the supervisor restarts
the planner pointing at it.

Pipeline:
  1. Load the base in BF16 on CPU (14B = ~28GB RAM; CPU because 16GB VRAM
     can't hold an FP16 base).
  2. Apply the PEFT adapter and `merge_and_unload`.
  3. Save the merged HF model to a scratch dir.
  4. Convert to GGUF FP16 via llama.cpp's `convert_hf_to_gguf.py`.
  5. Quantize to Q4_K_M via `llama-quantize`.
  6. Delete intermediates (the merged HF dir and the FP16 GGUF) — only
     the final Q4_K_M GGUF persists.

External dependencies:
  - llama.cpp source tree containing `convert_hf_to_gguf.py`. Discoverable
    via `--llama-cpp-dir` or `NAOMI_LLAMA_CPP_DIR` env var.
  - `llama-quantize` binary on PATH or in the llama.cpp build dir.

This is opt-in: callers must explicitly enable it. The `train_dpo_unsloth`
path produces an HF PEFT checkpoint regardless; the merge runs only when
`enable_merge_to_gguf` is set in the trainer-side config.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


# Total sub-steps the orchestrator expects (load → convert → quantize).
# Surfaced as `step/total` to the TUI so the progress bar advances even
# during phases that don't emit fine-grained progress (the BF16 load).
_MERGE_STEP_TOTAL = 3


def _emit_progress(
    *,
    step: int | None = None,
    total: int | None = _MERGE_STEP_TOTAL,
    metrics: dict[str, float] | None = None,
    message: str | None = None,
) -> None:
    """Print one `kind:step` JSONL line to stdout.

    The orchestrator reads stdout line-by-line and turns these into
    `SleepProgress` trace events. The merge subprocess uses sub-step
    indices (1=load, 2=convert, 3=quantize) plus optional `pct` for
    the live llama-quantize percentage.
    """
    record: dict[str, object] = {
        "kind": "step",
        "phase": "merge",
        "head": "planner_dpo",
    }
    if step is not None:
        record["step"] = int(step)
    if total is not None:
        record["total"] = int(total)
    if metrics:
        record["metrics"] = {k: float(v) for k, v in metrics.items()}
    if message:
        record["message"] = message
    sys.stdout.write(json.dumps(record) + "\n")
    sys.stdout.flush()


# llama-quantize prints lines like
#   [  42/ 363]               token_embd.weight - [ 5120, 152064,  1,  1], type =    f16,
# and intermittent
#   ...quantizing to q4_K .. size =   123.45 MB
# Either form lets us compute a percentage. We match the "[i/N]"
# bracket form first because it advances steadily and covers the bulk
# of the runtime.
_QUANT_PCT_RE = re.compile(r"\[\s*(\d+)\s*/\s*(\d+)\s*\]")


@dataclass
class MergeResult:
    base_model: str
    adapter_dir: str
    output_gguf: str
    duration_seconds: float
    intermediate_size_bytes: int
    final_size_bytes: int


def merge_lora_to_gguf(
    base_model: str,
    adapter_dir: Path,
    output_gguf: Path,
    *,
    llama_cpp_dir: Optional[Path] = None,
    quantize_bin: Optional[Path] = None,
    quant_type: str = "Q4_K_M",
    workspace: Optional[Path] = None,
) -> MergeResult:
    """Run the full merge → convert → quantize pipeline.

    The merged HF model and the FP16 GGUF are written under `workspace`
    and deleted on success. On failure the workspace is preserved so the
    caller can inspect the partial state.
    """
    started = time.time()
    output_gguf.parent.mkdir(parents=True, exist_ok=True)
    workspace = (workspace or output_gguf.parent / f".merge-{output_gguf.stem}").resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    merged_dir = workspace / "merged"
    fp16_gguf = workspace / "fp16.gguf"

    convert_script = _resolve_convert_script(llama_cpp_dir)
    quantize_path = _resolve_quantize_bin(quantize_bin, llama_cpp_dir)

    # Step 1-3: merge in Python (CPU, BF16).
    _emit_progress(step=1, message=f"loading base {base_model} on CPU in BF16")
    _merge_in_python(base_model, adapter_dir, merged_dir)

    # Step 4: convert HF → GGUF FP16.
    _emit_progress(
        step=2, message=f"converting merged HF → GGUF FP16 ({fp16_gguf.name})"
    )
    _run(
        [
            sys.executable,
            str(convert_script),
            str(merged_dir),
            "--outfile",
            str(fp16_gguf),
            "--outtype",
            "f16",
        ]
    )

    intermediate = fp16_gguf.stat().st_size

    # Step 5: quantize FP16 → Q4_K_M. Stream stderr so the live `[i/N]`
    # progress from llama-quantize becomes a `pct` metric on the bus.
    _emit_progress(
        step=3, message=f"quantizing FP16 → {quant_type} ({output_gguf.name})"
    )
    _run(
        [str(quantize_path), str(fp16_gguf), str(output_gguf), quant_type],
        progress_step=3,
    )

    final_size = output_gguf.stat().st_size

    # Step 6: clean up.
    shutil.rmtree(merged_dir, ignore_errors=True)
    fp16_gguf.unlink(missing_ok=True)
    # Workspace dir itself if empty.
    try:
        workspace.rmdir()
    except OSError:
        # Non-empty (something the user added); leave it.
        pass

    return MergeResult(
        base_model=base_model,
        adapter_dir=str(adapter_dir),
        output_gguf=str(output_gguf),
        duration_seconds=time.time() - started,
        intermediate_size_bytes=intermediate,
        final_size_bytes=final_size,
    )


def _merge_in_python(base_model: str, adapter_dir: Path, out_dir: Path) -> None:
    # Lazy imports — the merge path doesn't need to drag torch into the
    # naomi-trainer namespace at import time.
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    # Tokenizer travels with the merged checkpoint so the GGUF converter
    # picks up tokenization details (chat template, special tokens).
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.save_pretrained(str(out_dir))


def _resolve_convert_script(llama_cpp_dir: Optional[Path]) -> Path:
    candidates: list[Path] = []
    if llama_cpp_dir:
        candidates.append(Path(llama_cpp_dir) / "convert_hf_to_gguf.py")
    if env := os.environ.get("NAOMI_LLAMA_CPP_DIR"):
        candidates.append(Path(env) / "convert_hf_to_gguf.py")
    candidates.append(Path.home() / ".naomi" / "llama.cpp" / "convert_hf_to_gguf.py")
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "convert_hf_to_gguf.py not found. Set NAOMI_LLAMA_CPP_DIR to your "
        "llama.cpp source tree, or pass --llama-cpp-dir. Tried: "
        + ", ".join(str(c) for c in candidates)
    )


def _resolve_quantize_bin(
    explicit: Optional[Path], llama_cpp_dir: Optional[Path]
) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    on_path = shutil.which("llama-quantize")
    if on_path:
        candidates.append(Path(on_path))
    if llama_cpp_dir:
        candidates.append(Path(llama_cpp_dir) / "build" / "bin" / "llama-quantize")
    if env := os.environ.get("NAOMI_LLAMA_CPP_DIR"):
        candidates.append(Path(env) / "build" / "bin" / "llama-quantize")
    candidates.append(Path.home() / ".naomi" / "llama.cpp" / "build" / "bin" / "llama-quantize")
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "llama-quantize binary not found. Build llama.cpp (cmake -B build && "
        "cmake --build build -j --target llama-quantize) and either put the "
        "binary on PATH or set NAOMI_LLAMA_CPP_DIR. Tried: "
        + ", ".join(str(c) for c in candidates)
    )


def _run(cmd: list[str], *, progress_step: int | None = None) -> None:
    """Run a subprocess, optionally parsing its stderr for `[i/N]` lines.

    When `progress_step` is set, each matching stderr line emits a
    `pct` metric to the orchestrator so the TUI's quantize progress
    bar advances live. Stderr is also mirrored to our own stderr so
    failures still surface in logs.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    last_pct = -1.0
    assert proc.stderr is not None
    for line in proc.stderr:
        sys.stderr.write(line)
        sys.stderr.flush()
        if progress_step is not None:
            m = _QUANT_PCT_RE.search(line)
            if m:
                cur = int(m.group(1))
                tot = int(m.group(2))
                if tot > 0:
                    pct = (cur / tot) * 100.0
                    # Coalesce — only emit when the percent moves by a
                    # full point. Quantize prints hundreds of lines and
                    # we don't need to flood the bus.
                    if pct - last_pct >= 1.0 or cur == tot:
                        _emit_progress(
                            step=progress_step,
                            metrics={"pct": pct, "tensor": float(cur), "tensor_total": float(tot)},
                        )
                        last_pct = pct
    # Drain stdout (most llama tools write nothing here, but be safe).
    if proc.stdout is not None:
        sys.stderr.write(proc.stdout.read())
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}): {' '.join(cmd)}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge a planner DPO LoRA into the base and quantize to GGUF."
    )
    parser.add_argument("--base-model", required=True, help="HF model id or path.")
    parser.add_argument(
        "--adapter-dir",
        required=True,
        type=Path,
        help="PEFT checkpoint dir (contains adapter_config.json + adapter_model.safetensors).",
    )
    parser.add_argument(
        "--output-gguf",
        required=True,
        type=Path,
        help="Path for the final Q4_K_M GGUF.",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=None,
        help="llama.cpp source tree (override NAOMI_LLAMA_CPP_DIR).",
    )
    parser.add_argument(
        "--quantize-bin",
        type=Path,
        default=None,
        help="Path to llama-quantize binary (overrides PATH lookup).",
    )
    parser.add_argument("--quant-type", default="Q4_K_M")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Scratch dir for the merged HF model and intermediate FP16 GGUF.",
    )
    args = parser.parse_args(argv)

    result = merge_lora_to_gguf(
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        output_gguf=args.output_gguf,
        llama_cpp_dir=args.llama_cpp_dir,
        quantize_bin=args.quantize_bin,
        quant_type=args.quant_type,
        workspace=args.workspace,
    )
    # Single-line JSON for the orchestrator subprocess wrapper to parse.
    print(json.dumps(asdict(result)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
