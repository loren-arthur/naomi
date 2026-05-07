"""Real trainers — Unsloth NF4 QLoRA for both planner DPO and amygdala heads.

Imports of `unsloth` / `trl` / `peft` happen lazily inside the train
functions so the package is usable in mock mode without the heavy
dependency tree.

Progress-line protocol
----------------------
Every training subprocess prints a stream of JSONL records to stdout.
The orchestrator (`agent/src/sleep/training.rs`) parses each line:

    {"kind":"step","phase":"training","head":"planner_dpo","step":12,
     "total":50,"metrics":{"loss":0.71,"lr":5e-6,"epoch":0.24}}

`kind = "step"` lines become `SleepProgress` trace events the TUI
plots. The final line — emitted by `cli.py` after the trainer returns
— is the existing single-object result with `checkpoint_dir`. Any
non-JSON lines are treated as informational and logged but ignored.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

from naomi_trainer.checkpoint import (
    CheckpointMeta,
    checkpoint_dir,
    emit_orchestrator_result,
    write_meta,
)


def _emit_progress(
    *,
    phase: str,
    head: str,
    step: int | None = None,
    total: int | None = None,
    metrics: dict[str, float] | None = None,
    message: str | None = None,
) -> None:
    """Print one `kind:step` JSONL line to stdout.

    The orchestrator reads stdout line-by-line and turns these into
    `SleepProgress` trace events. Keep this single-line and small —
    the TUI streams them at training cadence.
    """
    record: dict[str, Any] = {
        "kind": "step",
        "phase": phase,
        "head": head,
    }
    if step is not None:
        record["step"] = int(step)
    if total is not None:
        record["total"] = int(total)
    if metrics:
        # JSON doesn't allow NaN/inf — strip them so the consumer
        # doesn't choke. Loss can briefly diverge during the first
        # warmup steps and we don't want to break the stream.
        clean = {}
        for k, v in metrics.items():
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if f != f or f in (float("inf"), float("-inf")):
                continue
            clean[k] = f
        if clean:
            record["metrics"] = clean
    if message:
        record["message"] = message
    sys.stdout.write(json.dumps(record) + "\n")
    sys.stdout.flush()


def train_dpo_unsloth(
    trace_dir: Path,
    naomi_id: str,
    sleep_cycle_id: str,
    samples: list[Any],
    base_model: str = "Qwen/Qwen3-14B",
    max_seq_length: int = 4096,
    lora_r: int = 16,
    lora_alpha: int = 32,
    epochs: int = 1,
    learning_rate: float = 5e-6,
) -> dict[str, Any]:
    """DPO over `(prompt, chosen, rejected)` triples on a LoRA adapter.

    The base model loads in NF4 via Unsloth's `FastLanguageModel`. We
    run one epoch by default — sleep cycles are frequent and the
    dataset per cycle is small; multi-epoch training is wasted compute.
    """
    if not samples:
        out = checkpoint_dir(trace_dir, "planner_dpo", naomi_id, sleep_cycle_id)
        meta = CheckpointMeta(
            component="planner_dpo",
            naomi_id=naomi_id,
            sleep_cycle_id=sleep_cycle_id,
            base_model=base_model,
            samples=0,
            mode="unsloth",
            notes="Skipped: no preference pairs.",
        )
        write_meta(out, meta)
        return emit_orchestrator_result(out, 0)

    # Lazy imports — heavy dependency surface.
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import DPOConfig, DPOTrainer
    from unsloth import FastLanguageModel, PatchDPOTrainer  # type: ignore

    PatchDPOTrainer()

    class _ProgressCallback(TrainerCallback):
        """Streams per-step training metrics to the orchestrator.

        Fires on each `on_log` (TRL emits these every `logging_steps`).
        We pull `loss`, `learning_rate`, `grad_norm`, `epoch` from the
        log dict and `global_step` / `max_steps` from trainer state.
        """

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            metrics: dict[str, float] = {}
            for src, dst in (
                ("loss", "loss"),
                ("learning_rate", "lr"),
                ("grad_norm", "grad_norm"),
                ("epoch", "epoch"),
            ):
                if src in logs:
                    metrics[dst] = logs[src]
            _emit_progress(
                phase="training",
                head="planner_dpo",
                step=int(state.global_step) if state.global_step else None,
                total=int(state.max_steps) if state.max_steps else None,
                metrics=metrics,
            )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
    )

    ds = Dataset.from_list(
        [
            {
                "prompt": s.prompt,
                "chosen": s.chosen,
                "rejected": s.rejected,
            }
            for s in samples
        ]
    )

    out = checkpoint_dir(trace_dir, "planner_dpo", naomi_id, sleep_cycle_id)
    out.mkdir(parents=True, exist_ok=True)

    cfg = DPOConfig(
        output_dir=str(out),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        bf16=True,
        max_length=max_seq_length,
        max_prompt_length=max_seq_length // 2,
    )
    # TRL 0.18+ renamed `tokenizer` to `processing_class`. Pass via
    # kwargs so we work across the supported range.
    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # Unsloth's PEFT path uses the base implicitly.
        args=cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        callbacks=[_ProgressCallback()],
    )
    trainer.train()
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))

    meta = CheckpointMeta(
        component="planner_dpo",
        naomi_id=naomi_id,
        sleep_cycle_id=sleep_cycle_id,
        base_model=base_model,
        samples=len(samples),
        mode="unsloth",
    )
    write_meta(out, meta)
    return emit_orchestrator_result(out, len(samples))


def train_amygdala_unsloth(
    trace_dir: Path,
    naomi_id: str,
    sleep_cycle_id: str,
    samples: list[Any],
    base_model: str = "RWKV/RWKV7-Goose-World2.9-0.4B-HF",
    service_url: str | None = None,
    epochs: int = 1,
    learning_rate: float | None = None,
    timeout_s: float = 300.0,
    replay_ratio: float = 1.5,
    replay_window_chars: int | None = None,
) -> dict[str, Any]:
    """Heads-only supervised fine-tune for amygdala valence/arousal/interrupt.

    Posts `(anchor_event_id, window, label)` triples to the amygdala
    service's `/v1/train` endpoint. The service holds the trunk + heads:
    it forwards the rendered window through the trunk from initial
    state and runs an Adam step against the reflection-emitted label
    on the matching head. Trained weights mutate the in-process
    `HeadBundle`; the next readout is the hot-load.

    Trunk weights are not yet updated — joint backward through the
    trunk lands in the next commit. Anchor+window plumbing is in place
    here so the next change is just enabling grad on the trunk and
    adding its parameters to the optimizer.

    The service URL falls back through arg → env (`NAOMI_AMYG_URL`) →
    default. We always write a checkpoint meta locally so the
    orchestrator's TrainingRun event has a `checkpoint_after` to record
    even when the service short-circuits (no samples).
    """
    out = checkpoint_dir(trace_dir, "amygdala_heads", naomi_id, sleep_cycle_id)
    out.mkdir(parents=True, exist_ok=True)

    if not samples:
        meta = CheckpointMeta(
            component="amygdala_heads",
            naomi_id=naomi_id,
            sleep_cycle_id=sleep_cycle_id,
            base_model=base_model,
            samples=0,
            mode="unsloth",
            notes="Skipped: no labeled examples.",
        )
        write_meta(out, meta)
        return emit_orchestrator_result(out, 0)

    url = (
        service_url
        or os.environ.get("NAOMI_AMYG_URL")
        or "http://127.0.0.1:8081"
    ).rstrip("/")

    headers = {"X-Naomi-Id": naomi_id}

    # Replay samples are uniform across history. Count is derived from
    # `replay_ratio` over labeled count: 1.5× labeled by default puts
    # 60% of the per-step training mass on replay, 40% on labeled —
    # forgetting protection without smothering the affective signal.
    # Skip replay sampling entirely when the ratio is 0 (heads-only
    # smoke testing) or when there are no labeled samples to anchor the
    # ratio.
    replay_samples: list[dict[str, Any]] = []
    if replay_ratio > 0.0 and samples:
        from naomi_trainer.dataset import build_replay_samples, DEFAULT_WINDOW_CHARS
        n_replay = max(1, int(round(replay_ratio * len(samples))))
        wc = replay_window_chars or DEFAULT_WINDOW_CHARS
        rs = build_replay_samples(trace_dir, n_samples=n_replay, window_chars=wc)
        replay_samples = [{"window": s.window} for s in rs]

    # Chunk the POSTs so we get per-chunk progress (loss, trained
    # count) the TUI can plot. The service trains in-place — chunking
    # is observability, not semantics. ~32 samples per chunk keeps
    # TUI updates frequent without spamming the bus.
    chunk_size = max(1, int(os.environ.get("NAOMI_AMYG_TRAIN_CHUNK", "32")))
    chunks = [samples[i : i + chunk_size] for i in range(0, len(samples), chunk_size)]
    total_chunks = len(chunks)

    notes = ""
    service_response: dict[str, Any] | None = None
    aggregate = {
        "samples_received": 0,
        "samples_trained": 0,
        "replay_samples_received": 0,
        "replay_samples_trained": 0,
        "loss_final": 0.0,
        "replay_loss_final": 0.0,
        "checkpoint_ref": "",
        # Trunk-swap signals — if any chunk reports `trunk_swapped=True`
        # the cycle as a whole swapped the trunk. Shrink-and-perturb is
        # a once-per-cycle event in the service, so it can fire at most
        # in one chunk; max() preserves the True if it does. RND
        # predictor reset is also once per cycle (resets all naomis at
        # once); take max() to surface the count from whichever chunk
        # triggered it.
        "trunk_swapped": False,
        "shrink_perturb_fired": False,
        "rnd_predictors_reset": 0,
    }
    # Spread replay samples evenly across labeled chunks so the trunk
    # gets replay-loss steps interleaved with head-loss steps over the
    # course of the cycle, not all at the start or end.
    if replay_samples and total_chunks > 0:
        per_chunk_replay = [[] for _ in range(total_chunks)]
        for idx, rs in enumerate(replay_samples):
            per_chunk_replay[idx % total_chunks].append(rs)
    else:
        per_chunk_replay = [[] for _ in range(max(total_chunks, 1))]
    try:
        with httpx.Client(timeout=timeout_s) as client:
            for i, chunk in enumerate(chunks, start=1):
                payload: dict[str, Any] = {
                    "samples": [
                        {
                            "anchor_event_id": s.anchor_event_id,
                            "window": s.window,
                            "readout_kind": s.readout_kind,
                            "candidate_idx": s.candidate_idx,
                            "wake_signal": s.wake_signal,
                            "label_kind": s.label_kind,
                            "label_value": float(s.label_value),
                            "rationale": s.rationale or None,
                        }
                        for s in chunk
                    ],
                    "replay_samples": per_chunk_replay[i - 1],
                    "epochs": int(epochs),
                }
                if learning_rate is not None:
                    payload["learning_rate"] = float(learning_rate)
                resp = client.post(f"{url}/v1/train", json=payload, headers=headers)
                resp.raise_for_status()
                chunk_response = resp.json()
                aggregate["samples_received"] += int(
                    chunk_response.get("samples_received", 0)
                )
                aggregate["samples_trained"] += int(
                    chunk_response.get("samples_trained", 0)
                )
                aggregate["replay_samples_received"] += int(
                    chunk_response.get("replay_samples_received", 0)
                )
                aggregate["replay_samples_trained"] += int(
                    chunk_response.get("replay_samples_trained", 0)
                )
                aggregate["loss_final"] = float(chunk_response.get("loss_final", 0.0))
                aggregate["replay_loss_final"] = float(
                    chunk_response.get("replay_loss_final", 0.0)
                )
                aggregate["checkpoint_ref"] = chunk_response.get(
                    "checkpoint_ref", aggregate["checkpoint_ref"]
                )
                aggregate["trunk_swapped"] = (
                    aggregate["trunk_swapped"]
                    or bool(chunk_response.get("trunk_swapped", False))
                )
                aggregate["shrink_perturb_fired"] = (
                    aggregate["shrink_perturb_fired"]
                    or bool(chunk_response.get("shrink_perturb_fired", False))
                )
                aggregate["rnd_predictors_reset"] = max(
                    aggregate["rnd_predictors_reset"],
                    int(chunk_response.get("rnd_predictors_reset", 0)),
                )
                _emit_progress(
                    phase="training",
                    head="amygdala_heads",
                    step=i,
                    total=total_chunks,
                    metrics={
                        "loss": float(chunk_response.get("loss_final", 0.0)),
                        "replay_loss": float(
                            chunk_response.get("replay_loss_final", 0.0)
                        ),
                        "trained": float(chunk_response.get("samples_trained", 0)),
                    },
                )
        service_response = aggregate
    except (httpx.HTTPError, ValueError) as e:
        notes = f"POST /v1/train failed: {e}; examples staged locally."
        # Fall back to the prior staging behavior so the pipeline still
        # produces a checkpoint dir even if the service is down.
        examples_path = out / "examples.jsonl"
        with examples_path.open("w") as f:
            for s in samples:
                f.write(s.to_jsonl())
                f.write("\n")
        meta = CheckpointMeta(
            component="amygdala_heads",
            naomi_id=naomi_id,
            sleep_cycle_id=sleep_cycle_id,
            base_model=base_model,
            samples=len(samples),
            mode="unsloth",
            notes=notes,
        )
        write_meta(out, meta)
        return emit_orchestrator_result(out, 0)

    # Persist the service's response for observability.
    (out / "service_response.json").write_text(
        json.dumps(service_response, indent=2)
    )
    notes = (
        "Trained via amygdala service /v1/train. "
        f"received={service_response.get('samples_received', 0)} "
        f"trained={service_response.get('samples_trained', 0)} "
        f"replay_received={service_response.get('replay_samples_received', 0)} "
        f"replay_trained={service_response.get('replay_samples_trained', 0)} "
        f"loss_final={float(service_response.get('loss_final', 0.0)):.6f} "
        f"replay_loss_final={float(service_response.get('replay_loss_final', 0.0)):.6f} "
        f"service_ckpt={service_response.get('checkpoint_ref', '')}"
    )
    meta = CheckpointMeta(
        component="amygdala_heads",
        naomi_id=naomi_id,
        sleep_cycle_id=sleep_cycle_id,
        base_model=base_model,
        samples=int(service_response.get("samples_trained", 0)),
        mode="unsloth",
        notes=notes,
    )
    write_meta(out, meta)
    return emit_orchestrator_result(
        out,
        int(service_response.get("samples_trained", 0)),
        trunk_swapped=bool(service_response.get("trunk_swapped", False)),
        shrink_perturb_fired=bool(
            service_response.get("shrink_perturb_fired", False)
        ),
        rnd_predictors_reset=int(
            service_response.get("rnd_predictors_reset", 0)
        ),
    )
