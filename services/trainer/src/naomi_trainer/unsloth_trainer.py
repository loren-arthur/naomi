"""Real trainers — Unsloth NF4 QLoRA for both planner DPO and amygdala heads.

Imports of `unsloth` / `trl` / `peft` happen lazily inside the train
functions so the package is usable in mock mode without the heavy
dependency tree.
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
    from trl import DPOConfig, DPOTrainer
    from unsloth import FastLanguageModel, PatchDPOTrainer  # type: ignore

    PatchDPOTrainer()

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
) -> dict[str, Any]:
    """Heads-only supervised fine-tune for amygdala valence/arousal/novelty.

    Stub for now: Unsloth doesn't ship an RWKV7 path, and the amygdala
    service holds its own trunk + heads. The intended real path is to
    POST `(state_hash, label)` to the amygdala service's `/v1/train`
    endpoint and let the service run a small Adam step on the heads.
    Until that endpoint exists, this writes a JSONL of training
    examples and a meta marker, so the e2e pipeline still produces a
    checkpoint dir.
    """
    out = checkpoint_dir(trace_dir, "amygdala_heads", naomi_id, sleep_cycle_id)
    out.mkdir(parents=True, exist_ok=True)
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
        notes=(
            "Examples staged for the amygdala service's heads-trainer "
            "endpoint. POST /v1/train when that lands."
        ),
    )
    write_meta(out, meta)
    return emit_orchestrator_result(out, len(samples))
