# naomi-trainer

Sleep-time trainer for Naomi. Reads trace events
(`Reflection`, `OutcomeLabel`, `PlannerPreference`) and produces:

- **planner DPO LoRA** — preference pairs over whole `Plan` objects
  (`(prompt, chosen, rejected)`), trained with `trl.DPOTrainer` on top of
  a Unsloth NF4-loaded base.
- **amygdala-heads adapter** — supervised pairs of
  `(state_hash, label)` for the trunk + heads.

The orchestrator (`crate::sleep::training`) invokes this as a
subprocess, parses the `{"checkpoint_dir": ..., "samples": ...}`
JSON it prints on stdout, and stamps the path into the trace's
`TrainingRun.checkpoint_after`.

## Modes

| Mode | What it does | When to use |
|---|---|---|
| `mock` | Writes a `meta.json` and a placeholder file under `<trace_dir>/checkpoints/<component>/<naomi_id>/<sleep_cycle_id>/`. No model load, no GPU. | Plumbing tests, CI, and the very first end-to-end run. |
| `unsloth` | NF4 QLoRA fine-tune via Unsloth. Real adapter weights. | Once the heavy stack is installed and you have a sleep cycle's worth of labels. |

## Install

### Lightweight (mock + dataset prep only)

```bash
cd services/trainer
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

This is enough to run the orchestrator with `--trainer-binary
.../naomi-trainer --trainer-mode mock`. Adapter directories will be
populated with `meta.json` and a placeholder file; the trace is fully
exercised end-to-end.

### Full (real Unsloth training)

You need a CUDA-capable PyTorch and the Unsloth stack. Verified
working pin set (Aug 2025 stack on a 4090 Laptop):

```bash
cd services/trainer
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.0' 'torchvision==0.22.0'
pip install -e ".[unsloth,dev]"
pip install 'transformers==4.51.3' 'trl==0.18.2' 'xformers==0.0.30'
```

The pyproject pins `transformers<5` and `trl<0.25`; the explicit
post-install pin above lands on the exact versions Unsloth 2026.5.1
accepts without dragging in torch 2.11 (xformers' upgrade path will
quietly upgrade torch otherwise — re-pin if it does).

Disk: the Qwen3-14B base downloads on first DPO run (~28GB to
`~/.cache/huggingface/`). The amygdala trunk is ~0.4B (~1GB). A 16GB
GPU fits Qwen3-14B NF4 + LoRA with `max_seq_length=4096` and
gradient_accumulation; smaller batches if VRAM is tight.

**VRAM contention with the wake planner.** `serve-planner.sh`'s
`llama.cpp` server holds ~10GB while running. Qwen3-14B in NF4 won't
load alongside it. For a real sleep cycle, stop the planner first
(`pkill -f llama_cpp.server`) and restart it after sleep finishes —
the orchestrator's lifecycle bracket is the right place to gate this,
and a follow-up will wire it. Until then, run training manually with
the wake server stopped, or smoke-test with a small base model
(`--base-model Qwen/Qwen3-0.6B`).

## CLI

```bash
# Build datasets only (no training).
naomi-trainer prepare-dpo       --trace-dir ./naomi-data --out ./datasets/dpo.jsonl
naomi-trainer prepare-amygdala  --trace-dir ./naomi-data --out ./datasets/amyg.jsonl

# Train (the orchestrator calls this; you can run it by hand too).
naomi-trainer train \
    --component planner_dpo \
    --trace-dir ./naomi-data \
    --naomi-id 11111111-1111-1111-1111-111111111111 \
    --sleep-cycle-id 22222222-2222-2222-2222-222222222222 \
    --mode mock          # or `unsloth`
```

Stdout on success is one JSON line:
`{"checkpoint_dir": "...", "samples": N}`.

## Wiring it into the wake binary

```bash
./target/release/naomi \
  --data-dir ./naomi-data \
  --trainer-binary ./services/trainer/.venv/bin/naomi-trainer \
  --trainer-mode mock     # flip to `unsloth` once weights are downloadable
```

When the planner invokes `start_sleep`, the orchestrator runs the
sleep cycle, calls reflection, then spawns the trainer once per
eligible head. The resulting checkpoint paths land in the trace as
`TrainingRun.checkpoint_after`.

## What's stubbed

- **Amygdala-heads training in `unsloth` mode** writes `examples.jsonl`
  but doesn't yet POST to the amygdala service's training endpoint
  (the service doesn't expose one yet). The dataset is staged so it's
  one endpoint away.
- **Adapter deployment** isn't automatic. After a real DPO run the
  LoRA needs to be merged and re-quantized into the GGUF used by
  `serve-planner.sh`; that's a follow-up tool. Until then the produced
  adapter dir is a manual artifact.
