#!/usr/bin/env bash
# Start llama.cpp serving Qwen3-14B Q4_K_M with the OpenAI-compatible API.
#
# We use llama.cpp + Q4_K_M (not vLLM bnb-NF4) because the always-on loop
# must run sustainably on 16GB consumer hardware. llama.cpp leaves 4-5GB
# more usable VRAM than vLLM at the same model size, with no CUDA-graph
# capture overhead and optionally quantized KV cache.
#
# Bit-match between train and serve is preserved via merge+requantize at
# each sleep — see memory/naomi_inference_quant_stack.md.
#
# Hardware target: a single 16GB consumer GPU (e.g. RTX 4090 mobile).
# Qwen3-14B Q4_K_M is ~9GB; 8K context + KV fits comfortably.
#
# First run downloads the GGUF from `Qwen/Qwen3-14B-GGUF` (~9GB).
set -euo pipefail

MODEL_REPO="${NAOMI_PLANNER_MODEL_REPO:-Qwen/Qwen3-14B-GGUF}"
MODEL_FILE="${NAOMI_PLANNER_MODEL_FILE:-Qwen3-14B-Q4_K_M.gguf}"
MODEL_DIR="${NAOMI_PLANNER_MODEL_DIR:-$HOME/.naomi/models}"
MODEL_PATH="$MODEL_DIR/$MODEL_FILE"

PORT="${NAOMI_PLANNER_PORT:-8000}"
HOST="${NAOMI_PLANNER_HOST:-127.0.0.1}"
N_CTX="${NAOMI_PLANNER_N_CTX:-8192}"
N_GPU_LAYERS="${NAOMI_PLANNER_N_GPU_LAYERS:--1}"   # -1 = all layers on GPU
CHAT_FORMAT="${NAOMI_PLANNER_CHAT_FORMAT:-chatml}"

# Auto-activate the canonical planner venv if present and the server
# entrypoint isn't already on PATH. Override path via NAOMI_PLANNER_VENV.
PLANNER_VENV="${NAOMI_PLANNER_VENV:-$HOME/.naomi/vllm-venv}"
if ! python -c "import llama_cpp.server" >/dev/null 2>&1; then
  if [[ -f "$PLANNER_VENV/bin/activate" ]]; then
    echo ">>> activating $PLANNER_VENV"
    # shellcheck disable=SC1091
    source "$PLANNER_VENV/bin/activate"
  fi
fi

if ! python -c "import llama_cpp.server" >/dev/null 2>&1; then
  echo "llama-cpp-python[server] not found in $PLANNER_VENV." >&2
  echo "Install with:" >&2
  echo "  CMAKE_ARGS=\"-DGGML_CUDA=on\" uv pip install 'llama-cpp-python[server]'" >&2
  echo "(CMAKE_ARGS enables CUDA support; the build takes a few minutes.)" >&2
  exit 1
fi

# Download the GGUF if not present. The HF CLI is `hf` (new) or
# `huggingface-cli` (deprecated). Prefer `hf`.
if [[ ! -f "$MODEL_PATH" ]]; then
  mkdir -p "$MODEL_DIR"
  if command -v hf >/dev/null 2>&1; then
    HF_CMD=(hf download "$MODEL_REPO" "$MODEL_FILE" --local-dir "$MODEL_DIR")
  elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_CMD=(huggingface-cli download "$MODEL_REPO" "$MODEL_FILE" --local-dir "$MODEL_DIR")
  else
    echo "Neither 'hf' nor 'huggingface-cli' on PATH. Install with:" >&2
    echo "  uv pip install -U huggingface-hub" >&2
    exit 1
  fi
  echo ">>> downloading $MODEL_FILE from $MODEL_REPO into $MODEL_DIR"
  "${HF_CMD[@]}"
fi

echo ">>> llama-cpp-python serving $MODEL_FILE on $HOST:$PORT (n_ctx=$N_CTX, n_gpu_layers=$N_GPU_LAYERS)"
exec python -m llama_cpp.server \
  --model "$MODEL_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --n_ctx "$N_CTX" \
  --n_gpu_layers "$N_GPU_LAYERS" \
  --chat_format "$CHAT_FORMAT" \
  "$@"
