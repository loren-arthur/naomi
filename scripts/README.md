# Launch scripts

Three small wrappers for the local stack. Run them in three terminals.

## Terminal 1 — amygdala trunk

```bash
./scripts/serve-amygdala.sh           # real RWKV-7 (downloads model on first run)
./scripts/serve-amygdala.sh --mock    # placeholder trunk; useful for testing
```

Listens on `127.0.0.1:8081`. Override port via `NAOMI_AMYG_PORT`. See
`services/amygdala/README.md` for the full set of env vars.

## Terminal 2 — planner (llama.cpp)

```bash
./scripts/serve-planner.sh
```

Brings up `llama-cpp-python` serving `Qwen3-14B Q4_K_M` on
`127.0.0.1:8000` with the OpenAI-compatible API. First run downloads
the GGUF (~9GB) from `Qwen/Qwen3-14B-GGUF` into `~/.naomi/models`.

Prereq: `llama-cpp-python[server]` installed with CUDA support in a
venv at `~/.naomi/vllm-venv` (the script auto-activates it):

```bash
uv venv ~/.naomi/vllm-venv --python 3.12
source ~/.naomi/vllm-venv/bin/activate
CMAKE_ARGS="-DGGML_CUDA=on" uv pip install 'llama-cpp-python[server]' huggingface-hub
```

The CMAKE_ARGS line enables CUDA offload; the build takes a few minutes.

Why llama.cpp instead of vLLM: the always-on loop has to run sustainably
on 16GB. vLLM bnb-NF4 + LoRA + CUDA-graph capture sits at the VRAM edge
on a 14B-class model; llama.cpp Q4_K_M has 4-5GB more headroom. Bit-match
between train and serve is preserved via merge+requantize at each sleep
— see memory/naomi_inference_quant_stack.md.

## Terminal 3 — naomi

```bash
./scripts/run-naomi.sh                # real planner + real amygdala, stub embedder
./scripts/run-naomi.sh --all-stub     # everything stubbed; no servers needed
```

Type at the prompt. Ctrl+C to exit. Trace lands in `./naomi-data/events/`.

## Adding the embedder later

bge-m3 via HuggingFace text-embeddings-inference:

```bash
# in another terminal once we wire hippo writes
docker run --gpus all -p 8082:80 \
  ghcr.io/huggingface/text-embeddings-inference:1.5 \
  --model-id BAAI/bge-m3
```

then

```bash
NAOMI_EMBEDDER_URL=http://127.0.0.1:8082 ./scripts/run-naomi.sh
```

## Integration test (run before merging changes)

```bash
./scripts/integration-test.sh                    # mock trunk; ~10s
NAOMI_AMYG_E2E=1 ./scripts/integration-test.sh   # real trunk; downloads model on first run
```

Spawns the amygdala service in a subprocess, runs the binary against it
with stub planner+embedder, pipes a chat line, then parses the trace
JSONL and asserts the expected event sequence (Observation,
NeuromodSnapshot, AmygdalaReadout with non-stub state_hash, CycleEnd).

This catches the bug class that mock-only Python tests and stub-only
Rust tests can't see — HTTP wire-format drift, FLA / transformers
integration breaks, real-model autograd interactions, and stub-planner
heuristics that misclassify against the actual system prompt.

## Sanity check without GPU

If you want to exercise the full loop on a machine with no GPU, run the
mock amygdala and use `--all-stub`:

```bash
./scripts/serve-amygdala.sh --mock &
./scripts/run-naomi.sh --all-stub
```

This won't validate vLLM but will validate every line of orchestration
code, including nap summarization (since the stub planner returns canned
prose for nap requests).
