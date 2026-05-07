# Full sleep e2e runbook

End-to-end verification that the joint amygdala trunk + heads training
path actually runs against a planner-generated wake trace. The
amygdala-side pieces have been verified in isolation against
`naomi-data` (real RWKV-7-0.4B forward + backward, 902 MB
`trunk_state.pt` round-trip, special-token resize 65536 → 65541, loss
moving from 0.98 → 0.54 → 0.53 across calls). Untested in isolation:
the **full sleep integration** — reflection emitting fresh labels off a
live wake trace, planner DPO on Qwen3-14B with NF4 QLoRA, the
GGUF merge, the planner-restart-after-merge round-trip, and the
orchestrator emitting `TrunkSwap` from a real subprocess result line.

## Prerequisites (verify before starting)

```bash
# Binary built
ls target/debug/naomi

# Service venvs
ls services/amygdala/.venv/bin/naomi-amygdala
ls services/trainer/.venv/bin/naomi-trainer

# llama.cpp serving venv (planner + embedder)
ls ~/.naomi/vllm-venv/bin/python
~/.naomi/vllm-venv/bin/python -c "import llama_cpp; print(llama_cpp.__version__)"

# GGUFs on disk
ls ~/.naomi/models/Qwen3-14B-Q4_K_M.gguf      # planner base
ls ~/.naomi/models/bge-m3-Q8_0.gguf            # embedder

# GPU clean before boot
nvidia-smi --query-gpu=memory.used --format=csv,noheader   # expect ~15 MiB
```

`naomi-data/naomi.toml` already has `manage = true` for planner /
embedder / amygdala — the orchestrator's supervisor spawns them.
`[trainer] mode = "unsloth"` runs the real fine-tune; flip to `"mock"`
to dry-run without GPU training.

## VRAM budget (4090 16GB)

Wake-time resident: planner ~7.5 GB + embedder ~0.6 GB + amygdala
~1 GB + KV cache + activations ≈ 11 GB. Headroom ~5 GB. Sleep-time:
planner + embedder paused (~8 GB freed); trainer subprocesses claim
that VRAM. Amygdala stays up (small enough to coexist).

If the math gets tight (e.g., longer `n_ctx` on the planner), set
`kv_quant = "q8_0"` in `naomi.toml` `[planner]` to halve KV memory.

## Boot

```bash
target/debug/naomi --data-dir ./naomi-data --ipc \
  > /tmp/naomi-run.log 2>&1 &
```

Boot order (from supervisor in `agent/src/main.rs`):
1. Planner: `llama_cpp.server` against `Qwen3-14B-Q4_K_M.gguf` on `:8000`. Loads in ~60–90 s on the 4090.
2. Embedder: `llama_cpp.server` against `bge-m3-Q8_0.gguf` on `:8002`. Loads in ~10 s.
3. Amygdala: `services/amygdala/.venv/bin/naomi-amygdala` on `:8081`. Loads RWKV-7-0.4B in ~10 s. Watch for **`extended tokenizer: 10 new special tokens`** and **`joint optimizer: 450778112 trunk params at lr=1e-05 + heads at lr=0.001`** in the log — both are required preconditions. Also watch for `loaded trunk checkpoint from ...` if a prior `~/.naomi/amygdala/checkpoints/trunk_state.pt` exists; first boot won't have one.
4. IPC server binds `naomi-data/naomid.sock`.

Wait for ready:
```bash
until [ -S naomi-data/naomid.sock ]; do sleep 1; done
curl -s --unix-socket naomi-data/naomid.sock http://localhost/health  # if exposed
```

Or just tail the log until "Wake loop ready" / equivalent.

## Drive Naomi via IPC

The IPC interface (see `agent/src/ipc.rs`) exposes:
- `POST /input` — submit a chat turn (lands in `IpcSensor`)
- `GET /events?follow=true` — SSE stream of trace events

Submit input:
```bash
curl --unix-socket naomi-data/naomid.sock \
  -X POST http://localhost/input \
  -H "Content-Type: application/json" \
  -d '{"text":"hi naomi"}'
```

Stream events to a file:
```bash
curl --unix-socket naomi-data/naomid.sock \
  -N "http://localhost/events?follow=true" \
  > /tmp/naomi-events.jsonl &
```

Each turn round-trip: planner thinks (5–30 s on Qwen3-14B-Q4) →
executor runs tool calls → next observation lands → next planner tick.

## Tool-building conversation

The user has confirmed Naomi can drive a `web_fetch` tool to roughly
working state. Suggested prompt sequence (substitute as needed):

1. `"hi naomi, please build yourself a web_fetch tool that takes a URL and returns the page text. Use the python_tool framework — write the tool to your python_jobs dir and register it."`
2. (let her propose a plan, possibly via `write_file` + `python_tool` calls)
3. `"now test it on https://example.com and show me the output"`
4. (one or two correction turns if the first attempt has bugs — Qwen3-14B at Q4 is decent but not perfect on first shot)

Goal here is **wake-time activity that produces real labeled events
during reflection** — observations, plan commits, executor calls,
results, amygdala readouts. The richer the trace, the more for
reflection to label.

## Trigger sleep

After enough wake activity (~10–20 cycles is plenty), prompt sleep:
```
"please trigger a sleep cycle now via start_sleep"
```

Or use whatever explicit sleep-tool invocation the current build
exposes. The supervisor will see `pause_for_training` fire and stop
planner + embedder.

## Sleep cycle phases (watch in log + trace)

1. **Reflection** — planner-as-reflector (uses the *current* planner)
   reads its own trace with hindsight, emits `OutcomeLabel` and
   `PlannerPreference` events. ~1–3 min on Qwen3-14B-Q4.
2. **Pause for training** — planner + embedder stopped, ~8 GB freed.
   Amygdala stays up.
3. **Planner DPO** — Unsloth NF4 QLoRA on `PlannerPreference` events.
   Full-tune of Qwen3-14B is impossible at 16GB; this is the LoRA
   adapter path. Takes the bulk of sleep wall time, **5–15 min**
   depending on label count.
4. **Merge** — `naomi-merge` folds the LoRA adapter into a fresh
   Q4_K_M GGUF under `~/.naomi/models/<naomi_id>/<sleep_cycle_id>.gguf`.
   ~1–2 min.
5. **Amygdala joint train** — POSTs labeled + replay samples to the
   live amygdala service on `:8081`. Service does joint backward
   through trunk + heads, persists `trunk_state.pt`. ~3–5 min on real
   labeled samples.
6. **Resume** — supervisor restarts planner pointing at the new GGUF,
   restarts embedder.

## Verification

After sleep completes:

```bash
# Filter today's trace JSONL to the new sleep cycle's events.
TRACE=$(ls -t naomi-data/events/*.jsonl | head -1)

# (a) Reflection produced labels
jq -c 'select(.type=="OutcomeLabel")' "$TRACE" | tail -5
jq -c 'select(.type=="PlannerPreference")' "$TRACE" | tail -3

# (b) Both training subprocesses ran successfully
jq -c 'select(.type=="TrainingRun") | .data' "$TRACE" | tail -2
# expect: {"component":"planner_dpo","checkpoint_after":"<path>"} and
#         {"component":"amygdala_heads","checkpoint_after":"<path>"}
# checkpoint_after must be non-empty for both.

# (c) Trunk swap event landed
jq -c 'select(.type=="TrunkSwap") | .data' "$TRACE" | tail -1
# expect: {"checkpoint_after":"...trunk_state.pt",
#          "shrink_perturb_fired":false,
#          "rnd_predictors_reset":<n>}

# (d) Trunk weights actually changed
ls -la ~/.naomi/amygdala/checkpoints/trunk_state.pt   # ~900MB
ls -la ~/.naomi/amygdala/checkpoints/shrink_perturb_counter.txt
# counter should read "1" (or whatever the cycle index is)

# (e) New planner GGUF exists
ls -la ~/.naomi/models/*/*.gguf | tail -3
# the one named <sleep_cycle_id>.gguf is the post-DPO + merge output

# (f) Sleep phase markers
jq -c 'select(.type=="SleepPhase") | .data' "$TRACE" | tail -10
# expect Start/EndOk pairs for: reflection, training (planner_dpo),
# merge (planner_dpo), training (amygdala_heads). Any EndErr is a bug.

# (g) RND reset count nonzero (proves the live amygdala had per-naomi
# RND state from wake-time consume that got reset on swap)
jq -r 'select(.type=="TrunkSwap") | .data.rnd_predictors_reset' "$TRACE"
# expect >= 1 (this naomi's wake-time RND was reset)
```

## Failure modes seen so far

- **FLA `L2Wrap.backward` dtype mismatch**: fixed in this branch by
  setting `model.config.use_l2warp = False` and bypassing `lm_head` in
  `forward_window`. If you swap the trunk model, re-test this — newer
  FLA versions may have addressed it.
- **First `/v1/train` POST is slow** (~25 s/sample on cold start, then
  ~1.6 s/sample after Triton kernels warm). Don't confuse first-call
  latency with broken — wait it out.
- **VRAM OOM on amygdala train**: if the planner failed to actually
  release VRAM (e.g., `pause_for_training` returned without the child
  process exiting), the joint backward will OOM. Check
  `nvidia-smi` after the supervisor logs "stopped"; expect ~9 GB free
  during training.
- **`TrunkSwap` event missing despite training succeeding**: indicates
  the trainer subprocess result line didn't carry `trunk_swapped: true`.
  Either the live amygdala service had `trunk_lr=0` (heads-only mode)
  or the trunk had no trainable params. Check `joint optimizer:` line
  in the amygdala log for `0 trunk params` vs the expected ~450 M.
- **Reflection produces 0 `OutcomeLabel` events**: not enough
  substantive wake activity, or `valence_train_floor` /
  `rpe_train_floor` thresholds rejecting everything. With <10 wake
  cycles this is normal; do another pass of tool building first.
- **Repo WIP state**: many in-flight modules touched as of this
  checkpoint (`worker.rs`, `ipc.rs`, `edit_file.rs`, `python_tool.rs`,
  etc.). End-to-end may surface unrelated bugs in those — the amygdala
  trunk training path is independent and verified, but it relies on
  reflection + planner DPO + merge working upstream.

## What "passing" looks like

All seven verification queries above return non-empty results. The
post-sleep `trunk_state.pt` size is similar to the pre-sleep size
(~902 MB) — same architecture, weights have moved. A subsequent
`/v1/sessions/open` + `/v1/consume` + `/v1/readout` against the live
amygdala produces different scalars than it would have pre-sleep
(harder to verify without a probe set; for now, trust the loss
trajectory in the trainer subprocess output).

If only `amygdala_heads` ran successfully but `planner_dpo` errored:
the amygdala training proves the joint trunk path works in the real
deployment. That's enough to consider the trunk-training work
verified end-to-end, even if the planner side needs a separate pass.
