# naomi-amygdala

Python FastAPI service implementing Naomi's `AmygdalaTrunk` trait
(`inference/src/amygdala.rs`). A streaming SSM trunk consumes the trace's
state-affecting events token-by-token, maintains a continuous hidden
state per `(naomi_id, session_id)`, and emits four scalars on demand:
`valence`, `arousal`, `novelty`, `interrupt_strength`.

## Trunk

Default trunk is RWKV-7-World 0.4B (`RWKV/RWKV7-Goose-World2.9-0.4B-HF`).
The 0.19B variant referenced in the design doc is not published as a
polished HF release; 0.4B is the smallest first-class RWKV-7 World
checkpoint and fits comfortably alongside the planner and embedder in the
local stack's VRAM budget. World3 variants exist at 1.5B and 2.9B but
not at 0.4B; bumping to one of those is one env var
(`NAOMI_AMYG_TRUNK_REPO`) if you want the newer training corpus.

If model download is impractical (no network, CI), set
`--use-mock-trunk` (or `NAOMI_AMYG_MOCK_TRUNK=1`). The mock trunk is a
deterministic hash-driven recurrent update with the same hidden-dim
contract; the heads work unchanged. Replace at any time by restarting
without the flag.

Three of the four heads (valence, arousal, interrupt) are
random-initialized; their training is a sleep-side pipeline (see
`docs/wake/amygdala.md` § Training). The **RND novelty predictor trains
online during wake** — every `consume` takes one Adam step on the
predictor against the frozen target, per the design doc. Training scope
is **per-naomi**: each `naomi_id` has its own predictor weights and
optimizer state, and sessions for the same naomi pool experience.
Disable with `NAOMI_AMYG_RND_TRAIN=0` for ablations or reproducible
smoke tests.

## Install

```bash
cd services/amygdala
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

PyTorch is the heaviest dependency. For CPU-only, the default wheel
suffices. For CUDA, install the matching torch wheel first.

## Run

```bash
# real trunk, default port 8081
naomi-amygdala

# mock trunk for development / CI
naomi-amygdala --use-mock-trunk

# pin model + device
naomi-amygdala --trunk-repo RWKV/RWKV7-Goose-World2.9-0.4B-HF --device cuda
```

Or via uvicorn directly:

```bash
NAOMI_AMYG_MOCK_TRUNK=1 \
uvicorn amygdala_service._runtime:app_factory \
  --factory --host 127.0.0.1 --port 8081
```

### Environment variables

| Var | Default | Notes |
|---|---|---|
| `NAOMI_AMYG_MOCK_TRUNK` | `0` | `1` to skip model load |
| `NAOMI_AMYG_TRUNK_REPO` | `RWKV/RWKV7-Goose-World2.9-0.4B-HF` | HF repo |
| `NAOMI_AMYG_HIDDEN_DIM` | `768` | Used by mock trunk; real trunk auto-detects |
| `NAOMI_AMYG_DEVICE` | `cpu` | `cpu`, `cuda`, `cuda:0` |
| `NAOMI_AMYG_HOST` | `127.0.0.1` | |
| `NAOMI_AMYG_PORT` | `8081` | Planner expected on 8080 |
| `NAOMI_AMYG_CHECKPOINT_DIR` | `~/.naomi/amygdala/checkpoints` | Persisted hidden states |
| `NAOMI_AMYG_W_VALENCE` | `0.5` | Interrupt-strength weight (negative valence) |
| `NAOMI_AMYG_W_AROUSAL` | `0.3` | Interrupt-strength weight |
| `NAOMI_AMYG_W_NOVELTY` | `0.2` | Interrupt-strength weight |
| `NAOMI_AMYG_RND_TRAIN` | `1` | Online RND-predictor training on consume |
| `NAOMI_AMYG_RND_LR` | `1e-4` | Adam learning rate for the RND predictor |

## Wire format

All requests carry `X-Naomi-Id: <uuid>` matching the convention in
`inference/src/http.rs`. Bodies are JSON.

### `POST /v1/sessions/open`

Open a fresh session.

```bash
curl -X POST http://127.0.0.1:8081/v1/sessions/open \
  -H "X-Naomi-Id: $NAOMI_ID" \
  -H "Content-Type: application/json" \
  -d '{}'
# {"session_id":"5fa81e44-..."}
```

### `POST /v1/sessions/{session_id}/restore`

Restore a session from a checkpoint blob (as returned by `/checkpoint`'s
`blob_b64`). The supplied `session_id` becomes the restored session's id.

```bash
curl -X POST http://127.0.0.1:8081/v1/sessions/$SID/restore \
  -H "X-Naomi-Id: $NAOMI_ID" \
  -H "Content-Type: application/json" \
  -d "{\"blob_b64\":\"$BLOB\"}"
# {"session_id":"..."}
```

### `POST /v1/sessions/{session_id}/consume`

Feed a batch of rendered events. State advances, no readout returned.

```bash
curl -X POST http://127.0.0.1:8081/v1/sessions/$SID/consume \
  -H "X-Naomi-Id: $NAOMI_ID" \
  -H "Content-Type: application/json" \
  -d '{"events":[
        {"kind":"obs","text":"user said hi"},
        {"kind":"plan","text":"reply with a greeting"}
      ]}'
# {"consumed":2}
```

`kind` is one of `obs`, `plan`, `exec`, `retrieval`, `tool`, `reflect`
(or any string — unknown kinds get a `<kind>` marker).

### `POST /v1/sessions/{session_id}/readout`

Read the four scalars at the current state. Body discriminator matches
`ReadoutKind` in the Rust trait.

```bash
# Input readout (after the cycle's observation tokens are ingested)
curl -X POST http://127.0.0.1:8081/v1/sessions/$SID/readout \
  -H "X-Naomi-Id: $NAOMI_ID" \
  -H "Content-Type: application/json" \
  -d '{"kind":{"kind":"input"}}'
# {"valence":0.04,"arousal":0.51,"novelty":0.50,"interrupt_strength":0.27,
#  "rnd_loss":0.013,"state_hash":"3ab9..."}

# Candidate readout (after a hypothetical action+expected_outcome). NOT
# mutating — the hypothetical text would have been fed via consume only
# if the planner committed.
curl -X POST http://127.0.0.1:8081/v1/sessions/$SID/readout \
  -H "X-Naomi-Id: $NAOMI_ID" \
  -H "Content-Type: application/json" \
  -d '{"kind":{"kind":"candidate","idx":0}}'
```

The shape matches the Rust `ReadoutResponse` — `AmygdalaSignal` flattened
plus `rnd_loss` and `state_hash` (sha256 of the serialized hidden
state).

### `POST /v1/sessions/{session_id}/checkpoint`

Snapshot the hidden state to disk under `NAOMI_AMYG_CHECKPOINT_DIR` and
return both an inline blob and a filesystem ref. Either is sufficient
for `/restore`; the filesystem ref is intended for the orchestrator's
trace-co-located persistence.

```bash
curl -X POST http://127.0.0.1:8081/v1/sessions/$SID/checkpoint \
  -H "X-Naomi-Id: $NAOMI_ID"
# {"blob_b64":"...","blob_ref":"/.../checkpoints/.../...bin",
#  "state_hash":"3ab9..."}
```

### `POST /v1/sessions/{session_id}/close`

Drop the session server-side.

```bash
curl -X POST http://127.0.0.1:8081/v1/sessions/$SID/close \
  -H "X-Naomi-Id: $NAOMI_ID"
# {"closed":true}
```

### `GET /healthz`

```bash
curl http://127.0.0.1:8081/healthz
# {"status":"ok","mock_trunk":false,"hidden_dim":768}
```

## Tests

```bash
pip install -e ".[dev]"
pytest tests/  # forces mock trunk; no network needed
```

## Layout

```
services/amygdala/
├── pyproject.toml
├── README.md
├── src/amygdala_service/
│   ├── __init__.py
│   ├── __main__.py        # python -m amygdala_service
│   ├── _runtime.py        # uvicorn factory binding
│   ├── app.py             # FastAPI app + endpoints
│   ├── cli.py             # CLI entrypoint
│   ├── config.py          # Settings dataclass
│   ├── heads.py           # Valence / Arousal / Interrupt / RND
│   ├── schemas.py         # Pydantic wire models
│   ├── sessions.py        # Per-session state cache + locking
│   └── trunk.py           # Mock + RWKV-7 trunk implementations
└── tests/
    └── test_smoke.py
```

## Notes & deviations

* **0.4B not 0.19B.** Picked the smallest workable polished RWKV-7-World
  checkpoint on Hugging Face. Swap via `--trunk-repo` once the smaller
  variant ships.
* **Candidate readouts are non-mutating.** `consume` is the only state
  mutator. This matches docs/wake/amygdala.md's "hypothetical
  continuation" language; the planner's caller-side pattern is to
  speculatively append candidate text to the rendered stream, take the
  candidate readout, and only `consume` for real if it commits.
* **Interrupt is a learned head plus a derived combination.** The design
  doc presents `interrupt_strength` as a derived linear combo; the trait
  exposes it as a fourth signal. We compute both (the learned head is
  random-init like all heads) and blend 50/50.
* **Valence/arousal/interrupt heads are random-init.** Outputs are
  shape-correct but uncalibrated. Their training is the sleep-side
  pipeline.
* **Per-session lock.** A single `asyncio.Lock` per session serializes
  consume/readout/checkpoint for that session; cross-session traffic
  runs in parallel. A second per-naomi lock guards the RND predictor
  weights (see below) — same-naomi consumes serialize on it, but
  cross-naomi consumes still run in parallel.
* **RND online training, per-naomi.** Each `consume` reports the current
  predictor surprise as the novelty signal (post-trunk, pre-train order)
  and then takes one Adam step on the predictor. Predictor weights and
  optimizer state are keyed by `naomi_id` — sessions for the same Naomi
  share the predictor and pool experience, matching the per-naomi
  adapters story for the planner. Per-session scope was rejected because
  it would re-randomize on every fresh session; global scope was
  rejected because it conflates streams across naomis. The choice
  matches the design doc's "RND predictor weights (updated online during
  wake; checkpointed at nap/sleep)" in `docs/wake/amygdala.md`.
* **Checkpoint blob format.** Checkpoints now wrap the trunk hidden
  state plus the per-naomi RND predictor + optimizer state in a
  versioned envelope (16-byte magic + `torch.save`'d dict). `state_hash`
  remains a fingerprint of the trunk hidden state alone, so existing
  callers comparing hashes are unaffected.
