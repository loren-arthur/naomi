#!/usr/bin/env bash
# End-to-end integration test: Rust binary <HTTP> Python amygdala service.
#
# Catches the class of bug that mock-trunk Python tests and stub-only
# Rust tests can't see — HTTP wire-format drift, real-model integration,
# orchestrator wiring against a real backend.
#
# By default uses the mock trunk for speed. Set NAOMI_AMYG_E2E=1 to
# exercise the real RWKV-7 trunk too (downloads ~2GB on first run).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${NAOMI_INTEGRATION_AMYG_PORT:-8281}"
DATA_DIR="$(mktemp -d -t naomi-integration-XXXX)"
LOG_DIR="$(mktemp -d -t naomi-integration-logs-XXXX)"
TRUNK_FLAG="--use-mock-trunk"

if [[ "${NAOMI_AMYG_E2E:-0}" == "1" ]]; then
  TRUNK_FLAG=""
  echo ">>> NAOMI_AMYG_E2E=1 — using real RWKV-7 trunk (slow first run)"
fi

cleanup() {
  echo ">>> cleanup: stopping amygdala"
  if [[ -n "${AMYG_PID:-}" ]] && kill -0 "$AMYG_PID" 2>/dev/null; then
    kill "$AMYG_PID" 2>/dev/null || true
    wait "$AMYG_PID" 2>/dev/null || true
  fi
  echo ">>> data_dir: $DATA_DIR"
  echo ">>> log_dir: $LOG_DIR"
}
trap cleanup EXIT

# --- 1) build the binary -------------------------------------------------
echo ">>> building naomi binary"
cargo build --quiet -p naomi-orchestrator --bin naomi

# --- 2) start the amygdala in the background ----------------------------
echo ">>> starting amygdala on port $PORT (trunk: $([[ -z "$TRUNK_FLAG" ]] && echo real || echo mock))"
cd "$ROOT/services/amygdala"
if [[ ! -d .venv ]]; then
  echo "ERROR: services/amygdala/.venv not found. Run ./scripts/serve-amygdala.sh once to set up." >&2
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate
NAOMI_AMYG_PORT="$PORT" \
NAOMI_AMYG_HOST=127.0.0.1 \
NAOMI_AMYG_DEVICE="${NAOMI_AMYG_DEVICE:-cpu}" \
NAOMI_AMYG_HIDDEN_DIM=128 \
naomi-amygdala $TRUNK_FLAG > "$LOG_DIR/amygdala.log" 2>&1 &
AMYG_PID=$!

# Wait for /healthz.
echo -n ">>> waiting for healthz "
for i in {1..60}; do
  if curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then
    echo "ok"
    break
  fi
  echo -n "."
  sleep 1
  if ! kill -0 "$AMYG_PID" 2>/dev/null; then
    echo
    echo "ERROR: amygdala died during startup. Tail of log:" >&2
    tail -40 "$LOG_DIR/amygdala.log" >&2
    exit 1
  fi
done

# --- 3) run the binary, pipe one chat line ------------------------------
cd "$ROOT"
BUDGET="${NAOMI_INTEGRATION_BUDGET_S:-12}"
echo ">>> running binary against amygdala (${BUDGET}s budget)"
printf "hello naomi, integration test speaking\n" | timeout "$BUDGET" \
  ./target/debug/naomi \
    --data-dir "$DATA_DIR" \
    --amygdala-url "http://127.0.0.1:$PORT" \
  > "$LOG_DIR/naomi.stdout" 2> "$LOG_DIR/naomi.stderr" || true

# --- 4) inspect the trace -----------------------------------------------
TRACE_FILE="$(ls -1 "$DATA_DIR"/events/*.jsonl 2>/dev/null | head -1 || true)"
if [[ -z "$TRACE_FILE" ]]; then
  echo "FAIL: no trace file written" >&2
  echo "stderr tail:" >&2
  tail -40 "$LOG_DIR/naomi.stderr" >&2
  exit 1
fi
echo ">>> trace: $TRACE_FILE ($(wc -l < "$TRACE_FILE") events)"

# --- 5) assert structure ------------------------------------------------
echo ">>> asserting expected event sequence"
python - <<EOF
import json
import sys

required_types = {"Observation", "NeuromodSnapshot", "AmygdalaReadout", "CycleEnd"}
seen = set()
amyg_states = []
errors = []

with open("$TRACE_FILE") as f:
    for line in f:
        e = json.loads(line)
        seen.add(e["type"])
        if e["type"] == "AmygdalaReadout":
            amyg_states.append(e["data"]["state_hash"])

missing = required_types - seen
if missing:
    errors.append(f"missing event types: {sorted(missing)}")

# State hash should not be the stub's literal "stub" — we hit a real backend.
if any(h == "stub" for h in amyg_states):
    errors.append("amygdala readouts have state_hash='stub' — request didn't reach the service")

if not amyg_states:
    errors.append("no amygdala readouts at all")

if errors:
    print("FAIL:")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)

print(f"OK: {len(seen)} event types, {len(amyg_states)} amygdala readouts")
EOF

echo ">>> integration test PASSED"
