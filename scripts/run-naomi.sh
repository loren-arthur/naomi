#!/usr/bin/env bash
# Run the orchestrator binary, wired to whichever servers are up.
#
# Each backend (planner, embedder, amygdala) is independently switchable
# between the in-process stub and a real HTTP server. By default this
# script targets a real amygdala and a real planner on their canonical
# local ports, with the embedder still stubbed (no embedder server yet).
#
# Override URLs via env or by passing --planner-url/--embedder-url/
# --amygdala-url through to the binary. Pass --all-stub to use stubs
# for everything (no servers needed).
set -euo pipefail

cd "$(dirname "$0")/.."

PLANNER_URL="${NAOMI_PLANNER_URL:-http://127.0.0.1:8000}"
PLANNER_MODEL="${NAOMI_PLANNER_MODEL:-Qwen/Qwen3-14B}"
AMYGDALA_URL="${NAOMI_AMYGDALA_URL:-http://127.0.0.1:8081}"
DATA_DIR="${NAOMI_DATA_DIR:-./naomi-data}"

ARGS=(--data-dir "$DATA_DIR")
if [[ "${1:-}" == "--all-stub" ]]; then
  echo ">>> all stubs (no servers needed)"
  shift
else
  ARGS+=(
    --planner-url "$PLANNER_URL"
    --planner-model "$PLANNER_MODEL"
    --amygdala-url "$AMYGDALA_URL"
  )
  if [[ -n "${NAOMI_PLANNER_BEARER:-}" ]]; then
    ARGS+=(--planner-bearer "$NAOMI_PLANNER_BEARER")
  fi
  if [[ -n "${NAOMI_EMBEDDER_URL:-}" ]]; then
    ARGS+=(
      --embedder-url "$NAOMI_EMBEDDER_URL"
      --embedder-model "${NAOMI_EMBEDDER_MODEL:-BAAI/bge-m3}"
    )
  fi
fi

echo ">>> cargo run --release -p naomi-orchestrator --bin naomi -- ${ARGS[*]} $*"
exec cargo run --release -p naomi-orchestrator --bin naomi -- "${ARGS[@]}" "$@"
