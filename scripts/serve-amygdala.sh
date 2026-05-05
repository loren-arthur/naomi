#!/usr/bin/env bash
# Start the amygdala trunk service.
#
# Reads NAOMI_AMYG_* env vars (see services/amygdala/README.md). By
# default the real RWKV-7 trunk loads from HF; pass --mock for the
# placeholder trunk used in CI / quick smoke runs.
set -euo pipefail

cd "$(dirname "$0")/../services/amygdala"

if [[ ! -d .venv ]]; then
  echo ">>> creating venv + installing"
  python -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install -e ".[dev]"
else
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

PORT="${NAOMI_AMYG_PORT:-8081}"
DEVICE="${NAOMI_AMYG_DEVICE:-cuda}"

EXTRA=()
if [[ "${1:-}" == "--mock" ]]; then
  EXTRA+=(--use-mock-trunk)
  shift || true
fi

echo ">>> naomi-amygdala on :$PORT (device=$DEVICE)"
exec naomi-amygdala --device "$DEVICE" --port "$PORT" "${EXTRA[@]}" "$@"
