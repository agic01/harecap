#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required for the locked ALFWorld environment: https://docs.astral.sh/uv/" >&2
  exit 1
fi

ALFWORLD_DIR="$ROOT_DIR/experiments/alfworld"
uv sync --project "$ALFWORLD_DIR" --python 3.9.6 --locked

ALFWORLD_DATA="$ALFWORLD_DIR/alfworld_data" \
  uv run --project "$ALFWORLD_DIR" alfworld-download --data-dir "$ALFWORLD_DIR/alfworld_data"

echo "ALFWorld environment and data are ready."
echo "Activate it with: source experiments/alfworld/.venv/bin/activate"
