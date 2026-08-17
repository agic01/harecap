#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required for the locked ALFWorld environment: https://docs.astral.sh/uv/" >&2
  exit 1
fi

uv sync --project alfworld-recap --python 3.9.6 --locked

ALFWORLD_DATA="$ROOT_DIR/alfworld-recap/alfworld_data" \
  uv run --project alfworld-recap alfworld-download --data-dir "$ROOT_DIR/alfworld-recap/alfworld_data"

echo "ALFWorld environment and data are ready."
echo "Activate it with: source alfworld-recap/.venv/bin/activate"
