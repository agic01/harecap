#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROBOTOUILLE_DIR="$ROOT_DIR/experiments/robotouille"
cd "$ROBOTOUILLE_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3.10}"
"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

echo "Robotouille environment is ready."
echo "Activate it with: source experiments/robotouille/.venv/bin/activate"
echo "Then copy .env.example to .env and configure the LLM endpoint."
