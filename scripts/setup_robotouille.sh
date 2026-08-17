#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3.10}"
"$PYTHON_BIN" -m venv .venv-robotouille
source .venv-robotouille/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-robotouille.lock.txt

echo "Robotouille environment is ready."
echo "Activate it with: source .venv-robotouille/bin/activate"
echo "Then copy .env.example to .env and configure the LLM endpoint."

