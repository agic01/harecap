#!/usr/bin/env python3
"""Run one ALFWorld HaReCAP episode with the bundled frozen library."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALFWORLD_ROOT = ROOT / "alfworld-recap"
LIBRARY = ROOT / "data/frozen_libraries/alfworld/frozen_habitual_action_library.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--task-types", default="1")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.output_dir) if args.output_dir else ALFWORLD_ROOT / "outputs" / "smoke" / time.strftime("%Y%m%d_%H%M%S_harecap")
    command = [
        sys.executable,
        "main.py",
        "base_config.yaml",
        "-a",
        "harecap",
        "--task-types",
        args.task_types,
        "--max-games",
        "1",
        "--ctx-len",
        "128",
        "--context-token-limit",
        "30000",
        "--output-dir",
        str(output_dir.resolve()),
    ]
    print(" ".join(map(str, command)))
    if args.dry_run:
        return 0
    if not (ROOT / ".env").exists():
        raise SystemExit("Missing .env. Copy .env.example to .env and configure the LLM endpoint.")
    data_dir = ALFWORLD_ROOT / "alfworld_data"
    if not data_dir.exists():
        raise SystemExit("ALFWorld data is missing. Run scripts/setup_alfworld.sh or setup_alfworld.ps1 first.")
    env = os.environ.copy()
    env.update(
        {
            "ALFWORLD_DATA": str(data_dir),
            "HARECAP_ENABLED": "1",
            "HARECAP_SKILL_LIBRARY": str(LIBRARY),
            "HARECAP_MIN_SUPPORT": "2",
        }
    )
    return subprocess.run(command, cwd=ALFWORLD_ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

