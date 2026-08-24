#!/usr/bin/env python3
"""Run the ALFWorld ReCAP and HaReCAP experiments."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "experiments" / "alfworld" / "run_sharded.py"
LIBRARY = ROOT / "data" / "alfworld" / "habitual_action_library.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=["recap", "harecap", "react", "cot"], default=["recap", "harecap"])
    parser.add_argument("--task-types", default="1,2,3,4,5,6")
    parser.add_argument("--num-shards", type=int, default=10)
    parser.add_argument("--max-parallel-shards", type=int, default=None)
    parser.add_argument("--episode-timeout-seconds", type=int, default=0)
    parser.add_argument("--support", type=int, default=2)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--skill-library-path", default=str(LIBRARY))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S_alfworld_harecap")
    command = [
        sys.executable,
        str(RUNNER),
        "--run-id",
        run_id,
        "--methods",
        *args.methods,
        "--task-types",
        args.task_types,
        "--num-shards",
        str(args.num_shards),
        "--skill-library-path",
        str(Path(args.skill_library_path).resolve()),
        "--skill-min-support",
        str(args.support),
    ]
    if args.max_parallel_shards is not None:
        command.extend(["--max-parallel-shards", str(args.max_parallel_shards)])
    if args.episode_timeout_seconds:
        command.extend(["--episode-timeout-seconds", str(args.episode_timeout_seconds)])
    if args.dry_run:
        command.append("--dry-run")
    print(" ".join(map(str, command)), flush=True)
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
