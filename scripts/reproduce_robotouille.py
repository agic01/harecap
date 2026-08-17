#!/usr/bin/env python3
"""Run the paper-style Robotouille HaReCAP evaluation with frozen rules."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "data/frozen_libraries/robotouille/frozen_leaf_reflex_library.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=["synchronous", "asynchronous"], default=["synchronous", "asynchronous"])
    parser.add_argument("--num-shards", type=int, default=10)
    parser.add_argument("--max-parallel-shards", type=int, default=None)
    parser.add_argument("--support", type=int, default=2)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--task-indices", default=None)
    parser.add_argument("--episode-timeout-seconds", type=int, default=0)
    parser.add_argument("--skill-library-path", default=str(LIBRARY))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S") + f"_harecap_s{args.support}"
    overall = 0
    for split in args.splits:
        command = [
            sys.executable,
            "tools/run_robotouille_sharded_recap_skill.py",
            "--run-id",
            run_id,
            "--split",
            split,
            "--num-shards",
            str(args.num_shards),
            "--skill-library-path",
            str(Path(args.skill_library_path).resolve()),
            "--skill-min-execute-support",
            str(args.support),
        ]
        if args.max_parallel_shards is not None:
            command.extend(["--max-parallel-shards", str(args.max_parallel_shards)])
        if args.task_indices:
            command.extend(["--task-indices", args.task_indices])
        if args.episode_timeout_seconds:
            command.extend(["--episode-timeout-seconds", str(args.episode_timeout_seconds)])
        if args.dry_run:
            command.append("--dry-run")
        print(" ".join(map(str, command)), flush=True)
        rc = subprocess.run(command, cwd=ROOT, check=False).returncode
        overall = max(overall, rc)
        if rc and not args.dry_run:
            break
    return overall


if __name__ == "__main__":
    raise SystemExit(main())
