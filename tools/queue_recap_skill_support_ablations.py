#!/usr/bin/env python3
"""Queue compact HaReCAP support-threshold ablations.

The queue waits for the currently running support-5 tmux experiments to finish,
then runs support thresholds sequentially.  Within each threshold, synchronous
and asynchronous splits run concurrently, matching the full experiment layout.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY = (
    ROOT
    / "data"
    / "frozen_libraries"
    / "robotouille"
    / "frozen_leaf_reflex_library.json"
)
DEFAULT_WAIT_SESSIONS = ["harecap-skill-sync10", "harecap-skill-async25"]
DEFAULT_SUPPORTS = [1, 2, 4, 6, 8, 10]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def tmux_session_exists(name: str) -> bool:
    return subprocess.run(
        ["tmux", "has-session", "-t", name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def wait_for_sessions(names: list[str], poll_seconds: int) -> None:
    while True:
        active = [name for name in names if tmux_session_exists(name)]
        if not active:
            return
        print(f"[{now()}] waiting for existing experiments: {active}", flush=True)
        time.sleep(poll_seconds)


def start_split(
    support: int,
    split: str,
    shards: int,
    library: Path,
    runner: Path,
    run_id_prefix: str,
    extra_overrides: list[str],
) -> subprocess.Popen:
    suffix = "sync10" if split == "synchronous" else "async25"
    run_id = f"{run_id_prefix}_support{support}_{suffix}_full"
    cmd = [
        sys.executable,
        str(runner),
        "--run-id",
        run_id,
        "--split",
        split,
        "--num-shards",
        str(shards),
        "--max-parallel-shards",
        str(shards),
        "--skill-library-path",
        str(library),
        "--skill-min-execute-support",
        str(support),
    ]
    if extra_overrides:
        cmd.extend(["--extra-overrides", *extra_overrides])
    print(f"[{now()}] starting support={support} split={split}: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd, cwd=ROOT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supports", nargs="+", type=int, default=DEFAULT_SUPPORTS)
    parser.add_argument("--skill-library-path", default=str(DEFAULT_LIBRARY))
    parser.add_argument("--wait-sessions", nargs="*", default=DEFAULT_WAIT_SESSIONS)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--sync-shards", type=int, default=10)
    parser.add_argument("--async-shards", type=int, default=25)
    parser.add_argument("--runner", default=str(ROOT / "tools" / "run_robotouille_sharded_recap_skill_compact.py"))
    parser.add_argument("--run-id-prefix", default="harecap_support_ablation")
    parser.add_argument("--extra-overrides", nargs="*", default=[])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    library = Path(args.skill_library_path).expanduser()
    if not library.is_absolute():
        library = ROOT / library
    library = library.resolve()
    if not library.exists():
        raise FileNotFoundError(f"Skill library not found: {library}")
    runner = Path(args.runner).expanduser()
    if not runner.is_absolute():
        runner = ROOT / runner
    runner = runner.resolve()
    wait_for_sessions(list(args.wait_sessions), args.poll_seconds)
    failures: list[tuple[int, str, int]] = []
    for support in args.supports:
        procs = [
            (
                "synchronous",
                start_split(
                    support,
                    "synchronous",
                    args.sync_shards,
                    library,
                    runner,
                    args.run_id_prefix,
                    list(args.extra_overrides),
                ),
            ),
            (
                "asynchronous",
                start_split(
                    support,
                    "asynchronous",
                    args.async_shards,
                    library,
                    runner,
                    args.run_id_prefix,
                    list(args.extra_overrides),
                ),
            ),
        ]
        for split, proc in procs:
            rc = proc.wait()
            print(f"[{now()}] finished support={support} split={split}: rc={rc}", flush=True)
            if rc != 0:
                failures.append((support, split, rc))
        if failures:
            print(f"[{now()}] stopping queue after failure: {failures}", flush=True)
            return max(rc for _, _, rc in failures)
    print(f"[{now()}] support ablation queue completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
