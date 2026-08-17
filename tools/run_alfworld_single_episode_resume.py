#!/usr/bin/env python3
"""Run selected ALFWorld episode ids as independent one-episode shards.

The normal ALFWorld runner processes each shard sequentially. When an episode
gets stuck, later episodes in that shard are blocked. This helper runs explicit
episode ids independently by using ``--num-shards 134`` and
``--shard-index episode_id-1``. Each episode writes to a temporary directory and
is merged back into the original sharded output after the process exits.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from run_alfworld_sharded_experiments import (
    ALFWORLD_ROOT,
    ROOT,
    build_env,
    command_for,
    merge_method,
    now_utc,
    read_jsonl,
)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def append_unique_episode(target_path: Path, record: dict) -> bool:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    episode_id = int(record["episode_id"])
    existing = read_jsonl(target_path)
    if any(int(item.get("episode_id", -1)) == episode_id for item in existing):
        return False
    with target_path.open("a", encoding="utf-8") as writer:
        writer.write(json.dumps(record, ensure_ascii=False) + "\n")
    return True


def start_episode(method: str, method_dir: Path, episode_id: int, task_types: str):
    temp_dir = method_dir / "single_episode_resume" / f"episode_{episode_id:03d}"
    temp_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = temp_dir / "stdout.log"
    cmd = command_for(method, temp_dir, episode_id - 1, 134, task_types)
    stdout_file = stdout_path.open("a", encoding="utf-8")
    print(f"[{now_utc()}] starting {method}/episode_{episode_id:03d}: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=ALFWORLD_ROOT,
        env=build_env(),
        stdout=stdout_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc, stdout_file, temp_dir, stdout_path


def run(args: argparse.Namespace) -> int:
    method_dir = ALFWORLD_ROOT / "outputs" / args.run_id / args.method
    method_dir.mkdir(parents=True, exist_ok=True)
    episode_ids = [int(item) for item in args.episode_ids]
    manifest = {
        "created_at": now_utc(),
        "runner": "tools/run_alfworld_single_episode_resume.py",
        "run_id": args.run_id,
        "method": args.method,
        "episode_ids": episode_ids,
        "max_parallel": args.max_parallel,
        "task_types": args.task_types,
    }
    write_json(method_dir / "single_episode_resume" / "manifest.json", manifest)
    pending = list(episode_ids)
    running: dict[int, tuple[subprocess.Popen, object, Path, Path]] = {}
    return_codes: dict[int, int] = {}
    merged: dict[int, str] = {}
    last_progress = 0.0
    while pending or running:
        while pending and len(running) < args.max_parallel:
            episode_id = pending.pop(0)
            proc, stdout_file, temp_dir, stdout_path = start_episode(args.method, method_dir, episode_id, args.task_types)
            running[episode_id] = (proc, stdout_file, temp_dir, stdout_path)
        finished: list[int] = []
        for episode_id, (proc, stdout_file, temp_dir, stdout_path) in running.items():
            rc = proc.poll()
            if rc is None:
                continue
            stdout_file.close()
            return_codes[episode_id] = int(rc)
            records = read_jsonl(temp_dir / "episodes.jsonl")
            record = next((item for item in records if int(item.get("episode_id", -1)) == episode_id), None)
            if record:
                original_shard = (episode_id - 1) % 10
                target = method_dir / "shards" / f"shard_{original_shard:03d}" / "episodes.jsonl"
                appended = append_unique_episode(target, record)
                merged[episode_id] = str(target.relative_to(ROOT)) if appended else "already_present"
                print(
                    f"[{now_utc()}] finished {args.method}/episode_{episode_id:03d}: "
                    f"rc={rc} success={record.get('success')} merged={appended}",
                    flush=True,
                )
            else:
                print(
                    f"[{now_utc()}] finished {args.method}/episode_{episode_id:03d}: "
                    f"rc={rc} but no record found in {temp_dir / 'episodes.jsonl'}",
                    flush=True,
                )
            finished.append(episode_id)
        for episode_id in finished:
            del running[episode_id]
        now = time.time()
        if now - last_progress >= 30:
            print(
                f"[{now_utc()}] {args.method}: pending={len(pending)} "
                f"running={sorted(running)} merged={sorted(merged)}",
                flush=True,
            )
            last_progress = now
        if pending or running:
            time.sleep(5)
    summary = merge_method(args.method, method_dir, 10, [int(item) for item in args.task_types.split(",") if item])
    write_json(
        method_dir / "single_episode_resume" / "summary.json",
        {
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "return_codes": return_codes,
            "merged": merged,
            "summary": summary,
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return max(return_codes.values()) if return_codes else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--method", choices=["recap", "harecap"], required=True)
    parser.add_argument("--episode-ids", nargs="+", required=True)
    parser.add_argument("--max-parallel", type=int, default=12)
    parser.add_argument("--task-types", default="1,2,3,4,5,6")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
