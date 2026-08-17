import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALFWORLD_ROOT = ROOT / "alfworld-recap"
VENV_SITE_PACKAGES = next((ROOT / "venv" / "lib").glob("python*/site-packages"), None)
ALFWORLD_DEPS = ALFWORLD_ROOT / ".deps"
DEFAULT_HARECAP_LIBRARY = (
    ROOT
    / "data"
    / "frozen_libraries"
    / "alfworld"
    / "frozen_habitual_action_library.json"
)


METHODS = {
    "recap_gv_nl_v1": {
        "kind": "recap",
        "args": ["-a", "goal_verified_nl_v1", "--ctx-len", "128", "--context-token-limit", "30000", "--max-goal-verifier-blocks", "1"],
    },
    "recap": {
        "kind": "recap",
        "args": ["--ctx-len", "128", "--context-token-limit", "30000"],
    },
    "harecap": {
        "kind": "recap",
        "args": ["-a", "harecap", "--ctx-len", "128", "--context-token-limit", "30000"],
    },
    "react": {
        "kind": "react",
        "args": [],
    },
    "cot": {
        "kind": "act",
        "args": ["--method-name", "cot"],
    },
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def build_env() -> dict:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["ALFWORLD_DATA"] = str(ALFWORLD_ROOT / "alfworld_data")
    env.setdefault("LLM_CONTEXT_TOKEN_LIMIT", "30000")
    env.setdefault("LLM_MAX_TOKENS", "2048")
    env.setdefault("LLM_TEMPERATURE", "0.0")
    env.setdefault("LLM_TOP_P", "0.8")
    env.setdefault("LLM_PRESENCE_PENALTY", "1.5")
    env.setdefault("LLM_TOP_K", "20")
    paths = [
        str(path)
        for path in (VENV_SITE_PACKAGES, ALFWORLD_DEPS, ALFWORLD_ROOT, ROOT)
        if path is not None and Path(path).exists()
    ]
    existing = env.get("PYTHONPATH")
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def command_for(
    method: str,
    output_dir: Path,
    shard_index: int,
    num_shards: int,
    task_types: str,
    episode_timeout_seconds: int = 0,
) -> list[str]:
    spec = METHODS[method]
    common = [
        "--task-types",
        task_types,
        "--num-shards",
        str(num_shards),
        "--shard-index",
        str(shard_index),
        "--output-dir",
        str(output_dir),
    ]
    if episode_timeout_seconds and episode_timeout_seconds > 0 and spec["kind"] == "recap":
        common.extend(["--episode-timeout-seconds", str(episode_timeout_seconds)])
    if spec["kind"] == "recap":
        return [
            sys.executable,
            "main.py",
            "base_config.yaml",
            *spec["args"],
            *common,
        ]
    if spec["kind"] == "react":
        return [
            sys.executable,
            "react_alfworld/react.py",
            "react_alfworld/base_config_react.yaml",
            *spec["args"],
            *common,
        ]
    return [
        sys.executable,
        "act_alfworld/act.py",
        "act_alfworld/base_config_react.yaml",
        *spec["args"],
        *common,
    ]


def start_shard(
    method: str,
    method_dir: Path,
    shard_index: int,
    num_shards: int,
    task_types: str,
    episode_timeout_seconds: int = 0,
):
    shard_dir = method_dir / "shards" / f"shard_{shard_index:03d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = method_dir / f"shard_{shard_index:03d}.stdout.log"
    cmd = command_for(method, shard_dir, shard_index, num_shards, task_types, episode_timeout_seconds)
    stdout_file = stdout_path.open("a", encoding="utf-8")
    print(f"[{now_utc()}] starting {method}/shard_{shard_index:03d}: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=ALFWORLD_ROOT,
        env=build_env(),
        stdout=stdout_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc, stdout_file, stdout_path


def shard_counts(method_dir: Path, num_shards: int) -> list[int]:
    counts = []
    for shard_index in range(num_shards):
        episodes_path = method_dir / "shards" / f"shard_{shard_index:03d}" / "episodes.jsonl"
        counts.append(len(read_jsonl(episodes_path)))
    return counts


def merge_method(method: str, method_dir: Path, num_shards: int, task_types: list[int]) -> dict:
    records: dict[int, dict] = {}
    for shard_index in range(num_shards):
        episodes_path = method_dir / "shards" / f"shard_{shard_index:03d}" / "episodes.jsonl"
        for record in read_jsonl(episodes_path):
            records[int(record["episode_id"])] = record
    ordered = [records[key] for key in sorted(records)]
    episodes_path = method_dir / "episodes.jsonl"
    with episodes_path.open("w", encoding="utf-8") as writer:
        for record in ordered:
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
    by_task: dict[str, dict] = {}
    success = 0.0
    for record in ordered:
        task_label = str(record.get("task_label", "unknown"))
        item = by_task.setdefault(task_label, {"episodes": 0, "success": 0.0, "accuracy": 0.0})
        item["episodes"] += 1
        reward = float(record.get("reward", 0.0))
        item["success"] += reward
        success += reward
    for item in by_task.values():
        item["accuracy"] = item["success"] / item["episodes"] if item["episodes"] else 0.0
    summary = {
        "method": method,
        "model": os.getenv("LLM_MODEL", ""),
        "task_types": task_types,
        "episodes": len(ordered),
        "success": success,
        "accuracy": success / len(ordered) if ordered else 0.0,
        "by_task": by_task,
        "episodes_path": str(episodes_path.relative_to(ALFWORLD_ROOT)),
        "sharded": True,
        "num_shards": num_shards,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (method_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_method(
    method: str,
    run_dir: Path,
    num_shards: int,
    max_parallel: int,
    task_types: str,
    dry_run: bool,
    episode_timeout_seconds: int,
) -> dict:
    method_dir = run_dir / method
    method_dir.mkdir(parents=True, exist_ok=True)
    running = {}
    pending = list(range(num_shards))
    return_codes = {}
    logs = {}
    if dry_run:
        for shard_index in pending:
            print(" ".join(command_for(method, method_dir / "shards" / f"shard_{shard_index:03d}", shard_index, num_shards, task_types, episode_timeout_seconds)))
        return {}
    last_progress = 0.0
    while pending or running:
        while pending and len(running) < max_parallel:
            shard_index = pending.pop(0)
            proc, stdout_file, stdout_path = start_shard(
                method,
                method_dir,
                shard_index,
                num_shards,
                task_types,
                episode_timeout_seconds,
            )
            running[shard_index] = (proc, stdout_file)
            logs[shard_index] = stdout_path
        finished = []
        for shard_index, (proc, stdout_file) in running.items():
            return_code = proc.poll()
            if return_code is None:
                continue
            stdout_file.close()
            return_codes[shard_index] = int(return_code)
            finished.append(shard_index)
            print(f"[{now_utc()}] finished {method}/shard_{shard_index:03d}: rc={return_code}", flush=True)
        for shard_index in finished:
            del running[shard_index]
        now = time.time()
        if now - last_progress >= 30:
            counts = shard_counts(method_dir, num_shards)
            print(f"[{now_utc()}] {method}: shards={counts}, total={sum(counts)}", flush=True)
            last_progress = now
        if pending or running:
            time.sleep(5)
    summary = merge_method(method, method_dir, num_shards, [int(item) for item in task_types.split(",") if item])
    summary["return_codes"] = return_codes
    summary["stdout_logs"] = {str(index): str(path.relative_to(ROOT)) for index, path in logs.items()}
    summary["episode_timeout_seconds"] = episode_timeout_seconds
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ALFWorld experiments with episode shards.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--methods", nargs="+", default=["recap_gv_nl_v1", "recap", "react"], choices=sorted(METHODS))
    parser.add_argument("--task-types", default="1,2,3,4,5,6")
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--max-parallel-shards", type=int, default=None)
    parser.add_argument("--episode-timeout-seconds", type=int, default=0)
    parser.add_argument(
        "--skill-library-path",
        default=str(DEFAULT_HARECAP_LIBRARY),
        help="Frozen ALFWorld habitual-action library used by the harecap method.",
    )
    parser.add_argument("--skill-min-support", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    max_parallel = args.max_parallel_shards or args.num_shards
    if "harecap" in args.methods:
        skill_library = Path(args.skill_library_path).expanduser()
        if not skill_library.is_absolute():
            skill_library = ROOT / skill_library
        skill_library = skill_library.resolve()
        if not skill_library.exists():
            raise FileNotFoundError(f"Frozen HaReCAP library not found: {skill_library}")
        os.environ["HARECAP_ENABLED"] = "1"
        os.environ["HARECAP_SKILL_LIBRARY"] = str(skill_library)
        os.environ["HARECAP_MIN_SUPPORT"] = str(args.skill_min_support)
    run_id = args.run_id or f"alfworld_qwen35_sharded_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = ALFWORLD_ROOT / "outputs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": run_id,
        "created_at": now_utc(),
        "runner": "tools/run_alfworld_sharded_experiments.py",
        "methods": args.methods,
        "task_types": args.task_types,
        "num_shards": args.num_shards,
        "max_parallel_shards": max_parallel,
        "episode_timeout_seconds": args.episode_timeout_seconds,
        "skill_library_path": os.environ.get("HARECAP_SKILL_LIBRARY"),
        "skill_min_support": args.skill_min_support,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    summaries = {}
    overall_return_code = 0
    for method in args.methods:
        summary = run_method(
            method,
            run_dir,
            args.num_shards,
            max_parallel,
            args.task_types,
            args.dry_run,
            args.episode_timeout_seconds,
        )
        summaries[method] = summary
        return_codes = summary.get("return_codes", {}) if isinstance(summary, dict) else {}
        if return_codes and max(return_codes.values()) != 0:
            overall_return_code = max(return_codes.values())
            break
    (run_dir / "combined_summary.json").write_text(
        json.dumps({"run_id": run_id, "summaries": summaries, "updated_at": now_utc()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[{now_utc()}] run dir: {run_dir}", flush=True)
    return overall_return_code


if __name__ == "__main__":
    raise SystemExit(main())
