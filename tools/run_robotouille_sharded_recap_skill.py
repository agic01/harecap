#!/usr/bin/env python3
"""Run ReCAP-Skill Robotouille evaluations with balanced episode shards."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VENV_SITE_PACKAGES = next((ROOT / "venv" / "lib").glob("python*/site-packages"), None)
if VENV_SITE_PACKAGES is not None:
    sys.path.insert(0, str(VENV_SITE_PACKAGES))

from omegaconf import OmegaConf  # noqa: E402
from run_recap_paper_deepseek import (  # noqa: E402
    PYTHON,
    aggregate_usage,
    read_results,
    run_capture,
    summarize_results,
    summarize_stdout,
    write_json,
)
from utils.llm_provider import get_default_llm_model, get_openai_base_url, load_local_env  # noqa: E402


RUN_ROOT = ROOT / "outputs" / "recap_skill"
DEFAULT_FROZEN_SKILL_LIBRARY = (
    ROOT
    / "data"
    / "frozen_libraries"
    / "robotouille"
    / "frozen_leaf_reflex_library.json"
)
SPLITS = {
    "synchronous": "ReAct/paper_deepseek/synchronous.yaml",
    "asynchronous": "ReAct/paper_deepseek/asynchronous.yaml",
}


BASE_OVERRIDES = [
    "evaluation.ablation=recap_skill",
    "llm.memory.mode=recap_skill",
    "llm.memory.enabled=false",
    "llm.memory.inject_memory_context=false",
    "+llm.memory.skill_enabled=true",
    "+llm.memory.skill_min_confidence=0.55",
    "llm.memory.max_think_chars=900",
    "llm.memory.max_subtasks=0",
    "llm.api.max_tokens=2048",
    "llm.context_token_limit=30000",
    "llm.api.timeout=300",
]
QWEN_TOKENIZER_PATHS = {}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_base_url() -> str | None:
    base_url = get_openai_base_url()
    if not base_url:
        return None
    parsed = urlparse(base_url)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return base_url


def load_split_config(split: str) -> dict:
    path = ROOT / "conf" / "experiments" / f"{SPLITS[split]}"
    cfg = OmegaConf.load(path)
    return OmegaConf.to_container(cfg, resolve=False)


def episode_rows(results: dict) -> dict:
    return {
        key: value
        for key, value in results.items()
        if isinstance(value, dict) and {"done", "steps", "max_steps"} <= set(value)
    }


def parse_task_indices(raw: str | None) -> set[int] | None:
    if not raw:
        return None
    return {int(item.strip()) for item in raw.split(",") if item.strip()}


def build_episodes(split: str, task_indices: set[int] | None = None) -> list[dict]:
    cfg = load_split_config(split)
    evaluation = cfg["evaluation"]
    environment_names = list(evaluation["environment_names"])
    optimal_steps = list(evaluation["optimal_steps"])
    testing_seeds = list(evaluation["testing_seeds"])
    episodes = []
    ordinal = 0
    for task_index, (environment_name, horizon) in enumerate(zip(environment_names, optimal_steps)):
        for seed in testing_seeds:
            selected = task_indices is None or task_index in task_indices
            weight = float(horizon)
            if split == "asynchronous":
                weight *= 1.0 + 0.08 * task_index
                if task_index >= 8:
                    weight *= 1.20
            if selected:
                episodes.append(
                    {
                        "ordinal": ordinal,
                        "environment_name": environment_name,
                        "seed": seed,
                        "task_index": task_index,
                        "horizon": horizon,
                        "weight": weight,
                    }
                )
            ordinal += 1
    return episodes


def balanced_partition(split: str, num_shards: int, task_indices: set[int] | None = None) -> list[dict]:
    episodes = build_episodes(split, task_indices)
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if not episodes:
        raise ValueError("No episodes selected")
    target_base = len(episodes) // num_shards
    target_extra = len(episodes) % num_shards
    max_counts = [target_base + (1 if index < target_extra else 0) for index in range(num_shards)]
    shards = [
        {"shard_index": index, "episodes": [], "load": 0.0, "max_count": max_counts[index]}
        for index in range(num_shards)
    ]
    for episode in sorted(episodes, key=lambda item: (-item["weight"], item["ordinal"])):
        candidates = [shard for shard in shards if len(shard["episodes"]) < shard["max_count"]]
        shard = min(candidates, key=lambda item: (item["load"], len(item["episodes"]), item["shard_index"]))
        shard["episodes"].append(episode)
        shard["load"] += episode["weight"]
    for shard in shards:
        shard["episodes"].sort(key=lambda item: item["ordinal"])
        shard["episode_indices"] = [item["ordinal"] for item in shard["episodes"]]
        shard["load"] = round(shard["load"], 3)
    return shards


def merged_results_from_shards(split_dir: Path, num_shards: int) -> dict:
    merged = {}
    for shard_index in range(num_shards):
        shard_results = read_results(
            split_dir / "shards" / f"shard_{shard_index:03d}" / "evaluation" / "results.json"
        )
        merged.update(episode_rows(shard_results))
    summary = summarize_results(merged)
    merged["accuracy"] = summary["accuracy"]
    merged["average_steps"] = summary["average_steps"]
    return merged


def build_env(split_dir: Path, shard_index: int) -> dict:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["RECAP_MATRIX_LOG_DIR"] = str(split_dir / "matrix_logs" / f"shard_{shard_index:03d}")
    env.setdefault("SDL_VIDEODRIVER", "dummy")
    env.setdefault("SDL_AUDIODRIVER", "dummy")
    env.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    model_name = get_default_llm_model().lower()
    for model_key, tokenizer_path in QWEN_TOKENIZER_PATHS.items():
        if model_key in model_name and tokenizer_path.exists():
            env.setdefault("QWEN_TOKENIZER_PATH", str(tokenizer_path))
            break
    if VENV_SITE_PACKAGES is not None:
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(VENV_SITE_PACKAGES) if not existing else f"{VENV_SITE_PACKAGES}{os.pathsep}{existing}"
    return env


def start_shard(
    split: str,
    split_dir: Path,
    shard: dict,
    frozen_library_path: Path,
    overrides: list[str],
) -> tuple[subprocess.Popen, object, Path, Path]:
    shard_index = int(shard["shard_index"])
    shard_dir = split_dir / "shards" / f"shard_{shard_index:03d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = split_dir / f"shard_{shard_index:03d}.stdout.log"
    indices = ",".join(str(index) for index in shard["episode_indices"])
    cmd = [
        str(PYTHON),
        "main.py",
        f"+experiments={SPLITS[split]}",
        f"hydra.run.dir={shard_dir}",
        f"+evaluation.episode_indices=[{indices}]",
        f"llm.memory.raw_event_run_id=recap_skill_{split}_shard_{shard_index:03d}",
        *overrides,
    ]
    stdout_file = stdout_path.open("a", encoding="utf-8")
    print(
        f"[{now_utc()}] starting recap_skill/{split}/shard_{shard_index:03d} "
        f"indices={shard['episode_indices']} load={shard['load']} frozen_library={frozen_library_path}: {' '.join(cmd)}",
        flush=True,
    )
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=build_env(split_dir, shard_index),
        stdout=stdout_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc, stdout_file, shard_dir, stdout_path


def start_episode(
    split: str,
    split_dir: Path,
    shard: dict,
    episode: dict,
    frozen_library_path: Path,
    overrides: list[str],
) -> tuple[subprocess.Popen, object, Path, Path]:
    shard_index = int(shard["shard_index"])
    ordinal = int(episode["ordinal"])
    episode_dir = split_dir / "shards" / f"shard_{shard_index:03d}" / "episodes" / f"episode_{ordinal:03d}"
    episode_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = split_dir / f"shard_{shard_index:03d}_episode_{ordinal:03d}.stdout.log"
    cmd = [
        str(PYTHON),
        "main.py",
        f"+experiments={SPLITS[split]}",
        f"hydra.run.dir={episode_dir}",
        f"+evaluation.episode_indices=[{ordinal}]",
        f"llm.memory.raw_event_run_id=recap_skill_{split}_shard_{shard_index:03d}_episode_{ordinal:03d}",
        *overrides,
    ]
    stdout_file = stdout_path.open("a", encoding="utf-8")
    print(
        f"[{now_utc()}] starting recap_skill/{split}/shard_{shard_index:03d}/episode_{ordinal:03d} "
        f"frozen_library={frozen_library_path}: {' '.join(cmd)}",
        flush=True,
    )
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=build_env(split_dir, shard_index),
        stdout=stdout_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc, stdout_file, episode_dir, stdout_path


def shard_episode_counts(split_dir: Path, num_shards: int) -> list[int]:
    counts = []
    for shard_index in range(num_shards):
        results_path = split_dir / "shards" / f"shard_{shard_index:03d}" / "evaluation" / "results.json"
        counts.append(len(episode_rows(read_results(results_path))))
    return counts


def episode_key(episode: dict) -> str:
    return f"{episode['environment_name']}_{episode['seed']}"


def mark_missing_timeout_results(shard_dir: Path, shard: dict, reason: str = "timeout_failure") -> dict:
    results_path = shard_dir / "evaluation" / "results.json"
    results = read_results(results_path)
    rows = episode_rows(results)
    added = 0
    for episode in shard["episodes"]:
        key = episode_key(episode)
        if key in rows:
            continue
        max_steps = int(round(float(episode["horizon"]) * 4.0))
        rows[key] = {
            "done": False,
            "steps": max_steps,
            "max_steps": max_steps,
            "end_reason": reason,
            "timeout_failure": True,
        }
        added += 1
    summary = summarize_results(rows)
    rows["accuracy"] = summary["accuracy"]
    rows["average_steps"] = summary["average_steps"]
    write_json(results_path, rows)
    return {"added_timeout_rows": added, "summary": summary}


def mark_episode_timeout_result(episode_dir: Path, episode: dict, reason: str = "timeout_failure") -> dict:
    results_path = episode_dir / "evaluation" / "results.json"
    rows = episode_rows(read_results(results_path))
    key = episode_key(episode)
    if key not in rows:
        max_steps = int(round(float(episode["horizon"]) * 4.0))
        rows[key] = {
            "done": False,
            "steps": max_steps,
            "max_steps": max_steps,
            "end_reason": reason,
            "timeout_failure": True,
        }
    summary = summarize_results(rows)
    rows["accuracy"] = summary["accuracy"]
    rows["average_steps"] = summary["average_steps"]
    write_json(results_path, rows)
    return {"episode_key": key, "summary": summary}


def merge_episode_results_for_shard(split_dir: Path, shard: dict) -> dict:
    shard_index = int(shard["shard_index"])
    shard_dir = split_dir / "shards" / f"shard_{shard_index:03d}"
    merged = episode_rows(read_results(shard_dir / "evaluation" / "results.json"))
    for episode_dir in sorted((shard_dir / "episodes").glob("episode_*")):
        merged.update(episode_rows(read_results(episode_dir / "evaluation" / "results.json")))
    summary = summarize_results(merged)
    merged["accuracy"] = summary["accuracy"]
    merged["average_steps"] = summary["average_steps"]
    (shard_dir / "evaluation").mkdir(parents=True, exist_ok=True)
    write_json(shard_dir / "evaluation" / "results.json", merged)
    return summary


def is_completed_for_resume(split_dir: Path, shard: dict, episode: dict) -> bool:
    shard_index = int(shard["shard_index"])
    key = episode_key(episode)
    shard_dir = split_dir / "shards" / f"shard_{shard_index:03d}"
    row = episode_rows(read_results(shard_dir / "evaluation" / "results.json")).get(key)
    if not row:
        return False
    is_timeout = bool(row.get("timeout_failure") or row.get("end_reason") == "timeout_failure")
    if not is_timeout:
        return True
    episode_dir = shard_dir / "episodes" / f"episode_{int(episode['ordinal']):03d}"
    return key in episode_rows(read_results(episode_dir / "evaluation" / "results.json"))


def terminate_timed_out_shard(proc: subprocess.Popen) -> int:
    proc.terminate()
    try:
        return int(proc.wait(timeout=20))
    except subprocess.TimeoutExpired:
        proc.kill()
        return int(proc.wait())


def run_episode_timeout_mode(
    args: argparse.Namespace,
    split: str,
    split_dir: Path,
    shards: list[dict],
    frozen_library_path: Path,
    overrides: list[str],
    max_parallel: int,
) -> dict:
    start = time.time()
    queues = {}
    for shard in shards:
        shard_index = int(shard["shard_index"])
        queues[shard_index] = [
            episode
            for episode in shard["episodes"]
            if not is_completed_for_resume(split_dir, shard, episode)
        ]
    shard_by_index = {int(shard["shard_index"]): shard for shard in shards}
    pending_shards = [int(shard["shard_index"]) for shard in shards]
    running: dict[int, tuple[subprocess.Popen, object, Path, Path, dict, float]] = {}
    shard_logs: dict[str, Path] = {}
    return_codes: dict[str, int] = {}
    completed = []
    while pending_shards or running:
        for shard_index in list(pending_shards):
            if len(running) >= max_parallel:
                break
            if shard_index in running:
                continue
            queue = queues[shard_index]
            if not queue:
                pending_shards.remove(shard_index)
                continue
            episode = queue.pop(0)
            proc, stdout_file, episode_dir, stdout_path = start_episode(
                split,
                split_dir,
                shard_by_index[shard_index],
                episode,
                frozen_library_path,
                overrides,
            )
            running[shard_index] = (proc, stdout_file, episode_dir, stdout_path, episode, time.time())
            shard_logs[f"{shard_index:03d}_{int(episode['ordinal']):03d}"] = stdout_path

        finished = []
        for shard_index, (proc, stdout_file, episode_dir, stdout_path, episode, episode_started) in running.items():
            timed_out = (
                proc.poll() is None
                and time.time() - episode_started > args.episode_timeout_seconds
            )
            if proc.poll() is None and not timed_out:
                continue
            return_code = terminate_timed_out_shard(proc) if timed_out else proc.wait()
            if timed_out:
                timeout_record = mark_episode_timeout_result(episode_dir, episode)
                print(
                    f"[{now_utc()}] timed out recap_skill/{split}/shard_{shard_index:03d}/"
                    f"episode_{int(episode['ordinal']):03d} after {args.episode_timeout_seconds}s",
                    flush=True,
                )
            else:
                timeout_record = None
            stdout_file.close()
            shard_summary = merge_episode_results_for_shard(split_dir, shard_by_index[shard_index])
            key = f"{shard_index:03d}_{int(episode['ordinal']):03d}"
            return_codes[key] = int(return_code)
            completed.append(
                {
                    "shard_index": shard_index,
                    "episode_ordinal": int(episode["ordinal"]),
                    "return_code": int(return_code),
                    "timed_out": bool(timed_out),
                    "timeout_record": timeout_record,
                    "summary": shard_summary,
                    "stdout": str(stdout_path.relative_to(ROOT)),
                    "stdout_summary": summarize_stdout(stdout_path),
                }
            )
            finished.append(shard_index)
            print(
                f"[{now_utc()}] finished recap_skill/{split}/shard_{shard_index:03d}/"
                f"episode_{int(episode['ordinal']):03d}: rc={return_code}",
                flush=True,
            )
        for shard_index in finished:
            del running[shard_index]
            if queues[shard_index] and shard_index not in pending_shards:
                pending_shards.append(shard_index)

        counts = shard_episode_counts(split_dir, args.num_shards)
        skill = aggregate_skill_summaries(split_dir)
        print(
            f"[{now_utc()}] recap_skill/{split}: shards={counts}, total={sum(counts)}/100, "
            f"skill_hit={skill['skill_hit_count']}, skill_complete={skill['skill_complete_count']}, "
            f"skill_abort={skill['skill_abort_count']}, skill_compiled={skill['skill_compiled_count']}",
            flush=True,
        )
        if pending_shards or running:
            time.sleep(5)

    merged = merged_results_from_shards(split_dir, args.num_shards)
    results_path = split_dir / "evaluation" / "results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(results_path, merged)
    summary = summarize_results(merged)
    run_dir = split_dir.parents[1]
    record = {
        "method": "recap_skill",
        "split": split,
        "sharded": True,
        "num_shards": args.num_shards,
        "max_parallel": max_parallel,
        "episode_timeout_seconds": args.episode_timeout_seconds,
        "return_code": max(return_codes.values()) if return_codes else 0,
        "episode_return_codes": return_codes,
        "started_at": datetime.fromtimestamp(start, timezone.utc).isoformat(),
        "finished_at": now_utc(),
        "elapsed_seconds": time.time() - start,
        "stdout_logs": {str(k): str(v.relative_to(ROOT)) for k, v in sorted(shard_logs.items())},
        "hydra_dir": str(split_dir.relative_to(ROOT)),
        "results_path": str(results_path.relative_to(ROOT)),
        "summary": summary,
        "usage": aggregate_usage(split_dir),
        "skill_runtime": aggregate_skill_summaries(split_dir),
        "episodes": completed,
    }
    write_json(run_dir / f"{split}.summary.json", record)
    write_json(run_dir / "combined_summary.json", {"run_dir": str(run_dir.relative_to(ROOT)), "summary": record})
    print(
        f"[{now_utc()}] merged recap_skill/{split}: episodes={summary['episodes']}, "
        f"successes={summary['successes']}, accuracy={summary['accuracy']}",
        flush=True,
    )
    return record


def aggregate_skill_summaries(split_dir: Path) -> dict:
    summary_files = sorted((split_dir / "matrix_logs").glob("**/recap_skill_summary_*.json"))
    aggregate = {
        "summary_files": len(summary_files),
        "skill_lookup_count": 0,
        "skill_hit_count": 0,
        "skill_started_count": 0,
        "skill_action_count": 0,
        "skill_complete_count": 0,
        "skill_abort_count": 0,
        "skill_compiled_count": 0,
        "skill_failure_attribution_count": 0,
        "llm_action_count": 0,
        "invalid_action_count": 0,
        "parse_error_count": 0,
        "api_error_count": 0,
    }
    for path in summary_files:
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for key in list(aggregate):
            if key == "summary_files":
                continue
            aggregate[key] += int(item.get(key) or 0)
    return aggregate


def run_split(args: argparse.Namespace) -> dict:
    split = args.split
    num_shards = args.num_shards
    max_parallel = args.max_parallel_shards or num_shards
    if max_parallel < 1:
        raise ValueError("--max-parallel-shards must be >= 1")
    frozen_library_path = Path(args.skill_library_path).expanduser()
    if not frozen_library_path.is_absolute():
        frozen_library_path = ROOT / frozen_library_path
    frozen_library_path = frozen_library_path.resolve()
    if not frozen_library_path.exists():
        raise FileNotFoundError(f"Frozen skill library not found: {frozen_library_path}")
    run_id = args.run_id or f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_recap_skill_{split}"
    args.run_id = run_id
    run_dir = RUN_ROOT / run_id
    split_dir = run_dir / "recap_skill" / split
    split_dir.mkdir(parents=True, exist_ok=True)
    task_indices = parse_task_indices(args.task_indices)
    shards = balanced_partition(split, num_shards, task_indices)
    overrides = [
        *BASE_OVERRIDES,
        f"+llm.memory.skill_min_execute_support={args.skill_min_execute_support}",
        f"+llm.memory.skill_library_path={frozen_library_path}",
        "+llm.memory.skill_library_frozen=true",
        *args.extra_overrides,
    ]
    manifest = {
        "run_id": run_id,
        "created_at": now_utc(),
        "runner": "tools/run_robotouille_sharded_recap_skill.py",
        "method": "recap_skill",
        "split": split,
        "num_shards": num_shards,
        "task_indices": sorted(task_indices) if task_indices is not None else None,
        "max_parallel_shards": max_parallel,
        "shard_timeout_seconds": args.shard_timeout_seconds,
        "partition_strategy": "weighted_lpt_equal_count",
        "skill_min_execute_support": args.skill_min_execute_support,
        "skill_library": {"path": str(frozen_library_path), "frozen": True},
        "shards": shards,
        "overrides": overrides,
        "llm": {"model": get_default_llm_model(), "base_url": safe_base_url()},
        "git": {
            "head": run_capture(["git", "rev-parse", "HEAD"]),
            "status_short": run_capture(["git", "status", "--short"]),
        },
        "config": load_split_config(split),
    }
    write_json(run_dir / "manifest.json", manifest)
    write_json(split_dir / "partition.json", {"split": split, "shards": shards})
    if args.dry_run:
        for shard in shards:
            indices = ",".join(str(index) for index in shard["episode_indices"])
            shard_dir = split_dir / "shards" / f"shard_{int(shard['shard_index']):03d}"
            print(
                str(PYTHON),
                "main.py",
                f"+experiments={SPLITS[split]}",
                f"hydra.run.dir={shard_dir}",
                f"+evaluation.episode_indices=[{indices}]",
                *overrides,
            )
        return {}
    if args.episode_timeout_seconds and args.episode_timeout_seconds > 0:
        return run_episode_timeout_mode(
            args,
            split,
            split_dir,
            shards,
            frozen_library_path,
            overrides,
            max_parallel,
        )
    start = time.time()
    pending = list(shards)
    running: dict[int, tuple[subprocess.Popen, object, Path, Path, dict, float]] = {}
    shard_logs: dict[int, Path] = {}
    return_codes: dict[int, int] = {}
    last_progress = 0.0
    while pending or running:
        while pending and len(running) < max_parallel:
            shard = pending.pop(0)
            proc, stdout_file, shard_dir, stdout_path = start_shard(
                split,
                split_dir,
                shard,
                frozen_library_path,
                overrides,
            )
            shard_index = int(shard["shard_index"])
            running[shard_index] = (proc, stdout_file, shard_dir, stdout_path, shard, time.time())
            shard_logs[shard_index] = stdout_path
        finished = []
        timed_out_shards = {}
        for shard_index, (proc, stdout_file, shard_dir, _stdout_path, shard, shard_started) in running.items():
            timed_out = (
                args.shard_timeout_seconds
                and proc.poll() is None
                and time.time() - shard_started > args.shard_timeout_seconds
            )
            return_code = proc.poll()
            if return_code is None and not timed_out:
                continue
            if timed_out:
                return_code = terminate_timed_out_shard(proc)
                timed_out_shards[shard_index] = mark_missing_timeout_results(shard_dir, shard)
                print(
                    f"[{now_utc()}] timed out recap_skill/{split}/shard_{shard_index:03d} "
                    f"after {args.shard_timeout_seconds}s; "
                    f"added_timeout_rows={timed_out_shards[shard_index]['added_timeout_rows']}",
                    flush=True,
                )
            stdout_file.close()
            return_codes[shard_index] = int(return_code)
            finished.append(shard_index)
            print(f"[{now_utc()}] finished recap_skill/{split}/shard_{shard_index:03d}: rc={return_code}", flush=True)
        for shard_index in finished:
            del running[shard_index]
        now = time.time()
        if now - last_progress >= 30:
            counts = shard_episode_counts(split_dir, num_shards)
            skill = aggregate_skill_summaries(split_dir)
            print(
                f"[{now_utc()}] recap_skill/{split}: shards={counts}, total={sum(counts)}/100, "
                f"skill_hit={skill['skill_hit_count']}, skill_complete={skill['skill_complete_count']}, "
                f"skill_abort={skill['skill_abort_count']}, skill_compiled={skill['skill_compiled_count']}",
                flush=True,
            )
            last_progress = now
        if pending or running:
            time.sleep(5)
    merged = merged_results_from_shards(split_dir, num_shards)
    results_path = split_dir / "evaluation" / "results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(results_path, merged)
    summary = summarize_results(merged)
    record = {
        "method": "recap_skill",
        "split": split,
        "sharded": True,
        "num_shards": num_shards,
        "max_parallel": max_parallel,
        "return_code": max(return_codes.values()) if return_codes else 0,
        "shard_return_codes": return_codes,
        "shard_timeout_seconds": args.shard_timeout_seconds,
        "started_at": datetime.fromtimestamp(start, timezone.utc).isoformat(),
        "finished_at": now_utc(),
        "elapsed_seconds": time.time() - start,
        "stdout_logs": {str(k): str(v.relative_to(ROOT)) for k, v in sorted(shard_logs.items())},
        "hydra_dir": str(split_dir.relative_to(ROOT)),
        "results_path": str(results_path.relative_to(ROOT)),
        "summary": summary,
        "usage": aggregate_usage(split_dir),
        "skill_runtime": aggregate_skill_summaries(split_dir),
        "stdout_summary": {f"shard_{idx:03d}": summarize_stdout(path) for idx, path in sorted(shard_logs.items())},
    }
    write_json(run_dir / f"{split}.summary.json", record)
    write_json(run_dir / "combined_summary.json", {"run_dir": str(run_dir.relative_to(ROOT)), "summary": record})
    print(
        f"[{now_utc()}] merged recap_skill/{split}: episodes={summary['episodes']}, "
        f"successes={summary['successes']}, accuracy={summary['accuracy']}",
        flush=True,
    )
    print(f"[{now_utc()}] run dir: {run_dir}", flush=True)
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--split", choices=sorted(SPLITS), required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-parallel-shards", type=int, default=None)
    parser.add_argument("--task-indices", default=None, help="Comma-separated Robotouille task indices to run, e.g. 2,4,6.")
    parser.add_argument("--skill-library-path", default=str(DEFAULT_FROZEN_SKILL_LIBRARY))
    parser.add_argument("--skill-min-execute-support", type=int, default=2)
    parser.add_argument("--shared-library", action="store_true", help="Deprecated; frozen skill runs use --skill-library-path for every shard.")
    parser.add_argument("--extra-overrides", nargs="*", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--episode-timeout-seconds",
        type=int,
        default=0,
        help="Run each episode as its own subprocess and skip only that episode on timeout. 0 disables.",
    )
    parser.add_argument(
        "--shard-timeout-seconds",
        type=int,
        default=0,
        help="Kill a shard after this many seconds and mark unfinished shard episodes as timeout_failure. 0 disables.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_local_env()
    record = run_split(args)
    return int(record.get("return_code", 0)) if record else 0


if __name__ == "__main__":
    raise SystemExit(main())
