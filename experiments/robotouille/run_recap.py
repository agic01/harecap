import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

VENV_SITE_PACKAGES = next((ROOT / ".venv" / "lib").glob("python*/site-packages"), None)
if VENV_SITE_PACKAGES is not None:
    sys.path.insert(0, str(VENV_SITE_PACKAGES))

from omegaconf import OmegaConf

from utils.llm_provider import get_default_llm_model, get_openai_base_url, load_local_env


def resolve_python():
    configured = os.getenv("RECAP_PYTHON")
    if configured:
        return Path(configured)
    for venv_python in (ROOT / ".venv" / "bin" / "python", ROOT / ".venv" / "Scripts" / "python.exe"):
        if venv_python.exists() and venv_python.stat().st_size > 0:
            return venv_python
    return Path(sys.executable)


PYTHON = resolve_python()
RUN_ROOT = ROOT / "outputs" / "recap_deepseek_paper"
SPLITS = {
    "synchronous": "ReAct/paper_deepseek/synchronous.yaml",
    "asynchronous": "ReAct/paper_deepseek/asynchronous.yaml",
}


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def run_capture(args):
    completed = subprocess.run(
        args,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return completed.stdout.strip()


def safe_base_url():
    base_url = get_openai_base_url()
    if not base_url:
        return None
    parsed = urlparse(base_url)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return base_url


def read_results(results_path):
    if not results_path.exists():
        return {}
    try:
        return json.loads(results_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def summarize_results(results):
    episodes = {
        key: value
        for key, value in results.items()
        if isinstance(value, dict) and {"done", "steps", "max_steps"} <= set(value)
    }
    by_task = {}
    for key, value in episodes.items():
        task = key.rsplit("_", 1)[0]
        bucket = by_task.setdefault(task, {"episodes": 0, "successes": 0, "steps": 0})
        bucket["episodes"] += 1
        bucket["successes"] += int(bool(value["done"]))
        bucket["steps"] += value["steps"]

    task_summary = {}
    for task, bucket in by_task.items():
        task_summary[task] = {
            "episodes": bucket["episodes"],
            "successes": bucket["successes"],
            "success_rate": bucket["successes"] / bucket["episodes"] if bucket["episodes"] else 0.0,
            "average_steps": bucket["steps"] / bucket["episodes"] if bucket["episodes"] else 0.0,
        }

    successes = sum(int(bool(value["done"])) for value in episodes.values())
    steps = sum(value["steps"] for value in episodes.values())
    return {
        "episodes": len(episodes),
        "successes": successes,
        "accuracy": successes / len(episodes) if episodes else None,
        "average_steps": steps / len(episodes) if episodes else None,
        "task_summary": task_summary,
    }


def aggregate_usage(split_dir):
    usage_files = sorted((split_dir / "matrix_logs").glob("**/cost_*.json"))
    aggregate = {
        "usage_files": len(usage_files),
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "known_cost_usd": 0.0,
        "has_unknown_cost": False,
    }
    for path in usage_files:
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            aggregate["llm_calls"] += 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = entry.get(key)
                if isinstance(value, int):
                    aggregate[key] += value
            if entry.get("cost_usd") is None:
                aggregate["has_unknown_cost"] = True
            else:
                aggregate["known_cost_usd"] += entry["cost_usd"]
    return aggregate


def load_split_config(split):
    config_path = ROOT / "conf" / "experiments" / "ReAct" / "paper_deepseek" / f"{split}.yaml"
    cfg = OmegaConf.load(config_path)
    return OmegaConf.to_container(cfg, resolve=False)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def summarize_stdout(stdout_path):
    if not stdout_path.exists():
        return {}
    text = stdout_path.read_text(encoding="utf-8", errors="replace")
    return {
        "json_parse_error_limit_reached": text.count("JSON parse error limit reached"),
        "json_decode_errors": text.count("Unterminated string")
        + text.count("Expecting value")
        + text.count("Expecting property name"),
        "http_200_count": text.count('"HTTP/1.1 200 OK"'),
        "openai_client_retries": text.count("Retrying request to /chat/completions"),
    }


def run_split(split, experiment, run_dir, overrides=None):
    split_dir = run_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = run_dir / f"{split}.stdout.log"
    results_path = split_dir / "evaluation" / "results.json"
    overrides = overrides or []
    cmd = [
        str(PYTHON),
        "main.py",
        f"+experiments={experiment}",
        f"hydra.run.dir={split_dir}",
        *overrides,
    ]

    start = time.time()
    print(f"[{now_utc()}] starting {split}: {' '.join(cmd)}", flush=True)
    with stdout_path.open("a", encoding="utf-8") as stdout_file:
        env = os.environ.copy()
        env["RECAP_MATRIX_LOG_DIR"] = str(split_dir / "matrix_logs")
        env.setdefault("SDL_VIDEODRIVER", "dummy")
        env.setdefault("SDL_AUDIODRIVER", "dummy")
        env.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        if VENV_SITE_PACKAGES is not None:
            existing_pythonpath = env.get("PYTHONPATH")
            env["PYTHONPATH"] = (
                str(VENV_SITE_PACKAGES)
                if not existing_pythonpath
                else f"{VENV_SITE_PACKAGES}{os.pathsep}{existing_pythonpath}"
            )
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=stdout_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        last_count = -1
        while proc.poll() is None:
            results = read_results(results_path)
            summary = summarize_results(results)
            count = summary["episodes"]
            if count != last_count:
                print(
                    f"[{now_utc()}] {split}: completed {count}/100 episodes",
                    flush=True,
                )
                last_count = count
            time.sleep(30)
        return_code = proc.wait()

    results = read_results(results_path)
    summary = summarize_results(results)
    elapsed = time.time() - start
    split_record = {
        "split": split,
        "command": cmd,
        "return_code": return_code,
        "started_at": datetime.fromtimestamp(start, timezone.utc).isoformat(),
        "finished_at": now_utc(),
        "elapsed_seconds": elapsed,
        "stdout_log": str(stdout_path.relative_to(ROOT)),
        "hydra_dir": str(split_dir.relative_to(ROOT)),
        "results_path": str(results_path.relative_to(ROOT)),
        "summary": summary,
        "usage": aggregate_usage(split_dir),
        "stdout_summary": summarize_stdout(stdout_path),
    }
    write_json(run_dir / f"{split}.summary.json", split_record)
    print(
        f"[{now_utc()}] finished {split}: rc={return_code}, "
        f"episodes={summary['episodes']}, accuracy={summary['accuracy']}, "
        f"llm_calls={split_record['usage']['llm_calls']}, "
        f"tokens={split_record['usage']['total_tokens']}",
        flush=True,
    )
    return split_record


def main():
    load_local_env()
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = RUN_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    base_llm = OmegaConf.to_container(OmegaConf.load(ROOT / "conf" / "llm" / "base_llm.yaml"), resolve=False)
    manifest = {
        "run_id": run_id,
        "created_at": now_utc(),
        "protocol": {
            "paper": "ReCAP: Recursive Context-Aware Reasoning and Planning for Large Language Model Agents",
            "robotouille": "10 synchronous tasks + 10 asynchronous tasks, 10 seeds each, pass@1",
            "one_shot_demo": "onion cheese sandwich",
            "max_step_multiplier": 4.0,
            "record_video": False,
        },
        "llm": {
            "model": get_default_llm_model(),
            "base_url": safe_base_url(),
            "base_llm_yaml": base_llm,
        },
        "git": {
            "head": run_capture(["git", "rev-parse", "HEAD"]),
            "status_short": run_capture(["git", "status", "--short"]),
        },
        "configs": {split: load_split_config(split) for split in SPLITS},
    }
    write_json(run_dir / "manifest.json", manifest)

    records = {}
    overall_return_code = 0
    for split, experiment in SPLITS.items():
        record = run_split(split, experiment, run_dir)
        records[split] = record
        if record["return_code"] != 0:
            overall_return_code = record["return_code"]
            break

    combined = {
        "run_dir": str(run_dir.relative_to(ROOT)),
        "finished_at": now_utc(),
        "splits": records,
    }
    total_episodes = sum(record["summary"]["episodes"] for record in records.values())
    total_successes = sum(record["summary"]["successes"] for record in records.values())
    total_steps = sum(
        record["summary"]["average_steps"] * record["summary"]["episodes"]
        for record in records.values()
        if record["summary"]["average_steps"] is not None
    )
    combined["overall"] = {
        "episodes": total_episodes,
        "successes": total_successes,
        "accuracy": total_successes / total_episodes if total_episodes else None,
        "average_steps": total_steps / total_episodes if total_episodes else None,
        "llm_calls": sum(record["usage"]["llm_calls"] for record in records.values()),
        "prompt_tokens": sum(record["usage"]["prompt_tokens"] for record in records.values()),
        "completion_tokens": sum(record["usage"]["completion_tokens"] for record in records.values()),
        "total_tokens": sum(record["usage"]["total_tokens"] for record in records.values()),
        "known_cost_usd": sum(record["usage"]["known_cost_usd"] for record in records.values()),
        "has_unknown_cost": any(record["usage"]["has_unknown_cost"] for record in records.values()),
    }
    write_json(run_dir / "combined_summary.json", combined)
    print(f"[{now_utc()}] run dir: {run_dir}", flush=True)
    return overall_return_code


if __name__ == "__main__":
    sys.exit(main())
