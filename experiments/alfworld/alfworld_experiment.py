from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import yaml


TASK_CNT_MAP = {
    1: 24,
    2: 18,
    3: 31,
    4: 23,
    5: 21,
    6: 17,
}

TASK_PREFIX_TO_LABEL = {
    "pick_and_place": "put",
    "pick_clean_then_place": "clean",
    "pick_heat_then_place": "heat",
    "pick_cool_then_place": "cool",
    "look_at_obj": "examine",
    "pick_two_obj": "puttwo",
}

TASK_PREFIX_TO_RECAP_KEY = {
    "pick_and_place": "matrix_put_0",
    "pick_clean_then_place": "matrix_clean_0",
    "pick_heat_then_place": "matrix_heat_0",
    "pick_cool_then_place": "matrix_cool_0",
    "look_at_obj": "matrix_examine_0",
    "pick_two_obj": "matrix_puttwo_0",
}


def parse_task_types(raw: str | None) -> list[int]:
    if not raw:
        return [1, 2, 3, 4, 5, 6]
    task_types = [int(item.strip()) for item in raw.split(",") if item.strip()]
    invalid = [item for item in task_types if item not in TASK_CNT_MAP]
    if invalid:
        raise ValueError(f"Invalid ALFWorld task types: {invalid}")
    return task_types


def total_games(task_types: list[int]) -> int:
    return sum(TASK_CNT_MAP[task_type] for task_type in task_types)


def load_yaml_config(config_file: str, params: list[str] | None = None) -> dict[str, Any]:
    config_path = Path(config_file)
    if not config_path.exists():
        raise FileNotFoundError(f"Invalid config file: {config_file}")
    with config_path.open(encoding="utf-8") as reader:
        config = yaml.safe_load(reader)
    for param in params or []:
        fqn_key, value = param.split("=", 1)
        entry_to_change = config
        keys = fqn_key.split(".")
        for key in keys[:-1]:
            entry_to_change = entry_to_change[key]
        entry_to_change[keys[-1]] = value
    return config


def task_info_from_gamefile(gamefile: str) -> tuple[str, str, str]:
    name = "/".join(gamefile.split("/")[-3:-1])
    for prefix, label in TASK_PREFIX_TO_LABEL.items():
        if name.startswith(prefix):
            return name, prefix, label
    return name, "unknown", "unknown"


def recap_key_from_prefix(prefix: str) -> str:
    return TASK_PREFIX_TO_RECAP_KEY.get(prefix, "matrix_put_0")


class ExperimentLogger:
    def __init__(self, output_dir: str | Path, method: str, model: str, task_types: list[int]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.method = method
        self.model = model
        self.task_types = task_types
        self.episodes_path = self.output_dir / "episodes.jsonl"
        self.summary_path = self.output_dir / "summary.json"

    def read_records(self) -> list[dict[str, Any]]:
        if not self.episodes_path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.episodes_path.open(encoding="utf-8") as reader:
            for line in reader:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        return records

    def completed_episode_ids(self) -> set[int]:
        return {int(record["episode_id"]) for record in self.read_records()}

    def append(self, record: dict[str, Any]) -> None:
        record = dict(record)
        record.setdefault("method", self.method)
        record.setdefault("model", self.model)
        record.setdefault("created_at", time.strftime("%Y-%m-%d %H:%M:%S"))
        with self.episodes_path.open("a", encoding="utf-8") as writer:
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.write_summary()

    def write_summary(self) -> dict[str, Any]:
        records = self.read_records()
        by_task: dict[str, dict[str, Any]] = {}
        success = 0.0
        for record in records:
            task_label = str(record.get("task_label", "unknown"))
            item = by_task.setdefault(task_label, {"episodes": 0, "success": 0.0, "accuracy": 0.0})
            item["episodes"] += 1
            reward = float(record.get("reward", 0.0))
            item["success"] += reward
            success += reward
        for item in by_task.values():
            item["accuracy"] = item["success"] / item["episodes"] if item["episodes"] else 0.0
        summary = {
            "method": self.method,
            "model": self.model,
            "task_types": self.task_types,
            "episodes": len(records),
            "success": success,
            "accuracy": success / len(records) if records else 0.0,
            "by_task": by_task,
            "episodes_path": str(self.episodes_path),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with self.summary_path.open("w", encoding="utf-8") as writer:
            json.dump(summary, writer, ensure_ascii=False, indent=2)
        return summary
