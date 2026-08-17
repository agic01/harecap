#!/usr/bin/env python3
"""Summarize Robotouille results.json or ALFWorld episodes.jsonl files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def summarize_robotouille(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = [value for value in payload.values() if isinstance(value, dict) and "done" in value and "steps" in value]
    successes = sum(bool(row.get("done")) for row in rows)
    return {
        "path": str(path),
        "format": "robotouille",
        "episodes": len(rows),
        "successes": successes,
        "accuracy": successes / len(rows) if rows else 0.0,
        "average_steps": mean(float(row.get("steps", 0)) for row in rows) if rows else 0.0,
    }


def summarize_alfworld(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    successes = sum(bool(row.get("success")) for row in rows)
    usage = [row.get("usage") or {} for row in rows]
    habitual = [row.get("habitual_action") or {} for row in rows]
    total_tokens = sum(int(item.get("total_tokens", 0) or 0) for item in usage)
    total_calls = sum(int(item.get("llm_call_count", 0) or 0) for item in usage)
    return {
        "path": str(path),
        "format": "alfworld",
        "episodes": len(rows),
        "successes": successes,
        "accuracy": successes / len(rows) if rows else 0.0,
        "average_steps": mean(float(row.get("steps", 0)) for row in rows) if rows else 0.0,
        "average_llm_calls": total_calls / len(rows) if rows else 0.0,
        "average_tokens": total_tokens / len(rows) if rows else 0.0,
        "skill_lookup_count": sum(int(item.get("skill_lookup_count", 0) or 0) for item in habitual),
        "skill_hit_count": sum(int(item.get("skill_hit_count", 0) or 0) for item in habitual),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    summaries = []
    for raw in args.paths:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(path)
        summaries.append(summarize_alfworld(path) if path.suffix == ".jsonl" else summarize_robotouille(path))
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

