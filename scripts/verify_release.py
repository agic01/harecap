#!/usr/bin/env python3
"""Validate the standalone release layout without contacting an LLM service."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    required = [
        ROOT / "main.py",
        ROOT / "MATRIX/MATRIX/chatbot_recap_skill.py",
        ROOT / "tools/run_robotouille_sharded_recap_skill.py",
        ROOT / "alfworld-recap/main.py",
        ROOT / "alfworld-recap/MATRIX/MATRIX/chatbot.py",
        ROOT / "tools/run_alfworld_sharded_experiments.py",
        ROOT / "data/reference_metrics.json",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        print("Missing required files:", *missing, sep="\n- ")
        return 1

    robot_library = ROOT / "data/frozen_libraries/robotouille/frozen_leaf_reflex_library.json"
    robot_events = ROOT / "data/frozen_libraries/robotouille/compiled_events.json"
    alf_library = ROOT / "data/frozen_libraries/alfworld/frozen_habitual_action_library.json"
    robot = json.loads(robot_library.read_text(encoding="utf-8"))
    events = json.loads(robot_events.read_text(encoding="utf-8"))
    alf = json.loads(alf_library.read_text(encoding="utf-8"))

    checks = {
        "robotouille_schema": robot.get("schema_version") == "canonical_leaf_task_action_v1",
        "robotouille_frozen": robot.get("frozen") is True,
        "robotouille_skills": len(robot.get("skills", [])) == 329,
        "robotouille_compiled_events": len(events) == 3785,
        "alfworld_skills_nonempty": len(alf.get("skills", [])) > 0,
        "alfworld_support_present": all(int(item.get("support", 0)) >= 1 for item in alf.get("skills", [])),
    }
    for name, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    print(f"robotouille_library_sha256={sha256(robot_library)}")
    print(f"alfworld_library_sha256={sha256(alf_library)}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

