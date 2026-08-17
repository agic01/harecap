#!/usr/bin/env python3
"""Rebuild a deterministic Robotouille frozen leaf-reflex library from events."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path


OBJECT_ID_RE = re.compile(r"\b[A-Za-z_]+[0-9]+\b")
SPACED_OBJECT_ID_RE = re.compile(r"\b([A-Za-z_]+)\s+([0-9]+)\b")
WRITEBACK = (
    "A cached habitual action was executed for leaf task '{task}'. "
    "Executed action: {action} This note records the executed action only; "
    "use the latest observation to verify whether the leaf task is complete "
    "and to refine the parent task."
)


def compact(text: object, limit: int = 240) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 3].rstrip() + "..."


def canonical(text: object) -> str:
    value = SPACED_OBJECT_ID_RE.sub(lambda match: f"{match.group(1)}{match.group(2)}", str(text or "").lower())
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9]*|\d+", value)
    normalized = []
    for token in tokens:
        match = re.match(r"^([a-zA-Z]+)\d+$", token)
        normalized.append(f"{match.group(1)}#" if match else token)
    return " ".join(normalized)


def object_ids(text: object) -> list[str]:
    value = str(text or "")
    compact_ids = OBJECT_ID_RE.findall(value)
    spaced_ids = [f"{name}{number}" for name, number in SPACED_OBJECT_ID_RE.findall(value)]
    return compact_ids + [item for item in spaced_ids if item not in compact_ids]


def skill_id(task_key: str, action_key: str) -> str:
    key = json.dumps({"kind": "leaf_reflex", "task_key": task_key, "action_key": action_key}, sort_keys=True)
    return "leaf_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-support", type=int, default=1)
    args = parser.parse_args()
    events_path = Path(args.events).resolve()
    events = json.loads(events_path.read_text(encoding="utf-8"))
    groups: OrderedDict[tuple[str, str], dict] = OrderedDict()
    rejected = 0
    for event in events:
        task = compact(event.get("task"))
        action = compact(event.get("action"))
        task_key, action_key = canonical(task), canonical(action)
        task_ids = set(object_ids(task))
        if not task_key or not action_key or not task_ids or not task_ids <= set(object_ids(action)):
            rejected += 1
            continue
        group = groups.setdefault(
            (task_key, action_key),
            {"intent": task, "support": 0, "examples": []},
        )
        group["support"] += 1
        group["examples"].append({"task": task, "action": action, "writeback": WRITEBACK, "created_at": 0})

    skills = []
    for (task_key, action_key), group in groups.items():
        support = int(group["support"])
        if support < args.min_support:
            continue
        skills.append(
            {
                "id": skill_id(task_key, action_key),
                "skill_kind": "leaf_reflex",
                "intent": group["intent"],
                "task_key": task_key,
                "canonical_task": task_key,
                "canonical_action": action_key,
                "writeback_template": WRITEBACK,
                "support": support,
                "success_count": support,
                "failure_count": 0,
                "confidence": round((support + 1) / (support + 2), 4),
                "examples": group["examples"][-12:],
                "created_at": 0,
                "last_success_at": 0,
                "failure_guards": [],
                "variants": [],
            }
        )

    payload = {
        "schema_version": "canonical_leaf_task_action_v1",
        "frozen": True,
        "source_manifest": {
            "source": str(events_path),
            "event_count": len(events),
            "rejected_event_count": rejected,
            "min_support": args.min_support,
            "builder": "tools/rebuild_robotouille_library.py",
        },
        "skills": skills,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "skills": len(skills), "events": len(events), "rejected": rejected}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

