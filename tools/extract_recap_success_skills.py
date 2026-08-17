#!/usr/bin/env python3
"""Build a frozen leaf-reflex skill library from successful ReCAP traces.

The extracted unit is intentionally narrow: one ReCAP leaf task and the single
valid action that ReCAP executed for that leaf.  Multi-step subtree/window
macros are not extracted here.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _install_optional_dependency_stubs() -> None:
    """Allow offline skill extraction without LLM client dependencies installed."""
    try:
        import openai  # noqa: F401
    except Exception:
        openai_stub = types.ModuleType("openai")
        for name in ("BadRequestError", "APIConnectionError", "APITimeoutError"):
            setattr(openai_stub, name, type(name, (Exception,), {}))
        openai_stub.OpenAI = type("OpenAI", (), {})
        openai_stub.AzureOpenAI = type("AzureOpenAI", (), {})
        sys.modules["openai"] = openai_stub
    try:
        import tiktoken  # noqa: F401
    except Exception:
        tiktoken_stub = types.ModuleType("tiktoken")
        tiktoken_stub.encoding_for_model = lambda _model: type(
            "Encoding",
            (),
            {"encode": lambda self, text: list(str(text))},
        )()
        sys.modules["tiktoken"] = tiktoken_stub
    try:
        import together  # noqa: F401
    except Exception:
        together_stub = types.ModuleType("together")
        together_stub.Together = object
        sys.modules["together"] = together_stub


_install_optional_dependency_stubs()

from MATRIX.MATRIX.chatbot_recap_skill import DEFAULT_WRITEBACK_TEMPLATE, SkillLibrary  # noqa: E402


TIMESTAMP_RE = re.compile(r"_(\d{8}_\d{6})\.json$")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def _episode_rows(results_path: Path) -> list[dict[str, Any]]:
    payload = _load_json(results_path)
    rows = []
    for episode_id, result in payload.items():
        if not isinstance(result, dict) or "done" not in result:
            continue
        row = dict(result)
        row["episode_id"] = episode_id
        rows.append(row)
    return rows


def _timestamp(path: Path) -> str:
    match = TIMESTAMP_RE.search(path.name)
    return match.group(1) if match else path.stem.rsplit("_", 1)[-1]


def _log_triples(split_root: Path, shard: str) -> list[dict[str, Any]]:
    triples: dict[str, dict[str, Any]] = {}
    for logs_dir in sorted((split_root / "matrix_logs").glob(f"{shard}*/logs_*_ctx_*")):
        for kind in ("tree", "history", "cost"):
            for path in logs_dir.glob(f"{kind}_*.json"):
                stamp = _timestamp(path)
                item = triples.setdefault(stamp, {"timestamp": stamp, "logs_dir": str(logs_dir)})
                item[kind] = path
    complete = [
        item
        for item in triples.values()
        if item.get("tree") and item.get("history")
    ]
    complete.sort(key=lambda item: item["timestamp"])
    return complete


def _natural_key(value: str) -> list[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def _collect_trajectories(source_root: Path, splits: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    trajectories: list[dict[str, Any]] = []
    warnings: list[str] = []
    for split in splits:
        split_root = source_root / split
        for results_path in sorted(split_root.glob("shards/shard_*/evaluation/results.json")):
            shard = results_path.parents[1].name
            rows = _episode_rows(results_path)
            triples = _log_triples(split_root, shard)
            if len(triples) != len(rows):
                warnings.append(
                    f"{split}/{shard}: results={len(rows)} log_triples={len(triples)}; "
                    "paired by chronological order and truncated to min length"
                )
            for index, (row, logs) in enumerate(zip(rows, triples)):
                if not row.get("done"):
                    continue
                trajectories.append(
                    {
                        "split": split,
                        "shard": shard,
                        "episode_index_in_shard": index,
                        "episode_id": row["episode_id"],
                        "steps": row.get("steps"),
                        "max_steps": row.get("max_steps"),
                        "timestamp": logs["timestamp"],
                        "tree": str(logs["tree"]),
                        "history": str(logs["history"]),
                        "cost": str(logs["cost"]) if logs.get("cost") else "",
                    }
                )
    trajectories.sort(key=lambda item: (_natural_key(item["episode_id"]), item["split"], item["shard"], item["timestamp"]))
    return trajectories, warnings


def _uniform_sample(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if count <= 0:
        return list(items)
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    indices = [round(i * (len(items) - 1) / (count - 1)) for i in range(count)]
    return [items[index] for index in indices]


def _leaf_action(node: dict[str, Any]) -> str | None:
    info_list = node.get("info_list") or []
    if info_list:
        subtasks = info_list[-1].get("subtasks") or []
        if len(subtasks) == 1:
            action = str(subtasks[0]).strip()
            return action or None
    return None


def _index_leaf_actions(root: dict[str, Any]) -> list[dict[str, Any]]:
    leaves: list[dict[str, Any]] = []

    def walk(node: dict[str, Any]) -> None:
        children = [child for child in node.get("children") or [] if isinstance(child, dict)]
        if children:
            for child in children:
                walk(child)
            return
        action = _leaf_action(node)
        task = str(node.get("task_name") or "").strip()
        obs_list = node.get("obs_list") or []
        obs_before = str(obs_list[0]) if obs_list else ""
        if task and action:
            leaves.append({"task": task, "action": action, "obs_before": obs_before, "node": node})

    walk(root)
    root_obs = [str(item) for item in (root.get("obs_list") or [])]
    for index, leaf in enumerate(leaves):
        if index + 1 < len(leaves):
            leaf["obs_after"] = leaves[index + 1]["obs_before"]
        elif len(root_obs) >= len(leaves) + 1:
            leaf["obs_after"] = root_obs[len(leaves)]
        elif root_obs:
            leaf["obs_after"] = root_obs[-1]
        else:
            leaf["obs_after"] = leaf["obs_before"]
    return leaves


def _iter_skill_candidates(root: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for index, leaf in enumerate(_index_leaf_actions(root)):
        key = (leaf["task"], leaf["action"])
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            {
                "task": leaf["task"],
                "actions": [leaf["action"]],
                "initial_obs": leaf["obs_before"],
                "final_obs": leaf.get("obs_after", leaf["obs_before"]),
                "completion_note": DEFAULT_WRITEBACK_TEMPLATE,
                "action_start": index,
                "action_end": index + 1,
                "source": "leaf_node",
            }
        )
    return candidates


def _prune_library(path: Path, min_support: int) -> dict[str, Any]:
    payload = _load_json(path) if path.exists() else {"skills": []}
    skills = [item for item in payload.get("skills", []) if isinstance(item, dict)]
    before_count = len(skills)
    kept = []
    dropped = Counter()
    for skill in skills:
        support = int(skill.get("support") or 0)
        if support < min_support:
            dropped["low_support"] += 1
            continue
        skill["writeback_template"] = skill.get("writeback_template") or DEFAULT_WRITEBACK_TEMPLATE
        kept.append(skill)
    payload["skills"] = kept
    payload["pruning"] = {
        "before_count": before_count,
        "after_count": len(kept),
        "min_support": min_support,
        "dropped": dict(dropped),
    }
    _write_json(path, payload)
    return payload["pruning"]


def _copy_selected_trajectory(item: dict[str, Any], output_root: Path, ordinal: int) -> dict[str, Any]:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", item["episode_id"]).strip("_")
    target_dir = output_root / "selected_trajectories" / f"{ordinal:03d}_{slug}"
    target_dir.mkdir(parents=True, exist_ok=True)
    copied = {}
    for kind in ("tree", "history", "cost"):
        source = item.get(kind)
        if source:
            source_path = Path(source)
            if source_path.exists():
                target_path = target_dir / f"{kind}.json"
                shutil.copy2(source_path, target_path)
                copied[kind] = str(target_path)
    metadata = {
        key: value
        for key, value in item.items()
        if key not in {"tree", "history", "cost"}
    }
    metadata["copied_files"] = copied
    _write_json(target_dir / "trajectory_meta.json", metadata)
    return metadata


def _mark_library_frozen(path: Path, source_manifest: dict[str, Any]) -> None:
    payload = _load_json(path)
    if not isinstance(payload, dict):
        return
    payload["frozen"] = True
    payload["frozen_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload["source_manifest"] = source_manifest
    _write_json(path, payload)


def _library_summary(path: Path) -> dict[str, Any]:
    payload = _load_json(path) if path.exists() else {"skills": []}
    skills = payload.get("skills") or []
    kinds = Counter(str(skill.get("skill_kind") or "unknown") for skill in skills)
    support_hist = Counter(str(skill.get("support") or 0) for skill in skills)
    top = sorted(
        (
            {
                "id": skill.get("id"),
                "kind": skill.get("skill_kind"),
                "support": skill.get("support"),
                "confidence": skill.get("confidence"),
                "intent": skill.get("intent"),
                "canonical_task": skill.get("canonical_task") or skill.get("task_key"),
                "canonical_action": skill.get("canonical_action"),
                "example_action": ((skill.get("examples") or [{}])[-1] or {}).get("action", ""),
            }
            for skill in skills
        ),
        key=lambda item: (int(item.get("support") or 0), float(item.get("confidence") or 0.0)),
        reverse=True,
    )[:20]
    return {
        "skill_count": len(skills),
        "kind_counts": dict(kinds),
        "support_histogram": dict(sorted(support_hist.items(), key=lambda kv: int(kv[0]))),
        "top_skills": top,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        default="outputs/recap_baseline/recap",
        help="Path to the ReCAP baseline root containing synchronous/asynchronous outputs.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["synchronous", "asynchronous"],
        choices=["synchronous", "asynchronous"],
    )
    parser.add_argument("--count", type=int, default=0, help="Number of successful trajectories to sample. Use 0 to use all successes.")
    parser.add_argument(
        "--output-dir",
        default="outputs/frozen_leaf_reflex_library",
    )
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--max-actions", type=int, default=1, help="Deprecated; leaf-only extraction always uses one action.")
    parser.add_argument("--max-skill-actions", type=int, default=1, help="Deprecated; kept for command-line compatibility.")
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    successes, warnings = _collect_trajectories(source_root, args.splits)
    selected = _uniform_sample(successes, args.count)

    library_path = output_root / "skill_library" / "frozen_recap_skill_library.json"
    if library_path.exists():
        library_path.unlink()
    failures_path = library_path.with_name(library_path.stem + "_failures.jsonl")
    if failures_path.exists():
        failures_path.unlink()
    library = SkillLibrary(
        {
            "skill_enabled": True,
            "skill_library_path": str(library_path),
        },
        str(output_root / "skill_library"),
    )

    compile_counts = Counter()
    copied_manifest = []
    candidate_count = 0
    compiled_events = []
    for ordinal, item in enumerate(selected):
        copied_manifest.append(_copy_selected_trajectory(item, output_root, ordinal))
        tree = _load_json(Path(item["tree"]))
        candidates = _iter_skill_candidates(tree)
        candidate_count += len(candidates)
        compiled_for_episode = 0
        for candidate in candidates:
            skill = library.record_success(
                candidate["task"],
                candidate["actions"],
                candidate["initial_obs"],
                candidate["final_obs"],
                completion_note=candidate["completion_note"],
            )
            if skill:
                compiled_for_episode += 1
                compile_counts[str(skill.get("skill_kind") or "unknown")] += 1
                compiled_events.append(
                    {
                        "episode_id": item["episode_id"],
                        "task": candidate["task"],
                        "action_count": len(candidate["actions"]),
                        "action": candidate["actions"][0],
                        "skill_id": skill.get("id"),
                        "skill_kind": skill.get("skill_kind"),
                        "support": skill.get("support"),
                        "source": candidate["source"],
                    }
                )
        copied_manifest[-1]["candidate_count"] = len(candidates)
        copied_manifest[-1]["compiled_count"] = compiled_for_episode

    pruning = _prune_library(library_path, args.min_support)

    source_manifest = {
        "source_root": str(source_root),
        "splits": args.splits,
        "available_successes": len(successes),
        "selected_count": len(selected),
        "selection": "all_successes" if args.count <= 0 else "uniform_over_successes_by_episode_order",
        "min_support": args.min_support,
        "skill_schema": "canonical_leaf_task_action_v1",
        "warnings": warnings,
    }
    _mark_library_frozen(library_path, source_manifest)

    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **source_manifest,
        "output_root": str(output_root),
        "skill_library_path": str(library_path),
        "candidate_count": candidate_count,
        "compiled_event_count": len(compiled_events),
        "compiled_kind_events": dict(compile_counts),
        "pruning": pruning,
        "library": _library_summary(library_path),
    }
    _write_json(output_root / "manifest.json", {**summary, "selected_trajectories": copied_manifest})
    _write_json(output_root / "compiled_events.json", compiled_events)
    _write_json(output_root / "summary.json", summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
