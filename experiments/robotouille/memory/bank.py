from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence

from .schemas import MemoryItem


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(_normalize_text(text)))


def _jaccard(lhs: str, rhs: str) -> float:
    lhs_tokens = _tokenize(lhs)
    rhs_tokens = _tokenize(rhs)
    if not lhs_tokens or not rhs_tokens:
        return 0.0
    return len(lhs_tokens & rhs_tokens) / len(lhs_tokens | rhs_tokens)


def build_valid_action_signature(valid_actions: Sequence[str] | None, max_items: int = 24) -> str:
    if not valid_actions:
        return ""
    action_types = []
    seen = set()
    for action in valid_actions:
        normalized = _normalize_text(str(action))
        if not normalized:
            continue
        action_type = normalized.split(" ", 1)[0]
        if action_type not in seen:
            seen.add(action_type)
            action_types.append(action_type)
        if len(action_types) >= max_items:
            break
    return " ".join(action_types)


def build_state_signature(
    obs: str,
    valid_actions: Sequence[str] | None = None,
    max_lines: int = 10,
    use_structured: bool = False,
) -> str:
    lines = []
    for raw_line in obs.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("Here is the current environment observation:"):
            continue
        if line.startswith("Valid Actions:"):
            break
        lines.append(line)
        if len(lines) >= max_lines:
            break
    signature = " | ".join(lines)
    if not use_structured:
        return signature
    valid_action_signature = build_valid_action_signature(valid_actions)
    if valid_action_signature:
        signature = f"{signature} | valid_action_types={valid_action_signature}"
    return signature


class HierarchicalMemoryBank:
    def __init__(
        self,
        root_dir: str,
        enabled: bool = False,
        environment_name: Optional[str] = None,
        top_k: int = 3,
        min_score: float = 0.18,
        storage_layout: str = "legacy",
        raw_event_run_id: Optional[str] = None,
    ) -> None:
        self.enabled = enabled
        self.environment_name = environment_name
        self.top_k = top_k
        self.min_score = min_score
        self.storage_layout = storage_layout
        self.raw_event_run_id = raw_event_run_id or "default"
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.memory_path = self.root_dir / "memory_items.jsonl"
        self.cases_dir = self.root_dir / "cases"
        self.schemas_dir = self.root_dir / "schemas"
        self.raw_events_dir = self.root_dir / "raw_events" / self.raw_event_run_id
        self.indexes_dir = self.root_dir / "indexes"
        self.stats_dir = self.root_dir / "stats"
        if self.storage_layout == "rbeg":
            for directory in (
                self.cases_dir,
                self.schemas_dir,
                self.raw_events_dir,
                self.indexes_dir,
                self.stats_dir,
            ):
                directory.mkdir(parents=True, exist_ok=True)

    def _case_path(self, memory_type: str) -> Path:
        if memory_type == "failure_recovery":
            return self.cases_dir / "failure_recovery.jsonl"
        if memory_type == "procedural":
            return self.schemas_dir / "procedural.jsonl"
        return self.cases_dir / "episodic.jsonl"

    def _storage_paths(self) -> list[Path]:
        if self.storage_layout != "rbeg":
            return [self.memory_path]
        return [
            self.cases_dir / "episodic.jsonl",
            self.cases_dir / "failure_recovery.jsonl",
            self.schemas_dir / "procedural.jsonl",
        ]

    def _path_for_item(self, item: MemoryItem) -> Path:
        if self.storage_layout == "rbeg":
            return self._case_path(item.memory_type)
        return self.memory_path

    def _load_from_path(self, path: Path) -> List[MemoryItem]:
        if not path.exists():
            return []
        items: List[MemoryItem] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                items.append(MemoryItem.from_dict(json.loads(line)))
        return items

    def _load_all(self) -> List[MemoryItem]:
        items: List[MemoryItem] = []
        seen = set()
        for path in self._storage_paths():
            for item in self._load_from_path(path):
                if item.memory_id in seen:
                    continue
                seen.add(item.memory_id)
                items.append(item)
        return items

    def _save_all(self, items: Iterable[MemoryItem]) -> None:
        buckets: dict[Path, list[MemoryItem]] = {}
        for item in items:
            buckets.setdefault(self._path_for_item(item), []).append(item)
        if self.storage_layout == "rbeg":
            for path in self._storage_paths():
                if path.exists() and path not in buckets:
                    path.write_text("", encoding="utf-8")
        for path, path_items in buckets.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as fh:
                for item in path_items:
                    fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    def add(self, item: MemoryItem) -> None:
        if not self.enabled:
            return
        path = self._path_for_item(item)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    def raw_event_path(self, episode_id: str) -> Path:
        safe_episode_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", episode_id).strip("_")
        return self.raw_events_dir / f"{safe_episode_id or 'episode'}.jsonl"

    def log_raw_event(self, episode_id: str, event: dict[str, Any]) -> None:
        if not self.enabled or self.storage_layout != "rbeg":
            return
        path = self.raw_event_path(episode_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def write_stats(self, name: str, stats: dict[str, Any]) -> None:
        if not self.enabled or self.storage_layout != "rbeg":
            return
        self.stats_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
        path = self.stats_dir / f"{safe_name or 'stats'}.json"
        path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    def retrieve(
        self,
        goal_pattern: str,
        subgoal_pattern: str = "",
        state_signature: str = "",
        valid_action_signature: str = "",
        memory_type: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> List[MemoryItem]:
        if not self.enabled:
            return []
        items = self._load_all()
        scored: list[tuple[float, MemoryItem]] = []
        query_goal = goal_pattern or ""
        query_subgoal = subgoal_pattern or ""
        query_state = state_signature or ""
        query_valid_actions = valid_action_signature or ""
        for item in items:
            if self.environment_name and item.environment_name not in (None, self.environment_name):
                continue
            if memory_type and item.memory_type != memory_type:
                continue
            score = (
                0.40 * _jaccard(query_goal, item.goal_pattern)
                + 0.30 * _jaccard(query_subgoal, item.subgoal_pattern)
                + 0.10 * _jaccard(query_state, item.state_signature)
                + 0.05 * _jaccard(query_valid_actions, item.valid_action_signature)
                + 0.15 * item.confidence
            )
            if score < self.min_score:
                continue
            scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        results = [item for _, item in scored[: (top_k or self.top_k)]]
        if results:
            self._apply_retrieval_feedback([item.memory_id for item in results])
        return results

    def retrieve_root(self, goal_pattern: str, top_k: Optional[int] = None) -> List[MemoryItem]:
        return self.retrieve(goal_pattern=goal_pattern, memory_type="procedural", top_k=top_k) or self.retrieve(
            goal_pattern=goal_pattern,
            memory_type="episodic",
            top_k=top_k,
        )

    def retrieve_failure(
        self,
        goal_pattern: str,
        subgoal_pattern: str,
        state_signature: str,
        valid_action_signature: str = "",
    ) -> List[MemoryItem]:
        return self.retrieve(
            goal_pattern=goal_pattern,
            subgoal_pattern=subgoal_pattern,
            state_signature=state_signature,
            valid_action_signature=valid_action_signature,
            memory_type="failure_recovery",
        )

    def _apply_retrieval_feedback(self, memory_ids: list[str]) -> None:
        items = self._load_all()
        changed = False
        now = time.time()
        for item in items:
            if item.memory_id in memory_ids:
                item.retrieval_count += 1
                item.last_used_at = now
                changed = True
        if changed:
            self._save_all(items)

    def update_confidence(
        self,
        memory_ids: Iterable[str],
        success: bool = False,
        contradiction: bool = False,
    ) -> None:
        if not self.enabled:
            return
        target_ids = set(memory_ids)
        if not target_ids:
            return
        items = self._load_all()
        changed = False
        now = time.time()
        for item in items:
            if item.memory_id not in target_ids:
                continue
            if contradiction:
                item.contradiction_count += 1
                item.confidence = max(0.0, item.confidence - 0.08)
            elif success:
                item.success_count += 1
                item.confidence = min(1.0, item.confidence + 0.06)
            else:
                item.failure_count += 1
                item.confidence = max(0.0, item.confidence - 0.04)
            item.last_used_at = now
            changed = True
        if changed:
            self._save_all(items)

    def maybe_promote_procedural(self, goal_pattern: str, subgoal_pattern: str) -> None:
        if not self.enabled:
            return
        items = self._load_all()
        matching = [
            item for item in items
            if item.memory_type == "episodic"
            and item.outcome == "success"
            and item.goal_pattern == goal_pattern
            and item.subgoal_pattern == subgoal_pattern
        ]
        if len(matching) < 3:
            return
        best = max(matching, key=lambda item: (item.confidence, item.success_count, -item.failure_count))
        procedural_exists = any(
            item.memory_type == "procedural"
            and item.goal_pattern == goal_pattern
            and item.subgoal_pattern == subgoal_pattern
            for item in items
        )
        if procedural_exists:
            return
        promoted = MemoryItem(
            memory_type="procedural",
            stage="schema_promotion",
            environment_name=self.environment_name,
            goal_pattern=goal_pattern,
            subgoal_pattern=subgoal_pattern,
            parent_task=best.parent_task,
            recursion_depth=best.recursion_depth,
            state_signature=best.state_signature,
            valid_action_signature=best.valid_action_signature,
            preconditions=best.preconditions,
            plan_sketch=best.plan_sketch,
            distilled_rationale=best.distilled_rationale,
            action_sketch=best.action_sketch,
            outcome="success",
            recovery_strategy=best.recovery_strategy,
            confidence=min(0.95, best.confidence + 0.1),
            promotion_count=1,
            cost={"source_memory_count": len(matching)},
        )
        items.append(promoted)
        self._save_all(items)
