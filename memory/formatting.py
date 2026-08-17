from __future__ import annotations

from typing import Iterable

from .schemas import MemoryItem


def _memory_to_lines(index: int, item: MemoryItem) -> list[str]:
    lines = [
        f"[Memory {index}] type={item.memory_type} stage={item.stage} confidence={item.confidence:.2f} outcome={item.outcome}",
        f"goal={item.goal_pattern}",
        f"subgoal={item.subgoal_pattern}",
    ]
    if item.parent_task:
        lines.append(f"parent={item.parent_task}")
    if item.state_signature:
        lines.append(f"state={item.state_signature}")
    if item.valid_action_signature:
        lines.append(f"valid_actions={item.valid_action_signature}")
    if item.preconditions:
        lines.append(f"preconditions={item.preconditions}")
    if item.plan_sketch:
        lines.append(f"plan={item.plan_sketch}")
    if item.distilled_rationale:
        lines.append(f"rationale={item.distilled_rationale}")
    if item.action_sketch:
        lines.append(f"action={item.action_sketch}")
    if item.failed_action:
        lines.append(f"failed_action={item.failed_action}")
    if item.corrected_action:
        lines.append(f"corrected_action={item.corrected_action}")
    if item.remaining_subtasks:
        lines.append(f"remaining={item.remaining_subtasks}")
    if item.failure_type:
        lines.append(f"failure={item.failure_type}")
    if item.llm_error_type:
        lines.append(f"llm_error={item.llm_error_type}")
    if item.recovery_strategy:
        lines.append(f"recovery={item.recovery_strategy}")
    return lines


def format_memory_items(items: Iterable[MemoryItem], header: str) -> str:
    items = list(items)
    if not items:
        return ""
    chunks = [header]
    for idx, item in enumerate(items, start=1):
        chunks.extend(_memory_to_lines(idx, item))
    return "\n".join(chunks) + "\n"
