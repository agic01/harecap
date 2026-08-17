from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional
import time
import uuid


@dataclass
class MemoryItem:
    memory_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    memory_type: str = "episodic"
    stage: str = ""
    environment_name: Optional[str] = None
    task_family: str = ""
    goal_pattern: str = ""
    parent_task: str = ""
    subgoal_pattern: str = ""
    recursion_depth: int = 0
    state_signature: str = ""
    valid_action_signature: str = ""
    preconditions: str = ""
    plan_sketch: str = ""
    distilled_rationale: str = ""
    action_sketch: str = ""
    failed_action: str = ""
    corrected_action: str = ""
    remaining_subtasks: str = ""
    outcome: str = "unknown"
    failure_type: str = ""
    recovery_strategy: str = ""
    llm_error_type: str = ""
    cost: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.5
    retrieval_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    contradiction_count: int = 0
    last_used_at: float = 0.0
    promotion_count: int = 0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryItem":
        valid_fields = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in valid_fields})
