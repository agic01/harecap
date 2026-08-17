#!/usr/bin/env python3
"""Run compact-writeback HaReCAP evaluations with balanced shards."""

from __future__ import annotations

import run_robotouille_sharded_recap_skill as base


base.BASE_OVERRIDES = [
    "evaluation.ablation=recap_skill_compact",
    "llm.memory.mode=recap_skill_compact",
    "llm.memory.enabled=false",
    "llm.memory.inject_memory_context=false",
    "+llm.memory.skill_enabled=true",
    "+llm.memory.skill_min_confidence=0.55",
    "+llm.memory.skill_writeback_include_observation=false",
    "llm.memory.max_think_chars=900",
    "llm.memory.max_subtasks=0",
    "llm.api.max_tokens=2048",
    "llm.context_token_limit=30000",
    "llm.api.timeout=300",
]


if __name__ == "__main__":
    raise SystemExit(base.main())
