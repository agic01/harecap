#!/usr/bin/env python3
"""Run one Robotouille HaReCAP episode with the bundled frozen library."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "data/frozen_libraries/robotouille/frozen_leaf_reflex_library.json"


def build_command(output_dir: Path) -> list[str]:
    return [
        sys.executable,
        "main.py",
        "+experiments=ReAct/paper_deepseek/synchronous.yaml",
        f"hydra.run.dir={output_dir}",
        "+evaluation.episode_indices=[0]",
        "evaluation.ablation=recap_skill",
        "llm.memory.mode=recap_skill",
        "llm.memory.enabled=false",
        "llm.memory.inject_memory_context=false",
        "+llm.memory.skill_enabled=true",
        "+llm.memory.skill_min_confidence=0.55",
        "+llm.memory.skill_min_execute_support=2",
        f"+llm.memory.skill_library_path={LIBRARY}",
        "+llm.memory.skill_library_frozen=true",
        "llm.memory.max_think_chars=900",
        "llm.memory.max_subtasks=0",
        "llm.api.max_tokens=2048",
        "llm.context_token_limit=30000",
        "llm.api.timeout=300",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.output_dir) if args.output_dir else ROOT / "outputs" / "smoke" / time.strftime("%Y%m%d_%H%M%S_robotouille")
    command = build_command(output_dir.resolve())
    print(" ".join(map(str, command)))
    if args.dry_run:
        return 0
    if not (ROOT / ".env").exists():
        raise SystemExit("Missing .env. Copy .env.example to .env and configure the LLM endpoint.")
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

