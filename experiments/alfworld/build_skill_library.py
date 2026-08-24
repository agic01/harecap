#!/usr/bin/env python3
"""Build a frozen ALFWorld HaReCAP habitual-action library from successful runs."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def canonical_action(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\b\d+\b", "<id>", text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-support", type=int, default=1)
    args = parser.parse_args()

    source = Path(args.episodes)
    counts: Counter[str] = Counter()
    examples: dict[str, set[str]] = {}
    with source.open(encoding="utf-8") as reader:
        for line in reader:
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("success"):
                continue
            for action in row.get("actions") or []:
                key = canonical_action(action)
                counts[key] += 1
                examples.setdefault(key, set()).add(action)

    skills = [
        {
            "canonical_action": key,
            "support": count,
            "examples": sorted(examples[key])[:8],
        }
        for key, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        if count >= args.min_support
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "source": str(source),
                "normalization": "lowercase + whitespace collapse + numeric ids -> <id>",
                "min_support_saved": args.min_support,
                "skill_count": len(skills),
                "skills": skills,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(skills)} skills to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
