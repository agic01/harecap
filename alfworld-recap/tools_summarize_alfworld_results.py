from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sum_usage(rows: list[dict]) -> dict:
    usage_rows = [row.get("usage") or {} for row in rows]
    return {
        "llm_call_count": sum(item.get("llm_call_count", 0) for item in usage_rows),
        "prompt_tokens": sum(item.get("prompt_tokens", 0) for item in usage_rows),
        "completion_tokens": sum(item.get("completion_tokens", 0) for item in usage_rows),
        "total_tokens": sum(item.get("total_tokens", 0) for item in usage_rows),
    }


def sum_habitual(rows: list[dict]) -> dict:
    stats = [row.get("habitual_action") or {} for row in rows]
    keys = [
        "skill_lookup_count",
        "skill_hit_count",
        "skill_complete_count",
        "skill_abort_count",
    ]
    out = {key: sum(item.get(key, 0) for item in stats) for key in keys}
    lookups = out["skill_lookup_count"]
    out["hit_rate"] = out["skill_hit_count"] / lookups if lookups else 0.0
    out["complete_rate_per_lookup"] = out["skill_complete_count"] / lookups if lookups else 0.0
    return out


def summarize_dir(output_dir: Path) -> dict:
    rows = read_jsonl(output_dir / "episodes.jsonl")
    successes = [row for row in rows if row.get("success")]
    failures = [row for row in rows if not row.get("success")]
    usage = sum_usage(rows)
    return {
        "output_dir": str(output_dir),
        "episodes": len(rows),
        "success": len(successes),
        "failure": len(failures),
        "accuracy": len(successes) / len(rows) if rows else 0.0,
        "avg_steps": mean([row.get("steps", 0) for row in rows]) if rows else 0.0,
        "usage": usage,
        "avg_total_tokens": usage["total_tokens"] / len(rows) if rows else 0.0,
        "avg_llm_calls": usage["llm_call_count"] / len(rows) if rows else 0.0,
        "habitual_action": sum_habitual(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dirs", nargs="+")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    summaries = [summarize_dir(Path(item)) for item in args.output_dirs]
    if args.json:
        print(json.dumps(summaries, ensure_ascii=False, indent=2))
        return

    print("| output | episodes | success | acc | avg steps | avg llm | avg tokens | skill hit/lookup |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in summaries:
        habitual = item["habitual_action"]
        print(
            "| {output_dir} | {episodes} | {success} | {accuracy:.2%} | "
            "{avg_steps:.2f} | {avg_llm_calls:.2f} | {avg_total_tokens:.0f} | "
            "{skill_hit_count}/{skill_lookup_count} |".format(
                **item,
                **habitual,
            )
        )


if __name__ == "__main__":
    main()
