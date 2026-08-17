import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ALFWORLD_ROOT = ROOT / "alfworld-recap"
SPLIT_NAMES = {"synchronous", "asynchronous"}


@dataclass
class ResultRow:
    environment: str
    family: str
    method: str
    run_id: str
    split: str
    episodes: int
    successes: float
    accuracy: float | None
    avg_steps: float | None
    llm_calls: int | None
    total_tokens: int | None
    tokens_per_episode: float | None
    source: str
    status: str


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def status_for(environment: str, split: str, episodes: int) -> str:
    expected = 134 if environment == "ALFWorld" else 100
    if environment != "ALFWorld" and split in {"overall", "all"}:
        expected = 268 if environment == "ALFWorld" else 200
    return "complete" if episodes >= expected else f"partial {episodes}/{expected}"


def classify_method(method: str, source: str) -> str:
    lower = f"{method} {source}".lower()
    if any(token in lower for token in ("io-cot", "io_cot", "/cot", "react", "act")):
        return "baseline"
    if "same_budget" in lower or lower.endswith("/recap") or method.lower() == "recap":
        return "baseline"
    if "nl_v1" in lower:
        if any(token in lower for token in ("contract", "gate", "no_type", "ablation")):
            return "new_ablation"
        return "new_method"
    if any(token in lower for token in ("goal_contract", "goal contract", "gate_only", "gate only", "no_type", "no type")):
        return "old_ablation"
    if any(token in lower for token in ("goal_verified", "recap_gv", "selective_context", "rbeg", "recap-em")):
        return "old_method"
    return "other"


def infer_robotouille_method(path: Path, payload: dict[str, Any] | None = None) -> str:
    text = rel(path).lower()
    payload = payload or {}
    if "display_name" in payload:
        return str(payload["display_name"])
    if "io_cot" in text:
        return "IO-CoT"
    if "react" in text and "recap" not in text:
        return "ReAct"
    if "same_budget" in text or "recap_deepseek" in text:
        return "ReCAP"
    if "goal_verified_nl_v1" in text or "recap_gv_nl_v1" in text:
        return "ReCAP-GV-NL-v1"
    if "goal_verified_v5" in text:
        return "ReCAP-GV-v5"
    if "goal_contract_only" in text:
        return "Goal-contract only"
    if "goal_verified_gate_only" in text:
        return "Gate only"
    if "goal_verified_no_type_hints" in text:
        return "No type hints"
    if "recap_gv" in text:
        return "ReCAP-GV"
    if "recap_em" in text or "rbeg" in text:
        return "ReCAP-EM"
    return path.parent.name


def robotouille_summary_from_results(results_path: Path) -> tuple[int, float, float | None, float | None]:
    data = read_json(results_path)
    rows = {
        key: value
        for key, value in data.items()
        if isinstance(value, dict) and {"done", "steps", "max_steps"} <= set(value)
    }
    episodes = len(rows)
    successes = float(sum(1 for value in rows.values() if value.get("done")))
    avg_steps = (
        sum(float(value.get("steps") or 0) for value in rows.values()) / episodes
        if episodes
        else None
    )
    accuracy = successes / episodes if episodes else None
    return episodes, successes, accuracy, avg_steps


def row_from_record(
    method: str,
    run_id: str,
    split: str,
    record: dict[str, Any],
    source_path: Path,
) -> ResultRow:
    summary = record.get("summary", {}) if isinstance(record, dict) else {}
    usage = record.get("usage", {}) if isinstance(record, dict) else {}
    episodes = int(summary.get("episodes") or 0)
    successes = float(summary.get("successes", summary.get("success", 0)) or 0)
    accuracy = summary.get("accuracy")
    avg_steps = summary.get("average_steps", summary.get("avg_steps"))
    total_tokens = usage.get("total_tokens")
    llm_calls = usage.get("llm_calls")
    tokens_per_episode = (total_tokens / episodes) if total_tokens and episodes else None
    source = rel(source_path)
    return ResultRow(
        environment="Robotouille",
        family=classify_method(method, source),
        method=method,
        run_id=run_id,
        split=split,
        episodes=episodes,
        successes=successes,
        accuracy=float(accuracy) if accuracy is not None else None,
        avg_steps=float(avg_steps) if avg_steps is not None else None,
        llm_calls=int(llm_calls) if llm_calls is not None else None,
        total_tokens=int(total_tokens) if total_tokens is not None else None,
        tokens_per_episode=tokens_per_episode,
        source=source,
        status=status_for("Robotouille", split, episodes),
    )


def is_smoke_path(path: Path) -> bool:
    return "smoke" in rel(path).lower()


def discover_robotouille_combined(include_smoke: bool = False) -> tuple[list[ResultRow], set[Path]]:
    rows: list[ResultRow] = []
    covered_results: set[Path] = set()
    for path in sorted((ROOT / "outputs").glob("**/combined_summary.json")):
        if not include_smoke and is_smoke_path(path):
            continue
        data = read_json(path)
        run_id = str(data.get("run_dir") or rel(path.parent))
        if "splits" in data:
            method = infer_robotouille_method(path, data)
            for split, record in data.get("splits", {}).items():
                rows.append(row_from_record(method, run_id, split, record, path))
                result_path = ROOT / str(record.get("results_path", ""))
                covered_results.add(result_path.resolve())
        if "variants" in data:
            for variant, split_records in data.get("variants", {}).items():
                method = variant.replace("_", " ")
                for split, record in split_records.items():
                    rows.append(row_from_record(method, run_id, split, record, path))
                    result_path = ROOT / str(record.get("results_path", ""))
                    covered_results.add(result_path.resolve())
        if "methods" in data:
            for method_key, method_record in data.get("methods", {}).items():
                method = str(method_record.get("display_name") or method_key)
                for split, record in method_record.get("splits", {}).items():
                    rows.append(row_from_record(method, run_id, split, record, path))
                    result_path = ROOT / str(record.get("results_path", ""))
                    covered_results.add(result_path.resolve())
    return rows, covered_results


def discover_robotouille_direct(covered_results: set[Path], include_smoke: bool = False) -> list[ResultRow]:
    rows: list[ResultRow] = []
    for path in sorted((ROOT / "outputs").glob("**/evaluation/results.json")):
        if not include_smoke and is_smoke_path(path):
            continue
        if path.resolve() in covered_results:
            continue
        episodes, successes, accuracy, avg_steps = robotouille_summary_from_results(path)
        if episodes == 0:
            continue
        parts = set(path.parts)
        split = next((part for part in path.parts if part in SPLIT_NAMES), "unknown")
        method = infer_robotouille_method(path)
        run_id_parts = []
        for part in path.relative_to(ROOT).parts:
            if part in {"evaluation", "results.json"}:
                break
            run_id_parts.append(part)
        run_id = "/".join(run_id_parts)
        source = rel(path)
        rows.append(
            ResultRow(
                environment="Robotouille",
                family=classify_method(method, source),
                method=method,
                run_id=run_id,
                split=split,
                episodes=episodes,
                successes=successes,
                accuracy=accuracy,
                avg_steps=avg_steps,
                llm_calls=None,
                total_tokens=None,
                tokens_per_episode=None,
                source=source,
                status=status_for("Robotouille", split, episodes),
            )
        )
    return rows


def resolve_alfworld_episodes(summary_path: Path, summary: dict[str, Any]) -> Path:
    raw_path = summary.get("episodes_path")
    if raw_path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        candidate = ALFWORLD_ROOT / path
        if candidate.exists():
            return candidate
    return summary_path.with_name("episodes.jsonl")


def infer_alfworld_method(summary_path: Path, summary: dict[str, Any]) -> str:
    method = str(summary.get("method") or summary_path.parent.name)
    mapping = {
        "recap": "ReCAP",
        "react": "ReAct",
        "cot": "CoT",
        "act": "Act",
        "recap_gv": "ReCAP-GV",
        "recap_gv_nl_v1": "ReCAP-GV-NL-v1",
        "goal_verified_nl_v1": "ReCAP-GV-NL-v1",
    }
    return mapping.get(method, method)


def discover_alfworld(include_smoke: bool = False) -> list[ResultRow]:
    rows: list[ResultRow] = []
    for path in sorted((ALFWORLD_ROOT / "outputs").glob("**/summary.json")):
        if not include_smoke and is_smoke_path(path):
            continue
        summary = read_json(path)
        episodes = int(summary.get("episodes") or 0)
        if episodes == 0:
            continue
        successes = float(summary.get("success") or 0)
        accuracy = summary.get("accuracy")
        episodes_path = resolve_alfworld_episodes(path, summary)
        records = read_jsonl(episodes_path)
        avg_steps = (
            sum(float(record.get("steps") or 0) for record in records) / len(records)
            if records
            else None
        )
        method = infer_alfworld_method(path, summary)
        run_id = rel(path.parent)
        source = rel(path)
        rows.append(
            ResultRow(
                environment="ALFWorld",
                family=classify_method(method, source),
                method=method,
                run_id=run_id,
                split="eval_out_of_distribution",
                episodes=episodes,
                successes=successes,
                accuracy=float(accuracy) if accuracy is not None else None,
                avg_steps=avg_steps,
                llm_calls=None,
                total_tokens=None,
                tokens_per_episode=None,
                source=source,
                status=status_for("ALFWorld", "eval_out_of_distribution", episodes),
            )
        )
    return rows


def weighted_average(items: list[ResultRow], attr: str) -> float | None:
    total_weight = sum(item.episodes for item in items if getattr(item, attr) is not None)
    if not total_weight:
        return None
    return sum(float(getattr(item, attr)) * item.episodes for item in items if getattr(item, attr) is not None) / total_weight


def aggregate_rows(rows: list[ResultRow]) -> list[ResultRow]:
    grouped: dict[tuple[str, str, str, str], list[ResultRow]] = defaultdict(list)
    for row in rows:
        grouped[(row.environment, row.family, row.method, row.run_id)].append(row)
    aggregated: list[ResultRow] = []
    for (environment, family, method, run_id), items in grouped.items():
        episodes = sum(item.episodes for item in items)
        successes = sum(item.successes for item in items)
        total_tokens = sum(item.total_tokens or 0 for item in items) or None
        llm_calls = sum(item.llm_calls or 0 for item in items) or None
        tokens_per_episode = total_tokens / episodes if total_tokens and episodes else None
        split = "+".join(sorted({item.split for item in items}))
        source = "; ".join(sorted({item.source for item in items}))
        aggregated.append(
            ResultRow(
                environment=environment,
                family=family,
                method=method,
                run_id=run_id,
                split=split,
                episodes=episodes,
                successes=successes,
                accuracy=successes / episodes if episodes else None,
                avg_steps=weighted_average(items, "avg_steps"),
                llm_calls=llm_calls,
                total_tokens=total_tokens,
                tokens_per_episode=tokens_per_episode,
                source=source,
                status=status_for(environment, "overall", episodes),
            )
        )
    return sorted(aggregated, key=lambda item: (item.environment, item.family, item.method, item.run_id))


def family_counts(rows: list[ResultRow]) -> str:
    counter = Counter((row.environment, row.family) for row in rows)
    lines = [
        "| Environment | Family | Rows |",
        "|---|---|---:|",
    ]
    for (environment, family), count in sorted(counter.items()):
        lines.append(f"| {environment} | {family} | {count} |")
    return "\n".join(lines)


def result_table(rows: list[ResultRow], include_source: bool = False) -> str:
    header = [
        "Environment",
        "Family",
        "Method",
        "Run",
        "Split",
        "Episodes",
        "Success",
        "Accuracy",
        "Avg Steps",
        "Tokens/Ep",
        "Status",
    ]
    if include_source:
        header.append("Source")
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for row in rows:
        values = [
            row.environment,
            row.family,
            row.method,
            row.run_id,
            row.split,
            str(row.episodes),
            fmt(row.successes),
            fmt(row.accuracy),
            fmt(row.avg_steps),
            fmt(row.tokens_per_episode),
            row.status,
        ]
        if include_source:
            values.append(row.source)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build markdown result tables for all ReCAP experiments.")
    parser.add_argument("--output", default="doc/generated_recap_em_results.md")
    parser.add_argument("--json-output", default="doc/generated_recap_em_results.json")
    parser.add_argument("--include-source", action="store_true")
    parser.add_argument("--include-smoke", action="store_true")
    parser.add_argument("--no-direct-results", action="store_true")
    parser.add_argument("--baseline-run-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--method", action="append", nargs=3, default=[], help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    robotouille_rows, covered = discover_robotouille_combined(include_smoke=args.include_smoke)
    if not args.no_direct_results:
        robotouille_rows.extend(discover_robotouille_direct(covered, include_smoke=args.include_smoke))
    alfworld_rows = discover_alfworld(include_smoke=args.include_smoke)
    rows = robotouille_rows + alfworld_rows
    overall = aggregate_rows(rows)

    generated_at = datetime.now(timezone.utc).isoformat()
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n\n".join(
            [
                "# ReCAP Experiment Result Tables",
                f"Generated at: `{generated_at}`",
                "## Coverage",
                family_counts(rows),
                "## Overall",
                result_table(overall, include_source=args.include_source),
                "## Robotouille By Split",
                result_table(
                    sorted(robotouille_rows, key=lambda item: (item.family, item.method, item.run_id, item.split)),
                    include_source=args.include_source,
                ),
                "## ALFWorld",
                result_table(
                    sorted(alfworld_rows, key=lambda item: (item.family, item.method, item.run_id)),
                    include_source=args.include_source,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    json_output = ROOT / args.json_output
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(
        json.dumps(
            {
                "generated_at": generated_at,
                "rows": [asdict(row) for row in rows],
                "overall": [asdict(row) for row in overall],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(output)
    print(json_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
