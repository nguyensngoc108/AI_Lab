"""Deterministically validate and summarize a saved baseline generation run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "evaluation/benchmarks/benchmark_v1.jsonl"
DEFAULT_RESULTS = ROOT / "evaluation/baseline/baseline_20261124_173010.jsonl"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def metric_summary(values: list[float]) -> dict[str, float]:
    return {
        "min": round(min(values), 4),
        "median": round(statistics.median(values), 4),
        "mean": round(statistics.fmean(values), 4),
        "p90": round(percentile(values, 0.90), 4),
        "p95": round(percentile(values, 0.95), 4),
        "max": round(max(values), 4),
        "sum": round(sum(values), 4),
    }


def repetition_metrics(text: str) -> dict[str, float | int]:
    lines = [re.sub(r"\s+", " ", line.strip().lower()) for line in text.splitlines() if line.strip()]
    repeated_lines = sum(count - 1 for count in Counter(lines).values() if count > 1)
    words = re.findall(r"\b[\w'-]+\b", text.lower())
    trigrams = [tuple(words[index:index + 3]) for index in range(max(0, len(words) - 2))]
    repeated_trigrams = sum(count - 1 for count in Counter(trigrams).values() if count > 1)
    return {
        "nonempty_lines": len(lines),
        "repeated_line_ratio": round(repeated_lines / max(1, len(lines)), 4),
        "word_count": len(words),
        "repeated_trigram_ratio": round(repeated_trigrams / max(1, len(trigrams)), 4),
    }


def capability_group(category: str) -> str:
    if category in {"code_generation", "debugging", "testing"}:
        return "implementation"
    if category == "review_refactoring":
        return "review"
    if category == "architecture":
        return "architecture"
    if category == "requirements_business_logic":
        return "requirements_analysis"
    return "general_instruction_following"


def format_flags(task: dict[str, Any], response: str) -> list[str]:
    expected = task["prompt"]["response_format"]
    flags: list[str] = []
    stripped = response.strip()
    if expected == "code_only":
        if stripped.startswith("```"):
            flags.append("code_only_wrapped_in_fence")
        first_line = stripped.splitlines()[0].lower() if stripped else ""
        if any(first_line.startswith(prefix) for prefix in ("here", "sure", "below", "this ")):
            flags.append("code_only_preface")
    elif expected == "structured_response":
        has_structure = bool(re.search(r"(?m)^(#{1,6}\s+|[-*]\s+|\d+[.)]\s+)", response))
        if not has_structure:
            flags.append("structured_response_without_detected_structure")
    if not stripped:
        flags.append("empty_response")
    return flags


def grouped_metrics(tasks: dict[str, dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[capability_group(tasks[row["task_id"]]["category"])].append(row)
    output: dict[str, Any] = {}
    for name, group in sorted(groups.items()):
        output[name] = {
            "tasks": len(group),
            "output_tokens": metric_summary([float(item["output_tokens"]) for item in group]),
            "generation_seconds": metric_summary([float(item["generation_seconds"]) for item in group]),
            "tokens_per_second": metric_summary([float(item["tokens_per_second"]) for item in group]),
        }
    return output


def render_markdown(report: dict[str, Any]) -> str:
    aggregate = report["aggregate"]
    coverage = report["coverage"]
    anomalies = report["anomalies"]
    lines = [
        "# Gemma Baseline Deterministic Analysis",
        "",
        f"Run: `{report['run_id']}`",
        "",
        "## Integrity and coverage",
        "",
        f"- Dataset SHA-256: `{report['files']['dataset_sha256']}`",
        f"- Results SHA-256: `{report['files']['results_sha256']}`",
        f"- Metadata SHA-256: `{report['files']['metadata_sha256']}`",
        f"- Dataset fingerprint matches metadata: **{report['integrity']['dataset_hash_matches_metadata']}**",
        f"- Tasks: {coverage['result_rows']} results / {coverage['dataset_tasks']} dataset tasks; missing {len(coverage['missing_task_ids'])}; extra {len(coverage['extra_task_ids'])}; duplicate {len(coverage['duplicate_task_ids'])}",
        f"- Statuses: `{coverage['statuses']}`",
        "",
        "## Aggregate generation",
        "",
        f"- Output tokens: {aggregate['output_tokens']['sum']:.0f} total; {aggregate['output_tokens']['median']:.1f} median; {aggregate['output_tokens']['p95']:.1f} p95",
        f"- Recorded generation time: {aggregate['generation_seconds']['sum']:.2f} seconds total; {aggregate['generation_seconds']['median']:.2f} median; {aggregate['generation_seconds']['p95']:.2f} p95",
        f"- Throughput: {aggregate['tokens_per_second']['median']:.2f} median tokens/s; {aggregate['tokens_per_second']['p95']:.2f} p95",
        f"- Peak allocated VRAM: {aggregate['peak_vram_gib']['max']:.4f} GiB maximum across tasks",
    ]
    if report.get("user_reported_wall_runtime_seconds") is not None:
        lines.append(f"- User-reported wall runtime: {report['user_reported_wall_runtime_seconds']:.2f} seconds")
    lines.extend([
        "- Performance is potentially confounded by concurrent gaming and is not a clean hardware benchmark.",
        "",
        "## Deterministic anomaly flags",
        "",
        f"- Token-limit responses: {', '.join(anomalies['token_limit_task_ids']) or 'none'}",
        f"- Repetition candidates: {', '.join(item['task_id'] for item in anomalies['repetition_candidates']) or 'none'}",
        f"- Unusually slow candidates: {', '.join(item['task_id'] for item in anomalies['unusually_slow_tasks']) or 'none'}",
        f"- Potential response-format failures: {len(anomalies['format_flags'])}",
        "",
        "These are deterministic screening flags, not correctness judgments. Execution and rubric reports supply separate evidence.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    parser.add_argument("--user-reported-wall-runtime", type=float)
    args = parser.parse_args()

    metadata_path = args.metadata or args.results.with_name(args.results.stem + "_metadata.json")
    tasks_list = load_jsonl(args.dataset)
    rows = load_jsonl(args.results)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    tasks = {task["id"]: task for task in tasks_list}
    ids = [row["task_id"] for row in rows]
    duplicate_ids = sorted(task_id for task_id, count in Counter(ids).items() if count > 1)
    missing_ids = sorted(set(tasks) - set(ids))
    extra_ids = sorted(set(ids) - set(tasks))
    dataset_hash = digest(args.dataset)

    durations = [float(row["generation_seconds"]) for row in rows]
    median_duration = statistics.median(durations)
    mad = statistics.median(abs(value - median_duration) for value in durations)
    slow_threshold = max(percentile(durations, 0.95), median_duration + 3 * mad)
    repetition = []
    format_issues = []
    for row in rows:
        metrics = repetition_metrics(row.get("response", ""))
        # Repeated braces and common statements make line-level repetition noisy
        # for source code. High trigram reuse is the conservative signal used
        # for the primary repetitive-generation flag.
        if metrics["repeated_trigram_ratio"] >= 0.45:
            repetition.append({"task_id": row["task_id"], **metrics})
        for flag in format_flags(tasks[row["task_id"]], row.get("response", "")):
            format_issues.append({"task_id": row["task_id"], "flag": flag})

    report: dict[str, Any] = {
        "analysis_version": "1.0.0",
        "run_id": metadata["run_id"],
        "files": {
            "dataset": str(args.dataset.resolve()),
            "dataset_sha256": dataset_hash,
            "results": str(args.results.resolve()),
            "results_sha256": digest(args.results),
            "metadata": str(metadata_path.resolve()),
            "metadata_sha256": digest(metadata_path),
        },
        "integrity": {
            "dataset_hash_matches_metadata": dataset_hash == metadata.get("dataset_sha256"),
            "task_count_matches_metadata": len(rows) == metadata.get("task_count"),
            "run_ids_match_metadata": sorted({row.get("run_id") for row in rows}) == [metadata.get("run_id")],
        },
        "coverage": {
            "dataset_tasks": len(tasks_list),
            "result_rows": len(rows),
            "unique_result_task_ids": len(set(ids)),
            "missing_task_ids": missing_ids,
            "extra_task_ids": extra_ids,
            "duplicate_task_ids": duplicate_ids,
            "statuses": dict(sorted(Counter(row.get("status") for row in rows).items())),
        },
        "aggregate": {
            "input_tokens": metric_summary([float(row["input_tokens"]) for row in rows]),
            "output_tokens": metric_summary([float(row["output_tokens"]) for row in rows]),
            "generation_seconds": metric_summary(durations),
            "tokens_per_second": metric_summary([float(row["tokens_per_second"]) for row in rows]),
            "peak_vram_gib": metric_summary([float(row["peak_vram_gib"]) for row in rows]),
        },
        "by_capability_group": grouped_metrics(tasks, rows),
        "anomalies": {
            "token_limit_task_ids": [row["task_id"] for row in rows if row.get("token_limit_reached")],
            "repetition_candidates": repetition,
            "slow_threshold_seconds": round(slow_threshold, 4),
            "unusually_slow_tasks": [
                {"task_id": row["task_id"], "generation_seconds": row["generation_seconds"], "output_tokens": row["output_tokens"]}
                for row in rows if float(row["generation_seconds"]) > slow_threshold
            ],
            "slowest_tasks": [
                {"task_id": row["task_id"], "generation_seconds": row["generation_seconds"], "output_tokens": row["output_tokens"], "tokens_per_second": row["tokens_per_second"]}
                for row in sorted(rows, key=lambda item: float(item["generation_seconds"]), reverse=True)[:10]
            ],
            "format_flags": format_issues,
        },
        "user_reported_wall_runtime_seconds": args.user_reported_wall_runtime,
        "performance_caveat": "Concurrent gaming may have affected latency and throughput.",
    }

    failures = [name for name, passed in report["integrity"].items() if not passed]
    if missing_ids or extra_ids or duplicate_ids or failures:
        raise ValueError(f"Baseline integrity failure: {failures=}, {missing_ids=}, {extra_ids=}, {duplicate_ids=}")

    json_output = args.json_output or ROOT / f"evaluation/reports/baseline_{report['run_id']}_analysis.json"
    markdown_output = args.markdown_output or ROOT / f"evaluation/reports/baseline_{report['run_id']}_analysis.md"
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"json_report": str(json_output), "markdown_report": str(markdown_output), "coverage": report["coverage"], "aggregate": report["aggregate"], "anomalies": report["anomalies"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
