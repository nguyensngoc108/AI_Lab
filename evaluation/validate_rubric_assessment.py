"""Validate task-level subjective rubric assessments against the frozen benchmark."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK = ROOT / "evaluation/benchmarks/benchmark_v1.jsonl"
DEFAULT_ASSESSMENT = ROOT / "evaluation/reports/baseline_20261124_173010_rubric_assessment.jsonl"
EXPECTED_EVIDENCE = "subjective rubric review; not execution-verified"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def capability_group(category: str) -> str:
    if category in {"code_generation", "debugging", "testing"}:
        return "implementation"
    return {
        "review_refactoring": "review",
        "architecture": "architecture",
        "requirements_business_logic": "requirements_analysis",
        "general_instruction_following": "general_instruction_following",
    }[category]


def criterion_value(item: dict[str, Any], primary: str, alternative: str) -> Any:
    return item[primary] if primary in item else item.get(alternative)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--assessment", type=Path, default=DEFAULT_ASSESSMENT)
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()

    benchmark = load_jsonl(args.benchmark)
    expected = {task["id"]: task for task in benchmark if task["evaluation_method"] == "rubric"}
    assessments = load_jsonl(args.assessment)
    errors: list[str] = []
    ids = [item.get("task_id") for item in assessments]
    duplicate_ids = sorted(task_id for task_id, count in Counter(ids).items() if count > 1)
    if duplicate_ids:
        errors.append(f"duplicate assessed IDs: {duplicate_ids}")
    missing = sorted(set(expected) - set(ids))
    extra = sorted(set(ids) - set(expected))
    if missing:
        errors.append(f"missing assessed IDs: {missing}")
    if extra:
        errors.append(f"unexpected assessed IDs: {extra}")

    for item in assessments:
        task_id = item.get("task_id")
        if task_id not in expected:
            continue
        task = expected[task_id]
        prefix = f"{task_id}:"
        if item.get("category") != task["category"]:
            errors.append(f"{prefix} category mismatch")
        if item.get("difficulty") != task["difficulty"]:
            errors.append(f"{prefix} difficulty mismatch")
        if item.get("capability_group") != capability_group(task["category"]):
            errors.append(f"{prefix} capability group mismatch")
        if item.get("evidence_basis") != EXPECTED_EVIDENCE:
            errors.append(f"{prefix} invalid evidence basis")
        if item.get("confidence") not in {"low", "medium", "high"}:
            errors.append(f"{prefix} invalid confidence")
        if not isinstance(item.get("potential_instruction_following_failure"), bool):
            errors.append(f"{prefix} instruction-following flag is not boolean")
        if not isinstance(item.get("strengths"), list) or not isinstance(item.get("weaknesses"), list):
            errors.append(f"{prefix} strengths/weaknesses must be arrays")

        expected_rubric = {entry["criterion"]: float(entry["max_score"]) for entry in task["evaluation"]["rubric"]}
        observed_entries = item.get("criterion_scores", [])
        observed_rubric = {entry.get("criterion"): entry for entry in observed_entries if isinstance(entry, dict)}
        if set(observed_rubric) != set(expected_rubric):
            errors.append(f"{prefix} criterion names do not match benchmark")
            continue
        awarded_total = 0.0
        for criterion, maximum in expected_rubric.items():
            entry = observed_rubric[criterion]
            observed_max = criterion_value(entry, "max", "max_score")
            awarded = criterion_value(entry, "awarded", "awarded_score")
            if observed_max != maximum:
                errors.append(f"{prefix} max mismatch for {criterion!r}")
            if not isinstance(awarded, (int, float)) or isinstance(awarded, bool) or not 0 <= float(awarded) <= maximum:
                errors.append(f"{prefix} invalid award for {criterion!r}")
            else:
                awarded_total += float(awarded)
            if not str(entry.get("reason", "")).strip():
                errors.append(f"{prefix} missing reason for {criterion!r}")
        rubric_max = sum(expected_rubric.values())
        if rubric_max != 100 or item.get("rubric_max_score") != 100:
            errors.append(f"{prefix} rubric maximum is not 100")
        if item.get("subjective_score_0_100") != awarded_total:
            errors.append(f"{prefix} score {item.get('subjective_score_0_100')} != awarded total {awarded_total}")

    grouped: dict[str, list[float]] = defaultdict(list)
    by_category: dict[str, list[float]] = defaultdict(list)
    by_difficulty: dict[str, list[float]] = defaultdict(list)
    for item in assessments:
        score = item.get("subjective_score_0_100")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            grouped[str(item.get("capability_group"))].append(float(score))
            by_category[str(item.get("category"))].append(float(score))
            by_difficulty[str(item.get("difficulty"))].append(float(score))

    def summarize(groups: dict[str, list[float]]) -> dict[str, dict[str, float | int]]:
        return {
            name: {"tasks": len(scores), "mean": round(statistics.fmean(scores), 2), "median": round(statistics.median(scores), 2)}
            for name, scores in sorted(groups.items()) if scores
        }

    summary = {
        "valid": not errors,
        "expected_tasks": len(expected),
        "assessed_tasks": len(assessments),
        "unique_assessed_ids": len(set(ids)),
        "errors": errors,
        "by_capability_group": summarize(grouped),
        "by_category": summarize(by_category),
        "by_difficulty": summarize(by_difficulty),
        "potential_instruction_following_failures": sum(bool(item.get("potential_instruction_following_failure")) for item in assessments),
        "confidence_counts": dict(sorted(Counter(item.get("confidence") for item in assessments).items(), key=lambda pair: str(pair[0]))),
        "evidence_basis": EXPECTED_EVIDENCE,
    }
    if args.summary_output:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
