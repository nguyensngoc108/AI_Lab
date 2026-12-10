"""Validate subjective architect-suite assessments against the frozen rubrics."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK = ROOT / "evaluation/architect_suite/architect_benchmark_v1.jsonl"
DEFAULT_ASSESSMENT = ROOT / "evaluation/reports/architect_baseline_20261124_204942_rubric_assessment.jsonl"
DEFAULT_SUMMARY = ROOT / "evaluation/reports/architect_baseline_20261124_204942_rubric_summary.json"
EVIDENCE_BASIS = "subjective rubric review; not execution-verified"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def summarize(groups: dict[str, list[float]]) -> dict[str, dict[str, float | int]]:
    return {
        name: {
            "tasks": len(scores),
            "mean": round(statistics.fmean(scores), 2),
            "median": round(statistics.median(scores), 2),
            "min": min(scores),
            "max": max(scores),
        }
        for name, scores in sorted(groups.items()) if scores
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--assessment", type=Path, default=DEFAULT_ASSESSMENT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()
    tasks = load_jsonl(args.benchmark)
    expected = {task["id"]: task for task in tasks}
    assessments = load_jsonl(args.assessment)
    errors: list[str] = []
    ids = [item.get("task_id") for item in assessments]
    duplicates = sorted(task_id for task_id, count in Counter(ids).items() if count > 1)
    missing = sorted(set(expected) - set(ids))
    extra = sorted(set(ids) - set(expected))
    if duplicates:
        errors.append(f"duplicate assessed IDs: {duplicates}")
    if missing:
        errors.append(f"missing assessed IDs: {missing}")
    if extra:
        errors.append(f"unexpected assessed IDs: {extra}")

    category_scores: dict[str, list[float]] = defaultdict(list)
    difficulty_scores: dict[str, list[float]] = defaultdict(list)
    tag_counts: Counter[str] = Counter()
    for item in assessments:
        task_id = item.get("task_id")
        if task_id not in expected:
            continue
        task = expected[task_id]
        prefix = f"{task_id}:"
        for key in ("category", "capability_group"):
            if item.get(key) != task["category"]:
                errors.append(f"{prefix} {key} mismatch")
        if item.get("difficulty") != task["difficulty"]:
            errors.append(f"{prefix} difficulty mismatch")
        if item.get("rubric_max_score") != 100:
            errors.append(f"{prefix} rubric_max_score must be 100")
        if item.get("evidence_basis") != EVIDENCE_BASIS:
            errors.append(f"{prefix} invalid evidence basis")
        if item.get("confidence") not in {"low", "medium", "high"}:
            errors.append(f"{prefix} invalid confidence")
        if not isinstance(item.get("potential_instruction_following_failure"), bool):
            errors.append(f"{prefix} instruction-following flag must be boolean")
        for key in ("strengths", "weaknesses", "recurring_pattern_tags"):
            if not isinstance(item.get(key), list):
                errors.append(f"{prefix} {key} must be an array")

        expected_rubric = {entry["criterion"]: float(entry["max_score"]) for entry in task["rubric"]}
        observed_entries = item.get("criterion_scores", [])
        observed = {entry.get("criterion"): entry for entry in observed_entries if isinstance(entry, dict)}
        if set(observed) != set(expected_rubric):
            errors.append(f"{prefix} criterion names do not match frozen rubric")
            continue
        total = 0.0
        for criterion, maximum in expected_rubric.items():
            entry = observed[criterion]
            awarded = entry.get("awarded")
            if entry.get("max") != maximum:
                errors.append(f"{prefix} max mismatch for {criterion!r}")
            if not isinstance(awarded, (int, float)) or isinstance(awarded, bool) or not 0 <= awarded <= maximum:
                errors.append(f"{prefix} invalid award for {criterion!r}")
            else:
                total += float(awarded)
            if not str(entry.get("reason", "")).strip():
                errors.append(f"{prefix} missing reason for {criterion!r}")
            if not str(entry.get("evidence", "")).strip():
                errors.append(f"{prefix} missing response evidence for {criterion!r}")
        if item.get("subjective_score_0_100") != total:
            errors.append(f"{prefix} score does not equal awarded total {total}")
        if sum(expected_rubric.values()) != 100:
            errors.append(f"{prefix} frozen rubric does not total 100")
        category_scores[task["category"]].append(total)
        difficulty_scores[task["difficulty"]].append(total)
        tag_counts.update(str(tag) for tag in item.get("recurring_pattern_tags", []))

    all_scores = [score for scores in category_scores.values() for score in scores]
    summary = {
        "valid": not errors,
        "assessment_type": EVIDENCE_BASIS,
        "expected_tasks": len(expected),
        "assessed_tasks": len(assessments),
        "unique_assessed_ids": len(set(ids)),
        "errors": errors,
        "overall": {
            "tasks": len(all_scores),
            "mean": round(statistics.fmean(all_scores), 2) if all_scores else None,
            "median": round(statistics.median(all_scores), 2) if all_scores else None,
        },
        "by_category": summarize(category_scores),
        "by_difficulty": summarize(difficulty_scores),
        "potential_instruction_following_failures": sum(
            item.get("potential_instruction_following_failure") is True for item in assessments
        ),
        "confidence_counts": dict(sorted(Counter(item.get("confidence") for item in assessments).items())),
        "recurring_pattern_tags": dict(tag_counts.most_common()),
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
