"""Deterministically validate the architect/analyst holdout suite."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft202012Validator

SUITE_DIR = Path(__file__).resolve().parent
DEFAULT_TASKS = SUITE_DIR / "architect_benchmark_v1.jsonl"
DEFAULT_SCHEMA = SUITE_DIR / "task_schema_v1.json"
DEFAULT_CONFIG = SUITE_DIR / "benchmark_config_v1.json"
DEFAULT_ORIGINAL = SUITE_DIR.parent / "benchmarks" / "benchmark_v1.jsonl"
CONTENT_FIELDS = (
    "scenario", "constraints", "response_requirements", "expected_behavior",
    "failure_scenarios", "security_reliability",
)


@dataclass(frozen=True)
class ValidationResult:
    errors: tuple[str, ...]
    task_count: int
    category_counts: dict[str, int]

    @property
    def valid(self) -> bool:
        return not self.errors


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: record must be a JSON object")
            records.append(record)
    return records


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


def word_ngrams(text: str, max_n: int = 3) -> frozenset[str]:
    words = normalize_text(text).split()
    return frozenset(
        " ".join(words[index:index + size])
        for size in range(1, max_n + 1)
        for index in range(len(words) - size + 1)
    )


def jaccard_similarity(left: str, right: str) -> float:
    left_grams, right_grams = word_ngrams(left), word_ngrams(right)
    if not left_grams and not right_grams:
        return 1.0
    return len(left_grams & right_grams) / len(left_grams | right_grams)


def task_content(task: dict[str, Any]) -> str:
    parts: list[str] = []
    for field in CONTENT_FIELDS:
        value = task.get(field, "")
        parts.extend(value if isinstance(value, list) else [value])
    return " ".join(str(part) for part in parts)


def original_content(task: dict[str, Any]) -> str:
    prompt = task.get("prompt", {})
    if not isinstance(prompt, dict):
        return ""
    pieces: list[str] = [str(prompt.get("instruction", "")), str(prompt.get("context", ""))]
    constraints = prompt.get("constraints", [])
    if isinstance(constraints, list):
        pieces.extend(str(item) for item in constraints)
    return " ".join(pieces)


def duplicate_errors(
    tasks: list[dict[str, Any]], original_tasks: list[dict[str, Any]], threshold: float
) -> Iterable[str]:
    suite_items = [(str(task.get("id", "<missing>")), task_content(task)) for task in tasks]
    original_items = [(str(task.get("id", "<missing>")), original_content(task)) for task in original_tasks]
    exact_seen: dict[str, str] = {}
    normalized_seen: dict[str, str] = {}
    for task_id, content in suite_items:
        if content in exact_seen:
            yield f"exact duplicate content: {task_id} and {exact_seen[content]}"
        else:
            exact_seen[content] = task_id
        normalized = normalize_text(content)
        if normalized in normalized_seen:
            if content not in exact_seen or exact_seen[content] == task_id:
                yield f"normalized duplicate content: {task_id} and {normalized_seen[normalized]}"
        else:
            normalized_seen[normalized] = task_id
    for index, (left_id, left_content) in enumerate(suite_items):
        for right_id, right_content in suite_items[index + 1:]:
            similarity = jaccard_similarity(left_content, right_content)
            if similarity >= threshold:
                yield f"near-duplicate within suite: {left_id}/{right_id} similarity={similarity:.4f}"
        for right_id, right_content in original_items:
            similarity = jaccard_similarity(left_content, right_content)
            if similarity >= threshold:
                yield f"near-duplicate against original: {left_id}/{right_id} similarity={similarity:.4f}"


def validate_suite(
    tasks_path: Path = DEFAULT_TASKS,
    schema_path: Path = DEFAULT_SCHEMA,
    config_path: Path = DEFAULT_CONFIG,
    original_path: Path = DEFAULT_ORIGINAL,
) -> ValidationResult:
    errors: list[str] = []
    try:
        schema, config = load_json(schema_path), load_json(config_path)
        tasks, original_tasks = load_jsonl(tasks_path), load_jsonl(original_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return ValidationResult((str(exc),), 0, {})

    schema_validator = Draft202012Validator(schema)
    if config.get("task_schema_version") != schema.get("properties", {}).get("schema_version", {}).get("const"):
        errors.append("config task_schema_version does not match schema const")
    if config.get("evaluation", {}).get("executable_hidden_tests") is not False:
        errors.append("config must disable executable hidden tests")
    if config.get("evaluation", {}).get("model_inference_required_for_validation") is not False:
        errors.append("config must disable model inference during validation")
    for index, task in enumerate(tasks, 1):
        task_id = task.get("id", f"record-{index}")
        for violation in sorted(schema_validator.iter_errors(task), key=lambda item: list(item.path)):
            location = ".".join(str(part) for part in violation.path) or "<root>"
            errors.append(f"{task_id}: schema {location}: {violation.message}")

    expected_total = int(config["total_tasks"])
    if len(tasks) != expected_total:
        errors.append(f"task count: expected {expected_total}, got {len(tasks)}")
    ids = [str(task.get("id", "")) for task in tasks]
    for task_id, count in Counter(ids).items():
        if count > 1:
            errors.append(f"duplicate ID: {task_id} appears {count} times")
    counts = Counter(str(task.get("category", "")) for task in tasks)
    expected_counts = config["category_distribution"]
    if dict(counts) != expected_counts:
        errors.append(f"category distribution: expected {expected_counts}, got {dict(counts)}")

    for task in tasks:
        task_id = str(task.get("id", "<missing>"))
        rubric = task.get("rubric", [])
        if isinstance(rubric, list):
            total = sum(item.get("max_score", 0) for item in rubric if isinstance(item, dict))
            if total != int(config["evaluation"]["rubric_total"]):
                errors.append(f"{task_id}: rubric total is {total}, expected 100")
            criteria = [normalize_text(str(item.get("criterion", ""))) for item in rubric if isinstance(item, dict)]
            if len(criteria) != len(set(criteria)):
                errors.append(f"{task_id}: duplicate rubric criterion")
        scenario = str(task.get("scenario", ""))
        if len(normalize_text(scenario).split()) < 30:
            errors.append(f"{task_id}: scenario must contain at least 30 normalized words")

    threshold = float(config["near_duplicate"]["threshold"])
    errors.extend(duplicate_errors(tasks, original_tasks, threshold))
    return ValidationResult(tuple(errors), len(tasks), dict(counts))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL)
    args = parser.parse_args(argv)
    result = validate_suite(args.tasks, args.schema, args.config, args.original)
    if result.valid:
        print(f"PASS: {result.task_count} tasks; distribution={result.category_counts}")
        return 0
    print(f"FAIL: {len(result.errors)} validation error(s)", file=sys.stderr)
    for error in result.errors:
        print(f"- {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
