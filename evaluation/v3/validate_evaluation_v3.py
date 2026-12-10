"""Validate V3 evaluation structure, fingerprints, separation, and overlap."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent
DOMAINS = tuple([
    "computer_science_fundamentals", "adaptive_tutoring", "mathematical_logical_reasoning",
    "software_architecture", "distributed_failure_semantics", "research_methodology",
    "quantitative_engineering", "uncertainty_handling",
])


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    result = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number}: object required")
        result.append(value)
    return result


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", text).lower()).split())


def ngrams(text: str) -> frozenset[str]:
    words = normalize(text).split()
    return frozenset(" ".join(words[i:i+n]) for n in range(1, 4) for i in range(len(words)-n+1))


def similarity(left: str, right: str) -> float:
    a, b = ngrams(left), ngrams(right)
    return len(a & b) / len(a | b) if a or b else 1.0


def content(task: dict[str, Any]) -> str:
    prompt = task.get("prompt", {})
    if isinstance(prompt, dict):
        return " ".join([str(prompt.get("scenario", "")), str(prompt.get("instruction", "")), *map(str, prompt.get("response_requirements", []))])
    original_prompt = task.get("prompt", {})
    return json.dumps(original_prompt, ensure_ascii=False, sort_keys=True)


def protected_content(task: dict[str, Any]) -> str:
    if "scenario" in task:
        return " ".join(str(task.get(key, "")) for key in ("scenario", "constraints", "response_requirements", "expected_behavior"))
    return content(task)


def validate() -> list[str]:
    errors: list[str] = []
    manifest = load_json(ROOT / "suite_manifest_v1.json")
    schema = load_json(ROOT / "task_schema_v1.json")
    registry = load_json(ROOT / "training_exclusion_registry_v1.json")
    final_manifest = load_json(ROOT / "final_unseen" / "manifest_v1.json")
    paths = {
        "development": ROOT / manifest["development"]["task_file"],
        "sealed_validation": ROOT / manifest["sealed_validation"]["task_file"],
    }
    records = {split: load_jsonl(path) for split, path in paths.items()}
    validator = Draft202012Validator(schema)
    for split, tasks in records.items():
        if len(tasks) != int(manifest[split]["tasks"]):
            errors.append(f"{split}: count mismatch")
        if sha256(paths[split]) != manifest[split]["sha256"]:
            errors.append(f"{split}: manifest fingerprint mismatch")
        counts = Counter(task.get("domain") for task in tasks)
        expected = {domain: manifest["distribution"][domain][split] for domain in DOMAINS}
        if dict(counts) != expected:
            errors.append(f"{split}: distribution mismatch: {dict(counts)}")
        for task in tasks:
            for violation in validator.iter_errors(task):
                errors.append(f"{task.get('id')}: schema: {violation.message}")
            if task.get("split") != split:
                errors.append(f"{task.get('id')}: split mismatch")
            total = sum(item.get("max_score", 0) for item in task.get("scoring", {}).get("rubric", []))
            if total != 100:
                errors.append(f"{task.get('id')}: rubric total {total}")
    all_tasks = records["development"] + records["sealed_validation"]
    ids = [str(task.get("id")) for task in all_tasks]
    if len(ids) != len(set(ids)):
        errors.append("duplicate task ID")
    normalized: dict[str, str] = {}
    for task in all_tasks:
        value = normalize(content(task))
        if value in normalized:
            errors.append(f"normalized duplicate: {task['id']} / {normalized[value]}")
        normalized[value] = task["id"]
    threshold = float(manifest["near_duplicate_threshold"])
    for index, left in enumerate(all_tasks):
        for right in all_tasks[index + 1:]:
            score = similarity(content(left), content(right))
            if score >= threshold:
                errors.append(f"near duplicate: {left['id']} / {right['id']} ({score:.4f})")
    protected_paths = [ROOT / path for path in manifest["protected_comparison_files"]]
    for protected_path in protected_paths:
        for candidate in load_jsonl(protected_path):
            right = protected_content(candidate)
            for task in all_tasks:
                score = similarity(content(task), right)
                if score >= threshold:
                    errors.append(f"protected overlap: {task['id']} / {candidate.get('id')} ({score:.4f})")
    registry_entries = {item["path"]: item["sha256"] for item in registry["artifacts"]}
    for split, path in paths.items():
        relative = path.relative_to(ROOT).as_posix()
        if registry_entries.get(relative) != sha256(path):
            errors.append(f"{split}: exclusion-registry fingerprint mismatch")
    if final_manifest.get("content_files_present") is not False or not final_manifest.get("governance", {}).get("no_contents_in_this_release"):
        errors.append("final unseen content must be absent")
    unexpected = [path for path in (ROOT / "final_unseen").iterdir() if path.name not in {"manifest_v1.json", "README.md"}]
    if unexpected:
        errors.append("unexpected final-unseen content file(s)")
    return errors


def main() -> int:
    try:
        errors = validate()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors = [str(exc)]
    if errors:
        print(f"FAIL: {len(errors)} error(s)", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print("PASS: 80 development + 48 sealed validation tasks; final unseen contents absent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
