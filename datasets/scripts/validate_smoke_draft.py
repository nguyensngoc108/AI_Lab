"""Validate and optionally consolidate the 64-example Claire Lab smoke draft.

This validator never reads protected evaluation text and never marks training
approval. Python code blocks are parsed as syntax only; they are not executed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "datasets" / "processed"
BATCHES = [PROCESSED / f"ai_lab_smoke_revised_batch_{number:02d}.jsonl" for number in range(1, 5)]
SHORTLIST = PROCESSED / "ai_lab_smoke_shortlist_v1.json"
SOURCE = PROCESSED / "candidates_draft_v3.jsonl"
EXPECTED_SOURCE_SHA256 = "12b908c2f21341ba41adfbb4d58ffa31fbe8a69dd4866a38d398e8193828466b"
EXPECTED_DOMAINS = {
    "computer_science": 24,
    "database": 11,
    "architecture": 9,
    "cloud_devops": 7,
    "backend": 4,
    "testing": 3,
    "ai_ml": 3,
    "general_reasoning": 3,
}
PYTHON_FENCE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
TOKEN = re.compile(r"[a-z0-9]+")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalized(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(TOKEN.findall(text))


def shingles(text: str, size: int = 3) -> set[tuple[str, ...]]:
    words = normalized(text).split()
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[index : index + size]) for index in range(len(words) - size + 1)}


def jaccard(left: set, right: set) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--consolidated", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    failures: list[str] = []
    warnings: list[str] = []
    if sha256(SOURCE) != EXPECTED_SOURCE_SHA256:
        failures.append("immutable source SHA-256 mismatch")

    shortlist_doc = json.loads(SHORTLIST.read_text(encoding="utf-8"))
    shortlist = shortlist_doc["records"]
    shortlist_ids = [record["example_id"] for record in shortlist]
    shortlist_by_id = {record["example_id"]: record for record in shortlist}
    if len(shortlist_ids) != 64 or len(set(shortlist_ids)) != 64:
        failures.append("shortlist is not exactly 64 unique identifiers")

    source_records = read_jsonl(SOURCE)
    source_by_id = {record["example_id"]: record for record in source_records}
    records = [record for path in BATCHES for record in read_jsonl(path)]
    original_ids = [record.get("original_example_id") for record in records]
    review_ids = [record.get("review_id") for record in records]

    if len(records) != 64:
        failures.append(f"expected 64 rewritten records, found {len(records)}")
    if len(set(original_ids)) != 64:
        failures.append("rewritten original identifiers are not unique")
    if set(original_ids) != set(shortlist_ids):
        failures.append("rewritten identifier coverage differs from shortlist")
    if len(set(review_ids)) != len(records) or any(not value for value in review_ids):
        failures.append("review identifiers are missing or duplicated")

    domain_counts = Counter(record.get("domain") for record in records)
    if dict(domain_counts) != EXPECTED_DOMAINS:
        failures.append(f"domain distribution mismatch: {dict(domain_counts)}")

    python_blocks: list[dict] = []
    provenance_unresolved = Counter()
    normalized_users: dict[str, str] = {}
    normalized_assistants: dict[str, str] = {}
    for record in records:
        identifier = record.get("original_example_id")
        messages = record.get("messages")
        if not isinstance(messages, list) or [item.get("role") for item in messages] != ["user", "assistant"]:
            failures.append(f"{identifier}: messages must be exactly user, assistant")
            continue
        if any(not isinstance(item.get("content"), str) or not item["content"].strip() for item in messages):
            failures.append(f"{identifier}: empty or non-string message content")
        if record.get("training_approved") is not False:
            failures.append(f"{identifier}: training_approved is not false")
        if record.get("status") != "revised_draft_not_approved":
            failures.append(f"{identifier}: unexpected status")
        if record.get("domain") != shortlist_by_id[identifier]["provisional_domain"]:
            failures.append(f"{identifier}: domain differs from shortlist")
        original = source_by_id.get(identifier)
        if original is None:
            failures.append(f"{identifier}: source record missing")
            continue
        if record.get("source_records") != original.get("source_records"):
            failures.append(f"{identifier}: source provenance changed from immutable draft")
        for source in record.get("source_records", []):
            if source.get("content_sha256") != identifier.removeprefix("draft-"):
                failures.append(f"{identifier}: content hash does not match identifier")
            for field in ("license_spdx", "attribution", "used_as"):
                if source.get(field) in (None, ""):
                    provenance_unresolved[field] += 1

        user_text = messages[0]["content"]
        assistant_text = messages[1]["content"]
        user_norm = normalized(user_text)
        assistant_norm = normalized(assistant_text)
        if user_norm in normalized_users:
            failures.append(f"normalized duplicate user prompts: {normalized_users[user_norm]} and {identifier}")
        normalized_users[user_norm] = identifier
        if assistant_norm in normalized_assistants:
            failures.append(f"normalized duplicate assistant answers: {normalized_assistants[assistant_norm]} and {identifier}")
        normalized_assistants[assistant_norm] = identifier

        for block_index, code in enumerate(PYTHON_FENCE.findall(assistant_text), 1):
            try:
                ast.parse(code)
                syntax = "passed"
            except SyntaxError as exc:
                syntax = "failed"
                failures.append(f"{identifier}: Python block {block_index} syntax error: {exc}")
            python_blocks.append(
                {"original_example_id": identifier, "block": block_index, "ast_parse": syntax}
            )

    near_pairs = []
    max_pair = None
    max_score = 0.0
    answer_shingles = {
        record["original_example_id"]: shingles(record["messages"][1]["content"])
        for record in records
    }
    identifiers = list(answer_shingles)
    for left_index, left in enumerate(identifiers):
        for right in identifiers[left_index + 1 :]:
            score = jaccard(answer_shingles[left], answer_shingles[right])
            if score > max_score:
                max_score = score
                max_pair = [left, right]
            if score >= 0.72:
                near_pairs.append({"left": left, "right": right, "jaccard_word_trigram": score})
    if near_pairs:
        failures.append(f"found {len(near_pairs)} answer near-duplicate pairs at threshold 0.72")

    if provenance_unresolved:
        warnings.append("source license/attribution/used_as fields remain unresolved; training approval is blocked")
    warnings.append("Python blocks were parsed but not executed because the restricted Docker evaluator is unavailable")
    warnings.append("contamination scan of rewritten content remains pending")

    consolidated_records = []
    for record in records:
        identifier = record["original_example_id"]
        consolidated_records.append(
            {
                "schema_version": "ai-lab-training-v1",
                "example_id": record["review_id"],
                "original_example_id": identifier,
                "status": "draft",
                "training_approved": False,
                "split": None,
                "domain": record["domain"],
                "skill_tags": [],
                "difficulty": None,
                "scenario_origin": "public_source_rewritten",
                "source_records": record["source_records"],
                "messages": record["messages"],
                "answer_contract": None,
                "verification": {
                    "method": "draft_static_review",
                    "artifact": "datasets/validation/ai_lab_smoke_draft_validation_v1.json",
                    "expected_result": "schema, identity, provenance preservation, duplicate, and syntax checks pass",
                    "verified_by": ["codex-static-validator"],
                    "verified_at": None,
                    "execution_status": "pending_restricted_docker_for_code_examples",
                },
                "contamination": {
                    "exact_match": None,
                    "normalized_match": None,
                    "semantic_max_similarity": None,
                    "nearest_holdout_id": None,
                    "scanner_version": None,
                },
                "quality": {
                    "rubric_version": "training-quality-v1",
                    "score": None,
                    "hard_failures": [],
                    "reviewers": [],
                },
                "transformation": {
                    "kind": "human_requested_ai_assisted_rewrite",
                    "change_summary": record["change_summary"],
                    "source_content_sha256": identifier.removeprefix("draft-"),
                },
                "pending_review": record["pending_review"],
            }
        )

    report = {
        "report_version": "ai-lab-smoke-draft-validation-v1",
        "result": "passed_with_pending_gates" if not failures else "failed",
        "training_approved": False,
        "counts": {
            "records": len(records),
            "unique_original_identifiers": len(set(original_ids)),
            "unique_review_identifiers": len(set(review_ids)),
            "python_code_blocks": len(python_blocks),
        },
        "domain_distribution": dict(domain_counts),
        "artifact_sha256": {
            "source": sha256(SOURCE),
            "shortlist": sha256(SHORTLIST),
            **{path.name: sha256(path) for path in BATCHES},
        },
        "checks": {
            "shortlist_coverage": set(original_ids) == set(shortlist_ids),
            "role_order": not any("messages must" in failure for failure in failures),
            "source_provenance_preserved": not any("source provenance changed" in failure for failure in failures),
            "normalized_duplicates_absent": not any("normalized duplicate" in failure for failure in failures),
            "near_duplicate_threshold": 0.72,
            "near_duplicate_pairs": near_pairs,
            "maximum_answer_word_trigram_jaccard": max_score,
            "maximum_pair": max_pair,
            "python_ast": python_blocks,
        },
        "unresolved_provenance_fields": dict(provenance_unresolved),
        "failures": failures,
        "warnings": warnings,
    }
    math_report_path = ROOT / "datasets" / "validation" / "ai_lab_smoke_math_verification_v1.json"
    if math_report_path.exists():
        math_report = json.loads(math_report_path.read_text(encoding="utf-8"))
        report["independent_math_verification"] = {
            "path": math_report_path.relative_to(ROOT).as_posix(),
            "sha256": sha256(math_report_path),
            "result": math_report.get("result"),
            "passed": math_report.get("passed"),
            "total": math_report.get("total"),
        }

    if args.consolidated:
        args.consolidated.parent.mkdir(parents=True, exist_ok=True)
        with args.consolidated.open("w", encoding="utf-8", newline="\n") as handle:
            for record in consolidated_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        report["consolidated"] = {
            "path": args.consolidated.resolve().relative_to(ROOT).as_posix(),
            "sha256": sha256(args.consolidated),
        }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
