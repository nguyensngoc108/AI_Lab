from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from validate_architect_benchmark import (
    DEFAULT_CONFIG,
    DEFAULT_ORIGINAL,
    DEFAULT_SCHEMA,
    DEFAULT_TASKS,
    duplicate_errors,
    jaccard_similarity,
    load_jsonl,
    normalize_text,
    validate_suite,
)


class ValidatorTests(unittest.TestCase):
    def validate_mutation(self, mutate) -> tuple[str, ...]:
        tasks = copy.deepcopy(load_jsonl(DEFAULT_TASKS))
        mutate(tasks)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tasks.jsonl"
            path.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")
            return validate_suite(path, DEFAULT_SCHEMA, DEFAULT_CONFIG, DEFAULT_ORIGINAL).errors

    def test_repository_suite_is_valid(self) -> None:
        result = validate_suite()
        self.assertEqual((), result.errors)
        self.assertEqual(50, result.task_count)

    def test_normalization_and_similarity_are_deterministic(self) -> None:
        self.assertEqual("café retry policy", normalize_text("  CAFÉ—retry\tpolicy "))
        self.assertEqual(1.0, jaccard_similarity("A B C", "a, b c"))
        self.assertLess(jaccard_similarity("queue recovery", "CSS palette"), 0.72)

    def test_duplicate_id_is_rejected(self) -> None:
        errors = self.validate_mutation(lambda tasks: tasks[1].update(id=tasks[0]["id"]))
        self.assertTrue(any("duplicate ID" in error for error in errors))

    def test_wrong_distribution_is_rejected(self) -> None:
        errors = self.validate_mutation(lambda tasks: tasks[0].update(category="logical_reasoning"))
        self.assertTrue(any("category distribution" in error for error in errors))

    def test_bad_rubric_total_is_rejected(self) -> None:
        errors = self.validate_mutation(lambda tasks: tasks[0]["rubric"][0].update(max_score=39))
        self.assertTrue(any("rubric total" in error for error in errors))

    def test_schema_violation_is_rejected(self) -> None:
        errors = self.validate_mutation(lambda tasks: tasks[0].pop("security_reliability"))
        self.assertTrue(any("schema" in error for error in errors))

    def test_exact_duplicate_content_is_rejected(self) -> None:
        def mutate(tasks: list[dict]) -> None:
            for field in ("scenario", "constraints", "response_requirements", "expected_behavior", "failure_scenarios", "security_reliability"):
                tasks[1][field] = copy.deepcopy(tasks[0][field])
        errors = self.validate_mutation(mutate)
        self.assertTrue(any("exact duplicate content" in error for error in errors))

    def test_normalized_duplicate_content_is_rejected(self) -> None:
        def mutate(tasks: list[dict]) -> None:
            for field in ("scenario", "constraints", "response_requirements", "expected_behavior", "failure_scenarios", "security_reliability"):
                value = copy.deepcopy(tasks[0][field])
                if isinstance(value, list):
                    tasks[1][field] = [f"  {item.upper()}!!!  " for item in value]
                else:
                    tasks[1][field] = f"  {value.upper()}!!!  "
        errors = self.validate_mutation(mutate)
        self.assertTrue(any("normalized duplicate content" in error for error in errors))

    def test_near_duplicate_is_rejected(self) -> None:
        def mutate(tasks: list[dict]) -> None:
            tasks[1]["scenario"] = tasks[0]["scenario"] + " One small additional detail."
            for field in ("constraints", "response_requirements", "expected_behavior", "failure_scenarios", "security_reliability"):
                tasks[1][field] = copy.deepcopy(tasks[0][field])
        errors = self.validate_mutation(mutate)
        self.assertTrue(any("near-duplicate within suite" in error for error in errors))

    def test_near_duplicate_against_original_is_rejected(self) -> None:
        content = "A concrete shared benchmark scenario with stable repeated words for overlap detection."
        task = {
            "id": "ARCH-SA-999", "scenario": content, "constraints": [],
            "response_requirements": [], "expected_behavior": [],
            "failure_scenarios": [], "security_reliability": [],
        }
        original = {"id": "ORIGINAL-1", "prompt": {"instruction": content, "context": "", "constraints": []}}
        errors = tuple(duplicate_errors([task], [original], threshold=0.72))
        self.assertTrue(any("near-duplicate against original" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
