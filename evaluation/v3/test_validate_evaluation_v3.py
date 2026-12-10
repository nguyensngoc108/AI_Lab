from __future__ import annotations

import unittest

from validate_evaluation_v3 import ROOT, load_json, load_jsonl, normalize, sha256, similarity, validate


class EvaluationV3Tests(unittest.TestCase):
    def test_release_is_valid(self) -> None:
        self.assertEqual([], validate())

    def test_expected_counts_and_splits(self) -> None:
        self.assertEqual(80, len(load_jsonl(ROOT / "development" / "development_v1.jsonl")))
        self.assertEqual(48, len(load_jsonl(ROOT / "sealed_validation" / "sealed_validation_v1.jsonl")))

    def test_manifest_fingerprints(self) -> None:
        manifest = load_json(ROOT / "suite_manifest_v1.json")
        for split in ("development", "sealed_validation"):
            self.assertEqual(manifest[split]["sha256"], sha256(ROOT / manifest[split]["task_file"]))

    def test_final_unseen_has_no_contents(self) -> None:
        manifest = load_json(ROOT / "final_unseen" / "manifest_v1.json")
        self.assertFalse(manifest["content_files_present"])
        self.assertTrue(manifest["governance"]["no_contents_in_this_release"])

    def test_normalization_and_similarity(self) -> None:
        self.assertEqual("retry policy", normalize(" RETRY—policy "))
        self.assertEqual(1.0, similarity("A B C", "a, b c"))
        self.assertLess(similarity("queue recovery", "linear algebra"), 0.72)

    def test_all_tasks_excluded_from_training(self) -> None:
        tasks = load_jsonl(ROOT / "development" / "development_v1.jsonl") + load_jsonl(ROOT / "sealed_validation" / "sealed_validation_v1.jsonl")
        self.assertTrue(all(task["governance"]["exclude_from_training"] for task in tasks))


if __name__ == "__main__":
    unittest.main()
