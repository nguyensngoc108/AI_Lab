from __future__ import annotations

import unittest

from validate_quarantine import EXPECTED, FORBIDDEN, validate


class QuarantineValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = validate()

    def test_quarantine_is_valid(self) -> None:
        self.assertEqual((), self.result.errors)

    def test_exact_source_coverage(self) -> None:
        self.assertEqual(EXPECTED, set(self.result.sources))
        self.assertFalse(FORBIDDEN & set(self.result.sources))

    def test_storage_and_package_caps(self) -> None:
        self.assertGreaterEqual(self.result.free_gib, 30.0)
        self.assertLessEqual(self.result.total_downloaded_bytes, int(0.65 * 1024**3))

    def test_no_candidate_is_promoted(self) -> None:
        self.assertEqual(934, self.result.total_candidates)


if __name__ == "__main__":
    unittest.main()
