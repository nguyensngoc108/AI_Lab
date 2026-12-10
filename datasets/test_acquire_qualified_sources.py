from __future__ import annotations

import copy
import unittest

from acquire_qualified_sources import cc_license, load_json, manifest_record, normalize, preflight, similarity, MANIFEST


class AcquisitionGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = load_json(MANIFEST)

    def test_authorized_static_sources_have_full_revisions(self) -> None:
        for source_id in ("oasst1-ready-en", "dolly-15k-v1", "gsm8k-train"):
            self.assertEqual(40, len(manifest_record(source_id, self.manifest)["pinned_revision"]))

    def test_blocked_source_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not acquisition-qualified"):
            manifest_record("prm800k-phase1-sample", self.manifest)

    def test_zero_cap_source_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not acquisition-qualified"):
            manifest_record("code-contests-train", self.manifest)

    def test_package_cap_is_enforced(self) -> None:
        changed = copy.deepcopy(self.manifest)
        changed["proposal_limits"]["download_gib"] = 0.001
        records = [manifest_record("oasst1-ready-en", changed)]
        with self.assertRaisesRegex(RuntimeError, "package cap"):
            preflight(changed, records)

    def test_license_date_mapping(self) -> None:
        self.assertEqual("CC-BY-SA-2.5", cc_license(0))
        self.assertEqual("CC-BY-SA-3.0", cc_license(1302220800))
        self.assertEqual("CC-BY-SA-4.0", cc_license(1525219200))

    def test_normalization_and_similarity(self) -> None:
        self.assertEqual("retry policy", normalize(" RETRY—policy "))
        self.assertEqual(1.0, similarity("A B C", "a, b c"))
        self.assertLess(similarity("queue recovery", "linear algebra"), 0.72)


if __name__ == "__main__":
    unittest.main()
