"""Reconcile Claire Lab smoke-shortlist and rewritten draft artifacts.

This script is deterministic and read-only unless --report is supplied.  It does
not approve examples or inspect protected evaluation content.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "datasets" / "processed"
TRUSTED_SOURCE_SHA256 = (
    "12b908c2f21341ba41adfbb4d58ffa31fbe8a69dd4866a38d398e8193828466b"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return records


def require_unique(values: list[str], label: str) -> None:
    counts = Counter(values)
    duplicates = sorted(value for value, count in counts.items() if count != 1)
    if duplicates:
        raise ValueError(f"{label} contains duplicate identifiers: {duplicates}")


def reconcile(extra_batches: list[Path]) -> tuple[dict, list[dict]]:
    source_path = PROCESSED / "candidates_draft_v3.jsonl"
    shortlist_path = PROCESSED / "ai_lab_smoke_shortlist_v1.json"
    resolved_extra_batches = [
        path.resolve() if path.is_absolute() else (ROOT / path).resolve()
        for path in extra_batches
    ]
    batch_paths = [
        PROCESSED / "ai_lab_smoke_revised_batch_01.jsonl",
        PROCESSED / "ai_lab_smoke_revised_batch_02.jsonl",
        PROCESSED / "ai_lab_smoke_revised_batch_03.jsonl",
        *resolved_extra_batches,
    ]

    source_hash = sha256(source_path)
    if source_hash != TRUSTED_SOURCE_SHA256:
        raise ValueError(
            f"source hash mismatch: expected {TRUSTED_SOURCE_SHA256}, got {source_hash}"
        )

    shortlist_document = json.loads(shortlist_path.read_text(encoding="utf-8"))
    shortlist = shortlist_document["records"]
    shortlist_ids = [record["example_id"] for record in shortlist]
    require_unique(shortlist_ids, "shortlist")
    if len(shortlist) != 64:
        raise ValueError(f"expected 64 shortlist records, found {len(shortlist)}")
    if shortlist_document["source_sha256"] != source_hash:
        raise ValueError("shortlist source_sha256 does not match the source artifact")

    source_records = read_jsonl(source_path)
    source_by_id = {record["example_id"]: record for record in source_records}
    require_unique([record["example_id"] for record in source_records], "source dataset")
    missing_source = sorted(set(shortlist_ids) - set(source_by_id))
    if missing_source:
        raise ValueError(f"shortlist identifiers absent from source dataset: {missing_source}")

    revisions: list[dict] = []
    present_batch_paths: list[Path] = []
    for batch_path in batch_paths:
        if batch_path.exists():
            revisions.extend(read_jsonl(batch_path))
            present_batch_paths.append(batch_path)

    revision_ids = [record["original_example_id"] for record in revisions]
    require_unique(revision_ids, "rewritten batches")
    outside_shortlist = sorted(set(revision_ids) - set(shortlist_ids))
    if outside_shortlist:
        raise ValueError(f"rewritten identifiers outside shortlist: {outside_shortlist}")

    remaining_ids = [identifier for identifier in shortlist_ids if identifier not in revision_ids]
    shortlist_by_id = {record["example_id"]: record for record in shortlist}
    remaining = []
    for identifier in remaining_ids:
        original = source_by_id[identifier]
        remaining.append(
            {
                **shortlist_by_id[identifier],
                "original_messages": original["messages"],
                "source_records": original["source_records"],
            }
        )

    report = {
        "report_version": "ai-lab-smoke-reconciliation-v1",
        "training_approved": False,
        "source": {
            "path": source_path.relative_to(ROOT).as_posix(),
            "sha256": source_hash,
            "records": len(source_records),
        },
        "shortlist": {
            "path": shortlist_path.relative_to(ROOT).as_posix(),
            "sha256": sha256(shortlist_path),
            "records": len(shortlist),
            "unique_identifiers": len(set(shortlist_ids)),
            "domain_distribution": dict(
                sorted(Counter(item["provisional_domain"] for item in shortlist).items())
            ),
        },
        "rewritten": {
            "batch_paths": [path.relative_to(ROOT).as_posix() for path in present_batch_paths],
            "batch_sha256": {
                path.name: sha256(path) for path in present_batch_paths
            },
            "records": len(revisions),
            "unique_identifiers": len(set(revision_ids)),
            "all_identifiers_in_shortlist": not outside_shortlist,
        },
        "remaining": {
            "records": len(remaining),
            "identifiers": remaining_ids,
            "domain_distribution": dict(
                sorted(Counter(item["provisional_domain"] for item in remaining).items())
            ),
        },
    }
    return report, remaining


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-batch", action="append", type=Path, default=[])
    parser.add_argument("--report", type=Path)
    parser.add_argument("--show-remaining", action="store_true")
    args = parser.parse_args()

    report, remaining = reconcile(args.extra_batch)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.show_remaining:
        print("\nREMAINING SOURCE MATERIAL")
        for index, record in enumerate(remaining, 1):
            print(f"\n[{index:02d}] {record['example_id']} | {record['provisional_domain']}")
            print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
