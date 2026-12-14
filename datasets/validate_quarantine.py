"""Deterministically validate acquired Claire Lab quarantine artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
MANIFEST = DATASETS / "acquisition_manifest_v3.json"
QUARANTINE = DATASETS / "quarantine"
EXPECTED = {"oasst1-ready-en", "dolly-15k-v1", "gsm8k-train", "stackexchange-engineering-select"}
FORBIDDEN = {"prm800k-phase1-sample", "mbpp-train-601-974", "the-stack-v2-curated-repositories", "code-contests-train"}


@dataclass(frozen=True)
class Result:
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    sources: dict[str, dict[str, Any]]
    total_downloaded_bytes: int
    total_candidates: int
    free_gib: float

    @property
    def valid(self) -> bool:
        return not self.errors


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def count_jsonl(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{number}: object required")
            count += 1
    return count


def validate() -> Result:
    errors: list[str] = []
    warnings: list[str] = []
    sources: dict[str, dict[str, Any]] = {}
    manifest = load_json(MANIFEST)
    manifest_records = {item["source_id"]: item for item in manifest["sources"]}
    receipt_paths = list(QUARANTINE.glob("*/*/acquisition_receipt.json")) if QUARANTINE.exists() else []
    present = {str(load_json(path).get("source_id")) for path in receipt_paths}
    if present != EXPECTED:
        errors.append(f"source coverage: expected {sorted(EXPECTED)}, got {sorted(present)}")
    forbidden_present = sorted(FORBIDDEN & present)
    if forbidden_present:
        errors.append(f"forbidden sources present: {forbidden_present}")
    partials = list(QUARANTINE.rglob("*.partial")) if QUARANTINE.exists() else []
    if partials:
        errors.append(f"partial transfer files remain: {len(partials)}")
    total_downloaded = 0
    total_candidates = 0
    for receipt_path in receipt_paths:
        receipt = load_json(receipt_path)
        source_id = str(receipt.get("source_id"))
        record = manifest_records.get(source_id)
        if not record:
            errors.append(f"{source_id}: absent from manifest")
            continue
        directory = receipt_path.parent
        downloaded = 0
        for item in receipt.get("files", []):
            path = directory / str(item.get("filename"))
            if not path.is_file():
                errors.append(f"{source_id}: missing file {path.name}")
                continue
            actual_size = path.stat().st_size
            downloaded += actual_size
            if actual_size != int(item.get("bytes", -1)):
                errors.append(f"{source_id}: size mismatch {path.name}")
            if sha256(path) != item.get("sha256"):
                errors.append(f"{source_id}: SHA-256 mismatch {path.name}")
        cap = int(float(record["maximum_acquisition_mib"]) * 1024 * 1024)
        if downloaded > cap:
            errors.append(f"{source_id}: {downloaded} bytes exceed cap {cap}")
        candidate_path = directory / "candidate_index.jsonl"
        contamination_path = directory / "contamination_report.json"
        if not candidate_path.is_file() or not contamination_path.is_file():
            errors.append(f"{source_id}: candidate or contamination artifact missing")
            continue
        candidate_count = count_jsonl(candidate_path)
        if candidate_path.stat().st_size != int(receipt["candidate_index"]["bytes"]) or sha256(candidate_path) != receipt["candidate_index"]["sha256"]:
            errors.append(f"{source_id}: candidate index fingerprint mismatch")
        if sha256(contamination_path) != receipt["contamination_report"]["sha256"]:
            errors.append(f"{source_id}: contamination report fingerprint mismatch")
        contamination = load_json(contamination_path)
        if contamination.get("flags"):
            errors.append(f"{source_id}: protected lexical overlap flags present")
        if contamination.get("semantic_scan_status") != "required_before_promotion_not_performed":
            errors.append(f"{source_id}: semantic scan boundary not recorded")
        if receipt.get("training_approved") is not False or not str(receipt.get("promotion_status", "")).startswith("quarantine_only"):
            errors.append(f"{source_id}: quarantine-only boundary violated")
        target = int(record["candidate_records"])
        if candidate_count < target:
            warnings.append(f"{source_id}: candidate shortfall {candidate_count}/{target}; no unapproved backfill performed")
        sources[source_id] = {"revision": receipt.get("revision"), "downloaded_bytes": downloaded, "candidate_records": candidate_count, "cap_bytes": cap, "receipt_sha256": sha256(receipt_path)}
        total_downloaded += downloaded
        total_candidates += candidate_count
    package_cap = int(float(manifest["proposal_limits"]["download_gib"]) * 1024**3)
    if total_downloaded > package_cap:
        errors.append(f"package download {total_downloaded} exceeds cap {package_cap}")
    free_gib = shutil.disk_usage(ROOT).free / 1024**3
    if free_gib < float(manifest["required_post_acquisition_free_gib"]):
        errors.append(f"free storage {free_gib:.4f} GiB below reserve")
    return Result(tuple(errors), tuple(warnings), sources, total_downloaded, total_candidates, round(free_gib, 4))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = validate()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    payload = {"valid": result.valid, "errors": list(result.errors), "warnings": list(result.warnings), "sources": result.sources, "total_downloaded_bytes": result.total_downloaded_bytes, "total_candidates": result.total_candidates, "free_gib": result.free_gib}
    if args.json_output:
        args.json_output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if result.valid:
        print(f"PASS: {len(result.sources)} sources; {result.total_candidates} candidates; {result.total_downloaded_bytes} downloaded bytes; {result.free_gib:.4f} GiB free")
        for warning in result.warnings:
            print(f"WARNING: {warning}")
        return 0
    print(f"FAIL: {len(result.errors)} error(s)", file=sys.stderr)
    for error in result.errors:
        print(f"- {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
