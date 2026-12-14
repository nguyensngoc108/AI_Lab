"""Acquire only authorized, bounded public-source candidates into quarantine."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
import re
import shutil
import sys
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
MANIFEST = DATASETS / "acquisition_manifest_v3.json"
QUARANTINE = DATASETS / "quarantine"
USER_AGENT = "Claire-Lab-Dataset-Acquisition/3.0"
ALLOWED_STATUSES = {
    "conditionally_qualified",
    "conditionally_qualified_sharealike_review",
    "conditionally_qualified_training_split_only",
    "conditionally_qualified_api_or_export_only",
}
STATIC_FILES = {
    "oasst1-ready-en": [
        ("oasst1_ready.messages.jsonl.gz", "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/{revision}/2023-04-12_oasst_ready.messages.jsonl.gz"),
        ("LICENSE", "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/{revision}/LICENSE"),
    ],
    "dolly-15k-v1": [
        ("databricks-dolly-15k.jsonl", "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/{revision}/databricks-dolly-15k.jsonl"),
        ("README.md", "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/{revision}/README.md"),
    ],
    "gsm8k-train": [
        ("gsm8k_train.jsonl", "https://raw.githubusercontent.com/openai/grade-school-math/{revision}/grade_school_math/data/train.jsonl"),
        ("LICENSE", "https://raw.githubusercontent.com/openai/grade-school-math/{revision}/LICENSE"),
    ],
}
ALLOWED_HOSTS = {"huggingface.co", "raw.githubusercontent.com", "api.stackexchange.com"}


def host_allowed(host: str | None) -> bool:
    return bool(host and (host in ALLOWED_HOSTS or host.endswith(".hf.co") or host.endswith(".xethub.hf.co")))


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text: str) -> str:
    value = unicodedata.normalize("NFKC", html.unescape(text)).lower()
    return " ".join(re.sub(r"[^\w]+", " ", value).split())


def ngrams(text: str) -> frozenset[str]:
    words = normalize(text).split()
    return frozenset(" ".join(words[i:i+n]) for n in range(1, 4) for i in range(len(words)-n+1))


def similarity(left: str, right: str) -> float:
    a, b = ngrams(left), ngrams(right)
    return len(a & b) / len(a | b) if a or b else 1.0


def manifest_record(source_id: str, manifest: dict[str, Any]) -> dict[str, Any]:
    matches = [item for item in manifest["sources"] if item["source_id"] == source_id]
    if len(matches) != 1:
        raise ValueError(f"source ID must resolve exactly once: {source_id}")
    record = matches[0]
    if record["status"] not in ALLOWED_STATUSES or float(record["maximum_acquisition_mib"]) <= 0:
        raise ValueError(f"source is not acquisition-qualified: {source_id} ({record['status']})")
    revision = str(record["pinned_revision"])
    if source_id != "stackexchange-engineering-select" and not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"immutable 40-character revision required: {source_id}")
    return record


def preflight(manifest: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    disk = shutil.disk_usage(ROOT)
    free_gib = disk.free / 1024**3
    reserve = float(manifest["required_post_acquisition_free_gib"])
    peak = float(manifest["proposal_limits"]["peak_working_gib"])
    if free_gib - peak < reserve:
        raise RuntimeError(f"storage gate failed: {free_gib:.4f} GiB free, {peak:.4f} GiB peak, {reserve:.4f} GiB reserve")
    selected_cap = sum(float(item["maximum_acquisition_mib"]) for item in records)
    package_cap = float(manifest["proposal_limits"]["download_gib"]) * 1024
    if selected_cap > package_cap:
        raise RuntimeError(f"selected source caps {selected_cap:.3f} MiB exceed package cap {package_cap:.3f} MiB")
    return {"free_gib": round(free_gib, 4), "reserve_gib": reserve, "peak_working_gib": peak, "selected_cap_mib": selected_cap}


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        host = urllib.parse.urlparse(newurl).hostname
        if not host_allowed(host):
            raise RuntimeError(f"redirect to unapproved host: {host}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url: str, target: Path, cap_bytes: int) -> dict[str, Any]:
    host = urllib.parse.urlparse(url).hostname
    if not host_allowed(host):
        raise RuntimeError(f"unapproved source host: {host}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    opener = urllib.request.build_opener(SafeRedirect())
    digest = hashlib.sha256()
    size = 0
    temporary = target.with_name(target.name + ".partial")
    try:
        with opener.open(request, timeout=60) as response, temporary.open("xb") as handle:
            final_host = urllib.parse.urlparse(response.geturl()).hostname
            if not host_allowed(final_host):
                raise RuntimeError(f"final unapproved host: {final_host}")
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > cap_bytes:
                    raise RuntimeError(f"download exceeded cap: {target.name}")
                digest.update(chunk)
                handle.write(chunk)
            final_url, status = response.geturl(), response.status
        temporary.replace(target)
        return {"url": url, "final_url": final_url, "status": status, "bytes": size, "sha256": digest.hexdigest(), "filename": target.name}
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def load_jsonl(path: Path, compressed: bool = False) -> list[dict[str, Any]]:
    opener = gzip.open if compressed else open
    records: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{number}: JSON object required")
            records.append(value)
    return records


def stable_pick(records: Iterable[dict[str, Any]], count: int, text_key: str) -> list[dict[str, Any]]:
    ranked = sorted(records, key=lambda item: hashlib.sha256(str(item.get(text_key, "")).encode("utf-8")).hexdigest())
    return ranked[:count]


def static_candidates(source_id: str, directory: Path, count: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if source_id == "oasst1-ready-en":
        raw = load_jsonl(directory / "oasst1_ready.messages.jsonl.gz", compressed=True)
        eligible = [item for item in raw if item.get("lang") == "en" and item.get("role") == "assistant" and not item.get("deleted", False) and item.get("text")]
        picked = stable_pick(eligible, count, "message_id")
        candidates = [{"source_id": source_id, "record_id": item.get("message_id"), "parent_id": item.get("parent_id"), "role": item.get("role"), "lang": item.get("lang"), "text": item.get("text", "")} for item in picked]
    elif source_id == "dolly-15k-v1":
        raw = load_jsonl(directory / "databricks-dolly-15k.jsonl")
        categories = {"explanation", "closed_qa", "information_extraction", "general_qa"}
        eligible = [item for item in raw if item.get("category") in categories and item.get("instruction") and item.get("response")]
        picked = stable_pick(eligible, count, "instruction")
        candidates = [{"source_id": source_id, "record_id": hashlib.sha256(str(item["instruction"]).encode()).hexdigest()[:20], "category": item.get("category"), "instruction": item.get("instruction", ""), "context": item.get("context", ""), "response": item.get("response", "")} for item in picked]
    elif source_id == "gsm8k-train":
        raw = load_jsonl(directory / "gsm8k_train.jsonl")
        eligible = [item for item in raw if item.get("question") and item.get("answer")]
        picked = stable_pick(eligible, count, "question")
        candidates = [{"source_id": source_id, "record_id": hashlib.sha256(str(item["question"]).encode()).hexdigest()[:20], "question": item.get("question", ""), "answer": item.get("answer", "")} for item in picked]
    else:
        raise ValueError(source_id)
    return candidates, {"raw_records": len(raw), "eligible_records": len(eligible), "candidate_records": len(candidates)}


def api_json(url: str, target: Path, cap_bytes: int) -> dict[str, Any]:
    receipt = fetch(url, target, cap_bytes)
    payload = load_json(target)
    if not isinstance(payload, dict) or "items" not in payload:
        raise ValueError(f"unexpected Stack Exchange response: {target}")
    receipt["quota_remaining"] = payload.get("quota_remaining")
    receipt["backoff"] = payload.get("backoff")
    return receipt


def cc_license(timestamp: int) -> str:
    if timestamp < 1302220800:
        return "CC-BY-SA-2.5"
    if timestamp < 1525219200:
        return "CC-BY-SA-3.0"
    return "CC-BY-SA-4.0"


def stackexchange_candidates(directory: Path, count: int, cap_bytes: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    sites = ("softwareengineering", "cs", "dba", "devops")
    per_site = count // len(sites)
    candidates: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    remaining = cap_bytes
    for site in sites:
        answer_url = "https://api.stackexchange.com/2.3/answers?" + urllib.parse.urlencode({"site": site, "pagesize": per_site, "page": 1, "sort": "votes", "order": "desc", "filter": "withbody"})
        answer_path = directory / f"{site}_answers.json"
        receipt = api_json(answer_url, answer_path, remaining)
        receipts.append(receipt)
        remaining -= int(receipt["bytes"])
        answers = load_json(answer_path)["items"]
        question_ids = sorted({int(item["question_id"]) for item in answers})
        ids = ";".join(map(str, question_ids))
        question_url = f"https://api.stackexchange.com/2.3/questions/{ids}?" + urllib.parse.urlencode({"site": site, "filter": "withbody"})
        question_path = directory / f"{site}_questions.json"
        receipt = api_json(question_url, question_path, remaining)
        receipts.append(receipt)
        remaining -= int(receipt["bytes"])
        questions = {int(item["question_id"]): item for item in load_json(question_path)["items"]}
        for answer in answers:
            owner = answer.get("owner", {})
            question = questions.get(int(answer["question_id"]))
            if not question or not owner.get("display_name") or not owner.get("link"):
                continue
            candidates.append({
                "source_id": "stackexchange-engineering-select", "site": site,
                "record_id": f"{site}-answer-{answer['answer_id']}", "answer_id": answer["answer_id"],
                "question_id": answer["question_id"], "score": answer.get("score"), "is_accepted": answer.get("is_accepted", False),
                "question_title": question.get("title", ""), "question_body": question.get("body", ""), "answer_body": answer.get("body", ""),
                "question_link": question.get("link"), "answer_link": answer.get("link"),
                "author_name": owner.get("display_name"), "author_link": owner.get("link"),
                "question_license": cc_license(int(question.get("creation_date", 0))), "answer_license": cc_license(int(answer.get("creation_date", 0))),
            })
    return candidates[:count], receipts, {"sites": list(sites), "candidate_records": min(len(candidates), count)}


def candidate_text(item: dict[str, Any]) -> str:
    keys = ("text", "instruction", "context", "response", "question", "answer", "question_title", "question_body", "answer_body")
    return " ".join(str(item.get(key, "")) for key in keys)


def protected_texts() -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    paths = [
        ROOT / "evaluation/benchmarks/benchmark_v1.jsonl",
        ROOT / "evaluation/architect_suite/architect_benchmark_v1.jsonl",
        ROOT / "evaluation/v3/development/development_v1.jsonl",
        ROOT / "evaluation/v3/sealed_validation/sealed_validation_v1.jsonl",
    ]
    for path in paths:
        for item in load_jsonl(path):
            task_id = str(item.get("id", "unknown"))
            if "prompt" in item:
                prompt = item["prompt"]
                text = canonical(prompt) if isinstance(prompt, dict) else str(prompt)
            else:
                text = " ".join(str(item.get(key, "")) for key in ("scenario", "constraints", "response_requirements", "expected_behavior"))
            result.append((task_id, text))
    return result


def contamination_report(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    protected = protected_texts()
    flags = []
    for item in candidates:
        text = candidate_text(item)
        nearest_id, nearest_score = None, 0.0
        normalized = normalize(text)
        for task_id, task_text in protected:
            score = 1.0 if normalized == normalize(task_text) else similarity(text, task_text)
            if score > nearest_score:
                nearest_id, nearest_score = task_id, score
        if nearest_score >= 0.72:
            flags.append({"record_id": item.get("record_id"), "nearest_protected_id": nearest_id, "similarity": round(nearest_score, 6)})
    return {"algorithm": "Unicode NFKC normalized exact plus word 1-3-gram Jaccard", "threshold": 0.72, "candidates": len(candidates), "protected_records": len(protected), "flags": flags, "semantic_scan_status": "required_before_promotion_not_performed"}


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.write_text("".join(canonical(value) + "\n" for value in values), encoding="utf-8")


def acquire(record: dict[str, Any]) -> dict[str, Any]:
    source_id = record["source_id"]
    revision = record["pinned_revision"] if source_id != "stackexchange-engineering-select" else datetime.now(timezone.utc).strftime("retrieved-%Y%m%dT%H%M%SZ")
    directory = QUARANTINE / source_id / revision
    if directory.exists():
        raise FileExistsError(f"refusing to overwrite quarantine directory: {directory}")
    directory.mkdir(parents=True)
    cap_bytes = int(float(record["maximum_acquisition_mib"]) * 1024 * 1024)
    receipts: list[dict[str, Any]] = []
    if source_id in STATIC_FILES:
        remaining = cap_bytes
        for filename, template in STATIC_FILES[source_id]:
            receipt = fetch(template.format(revision=revision), directory / filename, remaining)
            receipts.append(receipt)
            remaining -= int(receipt["bytes"])
        candidates, stats = static_candidates(source_id, directory, int(record["candidate_records"]))
    elif source_id == "stackexchange-engineering-select":
        candidates, receipts, stats = stackexchange_candidates(directory, int(record["candidate_records"]), cap_bytes)
    else:
        raise ValueError(source_id)
    write_jsonl(directory / "candidate_index.jsonl", candidates)
    contamination = contamination_report(candidates)
    write_json(directory / "contamination_report.json", contamination)
    receipt = {
        "source_id": source_id, "manifest_version": load_json(MANIFEST)["manifest_version"],
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "revision": revision,
        "declared_license_and_obligations": record["license"], "files": receipts,
        "stats": stats, "candidate_index": {"bytes": (directory / "candidate_index.jsonl").stat().st_size, "sha256": sha256(directory / "candidate_index.jsonl")},
        "contamination_report": {"sha256": sha256(directory / "contamination_report.json"), **contamination},
        "training_approved": False, "promotion_status": "quarantine_only_pending_quality_license_semantic_and_security_review",
    }
    write_json(directory / "acquisition_receipt.json", receipt)
    return {"source_id": source_id, "directory": str(directory), "candidate_records": len(candidates), "bytes_downloaded": sum(int(item["bytes"]) for item in receipts), "contamination_flags": len(contamination["flags"]), "receipt_sha256": sha256(directory / "acquisition_receipt.json")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True)
    parser.add_argument("--execute", action="store_true", help="perform network transfer; otherwise preflight only")
    args = parser.parse_args(argv)
    manifest = load_json(MANIFEST)
    if manifest.get("status") != "authorized_bounded_acquisition_2026-11-25":
        raise RuntimeError("manifest is not authorized for bounded acquisition")
    records = [manifest_record(source_id, manifest) for source_id in args.source]
    status = preflight(manifest, records)
    print(canonical({"preflight": status, "sources": [item["source_id"] for item in records]}))
    if not args.execute:
        return 0
    results = [acquire(record) for record in records]
    print(json.dumps({"results": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
