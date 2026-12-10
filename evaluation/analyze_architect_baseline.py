"""Deterministically validate and summarize the frozen architect baseline run."""

from __future__ import annotations

import hashlib
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261124_204942"
SUITE = ROOT / "evaluation/architect_suite/architect_benchmark_v1.jsonl"
SUITE_CONFIG = ROOT / "evaluation/architect_suite/benchmark_config_v1.json"
MODEL_CONFIG = ROOT / "evaluation/benchmarks/benchmark_config.json"
RUNNER = ROOT / "evaluation/run_architect_benchmark.py"
RUN_DIR = ROOT / "evaluation/architect_baseline"
RESULTS = RUN_DIR / f"architect_baseline_{RUN_ID}.jsonl"
METADATA = RUN_DIR / f"architect_baseline_{RUN_ID}_metadata.json"
STATUS = RUN_DIR / f"architect_baseline_{RUN_ID}_status.json"
REPORT_DIR = ROOT / "evaluation/reports"
JSON_REPORT = REPORT_DIR / f"architect_baseline_{RUN_ID}_analysis.json"
MD_REPORT = REPORT_DIR / f"architect_baseline_{RUN_ID}_analysis.md"
EXPECTED_DATASET_SHA256 = "af00b11a993afe1512209da402aec57e94fee77918087be78cb4e78fbb1e80fd"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path.name}:{line_number} is not an object")
            records.append(value)
    return records


def build_prompt(task: dict[str, Any]) -> str:
    sections = [f"Scenario:\n{task['scenario']}"]
    for heading, key in (
        ("Constraints", "constraints"),
        ("Response requirements", "response_requirements"),
        ("Failure scenarios to address", "failure_scenarios"),
        ("Security and reliability considerations", "security_reliability"),
    ):
        sections.append(heading + ":\n" + "\n".join(f"- {item}" for item in task[key]))
    return "\n\n".join(sections)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def model_manifest(model_dir: Path) -> dict[str, Any]:
    files = []
    combined = hashlib.sha256()
    for path in sorted(item for item in model_dir.rglob("*") if item.is_file()):
        relative = path.relative_to(model_dir).as_posix()
        digest = sha256(path)
        size = path.stat().st_size
        files.append({"path": relative, "size_bytes": size, "sha256": digest})
        combined.update(f"{relative}\0{size}\0{digest}\n".encode())
    return {
        "path": str(model_dir),
        "file_count": len(files),
        "total_bytes": sum(item["size_bytes"] for item in files),
        "manifest_sha256": combined.hexdigest(),
        "files": files,
        "provenance_note": (
            "Computed after inference. The run metadata identifies the model path and model-config hash "
            "but does not contain a pre-run full binary manifest, so byte identity to load time cannot be proven."
        ),
    }


def main() -> int:
    tasks = load_jsonl(SUITE)
    results = load_jsonl(RESULTS)
    suite_config = load_json(SUITE_CONFIG)
    model_config = load_json(MODEL_CONFIG)
    metadata = load_json(METADATA)
    status = load_json(STATUS)
    tasks_by_id = {task["id"]: task for task in tasks}
    task_ids = [task["id"] for task in tasks]
    result_ids = [row.get("task_id") for row in results]
    duplicates = sorted(task_id for task_id, count in Counter(result_ids).items() if count > 1)
    missing = sorted(set(task_ids) - set(result_ids))
    extra = sorted(set(result_ids) - set(task_ids))

    required = {
        "task_id", "category", "difficulty", "run_id", "attempt", "status", "prompt",
        "response", "input_tokens", "output_tokens", "generation_seconds",
        "tokens_per_second", "peak_vram_gib", "token_limit_reached",
    }
    malformed: list[dict[str, Any]] = []
    prompt_mismatches: list[str] = []
    task_field_mismatches: list[str] = []
    for index, row in enumerate(results, 1):
        absent = sorted(required - row.keys())
        if absent:
            malformed.append({"line": index, "task_id": row.get("task_id"), "missing_fields": absent})
            continue
        task = tasks_by_id.get(row["task_id"])
        if task is None:
            continue
        if row["prompt"] != build_prompt(task):
            prompt_mismatches.append(row["task_id"])
        if row["category"] != task["category"] or row["difficulty"] != task["difficulty"]:
            task_field_mismatches.append(row["task_id"])
        if not isinstance(row["response"], str) or not row["response"].strip():
            malformed.append({"line": index, "task_id": row["task_id"], "error": "empty/non-string response"})
        for key in ("input_tokens", "output_tokens", "generation_seconds", "tokens_per_second", "peak_vram_gib"):
            if not isinstance(row[key], (int, float)) or row[key] < 0:
                malformed.append({"line": index, "task_id": row["task_id"], "error": f"invalid {key}"})

    dataset_hash = sha256(SUITE)
    suite_config_hash = sha256(SUITE_CONFIG)
    model_config_hash = sha256(MODEL_CONFIG)
    runner_hash = sha256(RUNNER)
    fingerprint_checks = {
        "dataset_matches_frozen_expected": dataset_hash == EXPECTED_DATASET_SHA256,
        "dataset_matches_metadata": dataset_hash == metadata["dataset_sha256"],
        "suite_config_matches_metadata": suite_config_hash == metadata["suite_config_sha256"],
        "model_config_matches_metadata": model_config_hash == metadata["model_config_sha256"],
        "runner_matches_metadata": runner_hash == metadata["runner_sha256"],
        "model_identity_matches_config": metadata["model"] == model_config["model"],
        "generation_matches_config": metadata["generation"] == model_config["generation"],
        "seed_matches_config": metadata["seed"] == model_config["seed"],
    }
    times = [float(row["generation_seconds"]) for row in results]
    output_tokens = [int(row["output_tokens"]) for row in results]
    input_tokens = [int(row["input_tokens"]) for row in results]
    throughputs = [float(row["tokens_per_second"]) for row in results]
    vram = [float(row["peak_vram_gib"]) for row in results]
    truncated = [row["task_id"] for row in results if row["token_limit_reached"]]
    q1, q3 = percentile(times, 0.25), percentile(times, 0.75)
    slow_threshold = q3 + 1.5 * (q3 - q1)
    slow = [
        {"task_id": row["task_id"], "generation_seconds": row["generation_seconds"]}
        for row in results if row["generation_seconds"] > slow_threshold
    ]
    category_stats: dict[str, Any] = {}
    for category in suite_config["category_distribution"]:
        rows = [row for row in results if row["category"] == category]
        category_stats[category] = {
            "tasks": len(rows),
            "output_tokens": sum(row["output_tokens"] for row in rows),
            "generation_seconds": round(sum(row["generation_seconds"] for row in rows), 4),
            "median_tokens_per_second": round(statistics.median(row["tokens_per_second"] for row in rows), 4),
            "max_peak_vram_gib": max(row["peak_vram_gib"] for row in rows),
            "truncated_tasks": [row["task_id"] for row in rows if row["token_limit_reached"]],
        }

    integrity = {
        "expected_tasks": len(tasks),
        "result_rows": len(results),
        "unique_result_ids": len(set(result_ids)),
        "missing_task_ids": missing,
        "extra_task_ids": extra,
        "duplicate_task_ids": duplicates,
        "malformed_records": malformed,
        "prompt_mismatches": prompt_mismatches,
        "task_field_mismatches": task_field_mismatches,
        "successful_records": sum(row.get("status") == "success" for row in results),
        "failed_records": sum(row.get("status") != "success" for row in results),
        "status_stage": status.get("stage"),
        "status_completed_tasks": status.get("completed_tasks"),
    }
    integrity["valid"] = not any((missing, extra, duplicates, malformed, prompt_mismatches, task_field_mismatches)) and (
        integrity["result_rows"] == 50
        and integrity["successful_records"] == 50
        and integrity["status_stage"] == "completed"
        and integrity["status_completed_tasks"] == 50
    )
    statistics_report = {
        "total_input_tokens": sum(input_tokens),
        "total_output_tokens": sum(output_tokens),
        "total_tokens": sum(input_tokens) + sum(output_tokens),
        "total_generation_seconds": round(sum(times), 4),
        "total_generation_hours": round(sum(times) / 3600, 4),
        "mean_generation_seconds": round(statistics.mean(times), 4),
        "median_generation_seconds": round(statistics.median(times), 4),
        "min_generation_seconds": min(times),
        "max_generation_seconds": max(times),
        "weighted_output_tokens_per_second": round(sum(output_tokens) / sum(times), 4),
        "mean_task_tokens_per_second": round(statistics.mean(throughputs), 4),
        "median_task_tokens_per_second": round(statistics.median(throughputs), 4),
        "peak_vram_gib_min": min(vram),
        "peak_vram_gib_median": round(statistics.median(vram), 4),
        "peak_vram_gib_max": max(vram),
        "token_limit_reached_count": len(truncated),
        "token_limit_reached_tasks": truncated,
        "slow_task_threshold_seconds": round(slow_threshold, 4),
        "slow_tasks": slow,
        "by_category": category_stats,
    }
    report = {
        "report_schema": "architect-baseline-analysis-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": RUN_ID,
        "deterministic_verification": True,
        "subjective_scoring_performed": False,
        "fingerprints": {
            "dataset_sha256": dataset_hash,
            "suite_config_sha256": suite_config_hash,
            "model_config_sha256": model_config_hash,
            "runner_sha256": runner_hash,
            "results_sha256": sha256(RESULTS),
            "metadata_sha256": sha256(METADATA),
            "status_sha256": sha256(STATUS),
            "checks": fingerprint_checks,
        },
        "model_manifest": model_manifest(Path(model_config["model"]["base_model_path"])),
        "integrity": integrity,
        "statistics": statistics_report,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    checks_ok = all(fingerprint_checks.values())
    markdown = f"""# Architect Baseline Deterministic Analysis

Run: `{RUN_ID}`  
Assessment type: deterministic verification only; no rubric judgment is included.

## Integrity

- Valid: **{integrity['valid']}**
- Results: {integrity['result_rows']}/50 rows, {integrity['unique_result_ids']} unique IDs
- Successful/failed: {integrity['successful_records']}/{integrity['failed_records']}
- Missing/extra/duplicate IDs: {len(missing)}/{len(extra)}/{len(duplicates)}
- Malformed records: {len(malformed)}
- Prompt or frozen task-field mismatches: {len(prompt_mismatches) + len(task_field_mismatches)}
- Fingerprint/config checks all passed: **{checks_ok}**

## Generation statistics

- Input/output tokens: {statistics_report['total_input_tokens']:,} / {statistics_report['total_output_tokens']:,}
- Total generation time: {statistics_report['total_generation_seconds']:,.4f} seconds ({statistics_report['total_generation_hours']:.4f} hours)
- Weighted output throughput: {statistics_report['weighted_output_tokens_per_second']:.4f} tokens/s
- Median task throughput: {statistics_report['median_task_tokens_per_second']:.4f} tokens/s
- Median task duration: {statistics_report['median_generation_seconds']:.4f} seconds
- Peak allocated VRAM, min/median/max: {statistics_report['peak_vram_gib_min']:.4f} / {statistics_report['peak_vram_gib_median']:.4f} / {statistics_report['peak_vram_gib_max']:.4f} GiB
- Token-limit responses: {len(truncated)} ({', '.join(truncated) if truncated else 'none'})
- Robust slow-task outliers: {len(slow)} ({', '.join(item['task_id'] for item in slow) if slow else 'none'})

## Fingerprint scope

Dataset, suite config, model/generation config, seed, and runner match run metadata. A full model-directory manifest was computed after inference and stored in the JSON report. Because no pre-run binary manifest was recorded, exact byte identity between load time and post-run hashing cannot be proven; model identity at load time is verified only through the recorded path and matching model-config fingerprint.
"""
    MD_REPORT.write_text(markdown, encoding="utf-8")
    print(json.dumps({
        "json_report": str(JSON_REPORT),
        "markdown_report": str(MD_REPORT),
        "integrity_valid": integrity["valid"],
        "fingerprint_checks_passed": checks_ok,
        "results_sha256": report["fingerprints"]["results_sha256"],
        "model_manifest_sha256": report["model_manifest"]["manifest_sha256"],
        "statistics": statistics_report,
    }, indent=2))
    return 0 if integrity["valid"] and checks_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
