"""Read-only preflight checks for a Claire Lab experiment manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[2]
SCHEMA = Path(__file__).with_name("experiment_manifest.schema.json")
PROTECTED_OUTPUTS = {
    (ROOT / "evaluation/benchmarks/benchmark_v1.jsonl").resolve(),
    (ROOT / "evaluation/benchmarks/task_schema.json").resolve(),
    (ROOT / "evaluation/benchmarks/benchmark_config.json").resolve(),
    (ROOT / "evaluation/baseline/baseline_20261124_173010.jsonl").resolve(),
    (ROOT / "evaluation/baseline/baseline_20261124_173010_metadata.json").resolve(),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def within_root(path: Path) -> bool:
    try:
        path.relative_to(ROOT)
    except ValueError:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    errors = sorted(Draft202012Validator(schema).iter_errors(manifest), key=lambda error: list(error.path))
    checks: list[dict[str, object]] = []

    for error in errors:
        checks.append({"check": "schema", "passed": False, "detail": f"{'.'.join(map(str, error.path))}: {error.message}"})

    for item in manifest.get("inputs", []):
        path = (ROOT / item["path"]).resolve()
        exists = path.is_file()
        checks.append({"check": "input_exists", "path": str(path), "passed": exists})
        if exists:
            actual = digest(path)
            checks.append({"check": "input_sha256", "path": str(path), "passed": actual == item["sha256"], "expected": item["sha256"], "actual": actual})

    for item in manifest.get("outputs", []):
        path = (ROOT / item["path"]).resolve()
        checks.append({"check": "output_within_workspace", "path": str(path), "passed": within_root(path)})
        checks.append({"check": "output_not_protected", "path": str(path), "passed": path not in PROTECTED_OUTPUTS})
        checks.append({"check": "output_collision", "path": str(path), "passed": args.resume or not path.exists(), "resume": args.resume})

    free_gib = shutil.disk_usage(ROOT).free / 1024**3
    required_gib = float(manifest.get("resources", {}).get("minimum_free_gib", 0))
    checks.append({"check": "free_space", "passed": free_gib >= required_gib, "available_gib": round(free_gib, 2), "required_gib": required_gib})
    expected_python = (ROOT / "environments/gemma-finetune/Scripts/python.exe").resolve()
    checks.append({"check": "selected_python", "passed": Path(sys.executable).resolve() == expected_python, "actual": sys.executable, "expected": str(expected_python)})

    action = manifest.get("action")
    gpu_record = manifest.get("approval", {}).get("separate_gpu_approval")
    gpu_gate_passed = action not in {"gpu_inference", "training"} or bool(gpu_record)
    checks.append({"check": "gpu_approval_gate", "passed": gpu_gate_passed, "action": action, "approval_record": gpu_record})
    checks.append({"check": "gpu_requirement_consistency", "passed": manifest.get("resources", {}).get("gpu_required") == (action in {"gpu_inference", "training"})})

    passed = not errors and all(bool(check["passed"]) for check in checks)
    report = {"manifest": str(args.manifest.resolve()), "schema_sha256": digest(SCHEMA), "passed": passed, "checks": checks, "execution_started": False}
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

