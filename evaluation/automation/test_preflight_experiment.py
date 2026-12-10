"""Focused tests for experiment preflight guards."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXAMPLE = json.loads((HERE / "example_analysis_manifest.json").read_text(encoding="utf-8"))
SCRIPT = HERE / "preflight_experiment.py"


def run(manifest: dict[str, object]) -> tuple[int, dict[str, object]]:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        result = subprocess.run([sys.executable, str(SCRIPT), str(path)], capture_output=True, text=True, check=False)
        return result.returncode, json.loads(result.stdout)


def main() -> int:
    cases: list[tuple[str, dict[str, object], bool]] = []
    cases.append(("valid analysis", copy.deepcopy(EXAMPLE), True))
    wrong_hash = copy.deepcopy(EXAMPLE)
    wrong_hash["inputs"][0]["sha256"] = "0" * 64
    cases.append(("fingerprint mismatch", wrong_hash, False))
    protected = copy.deepcopy(EXAMPLE)
    protected["outputs"][0]["path"] = "evaluation/benchmarks/benchmark_v1.jsonl"
    cases.append(("protected output", protected, False))
    gpu = copy.deepcopy(EXAMPLE)
    gpu["action"] = "gpu_inference"
    gpu["resources"]["gpu_required"] = True
    cases.append(("GPU without separate approval", gpu, False))
    mismatch = copy.deepcopy(EXAMPLE)
    mismatch["resources"]["gpu_required"] = True
    cases.append(("resource/action mismatch", mismatch, False))

    failures = 0
    for name, manifest, expected in cases:
        code, report = run(manifest)
        actual = code == 0 and bool(report["passed"])
        success = actual == expected
        print(f"{'PASS' if success else 'FAIL'} {name}")
        failures += int(not success)
    print(f"Passed: {len(cases) - failures}; Failed: {failures}; Total: {len(cases)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
