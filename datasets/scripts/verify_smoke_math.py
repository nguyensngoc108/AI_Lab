"""Independently verify numerical claims in the Claire Lab smoke draft.

This script evaluates small arithmetic identities only. It does not import or
execute code contained in dataset responses.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def check(name: str, observed, expected, tolerance: float | None = None) -> dict:
    if tolerance is None:
        passed = observed == expected
    else:
        passed = abs(observed - expected) <= tolerance
    return {
        "name": name,
        "observed": observed,
        "expected": expected,
        "tolerance": tolerance,
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    results = []
    n = 100_000
    results.append(check("hash_expected_pairs_32", n * (n - 1) / 2**33, 1.1641415767371655, 1e-15))
    results.append(check("hash_expected_pairs_64", n * (n - 1) / 2**65, 2.710478326159449e-10, 1e-24))
    results.append(check("modulo_stride_4_mod_12_period", 12 // math.gcd(4, 12), 3))
    results.append(check("modulo_stride_4_mod_13_period", 13 // math.gcd(4, 13), 13))
    results.append(check("base4_123_value", ((1 * 4) + 2) * 4 + 3, 27))
    results.append(check("base6_43_value", 4 * 6 + 3, 27))
    results.append(check("pie_one_sixth_grams", 1200 // 5, 240))
    ron = 20
    roger = 4 * ron - 7
    rodney = 2 * roger
    results.append(check("lifting_total", ron + roger + rodney, 239))
    results.append(check("lifting_rodney", rodney, 146))
    results.append(check("paper_remaining", 120 - (25 * 120 // 100) - 10, 80))
    results.append(check("greedy_coin_counterexample", 1 + 4, 5))
    results.append(check("optimal_coin_counterexample", 2, 2))

    # Verify the algebraic Karatsuba identity on a bounded grid independently.
    identity_ok = True
    for x in range(0, 128):
        for y in range(0, 128):
            base = 16
            a, b = divmod(x, base)
            c, d = divmod(y, base)
            z2 = a * c
            z0 = b * d
            z1 = (a + b) * (c + d) - z2 - z0
            if z2 * base * base + z1 * base + z0 != x * y:
                identity_ok = False
                break
        if not identity_ok:
            break
    results.append(check("karatsuba_identity_grid_0_127", identity_ok, True))

    report = {
        "report_version": "ai-lab-smoke-math-verification-v1",
        "method": "independent deterministic calculations; dataset code not executed",
        "checks": results,
        "passed": sum(result["passed"] for result in results),
        "total": len(results),
        "result": "passed" if all(result["passed"] for result in results) else "failed",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["result"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
