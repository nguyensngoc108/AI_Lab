
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[2]

BENCHMARK_DIR = ROOT / "evaluation" / "benchmarks"

SCHEMA_PATH = BENCHMARK_DIR / "task_schema.json"
CONFIG_PATH = BENCHMARK_DIR / "benchmark_config.json"

DEFAULT_DATASET = BENCHMARK_DIR / "benchmark_v1.jsonl"


def load_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def group_language(language):

    mapping = {
        "javascript": "javascript_typescript",
        "typescript": "javascript_typescript",
        "bash": "bash_powershell",
        "powershell": "bash_powershell",
    }

    return mapping.get(language, language)


def validate_benchmark(dataset_path, strict=False):

    schema = load_json(SCHEMA_PATH)
    config = load_json(CONFIG_PATH)

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(schema)

    errors = []
    valid_tasks = []

    seen_ids = set()

    language_counts = Counter()
    category_counts = Counter()
    difficulty_counts = Counter()
    method_counts = Counter()
    domain_counts = Counter()

    if not dataset_path.is_file():
        print("Dataset not found:", dataset_path)
        return False

    with dataset_path.open(
        "r", encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            # 1. JSON parsing

            try:
                task = json.loads(line)

            except json.JSONDecodeError as error:

                errors.append(
                    f"Line {line_number}: Invalid JSON: {error}"
                )

                continue

            # 2. JSON Schema validation

            schema_errors = list(
                validator.iter_errors(task)
            )

            if schema_errors:

                for error in schema_errors:

                    path = ".".join(
                        str(part)
                        for part in error.absolute_path
                    )

                    errors.append(
                        f"Line {line_number} [{path}]: "
                        f"{error.message}"
                    )

                continue

            # 3. Semantic validation

            task_errors = []

            task_id = task["id"]

            if not task_id.strip():
                task_errors.append("Empty task ID.")

            if task_id in seen_ids:
                task_errors.append("Duplicate task ID.")

            seen_ids.add(task_id)

            instruction = task["prompt"]["instruction"]

            if not instruction.strip():
                task_errors.append("Empty instruction.")

            evaluation = task["evaluation"]

            test_cases = evaluation.get("test_cases", [])

            test_names = [
                test["name"]
                for test in test_cases
            ]

            if len(test_names) != len(set(test_names)):
                task_errors.append("Duplicate test names.")

            for test in test_cases:

                if not test["name"].strip():
                    task_errors.append("Empty test name.")

                if not test["test_code"].strip():
                    task_errors.append("Empty test code.")

            rubric = evaluation.get("rubric", [])

            if rubric:

                criteria = [
                    item["criterion"]
                    for item in rubric
                ]

                if len(criteria) != len(set(criteria)):
                    task_errors.append(
                        "Duplicate rubric criteria."
                    )

                total_score = sum(
                    item["max_score"]
                    for item in rubric
                )

                if not math.isclose(
                    total_score, 100.0, abs_tol=1e-6
                ):
                    task_errors.append(
                        f"Rubric total is {total_score}, "
                        "expected 100."
                    )

            if task_errors:

                for error in task_errors:

                    errors.append(
                        f"Line {line_number} "
                        f"[{task_id}]: {error}"
                    )

                continue

            # 4. Accept valid task

            valid_tasks.append(task)

            language_counts[
                group_language(task["language"])
            ] += 1

            category_counts[task["category"]] += 1
            difficulty_counts[task["difficulty"]] += 1
            method_counts[task["evaluation_method"]] += 1
            domain_counts[task["domain"]] += 1

    if not valid_tasks:
        errors.append("No valid evaluation tasks found.")

    # 5. Verify configured distributions

    benchmark = config["benchmark"]

    distributions = [
        (
            "LANGUAGE DISTRIBUTION",
            language_counts,
            benchmark["language_distribution"],
        ),
        (
            "TASK DISTRIBUTION",
            category_counts,
            benchmark["task_distribution"],
        ),
        (
            "DIFFICULTY DISTRIBUTION",
            difficulty_counts,
            benchmark["difficulty_distribution"],
        ),
    ]

    print("\n" + "=" * 60)
    print("CLAIRE LAB - BENCHMARK VALIDATION")
    print("=" * 60)

    print("Dataset:", dataset_path)
    print("Strict mode:", strict)
    print("Valid tasks:", len(valid_tasks))

    for title, actual, expected in distributions:

        print("\n" + title)

        for key, target in expected.items():

            count = actual.get(key, 0)

            print(
                f"{key:35s} "
                f"{count:4d} / {target:4d}"
            )

            if strict and count != target:

                errors.append(
                    f"{title}: {key} has {count}, "
                    f"expected {target}."
                )

            elif not strict and count > target:

                errors.append(
                    f"{title}: {key} exceeds "
                    f"its target of {target}."
                )

    if strict:

        expected_total = benchmark["total_tasks"]

        if len(valid_tasks) != expected_total:

            errors.append(
                f"Expected {expected_total} tasks, "
                f"found {len(valid_tasks)}."
            )

    print("\nEVALUATION METHODS")

    for key, count in sorted(method_counts.items()):
        print(f"{key:35s} {count:4d}")

    print("\nENGINEERING DOMAINS")

    for key, count in sorted(domain_counts.items()):
        print(f"{key:35s} {count:4d}")

    # 6. Final report

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    print("Valid tasks:", len(valid_tasks))
    print("Validation errors:", len(errors))

    if errors:

        for error in errors:
            print("ERROR:", error)

        print("\nBENCHMARK VALIDATION FAILED")

        return False

    print("\nBENCHMARK VALIDATION PASSED")

    return True


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Claire Lab benchmark validator"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require all configured task distributions.",
    )

    args = parser.parse_args()

    success = validate_benchmark(
        args.dataset,
        strict=args.strict,
    )

    raise SystemExit(0 if success else 1)
