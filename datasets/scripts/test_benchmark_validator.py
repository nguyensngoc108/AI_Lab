
import copy
import io
import json
import tempfile
from pathlib import Path
from contextlib import redirect_stdout

from validate_benchmark import validate_benchmark


ROOT = Path(__file__).resolve().parents[2]

PILOT_PATH = (
    ROOT
    / "evaluation"
    / "benchmarks"
    / "benchmark_pilot_v1.jsonl"
)


def load_tasks():

    with PILOT_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def write_tasks(path, tasks):

    with path.open("w", encoding="utf-8") as file:

        for task in tasks:

            file.write(
                json.dumps(task, ensure_ascii=False)
                + "\n"
            )


def run_validation(path, strict=False):

    output = io.StringIO()

    with redirect_stdout(output):

        result = validate_benchmark(
            path,
            strict=strict,
        )

    return result, output.getvalue()


def main():

    original_tasks = load_tasks()

    tests = []

    rubric_index = next(
        i for i, task in enumerate(original_tasks)
        if task["evaluation"].get("rubric")
    )

    execution_index = next(
        i for i, task in enumerate(original_tasks)
        if task["evaluation_method"] in (
            "execution", "hybrid"
        )
    )

    # Positive test

    tests.append((
        "Valid pilot dataset",
        copy.deepcopy(original_tasks),
        False,
        True,
    ))

    # Missing required field

    tasks = copy.deepcopy(original_tasks)
    del tasks[0]["language"]

    tests.append((
        "Missing required field",
        tasks, False, False,
    ))

    # Unsupported language

    tasks = copy.deepcopy(original_tasks)
    tasks[0]["language"] = "unsupported_language"

    tests.append((
        "Unsupported language",
        tasks, False, False,
    ))

    # Invalid difficulty

    tasks = copy.deepcopy(original_tasks)
    tasks[0]["difficulty"] = "expert"

    tests.append((
        "Invalid difficulty",
        tasks, False, False,
    ))

    # Duplicate ID

    tasks = copy.deepcopy(original_tasks)
    tasks[1]["id"] = tasks[0]["id"]

    tests.append((
        "Duplicate task ID",
        tasks, False, False,
    ))

    # Empty instruction

    tasks = copy.deepcopy(original_tasks)
    tasks[0]["prompt"]["instruction"] = "   "

    tests.append((
        "Empty instruction",
        tasks, False, False,
    ))

    # Incorrect rubric total

    tasks = copy.deepcopy(original_tasks)

    rubric = tasks[rubric_index]["evaluation"]["rubric"]

    if rubric[0]["max_score"] > 0:
        rubric[0]["max_score"] /= 2
    else:
        rubric[0]["max_score"] = 1

    tests.append((
        "Incorrect rubric total",
        tasks, False, False,
    ))

    # Duplicate rubric criteria

    tasks = copy.deepcopy(original_tasks)

    rubric = tasks[rubric_index]["evaluation"]["rubric"]

    rubric.append({
        "criterion": rubric[0]["criterion"],
        "max_score": 0,
    })

    tests.append((
        "Duplicate rubric criteria",
        tasks, False, False,
    ))

    # Duplicate execution test names

    tasks = copy.deepcopy(original_tasks)

    cases = tasks[execution_index]["evaluation"]["test_cases"]

    cases.append(copy.deepcopy(cases[0]))

    tests.append((
        "Duplicate test names",
        tasks, False, False,
    ))

    # Missing execution tests

    tasks = copy.deepcopy(original_tasks)

    del tasks[execution_index]["evaluation"]["test_cases"]

    tests.append((
        "Missing execution tests",
        tasks, False, False,
    ))

    # Empty dataset

    tests.append((
        "Empty dataset",
        [], False, False,
    ))

    # Strict mode with incomplete benchmark

    tests.append((
        "Incomplete strict benchmark",
        copy.deepcopy(original_tasks),
        True,
        False,
    ))

    passed = 0
    failed = 0

    print("=" * 65)
    print("CLAIRE LAB - BENCHMARK VALIDATOR TEST SUITE")
    print("=" * 65)

    with tempfile.TemporaryDirectory() as temp_dir:

        path = Path(temp_dir) / "test_dataset.jsonl"

        for name, tasks, strict, expected in tests:

            write_tasks(path, tasks)

            actual, output = run_validation(
                path,
                strict=strict,
            )

            success = actual == expected

            print(
                f"{'PASS' if success else 'FAIL':6s} "
                f"{name}"
            )

            if success:
                passed += 1
            else:
                failed += 1
                print(output)

        # Malformed JSON test

        path.write_text(
            '{"invalid_json": ',
            encoding="utf-8",
        )

        actual, output = run_validation(path)

        if actual is False:

            print("PASS   Malformed JSON")
            passed += 1

        else:

            print("FAIL   Malformed JSON")
            print(output)
            failed += 1

    print("\n" + "=" * 65)
    print("TEST SUMMARY")
    print("=" * 65)

    print("Passed:", passed)
    print("Failed:", failed)
    print("Total:", passed + failed)

    if failed:

        print("\nVALIDATOR TEST SUITE FAILED")
        return 1

    print("\nVALIDATOR TEST SUITE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
