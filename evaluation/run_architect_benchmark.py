"""Run one deterministic Gemma baseline inference over the frozen architect suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation/architect_suite/architect_benchmark_v1.jsonl"
MODEL_CONFIG = ROOT / "evaluation/benchmarks/benchmark_config.json"
SUITE_CONFIG = ROOT / "evaluation/architect_suite/benchmark_config_v1.json"
OUTPUT_DIR = ROOT / "evaluation/architect_baseline"
EXPECTED_DATASET_SHA256 = "af00b11a993afe1512209da402aec57e94fee77918087be78cb4e78fbb1e80fd"
PROMPT_BUILDER_VERSION = "architect-fields-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def build_prompt(task: dict[str, Any]) -> str:
    """Serialize prompt-visible frozen task fields without rubric leakage."""
    sections = [f"Scenario:\n{task['scenario']}"]
    fields = (
        ("Constraints", "constraints"),
        ("Response requirements", "response_requirements"),
        ("Failure scenarios to address", "failure_scenarios"),
        ("Security and reliability considerations", "security_reliability"),
    )
    for heading, key in fields:
        sections.append(heading + ":\n" + "\n".join(f"- {item}" for item in task[key]))
    return "\n\n".join(sections)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def status_update(path: Path, state: dict[str, Any], **changes: Any) -> None:
    state.update(changes, updated_at_utc=utc_now())
    atomic_json(path, state)


def preflight(expected_hash: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    if digest(DATASET) != expected_hash or expected_hash != EXPECTED_DATASET_SHA256:
        raise RuntimeError("Frozen architect dataset fingerprint mismatch")
    tasks = load_jsonl(DATASET)
    suite_config = load_json(SUITE_CONFIG)
    model_config = load_json(MODEL_CONFIG)
    ids = [task["id"] for task in tasks]
    if len(tasks) != suite_config["total_tasks"] or len(ids) != len(set(ids)):
        raise RuntimeError("Architect task count or identity validation failed")
    actual_distribution = Counter(task["category"] for task in tasks)
    if dict(actual_distribution) != suite_config["category_distribution"]:
        raise RuntimeError("Architect category distribution mismatch")
    model_path = Path(model_config["model"]["base_model_path"])
    if not model_path.is_dir():
        raise RuntimeError(f"Model directory not found: {model_path}")
    free_gib = shutil.disk_usage(ROOT).free / 1024**3
    if free_gib < 30:
        raise RuntimeError(f"Insufficient free storage: {free_gib:.2f} GiB")
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        raise RuntimeError("nvidia-smi not found")
    gpu = subprocess.run(
        [nvidia_smi, "--query-gpu=name,memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=15,
    ).stdout.strip()
    return tasks, model_config, {"free_storage_gib": round(free_gib, 2), "gpu_preflight": gpu}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--expected-dataset-sha256", default=EXPECTED_DATASET_SHA256)
    args = parser.parse_args()
    if not args.run_id.replace("_", "").isdigit():
        parser.error("--run-id must contain only digits and underscores")

    tasks, config, resources = preflight(args.expected_dataset_sha256)
    generation = config["generation"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"architect_baseline_{args.run_id}"
    results_path = OUTPUT_DIR / f"{stem}.jsonl"
    metadata_path = OUTPUT_DIR / f"{stem}_metadata.json"
    status_path = OUTPUT_DIR / f"{stem}_status.json"
    for path in (results_path, metadata_path, status_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")

    state: dict[str, Any] = {
        "run_id": args.run_id,
        "pid": os.getpid(),
        "stage": "loading_model",
        "total_tasks": len(tasks),
        "completed_tasks": 0,
        "successful_tasks": 0,
        "failed_tasks": 0,
        "current_task_id": None,
        "started_at_utc": utc_now(),
        "results_path": str(results_path),
        "metadata_path": str(metadata_path),
    }
    status_update(status_path, state)
    print(f"RUN_ID {args.run_id}", flush=True)
    print(f"PID {os.getpid()}", flush=True)
    print(f"DATASET_SHA256 {digest(DATASET)}", flush=True)
    print("Loading original Gemma model...", flush=True)

    from unsloth import FastModel
    import torch

    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    model, tokenizer = FastModel.from_pretrained(
        model_name=config["model"]["base_model_path"],
        max_seq_length=generation["max_seq_length"],
        dtype=None,
        load_in_4bit=True,
        text_only=True,
        device_map="sequential",
    )
    FastModel.for_inference(model)
    model.eval()
    status_update(status_path, state, stage="running", model_loaded_at_utc=utc_now())
    print("MODEL_LOADED", flush=True)

    metadata = {
        "run_id": args.run_id,
        "experiment": "architect_baseline_v1",
        "model": config["model"],
        "generation": generation,
        "seed": config["seed"],
        "dataset": str(DATASET.resolve()),
        "dataset_sha256": digest(DATASET),
        "suite_config_sha256": digest(SUITE_CONFIG),
        "model_config_sha256": digest(MODEL_CONFIG),
        "runner_sha256": digest(Path(__file__)),
        "prompt_builder_version": PROMPT_BUILDER_VERSION,
        "task_count": len(tasks),
        "adapter": None,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "resources_at_preflight": resources,
        "started_at_utc": state["started_at_utc"],
        "attempts_per_task": 1,
        "rubric_scoring_performed": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with results_path.open("x", encoding="utf-8") as output:
        for index, task in enumerate(tasks, 1):
            task_id = task["id"]
            status_update(status_path, state, current_task_id=task_id)
            row: dict[str, Any] = {
                "task_id": task_id,
                "category": task["category"],
                "difficulty": task["difficulty"],
                "run_id": args.run_id,
                "attempt": 1,
            }
            try:
                prompt = build_prompt(task)
                messages = [{"role": "user", "content": prompt}]
                formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to("cuda")
                input_tokens = inputs["input_ids"].shape[-1]
                if input_tokens + generation["max_new_tokens"] > generation["max_seq_length"]:
                    raise ValueError("Prompt and generation budget exceed context length")
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                with torch.inference_mode():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=generation["max_new_tokens"],
                        do_sample=generation["do_sample"],
                        use_cache=True,
                    )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                generated = outputs[0][input_tokens:]
                output_tokens = len(generated)
                row.update(
                    status="success",
                    prompt=prompt,
                    response=tokenizer.decode(generated, skip_special_tokens=True),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    generation_seconds=round(elapsed, 4),
                    tokens_per_second=round(output_tokens / elapsed, 4),
                    peak_vram_gib=round(torch.cuda.max_memory_allocated() / 1024**3, 4),
                    token_limit_reached=output_tokens >= generation["max_new_tokens"],
                )
                state["successful_tasks"] += 1
                del inputs, outputs, generated
            except Exception as error:
                row.update(status="failed", error=repr(error))
                state["failed_tasks"] += 1
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            state["completed_tasks"] = index
            status_update(status_path, state)
            print(f"TASK {index}/{len(tasks)} {task_id} {row['status']}", flush=True)

    final_stage = "completed" if state["failed_tasks"] == 0 else "completed_with_failures"
    status_update(status_path, state, stage=final_stage, current_task_id=None, completed_at_utc=utc_now())
    print(f"RUN_COMPLETE {final_stage}", flush=True)
    return 0 if state["failed_tasks"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

