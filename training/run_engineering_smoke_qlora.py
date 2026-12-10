"""Minimal guarded QLoRA runner for the disposable Track A engineering smoke set.

CPU validation is available with ``--dry-run``. GPU training requires the explicit
``--launch-approved`` switch and is intentionally not run by preparation work.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import torch
from unsloth import FastModel

from smoke_collator import encode_pair, pad_batch


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/processed/engineering_smoke_synthetic_v2.jsonl"
MODEL = ROOT / "models/gemma-4-12b-it"
EXPECTED_SHA256 = "c9413ea2620f809b48b92c64eeed8305893ddf26aa04072a6423de6813458d89"
MAX_SEQ_LENGTH = 1024
SEED = 3407
MICROBATCH = 1
GRADIENT_ACCUMULATION = 4
EPOCHS = 1
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.0
EXPECTED_TRAIN_RECORDS = 12
EXPECTED_VALIDATION_RECORDS = 4
EXPECTED_UPDATES = 3
MIN_FREE_GIB = 30.0
MAX_ALLOCATED_GIB = 14.5


def load_records(dataset: Path, expected_sha256: str, expected_records: int,
                 expected_train: int, expected_validation: int) -> list[dict]:
    actual = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise RuntimeError(f"dataset hash mismatch: expected {expected_sha256}, got {actual}")
    records = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    if len(records) != expected_records or len({row["example_id"] for row in records}) != expected_records:
        raise RuntimeError(f"dataset must contain {expected_records} unique records")
    if any(row.get("training_approved") is not False for row in records):
        raise RuntimeError("engineering dataset contains an approved record")
    if any(row.get("status") != "draft" for row in records):
        raise RuntimeError("engineering dataset contains a non-draft record")
    train = [row for row in records if row.get("split") == "train"]
    validation = [row for row in records if row.get("split") == "dataset_validation"]
    if len(train) != expected_train or len(validation) != expected_validation:
        raise RuntimeError("unexpected train/validation split")
    if any(row.get("provenance", {}).get("external_source_used") is not False for row in records):
        raise RuntimeError("engineering dataset contains an external source")
    if any(row.get("rights", {}).get("third_party_source") is not False for row in records):
        raise RuntimeError("engineering dataset contains a third-party source")
    return records


def compile_cpu(records: list[dict], dataset_sha256: str) -> dict:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    compiled = [encode_pair(tokenizer, row["messages"], MAX_SEQ_LENGTH) for row in records]
    for start in range(0, len(compiled), MICROBATCH):
        batch = pad_batch(compiled[start : start + MICROBATCH], tokenizer.pad_token_id)
        if any(len(set(map(len, item.values()))) != 1 for item in batch):
            raise RuntimeError("collator produced unequal tensor fields")
        if any(label != -100 for item in batch for label, mask in zip(item["labels"], item["attention_mask"]) if not mask):
            raise RuntimeError("padding label was not masked")
    return {
        "records": len(records),
        "train": sum(row["split"] == "train" for row in records),
        "validation": sum(row["split"] == "dataset_validation" for row in records),
        "max_length": max(len(row["input_ids"]) for row in compiled),
        "supervised_min": min(row["supervised_tokens"] for row in compiled),
        "supervised_max": max(row["supervised_tokens"] for row in compiled),
        "expected_optimizer_updates": len([row for row in records if row["split"] == "train"]) // GRADIENT_ACCUMULATION,
        "dataset_sha256": dataset_sha256,
    }


def nvidia_smi_snapshot() -> dict | None:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    result = subprocess.run(
        [executable, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return None
    rows = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2:
            rows.append({"used_mib": int(parts[0]), "total_mib": int(parts[1])})
    return {"gpus": rows, "used_mib": max((row["used_mib"] for row in rows), default=0),
            "total_mib": sum(row["total_mib"] for row in rows)} if rows else None


def validation_loss(model, tokenizer, records: list[dict]) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for row in records:
            example = encode_pair(tokenizer, row["messages"], MAX_SEQ_LENGTH)
            batch = pad_batch([example], tokenizer.pad_token_id)
            tensors = {key: torch.tensor([value[key] for value in batch], device="cuda") for key in ("input_ids", "labels", "attention_mask")}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(**tensors, use_cache=False).loss
            if not math.isfinite(float(loss.detach().float())):
                raise RuntimeError("nonfinite validation loss")
            losses.append(float(loss.detach().float()))
    model.train()
    return sum(losses) / len(losses)


def train(records: list[dict], output: Path, expected_updates: int,
          measure_validation_loss: bool) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if not MODEL.is_dir():
        raise RuntimeError(f"model path is missing: {MODEL}")
    free_gib = shutil.disk_usage(ROOT).free / 1024**3
    if free_gib < MIN_FREE_GIB:
        raise RuntimeError(f"insufficient free storage: {free_gib:.3f} GiB")

    from transformers import AutoTokenizer

    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    model, tokenizer = FastModel.from_pretrained(
        model_name=str(MODEL), max_seq_length=MAX_SEQ_LENGTH, dtype=None,
        load_in_4bit=True, text_only=True, device_map="sequential",
    )
    model = FastModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        finetune_vision_layers=False, finetune_audio_layers=False,
        finetune_language_layers=True, finetune_attention_modules=True,
        finetune_mlp_modules=True, use_gradient_checkpointing="unsloth",
        max_seq_length=MAX_SEQ_LENGTH, random_state=SEED, use_rslora=False,
    )
    FastModel.for_training(model)
    model.train()
    model.config.use_cache = False
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    compiled = [encode_pair(tokenizer, row["messages"], MAX_SEQ_LENGTH) for row in records if row["split"] == "train"]
    training_input_tokens = sum(len(example["input_ids"]) for example in compiled)
    initial = [parameter.detach().float().clone() for parameter in trainable]
    optimizer_steps = 0
    step_log = []
    external_initial = nvidia_smi_snapshot()
    external_peak = external_initial
    start_time = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    for index, example in enumerate(compiled, start=1):
        batch = pad_batch([example], tokenizer.pad_token_id)
        tensors = {key: torch.tensor([row[key] for row in batch], device="cuda") for key in ("input_ids", "labels", "attention_mask")}
        try:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(**tensors, use_cache=False).loss
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError("CUDA out of memory") from exc
        if not math.isfinite(float(loss.detach().float())):
            raise RuntimeError("nonfinite loss")
        (loss / GRADIENT_ACCUMULATION).backward()
        if index % GRADIENT_ACCUMULATION == 0:
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True))
            try:
                optimizer.step()
            except torch.cuda.OutOfMemoryError as exc:
                raise RuntimeError("CUDA out of memory during optimizer step") from exc
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            allocated_gib = torch.cuda.max_memory_allocated() / 1024**3
            reserved_gib = torch.cuda.max_memory_reserved() / 1024**3
            if allocated_gib > MAX_ALLOCATED_GIB:
                raise RuntimeError(f"allocated memory ceiling exceeded: {allocated_gib:.3f} GiB")
            external = nvidia_smi_snapshot()
            if external and (external_peak is None or external["used_mib"] > external_peak["used_mib"]):
                external_peak = external
            step_log.append({"step": optimizer_steps, "loss": float(loss.detach().float()), "gradient_norm": gradient_norm, "peak_allocated_gib": allocated_gib, "peak_reserved_gib": reserved_gib, "external_gpu": external})
    if optimizer_steps != expected_updates:
        raise RuntimeError(f"unexpected optimizer update count: {optimizer_steps}")
    deltas = [float((parameter.detach().float() - before).abs().max()) for parameter, before in zip(trainable, initial)]
    if not any(delta > 0.0 for delta in deltas):
        raise RuntimeError("no LoRA parameter changed")
    validation = [row for row in records if row["split"] == "dataset_validation"]
    val_loss = validation_loss(model, tokenizer, validation) if measure_validation_loss else None
    output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    return {
        "optimizer_steps": optimizer_steps,
        "steps": step_log,
        "initial_loss": step_log[0]["loss"],
        "final_loss": step_log[-1]["loss"],
        "validation_loss": val_loss,
        "trainable_parameter_count": sum(parameter.numel() for parameter in trainable),
        "nonzero_adapter_parameter_tensors": sum(delta > 0.0 for delta in deltas),
        "max_parameter_delta": max(deltas),
        "elapsed_seconds": time.perf_counter() - start_time,
        "training_input_tokens": training_input_tokens,
        "throughput_input_tokens_per_second": training_input_tokens / (time.perf_counter() - start_time),
        "nvidia_smi_initial": external_initial,
        "nvidia_smi_peak": external_peak,
        "nvidia_smi_final": nvidia_smi_snapshot(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--launch-approved", action="store_true")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--dataset-sha256", default=EXPECTED_SHA256)
    parser.add_argument("--expected-records", type=int, default=16)
    parser.add_argument("--expected-train-records", type=int, default=EXPECTED_TRAIN_RECORDS)
    parser.add_argument("--expected-validation-records", type=int, default=EXPECTED_VALIDATION_RECORDS)
    parser.add_argument("--validation-loss", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "training/adapters/engineering-smoke-v2-qlora")
    args = parser.parse_args()
    records = load_records(args.dataset, args.dataset_sha256, args.expected_records,
                           args.expected_train_records, args.expected_validation_records)
    cpu = compile_cpu(records, args.dataset_sha256)
    if args.dry_run:
        print(json.dumps({"status": "cpu_preflight_passed", **cpu}, indent=2))
        return
    if not args.launch_approved:
        raise SystemExit("refusing GPU training: pass --launch-approved after explicit approval")
    print(json.dumps({"status": "training_started", **cpu,
                      **train(records, args.output, cpu["expected_optimizer_updates"],
                              args.validation_loss)}, indent=2))


if __name__ == "__main__":
    main()
