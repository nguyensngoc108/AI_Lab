"""Bounded local four-way V4 Architect comparison using existing model/collator APIs."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from unsloth import FastModel
import torch
from peft import PeftModel

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from smoke_collator import encode_pair, pad_batch


ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "evaluation/v4_practical_architect_tasks_v1.jsonl"
DATASET = ROOT / "datasets/processed/ai_lab_v4_synthetic_v1.jsonl"
ADAPTER = ROOT / "training/adapters/v4-specialization-qlora"
MODEL = ROOT / "models/gemma-4-12b-it"
OUTPUT = ROOT / "evaluation/v4_practical_architect_comparison_v1.jsonl"
SUMMARY = ROOT / "evaluation/v4_practical_architect_comparison_v1_metadata.json"
EXPECTED_DATASET_SHA256 = "e821321a999e8901f269a56fb66faa1ebd6b9973e1e48c375df2d18b07e7df98"
SYSTEM_PROMPT = (
    "You are an AI Software Architect supporting engineering agents. Give technically sound, "
    "implementable guidance; separate facts from assumptions; explain key trade-offs and failure modes. "
    "For delegated work, specify inputs, outputs, dependencies, acceptance checks, and human decision gates. "
    "Do not claim to have inspected systems or run tests you have not. Escalate security, data, and irreversible decisions."
)
MAX_SEQ_LENGTH = 4096
MAX_NEW_TOKENS = 384
SEED = 3407


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validation_loss(model, tokenizer, rows: list[dict]) -> float:
    model.eval()
    losses = []
    with torch.inference_mode():
        for row in rows:
            example = encode_pair(tokenizer, row["messages"], 1024)
            batch = pad_batch([example], tokenizer.pad_token_id)
            inputs = {key: torch.tensor([item[key] for item in batch], device="cuda") for key in ("input_ids", "labels", "attention_mask")}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(**inputs, use_cache=False).loss
            losses.append(float(loss.detach().float()))
    return sum(losses) / len(losses)


def run_config(name: str, model, tokenizer, tasks: list[dict], system_prompt: bool, output) -> None:
    FastModel.for_inference(model)
    model.eval()
    for task in tasks:
        messages = ([{"role": "system", "content": SYSTEM_PROMPT}] if system_prompt else []) + [{"role": "user", "content": task["task"]}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to("cuda")
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        if prompt_tokens + MAX_NEW_TOKENS > MAX_SEQ_LENGTH:
            raise RuntimeError(f"prompt too long: {task['id']}")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        new_tokens = generated[0][prompt_tokens:]
        row = {
            "config": name, "task_id": task["id"], "domain": task["domain"],
            "response": tokenizer.decode(new_tokens, skip_special_tokens=True),
            "input_tokens": prompt_tokens, "output_tokens": int(new_tokens.numel()),
            "seconds": elapsed, "tokens_per_second": float(new_tokens.numel()) / elapsed,
            "token_limit_reached": int(new_tokens.numel()) >= MAX_NEW_TOKENS,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        }
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.flush()
        print(f"{name} {task['id']} {row['output_tokens']} tokens {elapsed:.1f}s", flush=True)


def main() -> None:
    if sha(DATASET) != EXPECTED_DATASET_SHA256:
        raise RuntimeError("frozen V4 fingerprint mismatch")
    if OUTPUT.exists() or SUMMARY.exists():
        raise FileExistsError("comparison outputs exist; refusing overwrite")
    if not ADAPTER.joinpath("adapter_model.safetensors").is_file() or not MODEL.is_dir():
        raise RuntimeError("local adapter or base model missing")
    tasks = [json.loads(line) for line in TASKS.read_text(encoding="utf-8").splitlines()]
    if len(tasks) != 8 or len({row["id"] for row in tasks}) != 8:
        raise RuntimeError("expected eight distinct tasks")
    rows = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]
    validation = [row for row in rows if row["split"] == "dataset_validation"]
    if len(validation) != 8:
        raise RuntimeError("expected eight V4 validation records")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    base, tokenizer = FastModel.from_pretrained(model_name=str(MODEL), max_seq_length=MAX_SEQ_LENGTH, dtype=None, load_in_4bit=True, text_only=True, device_map="sequential")
    base_loss = validation_loss(base, tokenizer, validation)
    print(f"base_validation_loss {base_loss:.6f}", flush=True)
    with OUTPUT.open("x", encoding="utf-8") as output:
        run_config("A_base", base, tokenizer, tasks, False, output)
        run_config("B_base_prompt", base, tokenizer, tasks, True, output)
        adapted = PeftModel.from_pretrained(base, str(ADAPTER), is_trainable=False)
        adapter_loss = validation_loss(adapted, tokenizer, validation)
        print(f"adapter_validation_loss {adapter_loss:.6f}", flush=True)
        run_config("C_adapter", adapted, tokenizer, tasks, False, output)
        run_config("D_adapter_prompt", adapted, tokenizer, tasks, True, output)
    SUMMARY.write_text(json.dumps({
        "task_sha256": sha(TASKS), "dataset_sha256": sha(DATASET), "adapter_safetensors_sha256": sha(ADAPTER / "adapter_model.safetensors"),
        "system_prompt": SYSTEM_PROMPT, "max_seq_length": MAX_SEQ_LENGTH, "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False, "seed": SEED, "attempts_per_task": 1,
        "base_validation_loss": base_loss, "adapter_validation_loss": adapter_loss,
        "validation_method": "mean per-record assistant-only loss using existing smoke_collator on identical eight V4 validation records",
    }, indent=2) + "\n", encoding="utf-8")
    print("comparison_complete", flush=True)


if __name__ == "__main__":
    main()
