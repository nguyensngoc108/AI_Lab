"""Post-training reload and inference verification for the Track A adapter."""
from __future__ import annotations

import json
import argparse
import shutil
import subprocess
import time
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file
from unsloth import FastModel


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/gemma-4-12b-it"
ADAPTER = ROOT / "training/adapters/engineering-smoke-v2-qlora"
MAX_SEQ_LENGTH = 1024


def nvidia_smi_snapshot() -> dict | None:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    result = subprocess.run([executable, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False)
    rows = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2:
            rows.append({"used_mib": int(parts[0]), "total_mib": int(parts[1])})
    return {"gpus": rows, "used_mib": max((row["used_mib"] for row in rows), default=0), "total_mib": sum(row["total_mib"] for row in rows)} if rows else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    args = parser.parse_args()
    adapter = args.adapter
    adapter_file = adapter / "adapter_model.safetensors"
    if not adapter_file.is_file():
        raise RuntimeError(f"adapter is missing: {adapter_file}")
    state = load_file(str(adapter_file), device="cpu")
    adapter_parameters = sum(value.numel() for value in state.values())
    model, tokenizer = FastModel.from_pretrained(
        model_name=str(MODEL), max_seq_length=MAX_SEQ_LENGTH, dtype=None,
        load_in_4bit=True, text_only=True, device_map="sequential",
    )
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.eval()
    FastModel.for_inference(model)
    messages = [{"role": "user", "content": "A queue holds 15 jobs and processes 3 jobs per minute. How many minutes are needed? Explain briefly."}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    torch.cuda.reset_peak_memory_stats()
    external_initial = nvidia_smi_snapshot()
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    external_final = nvidia_smi_snapshot()
    generated = outputs[0][inputs["input_ids"].shape[-1] :]
    print(json.dumps({
        "status": "reload_inference_passed",
        "adapter": str(adapter),
        "adapter_bytes": sum(path.stat().st_size for path in adapter.rglob("*" ) if path.is_file()),
        "adapter_parameter_count": adapter_parameters,
        "input_tokens": int(inputs["input_ids"].shape[-1]),
        "generated_tokens": int(generated.numel()),
        "elapsed_seconds": elapsed,
        "tokens_per_second": generated.numel() / elapsed if elapsed else 0.0,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "nvidia_smi_initial": external_initial,
        "nvidia_smi_final": external_final,
        "response": tokenizer.decode(generated, skip_special_tokens=True),
    }, indent=2))


if __name__ == "__main__":
    main()
