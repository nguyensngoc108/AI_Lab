from pathlib import Path

import torch
from unsloth import FastModel

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = str(ROOT / "models" / "gemma-4-12b-it")

print("=" * 60)
print("GEMMA 4 12B - TEXT-ONLY 4-BIT LOAD TEST")
print("=" * 60)

print("GPU:", torch.cuda.get_device_name(0))
print("Available VRAM before loading:",
      round(torch.cuda.mem_get_info()[0] / 1024**3, 2), "GB")

print("\nLoading model...")

model, tokenizer = FastModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=1024,
    dtype=None,
    load_in_4bit=True,
    text_only=True,
    device_map="sequential",
)

torch.cuda.synchronize()

print("\nMODEL LOADED SUCCESSFULLY")
print("Model class:", type(model).__name__)
print("Tokenizer:", type(tokenizer).__name__)
print("VRAM allocated:",
      round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")
print("VRAM reserved:",
      round(torch.cuda.memory_reserved() / 1024**3, 2), "GB")
print("VRAM available:",
      round(torch.cuda.mem_get_info()[0] / 1024**3, 2), "GB")

print("\nLoading test completed.")
