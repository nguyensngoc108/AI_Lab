from pathlib import Path

from unsloth import FastModel
import torch
from collections import Counter
from bitsandbytes.nn import Linear4bit

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = str(ROOT / "models" / "gemma-4-12b-it")

model, tokenizer = FastModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=1024,
    dtype=None,
    load_in_4bit=True,
    text_only=True,
    device_map="sequential",
)

print("\n" + "=" * 60)
print("GEMMA 4 - QUANTIZED MODULE INSPECTION")
print("=" * 60)

module_counts = Counter()
module_examples = {}

for name, module in model.named_modules():

    if isinstance(module, Linear4bit):

        short_name = name.split(".")[-1]

        module_counts[short_name] += 1

        if short_name not in module_examples:
            module_examples[short_name] = name

print("\nQUANTIZED MODULE TYPES:")

for name, count in sorted(module_counts.items()):
    print(f"{name:30s} Count: {count}")

print("\nEXAMPLE MODULE PATHS:")

for name, path in sorted(module_examples.items()):
    print(f"{name:20s} {path}")

print("\nTotal 4-bit linear modules:",
      sum(module_counts.values()))

print("Model class:", type(model).__name__)

print("VRAM allocated:",
      round(torch.cuda.memory_allocated() / 1024**3, 2),
      "GiB")

print("\nMODULE INSPECTION COMPLETED")
