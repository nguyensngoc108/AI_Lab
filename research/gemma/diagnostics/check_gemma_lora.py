from pathlib import Path

from unsloth import FastModel
import torch
from collections import Counter

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = str(ROOT / "models" / "gemma-4-12b-it")
MAX_SEQ_LENGTH = 1024

print("=" * 60)
print("GEMMA 4 12B - QLORA INITIALIZATION TEST")
print("=" * 60)

# 1. Load the quantized base model
model, tokenizer = FastModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
    text_only=True,
    device_map="sequential",
)

torch.cuda.synchronize()

before_vram = torch.cuda.memory_allocated() / 1024**3

print("\nBase model loaded.")
print("VRAM before LoRA:", round(before_vram, 3), "GiB")

# 2. Attach LoRA adapters
print("\nInitializing LoRA adapters...")

model = FastModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0.0,
    bias="none",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    finetune_vision_layers=False,
    finetune_audio_layers=False,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    use_gradient_checkpointing="unsloth",
    max_seq_length=MAX_SEQ_LENGTH,
    random_state=3407,
    use_rslora=False,
)

torch.cuda.synchronize()

after_vram = torch.cuda.memory_allocated() / 1024**3

# 3. Count trainable parameters
print("\n" + "=" * 60)
print("TRAINABLE PARAMETER REPORT")
print("=" * 60)

model.print_trainable_parameters()

trainable_params, total_params = (
    model.get_nb_trainable_parameters()
)

print("Trainable parameters:", f"{trainable_params:,}")
print("Total parameters:", f"{total_params:,}")
print("Trainable percentage:",
      round(100 * trainable_params / total_params, 4))

# 4. Inspect trainable tensors
trainable_tensors = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

dtype_counts = Counter(
    str(param.dtype)
    for name, param in trainable_tensors
)

unexpected = [
    name
    for name, param in trainable_tensors
    if "lora_" not in name
]

lora_modules = [
    name
    for name, module in model.named_modules()
    if hasattr(module, "lora_A")
    and hasattr(module, "lora_B")
]

print("\nLoRA-wrapped modules:", len(lora_modules))
print("Trainable tensors:", len(trainable_tensors))
print("Trainable tensor dtypes:", dict(dtype_counts))

print("\nExample trainable tensors:")

for name, param in trainable_tensors[:10]:
    print(name, tuple(param.shape), param.dtype)

print("\nNon-LoRA trainable tensors:", len(unexpected))

for name in unexpected[:10]:
    print("Unexpected:", name)

# 5. Memory report
print("\n" + "=" * 60)
print("GPU MEMORY REPORT")
print("=" * 60)

print("VRAM before LoRA:", round(before_vram, 3), "GiB")
print("VRAM after LoRA:", round(after_vram, 3), "GiB")
print("LoRA initialization overhead:",
      round(after_vram - before_vram, 3), "GiB")
print("Remaining VRAM:",
      round(torch.cuda.mem_get_info()[0] / 1024**3, 3),
      "GiB")

# 6. Basic validation
assert trainable_params > 0, "No trainable parameters found."
assert len(unexpected) == 0, "Unexpected trainable parameters."
assert len(lora_modules) == 328, "Unexpected LoRA module count."

print("\nLORA INITIALIZATION TEST PASSED")
