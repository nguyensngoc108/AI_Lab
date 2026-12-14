from pathlib import Path

from unsloth import FastModel
import torch
import time
import math

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = str(ROOT / "models" / "gemma-4-12b-it")
MAX_SEQ_LENGTH = 1024

print("=" * 60)
print("GEMMA 4 - FORWARD AND BACKWARD TEST")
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

# 2. Attach LoRA adapters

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

# 3. Enable training mode

FastModel.for_training(model)
model.train()
model.config.use_cache = False
model.zero_grad(set_to_none=True)

# 4. Create a small training example

messages = [
    {
        "role": "user",
        "content": "Write a Python function that adds two integers.",
    },
    {
        "role": "assistant",
        "content": (
            "def add(a: int, b: int) -> int:\n"
            "    return a + b"
        ),
    },
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False,
)

inputs = tokenizer(
    text,
    return_tensors="pt",
    add_special_tokens=False,
    truncation=True,
    max_length=MAX_SEQ_LENGTH,
).to("cuda")

labels = inputs["input_ids"].clone()

print("\nTraining example:")
print(text)

print("\nInput tokens:", inputs["input_ids"].shape[-1])
print("BF16 supported:", torch.cuda.is_bf16_supported())

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

# 5. Forward propagation

print("\nStarting forward propagation...")

start = time.perf_counter()

with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    outputs = model(
        **inputs,
        labels=labels,
        use_cache=False,
    )
    loss = outputs.loss

torch.cuda.synchronize()

forward_time = time.perf_counter() - start

loss_value = loss.detach().float().item()

assert math.isfinite(loss_value), "Non-finite loss."

print("Forward propagation completed.")
print("Training loss:", loss_value)
print("Forward time:", round(forward_time, 2), "seconds")

# 6. Backward propagation

print("\nStarting backward propagation...")

start = time.perf_counter()

loss.backward()

torch.cuda.synchronize()

backward_time = time.perf_counter() - start

print("Backward propagation completed.")
print("Backward time:", round(backward_time, 2), "seconds")

# 7. Inspect gradients

trainable_count = 0
gradient_count = 0
nonzero_count = 0
invalid_count = 0
frozen_gradient_count = 0
grad_norm_sq = torch.zeros((), device="cuda")

for name, param in model.named_parameters():

    if param.requires_grad:

        trainable_count += 1

        if param.grad is not None:

            gradient_count += 1

            grad = param.grad.detach().float()

            if not torch.isfinite(grad).all().item():
                invalid_count += 1

            if torch.count_nonzero(grad).item() > 0:
                nonzero_count += 1

            grad_norm_sq += grad.square().sum()

    elif param.grad is not None:
        frozen_gradient_count += 1

print("\n" + "=" * 60)
print("GRADIENT REPORT")
print("=" * 60)

print("Trainable tensors:", trainable_count)
print("Tensors with gradients:", gradient_count)
print("Tensors with nonzero gradients:", nonzero_count)
print("Invalid gradient tensors:", invalid_count)
print("Frozen tensors with gradients:", frozen_gradient_count)
print("Global gradient norm:", grad_norm_sq.sqrt().item())

# 8. GPU memory report

print("\n" + "=" * 60)
print("TRAINING MEMORY REPORT")
print("=" * 60)

print("Current VRAM allocated:",
      round(torch.cuda.memory_allocated() / 1024**3, 3),
      "GiB")

print("Peak VRAM allocated:",
      round(torch.cuda.max_memory_allocated() / 1024**3, 3),
      "GiB")

print("Peak VRAM reserved:",
      round(torch.cuda.max_memory_reserved() / 1024**3, 3),
      "GiB")

print("Remaining VRAM:",
      round(torch.cuda.mem_get_info()[0] / 1024**3, 3),
      "GiB")

# 9. Validate results

assert gradient_count > 0, "No gradients calculated."
assert nonzero_count > 0, "All gradients are zero."
assert invalid_count == 0, "Invalid gradients detected."
assert frozen_gradient_count == 0, "Frozen weights have gradients."

print("\nFORWARD AND BACKWARD TEST PASSED")

# 10. First optimizer update

print("\n" + "=" * 60)
print("OPTIMIZER UPDATE TEST")
print("=" * 60)

trainable_parameters = [
    param for param in model.parameters()
    if param.requires_grad
]

optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=2e-4,
    weight_decay=0.0,
)

# Save one LoRA B tensor before the update

name, tracked_param = next(
    (name, param)
    for name, param in model.named_parameters()
    if "lora_B" in name
    and param.requires_grad
    and param.grad is not None
    and torch.count_nonzero(param.grad).item() > 0
)

before = tracked_param.detach().clone()

print("Optimizer: AdamW")
print("Learning rate:", 2e-4)
print("Tracked parameter:", name)

# Clip gradients to improve numerical stability

grad_norm = torch.nn.utils.clip_grad_norm_(
    trainable_parameters,
    max_norm=1.0,
    error_if_nonfinite=True,
)

print("Gradient norm before clipping:", grad_norm.item())

# Perform the first parameter update

torch.cuda.synchronize()

start = time.perf_counter()

optimizer.step()

torch.cuda.synchronize()

optimizer_time = time.perf_counter() - start

after = tracked_param.detach()

weight_change = (after - before).abs()

changed_elements = torch.count_nonzero(
    weight_change
).item()

max_change = weight_change.max().item()
mean_change = weight_change.mean().item()

assert torch.isfinite(after).all().item()
assert changed_elements > 0, "Weights did not update."

print("\nOptimizer update completed.")
print("Optimizer time:", round(optimizer_time, 2), "seconds")
print("Changed elements:", changed_elements)
print("Maximum weight change:", max_change)
print("Mean weight change:", mean_change)

# Clear gradients before evaluating updated weights

optimizer.zero_grad(set_to_none=True)

# Evaluate loss after one optimizer update

print("\nCalculating updated loss...")

with torch.no_grad():
    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
    ):
        updated_outputs = model(
            **inputs,
            labels=labels,
            use_cache=False,
        )

        updated_loss = (
            updated_outputs.loss.detach().float().item()
        )

assert math.isfinite(updated_loss)

print("\n" + "=" * 60)
print("OPTIMIZATION RESULTS")
print("=" * 60)

print("Loss before update:", loss_value)
print("Loss after update:", updated_loss)
print("Loss reduction:", loss_value - updated_loss)

print("\nPeak VRAM allocated:",
      round(torch.cuda.max_memory_allocated() / 1024**3, 3),
      "GiB")

print("Peak VRAM reserved:",
      round(torch.cuda.max_memory_reserved() / 1024**3, 3),
      "GiB")

print("Remaining VRAM:",
      round(torch.cuda.mem_get_info()[0] / 1024**3, 3),
      "GiB")

print("\nOPTIMIZER UPDATE TEST PASSED")


# 11. Save the trained LoRA adapter

ADAPTER_PATH = ROOT / "training" / "adapters" / "gemma-4-12b-coding-smoke-v1"

print("\n" + "=" * 60)
print("ADAPTER SAVING TEST")
print("=" * 60)

ADAPTER_PATH.mkdir(parents=True, exist_ok=False)

# Save adapter weights and configuration
model.save_pretrained(
    str(ADAPTER_PATH),
    safe_serialization=True,
)

# Save the associated tokenizer
tokenizer.save_pretrained(str(ADAPTER_PATH))

print("\nAdapter saved to:")
print(ADAPTER_PATH)

# Inspect saved files

total_bytes = 0

print("\nSAVED FILES:")

for file in sorted(ADAPTER_PATH.rglob("*")):

    if file.is_file():

        size = file.stat().st_size
        total_bytes += size

        print(
            f"{str(file.relative_to(ADAPTER_PATH)):40s}"
            f"{size / 1024**2:10.3f} MiB"
        )

print("\nTotal saved size:",
      round(total_bytes / 1024**2, 3),
      "MiB")

# Validate required adapter files

weights_file = ADAPTER_PATH / "adapter_model.safetensors"
config_file = ADAPTER_PATH / "adapter_config.json"

assert weights_file.is_file(), "Adapter weights missing."
assert config_file.is_file(), "Adapter configuration missing."
assert weights_file.stat().st_size > 0

print("\nAdapter weights: VERIFIED")
print("Adapter configuration: VERIFIED")
print("Original base checkpoint: Not overwritten")

print("\nADAPTER SAVING TEST PASSED")
