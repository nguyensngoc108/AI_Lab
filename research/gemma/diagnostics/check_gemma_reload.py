
from unsloth import FastModel
import torch
from peft import PeftModel
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = str(ROOT / "models" / "gemma-4-12b-it")

ADAPTER_PATH = ROOT / "training" / "adapters" / "gemma-4-12b-coding-smoke-v1"

MAX_SEQ_LENGTH = 1024

EXPECTED_BASE_LOSS = 6.031881332397461
EXPECTED_ADAPTER_LOSS = 5.083660125732422

print("=" * 60)
print("GEMMA 4 - ADAPTER RELOAD TEST")
print("=" * 60)

# 1. Verify saved files

assert (ADAPTER_PATH / "adapter_config.json").is_file()
assert (ADAPTER_PATH / "adapter_model.safetensors").is_file()

# 2. Reload the original base model

model, tokenizer = FastModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
    text_only=True,
    device_map="sequential",
)

model.eval()
model.config.use_cache = False

# 3. Reconstruct the original training example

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

# 4. Define evaluation function

def calculate_loss(current_model):

    current_model.eval()

    with torch.no_grad():
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            outputs = current_model(
                **inputs,
                labels=labels,
                use_cache=False,
            )

    return outputs.loss.detach().float().item()


# 5. Measure the untouched base model

print("\nEvaluating original base model...")

base_loss = calculate_loss(model)

print("Base model loss:", base_loss)

# 6. Load the saved adapter

print("\nLoading trained LoRA adapter...")

model = PeftModel.from_pretrained(
    model,
    str(ADAPTER_PATH),
    is_trainable=False,
)

model.eval()

print("Adapter loaded successfully.")
print("Active adapter:", model.active_adapter)

# 7. Evaluate the restored model

print("\nEvaluating restored adapter...")

adapter_loss = calculate_loss(model)

# 8. Compare against previous measurements

print("\n" + "=" * 60)
print("CHECKPOINT VERIFICATION")
print("=" * 60)

print("Expected base loss:", EXPECTED_BASE_LOSS)
print("Actual base loss:", base_loss)

print("\nExpected adapter loss:", EXPECTED_ADAPTER_LOSS)
print("Actual adapter loss:", adapter_loss)

print("\nBase loss difference:",
      abs(base_loss - EXPECTED_BASE_LOSS))

print("Adapter loss difference:",
      abs(adapter_loss - EXPECTED_ADAPTER_LOSS))

print("Restored loss reduction:",
      base_loss - adapter_loss)

print("\nVRAM allocated:",
      round(torch.cuda.memory_allocated() / 1024**3, 3),
      "GiB")

# 9. Validate checkpoint restoration

assert math.isfinite(base_loss)
assert math.isfinite(adapter_loss)

assert adapter_loss < base_loss, (
    "Saved adapter did not preserve the loss improvement."
)

assert abs(adapter_loss - EXPECTED_ADAPTER_LOSS) < 0.1, (
    "Reloaded loss differs unexpectedly from saved result."
)

print("\nADAPTER RELOAD TEST PASSED")
