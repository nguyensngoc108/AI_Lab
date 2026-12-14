from pathlib import Path

from unsloth import FastModel
import torch
import time

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = str(ROOT / "models" / "gemma-4-12b-it")

print("=" * 60)
print("GEMMA 4 12B - INFERENCE TEST")
print("=" * 60)

model, tokenizer = FastModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=1024,
    dtype=None,
    load_in_4bit=True,
    text_only=True,
    device_map="sequential",
)

FastModel.for_inference(model)
model.eval()

messages = [
    {
        "role": "user",
        "content": (
            "Write a Python function that checks whether "
            "an integer is a prime number. "
            "Include type hints and handle edge cases. "
            "Return only the Python code."
        ),
    }
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(
    prompt,
    return_tensors="pt",
    add_special_tokens=False,
).to("cuda")

print("\nInput tokens:", inputs["input_ids"].shape[-1])
print("\nGenerating response...\n")

for run in range(1, 3):

    print(f"\n{'=' * 60}")
    print(f"INFERENCE RUN {run}")
    print("=" * 60)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            use_cache=True,
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    generated = outputs[0][inputs["input_ids"].shape[-1]:]

    response = tokenizer.decode(
        generated,
        skip_special_tokens=True,
    )

    print("\nMODEL RESPONSE:\n")
    print(response)

    print("\nINFERENCE METRICS")
    print("Generated tokens:", len(generated))
    print("Generation time:", round(elapsed, 2), "seconds")
    print("Tokens per second:",
          round(len(generated) / elapsed, 2))
    print("Peak VRAM allocated:",
          round(torch.cuda.max_memory_allocated() / 1024**3, 2),
          "GiB")
    print("Remaining VRAM:",
          round(torch.cuda.mem_get_info()[0] / 1024**3, 2),
          "GiB")

print("\nINFERENCE BENCHMARK COMPLETED")
