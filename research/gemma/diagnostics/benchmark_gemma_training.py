from pathlib import Path

from unsloth import FastModel
import torch
import time
import math
import gc

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = str(ROOT / "models" / "gemma-4-12b-it")

MAX_SEQ_LENGTH = 1024
SEQUENCE_LENGTHS = [128, 256, 512, 1024]
STEPS_PER_LENGTH = 2

print("=" * 60)
print("GEMMA 4 12B - TRAINING CAPACITY BENCHMARK")
print("=" * 60)

# 1. Load base model

model, tokenizer = FastModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
    text_only=True,
    device_map="sequential",
)

# 2. Initialize LoRA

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

FastModel.for_training(model)
model.train()
model.config.use_cache = False

# 3. Initialize optimizer

trainable_parameters = [
    param for param in model.parameters()
    if param.requires_grad
]

optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=2e-4,
    weight_decay=0.0,
)

# 4. Prepare synthetic benchmark tokens

sample_text = """
def process_records(records):
    results = []

    for record in records:
        if record is None:
            continue

        results.append(record)

    return results

"""

sample_tokens = tokenizer(
    sample_text,
    add_special_tokens=False,
)["input_ids"]

results = []


# 5. Benchmark increasing sequence lengths

for seq_length in SEQUENCE_LENGTHS:

    print("\n" + "=" * 60)
    print("SEQUENCE LENGTH:", seq_length)
    print("=" * 60)

    gc.collect()
    torch.cuda.empty_cache()

    repeats = (
        seq_length + len(sample_tokens) - 1
    ) // len(sample_tokens)

    token_ids = (
        sample_tokens * repeats
    )[:seq_length]

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device="cuda",
    )

    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()

    for step in range(1, STEPS_PER_LENGTH + 1):

        optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        print(f"\nStep {step}/{STEPS_PER_LENGTH}")

        try:

            # Forward propagation

            start = time.perf_counter()

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                )

                loss = outputs.loss

            torch.cuda.synchronize()

            forward_time = time.perf_counter() - start

            loss_value = loss.detach().float().item()

            assert math.isfinite(loss_value)

            # Backward propagation

            start = time.perf_counter()

            loss.backward()

            torch.cuda.synchronize()

            backward_time = time.perf_counter() - start

            # Optimizer update

            start = time.perf_counter()

            torch.nn.utils.clip_grad_norm_(
                trainable_parameters,
                max_norm=1.0,
                error_if_nonfinite=True,
            )

            optimizer.step()

            torch.cuda.synchronize()

            optimizer_time = time.perf_counter() - start

            total_time = (
                forward_time
                + backward_time
                + optimizer_time
            )

            peak_vram = (
                torch.cuda.max_memory_allocated()
                / 1024**3
            )

            peak_reserved = (
                torch.cuda.max_memory_reserved()
                / 1024**3
            )

            throughput = seq_length / total_time

            free_vram = (
                torch.cuda.mem_get_info()[0]
                / 1024**3
            )

            result = {
                "sequence": seq_length,
                "step": step,
                "loss": loss_value,
                "time": total_time,
                "tokens_per_second": throughput,
                "peak_vram": peak_vram,
                "peak_reserved": peak_reserved,
            }

            results.append(result)

            print("Loss:", round(loss_value, 4))
            print("Forward:", round(forward_time, 3), "s")
            print("Backward:", round(backward_time, 3), "s")
            print("Optimizer:", round(optimizer_time, 3), "s")
            print("Total step time:", round(total_time, 3), "s")
            print("Training tokens/s:", round(throughput, 2))
            print("Peak allocated:", round(peak_vram, 3), "GiB")
            print("Peak reserved:", round(peak_reserved, 3), "GiB")
            print("Remaining VRAM:", round(free_vram, 3), "GiB")

            del outputs, loss

        except torch.cuda.OutOfMemoryError:

            print("\nGPU OUT OF MEMORY")
            print("Failed sequence length:", seq_length)

            # Stop rather than retry a failed allocation.
            raise SystemExit(1)

    optimizer.zero_grad(set_to_none=True)

    del input_ids, attention_mask, labels

    gc.collect()
    torch.cuda.empty_cache()


# 6. Final benchmark summary

print("\n" + "=" * 85)
print("FINAL TRAINING CAPACITY REPORT")
print("=" * 85)

print(
    f"{'Tokens':>8}"
    f"{'Step':>8}"
    f"{'Loss':>10}"
    f"{'Time(s)':>12}"
    f"{'Tokens/s':>12}"
    f"{'Peak GiB':>12}"
    f"{'Reserved':>12}"
)

for result in results:

    print(
        f"{result['sequence']:8d}"
        f"{result['step']:8d}"
        f"{result['loss']:10.4f}"
        f"{result['time']:12.3f}"
        f"{result['tokens_per_second']:12.2f}"
        f"{result['peak_vram']:12.3f}"
        f"{result['peak_reserved']:12.3f}"
    )

print("\nTRAINING CAPACITY BENCHMARK COMPLETED")
print("No adapter checkpoint was saved.")
