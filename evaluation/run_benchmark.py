
from unsloth import FastModel
import torch

import argparse
import hashlib
import json
import time

from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_DIR = ROOT / "evaluation" / "benchmarks"

CONFIG_PATH = BENCHMARK_DIR / "benchmark_config.json"

DEFAULT_DATASET = (
    BENCHMARK_DIR / "benchmark_pilot_v1.jsonl"
)

OUTPUT_DIR = ROOT / "evaluation" / "baseline"


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_tasks(path):
    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_prompt(task):

    prompt = task["prompt"]

    sections = [prompt["instruction"]]

    if prompt.get("context"):
        sections.append(
            "Context:\n" + prompt["context"]
        )

    constraints = prompt.get("constraints", [])

    if constraints:
        sections.append(
            "Requirements:\n"
            + "\n".join(
                f"- {item}" for item in constraints
            )
        )

    formats = {
        "code_only": "Return only the requested code.",
        "explanation": "Provide a clear explanation.",
        "code_and_explanation": (
            "Provide the code and explain your solution."
        ),
        "structured_response": (
            "Provide a clearly structured response."
        ),
    }

    sections.append(
        formats[prompt["response_format"]]
    )

    return "\n\n".join(sections)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    config = load_json(CONFIG_PATH)
    tasks = load_tasks(args.dataset)

    if args.limit is not None:

        if args.limit < 1:
            parser.error("--limit must be positive.")

        tasks = tasks[:args.limit]

    if not tasks:
        raise ValueError("No benchmark tasks found.")

    generation = config["generation"]

    max_seq_length = generation["max_seq_length"]
    max_new_tokens = generation["max_new_tokens"]

    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])

    print("=" * 60)
    print("CLAIRE LAB - BASELINE MODEL EVALUATION")
    print("=" * 60)

    print("Tasks:", len(tasks))
    print("Maximum sequence length:", max_seq_length)
    print("Maximum generated tokens:", max_new_tokens)

    print("\nLoading original Gemma model...")

    model, tokenizer = FastModel.from_pretrained(
        model_name=config["model"]["base_model_path"],
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
        text_only=True,
        device_map="sequential",
    )

    FastModel.for_inference(model)
    model.eval()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_path = (
        OUTPUT_DIR / f"baseline_{run_id}.jsonl"
    )

    metadata_path = (
        OUTPUT_DIR / f"baseline_{run_id}_metadata.json"
    )

    metadata = {
        "run_id": run_id,
        "model": config["model"],
        "generation": generation,
        "seed": config["seed"],
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": file_hash(args.dataset),
        "config_sha256": file_hash(CONFIG_PATH),
        "task_count": len(tasks),
        "adapter": None,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    successful = 0
    failed = 0

    benchmark_start = time.perf_counter()

    with output_path.open("x", encoding="utf-8") as file:

        for index, task in enumerate(tasks, start=1):

            print("\n" + "=" * 60)
            print(f"TASK {index}/{len(tasks)}")
            print("ID:", task["id"])
            print("Language:", task["language"])
            print("Category:", task["category"])
            print("=" * 60)

            result = {
                "task_id": task["id"],
                "language": task["language"],
                "category": task["category"],
                "difficulty": task["difficulty"],
                "run_id": run_id,
            }

            try:

                prompt = build_prompt(task)

                messages = [
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ]

                formatted = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

                inputs = tokenizer(
                    formatted,
                    return_tensors="pt",
                    add_special_tokens=False,
                ).to("cuda")

                input_tokens = inputs["input_ids"].shape[-1]

                if input_tokens + max_new_tokens > max_seq_length:
                    raise ValueError(
                        "Prompt and generation budget "
                        "exceed configured context length."
                    )

                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                start = time.perf_counter()

                with torch.inference_mode():

                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=generation["do_sample"],
                        use_cache=True,
                    )

                torch.cuda.synchronize()

                elapsed = time.perf_counter() - start

                generated = outputs[0][input_tokens:]
                output_tokens = len(generated)

                response = tokenizer.decode(
                    generated,
                    skip_special_tokens=True,
                )

                result.update({
                    "status": "success",
                    "prompt": prompt,
                    "response": response,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "generation_seconds": round(elapsed, 4),
                    "tokens_per_second": round(
                        output_tokens / elapsed, 4
                    ),
                    "peak_vram_gib": round(
                        torch.cuda.max_memory_allocated()
                        / 1024**3, 4
                    ),
                    "token_limit_reached": (
                        output_tokens >= max_new_tokens
                    ),
                })

                successful += 1

                print("\nMODEL RESPONSE:\n")
                print(response)

                print("\nPERFORMANCE:")
                print("Input tokens:", input_tokens)
                print("Output tokens:", output_tokens)
                print("Generation time:", round(elapsed, 2))
                print(
                    "Tokens/s:",
                    result["tokens_per_second"]
                )
                print(
                    "Peak VRAM:",
                    result["peak_vram_gib"],
                    "GiB"
                )
                print(
                    "Token limit reached:",
                    result["token_limit_reached"]
                )

                del inputs, outputs, generated

            except Exception as error:

                failed += 1

                result.update({
                    "status": "failed",
                    "error": repr(error),
                })

                print("TASK FAILED:", error)

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                ) + "\n"
            )

            file.flush()

            if result["status"] == "failed":
                break

    duration = time.perf_counter() - benchmark_start

    print("\n" + "=" * 60)
    print("BENCHMARK GENERATION SUMMARY")
    print("=" * 60)

    print("Successful tasks:", successful)
    print("Failed tasks:", failed)
    print("Total time:", round(duration, 2), "seconds")
    print("Results:", output_path)
    print("Metadata:", metadata_path)

    if failed:
        return 1

    print("\nBENCHMARK GENERATION COMPLETED")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
