# Repository map

| Path | Purpose | How to treat it |
| --- | --- | --- |
| `demos/local-first-routing/` | Local-first routing, approval, Docker verification, and recovery. | Start here for Claire's coding workflow. Public demo uses synthetic jobs and simulated workers. |
| `demos/personal-memory/` | Typed, opt-in preference storage and offline restart checks. | See [the local memory checkpoint](local-memory-pilot.md). No automatic extraction. |
| `demos/playbook-eval/` | Offline comparison of fake worker receipts. | Research fixture. Does not rank live models or promote changes. |
| `demos/offline-agent-workflow/` | Synthetic request, task execution, independent verification, and duplicate handling. | Fast introduction without Docker. The CLI and tests run on Node.js 24. |
| `.github/workflows/` | Run the offline demo tests on GitHub Actions. | CPU-only; no deployment or GPU work. |
| `chatbot/` | Windows-only experimental local-chat launch, stop, and client scripts, with Windows process helpers. | Not required for the demo. Needs a local model and engine setup. |
| `datasets/` | Source intake, normalization, screening, and validation tooling. | Code only. Private candidate records and held-out data are not provided. |
| `evaluation/` | Benchmark runners, scoring, validation, and an experiment preflight contract. | Research code. Some entry points require local corpora, model dependencies, or Docker. |
| `training/` | QLoRA smoke-run code, batching helpers, and verification utilities. | Research code. Not part of default tests; do not run on an ordinary checkout. |
| `research/gemma/diagnostics/` | One-off Gemma model, adapter, and performance checks from the local lab. | Historical diagnostics, not unit tests. Some require paths, a GPU, or a local adapter. |

The public demos intentionally use simulated workers. Its SQLite receipt covers only the fixed synthetic task and is not proof of exactly-once writes to another service. Test fixtures are deliberately synthetic; model output, local state, and credentials should stay out of version control.

## Research paths and compatibility

The architect launcher and monitor resolve paths from their scripts. The launcher checks free space on the output drive and requires the Python environment under `environments/gemma-finetune`, the frozen suite under `evaluation/architect_suite` and a local model configuration. If you move the checkout, keep the configured model path and the paths recorded in existing receipts accessible.

Gemma diagnostics and training look for the model at `models/gemma-4-12b-it` and the smoke adapter at `training/adapters/gemma-4-12b-coding-smoke-v1`. Supply these locally before running diagnostics that use them.

- Preserve schema IDs and version strings when validating existing results. Keep dataset and report filenames stable so readers can find them.
- Preserve evaluator container prefixes and completion markers used by cleanup checks and scoring.
- Keep the native chat helper type, mutex and stop event consistent across clients so they can coordinate startup and shutdown.

Run `node --test tests/checkout-paths.test.mjs` from the repository root with Node.js 24 and Windows PowerShell or PowerShell 7 on other platforms. This checks source paths and exercises the monitor with a temporary receipt. It never launches a benchmark or imports model libraries.
