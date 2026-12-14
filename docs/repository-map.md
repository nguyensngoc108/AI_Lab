# Repository map

| Path | Purpose | How to treat it |
| --- | --- | --- |
| `demos/offline-agent-workflow/` | Synthetic request, task execution, independent verification, and duplicate handling. | Start here. The CLI and tests run on Node.js 24. |
| `.github/workflows/` | Run the offline demo tests on GitHub Actions. | CPU-only; no deployment or GPU work. |
| `chatbot/` | Windows-only experimental local-chat launch, stop, and client scripts, with Windows process helpers. | Not required for the demo. Needs a local model and engine setup. |
| `datasets/` | Source intake, normalization, screening, and validation tooling. | Code only. Private candidate records and held-out data are not provided. |
| `evaluation/` | Benchmark runners, scoring, validation, and an experiment preflight contract. | Research code. Some entry points require local corpora, model dependencies, or Docker. |
| `training/` | QLoRA smoke-run code, batching helpers, and verification utilities. | Research code. Not part of default tests; do not run on an ordinary checkout. |
| `research/gemma/diagnostics/` | One-off Gemma model, adapter, and performance checks from the local lab. | Historical diagnostics, not unit tests. Some require paths, a GPU, or a local adapter. |

The main demo intentionally has no live adapter. Its SQLite receipt covers only the fixed synthetic task and is not proof of exactly-once writes to another service. Test fixtures are deliberately synthetic; model output, local state, and credentials should stay out of version control.

## Checkout paths and compatibility

The architect launcher and monitor resolve paths from their scripts. The launcher checks free space on the output drive. It still expects the approved Python environment under `environments/gemma-finetune`, the frozen suite under `evaluation/architect_suite` and the existing private configuration. The configured base model path is independent of the checkout name. Receipts keep their recorded paths, so preserve access to their original locations after a move.

The historical Gemma diagnostics now use the same checkout layout as training. The model stays at `models/gemma-4-12b-it` and the smoke adapter at `training/adapters/gemma-4-12b-coding-smoke-v1`. A separate clone needs those local prerequisites before use. No files are moved or copied by this rename.

Claire Lab is the project and Claire is the assistant. Some older names remain part of existing interfaces.

- Schema IDs, version strings, dataset and report filenames let readers find and validate previous results.
- Evaluator container prefixes, test fixtures and completion markers match the current cleanup checks and scoring protocol.
- The native chat helper type, mutex and stop event keep older and newer clients coordinated.
- The historical CI branch filter, private handoff ignore rule and license attribution retain their original meaning.

Run `node --test tests/checkout-paths.test.mjs` from the repository root with Node.js 24 and Windows PowerShell or PowerShell 7 on other platforms. This checks source paths and exercises the monitor with a temporary receipt. It never launches a benchmark or imports model libraries.
