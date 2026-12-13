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
