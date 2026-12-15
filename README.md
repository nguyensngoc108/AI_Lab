# Claire

Claire is a local-first coding assistant prototype. A worker proposes a bounded patch; Claire checks it independently in Docker and saves a receipt. Cloud fallback requires approval.

## See the routing demo

Start with the [local-first routing demo](demos/local-first-routing/README.md) to see readiness checks, approval-gated fallback, isolated verification and receipt recovery on a synthetic invoice task. The public demo uses simulated workers. [Progress and evidence](demos/local-first-routing/REVIEW.md) explains what was tested separately on live workers.

## Quick start without Docker

With Node.js 24:

```sh
cd demos/offline-agent-workflow
node run.mjs < request.json
node --test workflow.test.mjs
```

On PowerShell, use `Get-Content -Raw ./request.json | node ./run.mjs` for the sample request. The first run should report `completed` with a count of `4`. Run the same command again to verify that the status changes to `duplicate`.

## Repository guide

- [Offline workflow demo](demos/offline-agent-workflow/README.md): the supported public example, runnable without credentials or a GPU.
- [Opt-in terminal memory](docs/local-memory-pilot.md): predefined style preferences for the private Windows Qwen client. Off by default; automatic extraction is not implemented.
- [Repository map](docs/repository-map.md): what the research code does and which parts require local inputs.

Telegram, Hermes, and Codex are simulated in the public demo. There is no production service or deployment. Private datasets, model weights, raw evaluation outputs, and machine-specific state are not distributed here.

[MIT license](LICENSE)
