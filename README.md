# Claire Lab

A personal AI assistant built to verify its work. Claire Lab is the research project behind Claire. Start with the offline demo: it independently checks a result and saves a receipt so a repeated request does not run the task again.

## Quick start

With Node.js 24:

```sh
cd demos/offline-agent-workflow
node run.mjs < request.json
node --test workflow.test.mjs
```

On PowerShell, use `Get-Content -Raw ./request.json | node ./run.mjs` for the sample request. The first run verifies four nonblank lines; replay returns the saved receipt.

## Repository guide

- [Offline workflow demo](demos/offline-agent-workflow/README.md): the supported public example, runnable without credentials or a GPU.
- [Repository map](docs/repository-map.md): what the research code does and which parts require local inputs.

Telegram, Hermes, and Codex are simulated in the public demo. There is no production service or deployment. Private datasets, model weights, raw evaluation outputs, and machine-specific state are not distributed here.

The project was previously called AI Lab. Existing dataset versions, schema IDs, and runtime identifiers keep their original names for compatibility.

[MIT license](LICENSE)
