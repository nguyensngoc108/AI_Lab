# Claire

Claire is a personal AI assistant built to verify its work. The offline demo counts nonblank lines in a sample file, checks the result independently and saves a receipt. Repeating the request returns the saved receipt without rerunning the task.

## Quick start

With Node.js 24:

```sh
cd demos/offline-agent-workflow
node run.mjs < request.json
node --test workflow.test.mjs
```

On PowerShell, use `Get-Content -Raw ./request.json | node ./run.mjs` for the sample request. The first run should report `completed` with a count of `4`. Run the same command again to verify that the status changes to `duplicate`.

## Repository guide

- [Offline workflow demo](demos/offline-agent-workflow/README.md): the supported public example, runnable without credentials or a GPU.
- [Repository map](docs/repository-map.md): what the research code does and which parts require local inputs.

Telegram, Hermes, and Codex are simulated in the public demo. There is no production service or deployment. Private datasets, model weights, raw evaluation outputs, and machine-specific state are not distributed here.

[MIT license](LICENSE)
