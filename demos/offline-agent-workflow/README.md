# Offline agent workflow demo

This small demo tests a single allowed task end to end without a live model or messaging service. A synthetic Telegram request goes through a simulated Hermes router and Codex worker. A separate verifier checks the result before a real SQLite receipt is saved.

## Run it

Use Node.js 24. From this folder:

```sh
node run.mjs < request.json
node --test workflow.test.mjs
```

In PowerShell, use `Get-Content -Raw ./request.json | node ./run.mjs` for the first command.

The first run verifies four nonblank lines. A second run returns the same receipt without doing the task again. The tests use isolated temporary fixtures inside the ignored `state/` folder.

## What this does and does not prove

The demo checks persistence across restart, duplicate delivery including two competing processes, rejection of unsupported requests, and independent validation of the worker result. The state directory is operator-controlled. This is not a sandbox for untrusted operating-system users and does not verify exactly-once effects in an external service.

All inputs are synthetic. The public version does not connect to Telegram, Hermes, Codex or any cloud API. No model, GPU, API key or paid service is needed.
