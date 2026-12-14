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

## Recover after a crash

Run `node --test recovery.test.mjs` in this folder. Each case starts new Node processes in a fresh fixture under `state/`. The two SQLite databases commit separately. The jobs database records the update key and a SHA-256 digest of the command and fixture text. The destination records the verified count under a unique key.

The test child exits immediately before or after the destination insert. A restart writes a missing effect or recovers the receipt from a matching row. A different request under the same key or a conflicting destination row stops recovery. The tests inspect both databases across restarts. The demo CLI has no crash controls.

This works because the synthetic destination enforces uniqueness and supports lookup by key. After a lost acknowledgement, an unavailable lookup or a stale miss leaves the job pending. Only an authoritative miss permits another write. A real API would need to guarantee when a missing result proves absence and how long it retains keys across retries. A local receipt alone cannot settle an ambiguous remote write.

## Check a recovery job

With Node.js 24.24.0, run `node --test recovery.test.mjs` and copy one of the three `node status.mjs` commands it prints. They refer to pending, completed and conflicting runs, in that order. For example, replace the run name below with one printed by your test.

```sh
node status.mjs recovery-abc123 41001
```

The two arguments are a recovery run name and a numeric update ID. The command prints one JSON object, such as `{"status":"pending_verification"}`.

| Status | Meaning |
| --- | --- |
| `no_job` | The run or job is absent. |
| `pending_verification` | The job has no receipt or recorded conflict. The destination may already have accepted the write. |
| `completed` | A saved receipt matches the job key and request digest. |
| `conflict` | The worker recorded a destination mismatch for this unfinished job. Reusing the key for different input does not change the original job. |

The command reads an in-memory snapshot of the run’s `jobs.sqlite`. It never starts a worker, reads the destination or prints the receipt. Use it on idle, operator-controlled recovery fixtures up to 1 MiB. The regular `run.mjs` demo has a separate receipt store. Invalid arguments produce `invalid_request`. Unsafe, busy or unreadable state produces `unavailable`. Both errors exit with code 1.

## What this does and does not prove

The demo checks persistence across restart, duplicate delivery including two competing processes, rejection of unsupported requests, and independent validation of the worker result. The state directory is operator-controlled. This is not a sandbox for untrusted operating-system users and does not verify exactly-once effects in an external service.

All inputs are synthetic. The public version does not connect to Telegram, Hermes, Codex or any cloud API. No model, GPU, API key or paid service is needed.
