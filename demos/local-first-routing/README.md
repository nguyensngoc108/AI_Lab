# Claire: the same verified patch, two routes

Claire is a local-first assistant prototype. It tries a local worker when ready, asks before falling back to a cloud worker, and verifies the patch independently. It keeps enough job state to reopen a receipt or recover after a crash without repeating the worker request.

## Run the offline demonstration

On Windows x64 with Node.js 24, Git for Windows, Docker Desktop (Linux containers), and this cached image ID:

sha256:32e57b5784e8875d2cc0112dcaf13f9100f2d0d9446187808738e99aee29a5a2 (node:24-slim in the reference run).

The demo checks the image ID and never pulls an image itself. If the expected image is not cached, the demo stops rather than silently testing against a different runtime. The same environment is needed to reproduce the reference Docker run.

1. Extract the archive.
2. Open a terminal in the extracted directory.
3. Run: node demo.mjs
4. For the integration suite: node --test route.test.mjs

The demo uses canned workers. The simulated approval has no authority outside the demo. No model, account credential, service port, private checkout, or paid API is used. The patch is applied to a disposable Git fixture and graded in Docker with no network; the host compares expected values. Temporary fixtures may remain for inspection.

## Evidence from the separate live trial

live-evidence.json contains selected fields from the two live receipts, not raw job databases. Same synthetic invoice bug, exact same patch hash, and four checks passed on each path. Live Qwen path: one local call, zero cloud calls. Live fallback: zero local calls, one Codex call after explicit approval. Fresh-process replay left both receipts unchanged. The attached offline demo reproduces the workflow, not these historic live calls.

## What this proves and doesn't

This is a proof of one bounded path and its recovery behavior, not production deployment, arbitrary code repair or evidence of cloud savings across a representative workload. The next experiment compares local-first and always-cloud on held-out tasks, measuring verified completions, cloud requests and end-to-end time.