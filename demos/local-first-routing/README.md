# Claire: the same verified patch, two routes

Claire is a local-first assistant prototype. It tries a local worker when ready, asks before falling back to a cloud worker, and verifies the patch independently. It keeps enough state to recover after a crash without repeating the worker request.

## Reproduce the demo

Use Node.js 24, Git, and Docker with Linux amd64 containers. CI uses Ubuntu; the demo has also run on Windows with Docker Desktop.

```sh
docker pull --platform linux/amd64 node@sha256:32e57b5784e8875d2cc0112dcaf13f9100f2d0d9446187808738e99aee29a5a2
node demo.mjs
node --test route.test.mjs
```

The image preparation step is explicit. After that, the grader uses the pinned image with no network. The workers and approval are simulated. The demo needs no model, credentials, or private checkout; it applies a patch in a disposable fixture.

## CI checks

On pull requests and pushes to main, GitHub runs a lint and policy-test job and a separate Docker integration job. Neither job uses credentials or deploys anything.

```sh
npm ci --ignore-scripts --no-audit --no-fund
npm run lint
npm test
```

The three policy tests do not require Docker. CI reports coverage for the proposal validator without a percentage gate. The lint dependency is development-only; running the demo itself does not need npm.

## Evidence and limitations

See REVIEW.md for the architecture and project status, and live-evidence.json for selected evidence from the approved live runs. Both live paths produced the same synthetic patch, passed four independent checks, and replayed the receipt without a new request. This is a proof for one bounded fixture, not evidence of broad model quality, real repository automation, or general cloud savings.