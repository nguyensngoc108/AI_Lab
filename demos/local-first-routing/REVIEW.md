# Claire: progress and evidence

## Objective

Run small engineering tasks locally when their results can be checked, and ask before falling back to a cloud worker. A deterministic harness owns policy, independent verification, and durable receipts. Model agreement alone is not verification.

## Architecture

- Hermes coordinates requests. Qwen is the first local worker. Codex is the approval-gated fallback. Gemma remains an experiment for planning, not a required stage.
- The worker proposes a narrowly scoped edit. The harness binds it to a task and base version, runs the candidate in isolated Docker, and compares the observed result with checks the worker cannot change.
- SQLite records routing, approval and the receipt. A definite pre-dispatch block can offer a fallback. If a worker might already have started, the job stays pending instead of sending the same request twice.
- Terminal is the verified entry point. Telegram is a separate, private, manually operated integration; it does not dispatch general coding tasks.

## What was demonstrated

| Milestone | Outcome |
| --- | --- |
| Durable terminal recovery | 30 offline checks passed at that checkpoint, including a host exit before receipt commit. |
| Live bounded patch | Hermes to Codex produced a verified patch on a fake invoice task. Replay did not call the worker. |
| Six synthetic decisions | Local Qwen was correct on 5 of 5 sent; local RAM guard blocked case six before dispatch. Codex was correct on 6 of 6. This was a decision pilot, not a coding leaderboard. |
| Python batching function | Both workers independently wrote a function that passed 12 of 12 shared checks. In one offline 500,000-record microbenchmark, CPU medians were about 48 ms (Qwen) and 46 ms (Astra); peak Python allocations excluding the input were about 39 and 37 MiB. |
| Two-path live router | Ready Qwen: 1 local, 0 cloud calls. Qwen stopped: 0 local, 1 approved Codex call. Both produced the identical patch, passed four independent checks, and replayed the receipt without another call. |

The bundle's runnable demo uses stub workers and simulated approval. The live evidence is a separate selected receipt summary, not a promise that anyone can repeat the live session without their own setup. The public project still does not apply arbitrary patches to real repositories.

## Reproduce and review

Read README.md, then run node demo.mjs and node --test route.test.mjs with the documented cached Docker image. live-evidence.json shows the matching patch and check outcomes. The timing samples are descriptive and are not needed to reproduce the routing result.

## Next work

Compare Claire local-first against an always-Codex baseline on new held-out tasks. Report verified completions, cloud calls, and whole-job time including model startup. Separately trial Gemma's planning role on tasks where decomposition matters. Do not assume a quality or cost advantage from a single successful demonstration.