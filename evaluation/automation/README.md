# Experiment Automation Design

## Purpose

Provide a reproducible control plane for analysis, evaluation, inference, and training while keeping authorization separate from execution. This package does not launch GPU work.

## State flow

1. **Draft manifest** — immutable experiment ID, action, inputs, expected hashes, outputs, resources, retry limits, and approval record.
2. **Preflight** — schema validation, input existence/fingerprints, output collision checks, protected-path guards, free-space check, Python identity, and approval gate.
3. **Execute** — future action adapter starts one bounded operation and writes append-only events. GPU adapters remain unimplemented until separately approved.
4. **Checkpoint** — each completed task is keyed by experiment identity plus task ID. Resume skips only complete records with matching identities.
5. **Score** — deterministic execution scorers run first; subjective rubric reviews are stored separately with method and confidence.
6. **Consolidate** — raw outputs, scorer reports, failures, resource summaries, and caveats are linked in one report.
7. **Record outcomes** — update the local project checkpoint and work log only after artifact validation.

## Identity and resumability

An experiment identity is the canonical JSON of model/checkpoint, adapter, dataset SHA-256, generation/training configuration SHA-256, runner SHA-256, environment summary, and seed. A resume operation must match every identity field. Output files use exclusive creation; checkpoints use atomic temporary-file replacement.

## Failure taxonomy

- `preflight`: missing input, fingerprint mismatch, insufficient storage, incompatible environment, output collision, or missing approval.
- `generation`: model load, out-of-memory, context overflow, timeout, or response failure.
- `evaluation`: extraction failure, candidate failure, reference failure, unsupported task, or rubric-review failure.
- `infrastructure`: Docker unavailable, image unavailable, cleanup unconfirmed, process loss, or filesystem error.
- `integrity`: duplicate IDs, mismatched run IDs, partial output, changed protected input, or stale checkpoint.

Retries are allowed only for explicitly transient infrastructure failures, default maximum one retry. Candidate failures, integrity failures, OOM, and approval failures are not automatically retried.

## Approval gates

| Action | Current preflight behavior |
|---|---|
| deterministic analysis | Allowed with an approved work-package record |
| restricted Docker scoring | Allowed with an approved work-package record |
| dataset validation | Allowed with an approved work-package record |
| GPU inference | Rejected unless a separate approval record is present |
| training | Rejected unless a separate approval record is present |
| dependency/model download | Not implemented; requires separate approval |
| publishing/deletion/configuration changes | Not implemented; requires separate approval |

## Monitoring

Future execution adapters should sample wall time, CPU/RAM, GPU allocation, GPU utilization, disk free space, and process health into append-only JSONL. Monitoring is evidence, not a control signal for unconstrained retries.

## Current implementation

`preflight_experiment.py` performs read-only manifest and host checks. It never starts an experiment. `experiment_manifest.schema.json` defines the durable contract. `example_analysis_manifest.json` is a non-executable template: replace every placeholder path, fingerprint, and approval record before use. It grants no approval.
