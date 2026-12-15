# Claire playbook comparison fixture

Run `node --test demos/playbook-eval/compare.test.mjs` from the repository root.
This compares prebuilt synthetic receipts from a fake worker and a fixed grader;
it does not call a model, use user memory, execute candidate code, or modify routing.
The manifest binds the pinned configuration, the two playbooks and the fixed task set.
Use trusted grader output only; receipt hashes are provenance identifiers, not signatures.

Before a first real experiment, pin the model, runtime, budgets and grader;
keep hidden tasks and rubrics inaccessible to the worker; refresh sessions and
counterbalance paired runs. Compare held-out verified solves, correct abstentions,
false accepts, availability and total time/cost. A human must approve any promotion
after no critical regressions or increased false accepts, agreed cost ceilings, and
a fresh confirmation set. The runner never promotes a playbook.