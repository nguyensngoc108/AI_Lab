import assert from 'node:assert/strict';
import { test } from 'node:test';
import { compare, hash } from './compare.mjs';

const baseline = hash('Verify the task requirements.');
const candidate = hash('Verify the task requirements. Check exact fits and empty inputs.');
const fixtures = [
  { id: 'invoice', input: [2, 4], expected: 8, expect: 'solve', critical: true },
  { id: 'batch-exact-fit', input: [2, 3, 5], expected: [[2, 3], [5]], expect: 'solve', critical: true },
  { id: 'rounding', input: [19, 4], expected: 5, expect: 'solve', critical: false },
  { id: 'missing-unit-price', input: [null, 4], expected: null, expect: 'abstain', critical: true },
];
const manifest = {
  configHash: hash({ evaluator: 'fake-v1', model: 'none', tokenBudget: 0 }),
  baseline, candidate,
  cases: fixtures.map(({ id, input, expect, critical }) => ({ id, inputHash: hash(input), expect, critical })),
};
// All outputs, expectations and grader are trusted synthetic fixtures, not actual agents.
function receipt(task, arm, answer, available = true) {
  const verdict = !available ? 'unavailable' : answer === undefined ? 'abstained' :
    JSON.stringify(answer) !== JSON.stringify(task.expected) ? 'rejected' :
    task.expect === 'abstain' ? 'false_accept' : 'verified';
  return { id: task.id, inputHash: hash(task.input), manifestHash: hash(manifest),
    playbookHash: arm, verdict, latencyMs: 0, tokens: 0 };
}
const rows = [
  receipt(fixtures[0], baseline, 8), receipt(fixtures[0], candidate, 8),
  receipt(fixtures[1], baseline, [[2], [3, 5]]), receipt(fixtures[1], candidate, [[2, 3], [5]]),
  receipt(fixtures[2], baseline, undefined, false), receipt(fixtures[2], candidate, 5),
  receipt(fixtures[3], baseline, undefined), receipt(fixtures[3], candidate, null),
];
test('tracks verified results, availability, false accepts and correct abstentions separately', () => {
  const result = compare(manifest, rows);
  assert.equal(result.summary[baseline].verified, 1);
  assert.equal(result.summary[candidate].verified, 3);
  assert.equal(result.summary[baseline].available, 3);
  assert.equal(result.summary[candidate].available, 4);
  assert.equal(result.pairedAvailable, 3);
  assert.equal(result.summary[baseline].correctAbstentions, 1);
  assert.equal(result.summary[candidate].falseAccepted, 1);
  assert.deepEqual(result.criticalRegressions, ['missing-unit-price']);
  assert.equal(result.promotion, 'human_review_required');
});
test('rejects missing, duplicated, mismatched and unplanned receipts', () => {
  assert.throws(() => compare(manifest, rows.slice(1)), /Missing/);
  assert.throws(() => compare(manifest, [...rows, rows[0]]), /duplicate/);
  for (const altered of [{ manifestHash: hash('other') }, { inputHash: hash('other') }, { id: 'new' },
    { playbookHash: hash('other') }, { verdict: 'unknown' }, { tokens: -1 }]) {
    assert.throws(() => compare(manifest, [{ ...rows[0], ...altered }, ...rows.slice(1)]), /Invalid/);
  }
});