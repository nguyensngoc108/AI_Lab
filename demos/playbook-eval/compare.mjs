// Offline one-task/one-trial paired comparison; fixture-only, never dispatches a worker.
import { createHash } from 'node:crypto';

export const hash = (value) => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const hex = (value) => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
const metric = (value) => Number.isFinite(value) && value >= 0;

// Manifest binds the pinned model/config/budget/grader and the exact synthetic task set.
export function compare(manifest, rows) {
  const { configHash, baseline, candidate, cases } = manifest;
  if (![configHash, baseline, candidate].every(hex) || baseline === candidate ||
      !Array.isArray(cases) || !cases.length || new Set(cases.map(c => c.id)).size !== cases.length ||
      cases.some(c => typeof c.id !== 'string' || !c.id || !hex(c.inputHash) ||
        !['solve', 'abstain'].includes(c.expect) || typeof c.critical !== 'boolean')) {
    throw new Error('Invalid comparison manifest');
  }
  const manifestHash = hash(manifest);
  const plans = new Map(cases.map(c => [c.id, c]));
  const arms = new Map([[baseline, new Map()], [candidate, new Map()]]);
  for (const row of rows) {
    const planned = plans.get(row.id);
    const arm = arms.get(row.playbookHash);
    if (!planned || !arm || row.manifestHash !== manifestHash ||
        row.inputHash !== planned.inputHash || arm.has(row.id) ||
        !['verified', 'false_accept', 'abstained', 'rejected', 'unavailable'].includes(row.verdict) ||
        !metric(row.latencyMs) || !Number.isSafeInteger(row.tokens) || row.tokens < 0 ||
        (row.verdict === 'unavailable' && row.tokens !== 0) ||
        (row.verdict === 'verified' && planned.expect !== 'solve')) {
      throw new Error('Invalid or duplicate paired receipt');
    }
    arm.set(row.id, row);
  }
  if ([...arms.values()].some(arm => arm.size !== cases.length)) {
    throw new Error('Missing paired receipt');
  }
  const b = arms.get(baseline);
  const c = arms.get(candidate);
  const summary = Object.fromEntries([...arms].map(([armId, arm]) => {
    const received = [...arm.values()].filter(r => r.verdict !== 'unavailable');
    const timings = received.map(r => r.latencyMs).sort((a, z) => a - z);
    const percentile = p => timings.length ? timings[Math.ceil(p * timings.length) - 1] : null;
    return [armId, {
      totalTasks: cases.length,
      available: received.length,
      verified: received.filter(r => r.verdict === 'verified').length,
      falseAccepted: received.filter(r => r.verdict === 'false_accept').length,
      correctAbstentions: received.filter(r => r.verdict === 'abstained' &&
        plans.get(r.id).expect === 'abstain').length,
      p50LatencyMs: percentile(0.5),
      p95LatencyMs: percentile(0.95),
      tokens: received.reduce((sum, r) => sum + r.tokens, 0),
    }];
  }));
  const expectedPass = (plan, row) => row.verdict === (plan.expect === 'solve' ? 'verified' : 'abstained');
  return {
    manifestHash, summary,
    criticalRegressions: cases.filter(plan => plan.critical &&
      expectedPass(plan, b.get(plan.id)) && !expectedPass(plan, c.get(plan.id))).map(plan => plan.id),
    pairedAvailable: cases.filter(plan => b.get(plan.id).verdict !== 'unavailable' &&
      c.get(plan.id).verdict !== 'unavailable').length,
    promotion: 'human_review_required',
  };
}