// Test child only. Each statement commits independently, with no shared transaction.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { readFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { verifyCount } from './verify-count.mjs';

assert.equal(dirname(process.cwd()), join(import.meta.dirname, 'state'));
assert.match(basename(process.cwd()), /^recovery-[\w-]{6}$/);
const phase = process.argv[2];
assert(['before-effect', 'after-effect', 'run', 'lost-ack', 'lost-ack-unavailable',
  'lost-ack-conflict', 'lookup-unavailable', 'lookup-stale', 'lookup-current'].includes(phase));

const { update_id, message } = JSON.parse(readFileSync(new URL('./request.json', import.meta.url)));
assert.equal(message.text, '/count-demo');
const key = `count-demo:${update_id}`;
const text = readFileSync('fixture.txt', 'utf8');
const digest = createHash('sha256').update(JSON.stringify([message.text, text])).digest('hex');
const jobs = new DatabaseSync('jobs.sqlite', { timeout: 5000 });
const destination = new DatabaseSync('destination.sqlite', { timeout: 5000 });

// Synthetic destination boundary. Count calls independently of rows: a unique
// constraint alone would hide a second submission.
class LostAck extends Error {}
class LookupUnavailable extends Error {}
const calls = [];
let ackLost = false;

function lookup() {
  calls.push('lookup');
  if (phase === 'lookup-unavailable' || (ackLost && phase === 'lost-ack-unavailable')) {
    throw new LookupUnavailable();
  }
  if (phase === 'lookup-stale') return { row: undefined, authoritative: false };
  const row = destination.prepare('SELECT * FROM effects WHERE key = ?').get(key);
  if (ackLost && phase === 'lost-ack-conflict') row.value += 1;
  return { row, authoritative: true };
}

function write(value) {
  calls.push('write');
  const inserted = destination.prepare(`INSERT INTO effects (key, digest, value) VALUES (?, ?, ?)
    ON CONFLICT(key) DO NOTHING`).run(key, digest, value).changes === 1;
  if (inserted && phase.startsWith('lost-ack')) {
    // The autocommit has finished. Only the acknowledgement is lost.
    ackLost = true;
    throw new LostAck();
  }
  return inserted;
}

async function run() {
  jobs.exec(`PRAGMA synchronous = FULL;
    CREATE TABLE IF NOT EXISTS job_conflicts (key TEXT, digest TEXT, PRIMARY KEY (key, digest));
    CREATE TABLE IF NOT EXISTS jobs (key TEXT PRIMARY KEY, digest TEXT NOT NULL, receipt TEXT)`);
  destination.exec(`PRAGMA synchronous = FULL;
    CREATE TABLE IF NOT EXISTS effects (
      id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT UNIQUE NOT NULL, digest TEXT NOT NULL, value INTEGER NOT NULL
    )`);

  // Bind the key before the first possible crash, including before any effect.
  jobs.prepare('INSERT INTO jobs (key, digest) VALUES (?, ?) ON CONFLICT(key) DO NOTHING').run(key, digest);
  const job = jobs.prepare('SELECT digest, receipt FROM jobs WHERE key = ?').get(key);
  if (job.digest !== digest) return { status: 'conflict' };
  if (job.receipt) return { status: 'duplicate', receipt: JSON.parse(job.receipt) };

  const value = verifyCount(text, text.split('\n').filter(line => line.trim()).length);
  const { row: previous, authoritative } = lookup();
  let inserted = false;
  if (!previous) {
    if (authoritative !== true) return { status: 'uncertain' };
    if (phase === 'before-effect') process.exit(71);
    if (process.send) {
      // Both retries must observe the missing row before either writes.
      process.send('missing');
      const [signal] = await once(process, 'message');
      assert.equal(signal, 'insert');
    }
    try {
      inserted = write(value);
    } catch (error) {
      if (!(error instanceof LostAck)) throw error;
      // Reconcile by key below, without calling write again.
    }
    if (inserted && phase === 'after-effect') process.exit(72);
  }

  const effect = previous ?? lookup().row;
  if (!effect) return { status: 'uncertain' };
  if (effect.key !== key || effect.digest !== digest || effect.value !== value ||
      !Number.isSafeInteger(effect.id) || effect.id < 1) {
    // Only a destination mismatch for this bound, unfinished job is evidence.
    jobs.prepare(`INSERT INTO job_conflicts (key, digest)
      SELECT key, digest FROM jobs WHERE key = ? AND digest = ? AND receipt IS NULL
      ON CONFLICT DO NOTHING`).run(key, digest);
    return { status: 'conflict' };
  }
  const receipt = { key, digest, effectId: effect.id, count: effect.value };
  jobs.prepare('UPDATE jobs SET receipt = ? WHERE key = ? AND digest = ? AND receipt IS NULL')
    .run(JSON.stringify(receipt), key, digest);
  return { status: inserted ? 'completed' : 'recovered', receipt };
}

const result = await run().catch(error => {
  if (error instanceof LookupUnavailable) return { status: 'uncertain' };
  throw error;
});
if (phase.startsWith('lost-ack') || phase.startsWith('lookup-')) result.calls = calls;
jobs.close();
destination.close();
console.log(JSON.stringify(result));
if (result.status === 'conflict') process.exitCode = 1;
if (result.status === 'uncertain') process.exitCode = 2;
