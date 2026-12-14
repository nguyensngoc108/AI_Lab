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
assert(['before-effect', 'after-effect', 'run'].includes(phase));

const { update_id, message } = JSON.parse(readFileSync(new URL('./request.json', import.meta.url)));
assert.equal(message.text, '/count-demo');
const key = `count-demo:${update_id}`;
const text = readFileSync('fixture.txt', 'utf8');
const digest = createHash('sha256').update(JSON.stringify([message.text, text])).digest('hex');
const jobs = new DatabaseSync('jobs.sqlite', { timeout: 5000 });
const destination = new DatabaseSync('destination.sqlite', { timeout: 5000 });

async function run() {
  jobs.exec(`PRAGMA synchronous = FULL;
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
  const lookup = destination.prepare('SELECT * FROM effects WHERE key = ?');
  const previous = lookup.get(key);
  let inserted = false;
  if (!previous) {
    if (phase === 'before-effect') process.exit(71);
    if (process.send) {
      // Both retries must observe the missing row before either writes.
      process.send('missing');
      const [signal] = await once(process, 'message');
      assert.equal(signal, 'insert');
    }
    inserted = destination.prepare(`INSERT INTO effects (key, digest, value) VALUES (?, ?, ?)
      ON CONFLICT(key) DO NOTHING`).run(key, digest, value).changes === 1;
    if (inserted && phase === 'after-effect') process.exit(72);
  }

  const effect = previous ?? lookup.get(key);
  if (!effect || effect.digest !== digest || effect.value !== value) return { status: 'conflict' };
  const receipt = { key, digest, effectId: effect.id, count: effect.value };
  jobs.prepare('UPDATE jobs SET receipt = ? WHERE key = ? AND digest = ? AND receipt IS NULL')
    .run(JSON.stringify(receipt), key, digest);
  return { status: inserted ? 'completed' : 'recovered', receipt };
}

const result = await run();
jobs.close();
destination.close();
console.log(JSON.stringify(result));
if (result.status === 'conflict') process.exitCode = 1;
