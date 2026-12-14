import assert from 'node:assert/strict';
import { fork, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import {
  copyFileSync, linkSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, symlinkSync, writeFileSync
} from 'node:fs';
import { basename, join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';

const state = join(import.meta.dirname, 'state');
mkdirSync(state, { recursive: true });
assert(lstatSync(state).isDirectory());

function sandbox() {
  const cwd = mkdtempSync(join(state, 'recovery-'));
  copyFileSync(join(import.meta.dirname, 'fixture.txt'), join(cwd, 'fixture.txt'));
  return cwd;
}

function attempt(cwd, phase = 'run', exit = 0) {
  const child = spawnSync(process.execPath, [join(import.meta.dirname, 'recovery-fixture.mjs'), phase],
    { cwd, encoding: 'utf8', timeout: 10000 });
  assert.ifError(child.error);
  assert.equal(child.status, exit, child.stderr);
  if (exit === 71 || exit === 72) {
    assert.equal(child.stdout, '');
    return;
  }
  return JSON.parse(child.stdout);
}

function inspect(cwd) {
  const jobs = new DatabaseSync(join(cwd, 'jobs.sqlite'), { readOnly: true });
  const destination = new DatabaseSync(join(cwd, 'destination.sqlite'), { readOnly: true });
  try {
    const rows = jobs.prepare('SELECT * FROM jobs').all();
    assert.equal(rows.length, 1);
    return { job: rows[0], effects: destination.prepare('SELECT * FROM effects').all() };
  } finally {
    jobs.close();
    destination.close();
  }
}

test('crash after effect: reconcile the durable row before completing the receipt', () => {
  const cwd = sandbox();
  attempt(cwd, 'after-effect', 72);
  const { job, effects } = inspect(cwd);
  assert.equal(job.receipt, null);
  assert.equal(effects.length, 1);
  const [effect] = effects;
  assert.equal(effect.key, job.key);
  assert.equal(effect.digest, job.digest);
  assert.equal(effect.value, 4);

  const receipt = { key: job.key, digest: job.digest, effectId: effect.id, count: 4 };
  assert.deepEqual(attempt(cwd), { status: 'recovered', receipt });
  assert.deepEqual(JSON.parse(inspect(cwd).job.receipt), receipt);
  assert.deepEqual(attempt(cwd), { status: 'duplicate', receipt });
  assert.deepEqual(inspect(cwd).effects, effects);
});

test('crash before effect: retry applies it once', () => {
  const cwd = sandbox();
  attempt(cwd, 'before-effect', 71);
  const { job, effects } = inspect(cwd);
  assert.equal(job.receipt, null);
  assert.deepEqual(effects, []);
  const first = attempt(cwd);
  assert.equal(first.status, 'completed');
  assert.equal(first.receipt.count, 4);
  assert.deepEqual(attempt(cwd), { status: 'duplicate', receipt: first.receipt });
  assert.equal(inspect(cwd).effects.length, 1);
});

test('same key with changed content fails closed before and after completion', () => {
  const cwd = sandbox();
  const file = join(cwd, 'fixture.txt');
  const original = readFileSync(file, 'utf8');
  attempt(cwd, 'after-effect', 72);
  for (const expected of ['recovered', 'duplicate']) {
    const before = inspect(cwd);
    writeFileSync(file, original.replace('amber', 'green')); // Still four nonblank lines.
    assert.deepEqual(attempt(cwd, 'run', 1), { status: 'conflict' });
    assert.deepEqual(inspect(cwd), before);
    writeFileSync(file, original);
    assert.equal(attempt(cwd).status, expected);
  }
});

test('a conflicting destination record cannot certify a pending job', () => {
  const cwd = sandbox();
  attempt(cwd, 'before-effect', 71);
  const { job } = inspect(cwd);
  const db = new DatabaseSync(join(cwd, 'destination.sqlite'));
  db.prepare('INSERT INTO effects (key, digest, value) VALUES (?, ?, 4)').run(job.key, '0'.repeat(64));
  db.close();
  const before = inspect(cwd);
  assert.deepEqual(attempt(cwd, 'run', 1), { status: 'conflict' });
  assert.deepEqual(inspect(cwd), before);
});

test('concurrent retries after a pre-effect crash converge on one receipt', async () => {
  const cwd = sandbox();
  attempt(cwd, 'before-effect', 71);
  const waiting = new Set();
  const workers = [1, 2].map(() => fork(join(import.meta.dirname, 'recovery-fixture.mjs'), ['run'],
    { cwd, silent: true, timeout: 10000, execArgv: [] }));
  const results = await Promise.all(workers.map(async child => {
    let stdout = '', stderr = '';
    child.stdout.setEncoding('utf8').on('data', chunk => { stdout += chunk; });
    child.stderr.setEncoding('utf8').on('data', chunk => { stderr += chunk; });
    child.once('message', signal => {
      if (signal === 'missing') waiting.add(child);
      if (waiting.size === workers.length) {
        for (const worker of workers) worker.send('insert');
      }
    });
    const [exit] = await once(child, 'close');
    assert.equal(exit, 0, stderr);
    return JSON.parse(stdout);
  }));

  assert.equal(waiting.size, 2);
  const { job, effects } = inspect(cwd);
  assert.equal(effects.length, 1);
  const [effect] = effects;
  assert.equal(effect.key, job.key);
  assert.equal(effect.digest, job.digest);
  assert.equal(effect.value, 4);
  const receipt = { key: job.key, digest: job.digest, effectId: effect.id, count: 4 };
  assert.deepEqual(JSON.parse(job.receipt), receipt);
  for (const result of results) assert.deepEqual(result.receipt, receipt);
  assert.deepEqual(results.map(r => r.status).sort(), ['completed', 'recovered']);
  assert.deepEqual(attempt(cwd), { status: 'duplicate', receipt });
  assert.deepEqual(inspect(cwd).effects, effects);
});

test('lost acknowledgement: same worker recovers one committed write without resubmission', () => {
  const cwd = sandbox();
  const result = attempt(cwd, 'lost-ack');
  const { job, effects } = inspect(cwd);
  assert.equal(effects.length, 1);
  const [effect] = effects;
  assert.equal(effect.key, job.key);
  assert.equal(effect.digest, job.digest);
  assert.equal(effect.value, 4);
  const receipt = { key: job.key, digest: job.digest, effectId: effect.id, count: 4 };
  assert.deepEqual(result, { status: 'recovered', receipt, calls: ['lookup', 'write', 'lookup'] });
  assert.deepEqual(JSON.parse(job.receipt), receipt);
  assert.deepEqual(attempt(cwd, 'lost-ack'), { status: 'duplicate', receipt, calls: [] });
  assert.deepEqual(inspect(cwd), { job, effects });
});

test('lost acknowledgement: unavailable lookup leaves the job pending until a matching read', () => {
  const cwd = sandbox();
  assert.deepEqual(attempt(cwd, 'lost-ack-unavailable', 2),
    { status: 'uncertain', calls: ['lookup', 'write', 'lookup'] });
  const pending = inspect(cwd);
  assert.equal(pending.job.receipt, null);
  assert.equal(pending.effects.length, 1);
  assert.deepEqual(attempt(cwd, 'lookup-unavailable', 2), { status: 'uncertain', calls: ['lookup'] });
  assert.deepEqual(inspect(cwd), pending);
  const retry = attempt(cwd, 'lost-ack');
  assert.equal(retry.status, 'recovered');
  assert.deepEqual(retry.calls, ['lookup']);
  assert.equal(retry.receipt.effectId, pending.effects[0].id);
  assert.deepEqual(inspect(cwd).effects, pending.effects);
});

test('lost acknowledgement: a conflicting read cannot certify the effect', () => {
  const cwd = sandbox();
  assert.deepEqual(attempt(cwd, 'lost-ack-conflict', 1),
    { status: 'conflict', calls: ['lookup', 'write', 'lookup'] });
  const { job, effects } = inspect(cwd);
  assert.equal(job.receipt, null);
  assert.equal(effects.length, 1);
});

test('a pending job can submit only after a successful lookup confirms absence', () => {
  const cwd = sandbox();
  attempt(cwd, 'before-effect', 71);
  assert.deepEqual(attempt(cwd, 'lookup-unavailable', 2), { status: 'uncertain', calls: ['lookup'] });
  assert.deepEqual(inspect(cwd).effects, []);
  const retry = attempt(cwd, 'lost-ack');
  assert.deepEqual(retry.calls, ['lookup', 'write', 'lookup']);
  assert.equal(retry.status, 'recovered');
  assert.equal(inspect(cwd).effects.length, 1);
});

test('a stale miss after restart cannot authorize another write or a receipt', () => {
  const cwd = sandbox();
  const first = attempt(cwd, 'lost-ack-unavailable', 2);
  assert.deepEqual(first, { status: 'uncertain', calls: ['lookup', 'write', 'lookup'] });
  const pending = inspect(cwd);
  assert.equal(pending.job.receipt, null);
  assert.equal(pending.effects.length, 1);

  const stale = attempt(cwd, 'lookup-stale', 2);
  assert.deepEqual(stale, { status: 'uncertain', calls: ['lookup'] });
  assert.deepEqual(inspect(cwd), pending);

  const { key, digest } = pending.job;
  const receipt = { key, digest, effectId: pending.effects[0].id, count: 4 };
  const recovered = attempt(cwd, 'lookup-current');
  assert.deepEqual(recovered, { status: 'recovered', receipt, calls: ['lookup'] });
  const saved = inspect(cwd);
  assert.deepEqual(JSON.parse(saved.job.receipt), receipt);
  assert.deepEqual(saved.effects, pending.effects);
  const replay = attempt(cwd, 'lookup-current');
  assert.deepEqual(replay, { status: 'duplicate', receipt, calls: [] });
  assert.deepEqual(inspect(cwd), saved);

  // A unique row alone cannot detect a redundant, ignored insert.
  const calls = [first, stale, recovered, replay].flatMap(result => result.calls);
  assert.equal(calls.filter(call => call === 'write').length, 1);
});

function query(root, args, expected) {
  const child = spawnSync(process.execPath, [join(root, 'status.mjs'), ...args],
    { encoding: 'utf8', timeout: 10000 });
  assert.ifError(child.error);
  assert.equal(child.status, ['invalid_request', 'unavailable'].includes(expected) ? 1 : 0);
  assert.equal(child.stderr, '');
  assert.deepEqual(JSON.parse(child.stdout), { status: expected });
}

function checkStatus(cwd, expected, id = '41001') {
  const snapshot = () => readdirSync(cwd).sort().map(name => {
    const file = join(cwd, name);
    return [name, lstatSync(file, { bigint: true }).mtimeNs, readFileSync(file)];
  });
  const before = snapshot();
  query(import.meta.dirname, [basename(cwd), id], expected);
  assert.deepEqual(snapshot(), before);
}

test('status reads pending, completed and conflict without altering the run', t => {
  const pending = sandbox();
  checkStatus(pending, 'no_job');
  attempt(pending, 'lost-ack-unavailable', 2);
  checkStatus(pending, 'pending_verification');
  checkStatus(pending, 'no_job', '41002');

  const completed = sandbox();
  attempt(completed);
  const conflict = sandbox();
  attempt(conflict, 'lost-ack-conflict', 1);
  assert.equal(inspect(conflict).job.receipt, null);
  checkStatus(conflict, 'conflict');

  for (const [cwd, expected] of [[pending, 'pending_verification'], [completed, 'completed']]) {
    writeFileSync(join(cwd, 'fixture.txt'), 'different request');
    assert.equal(attempt(cwd, 'run', 1).status, 'conflict');
    checkStatus(cwd, expected);
  }
  for (const cwd of [pending, completed, conflict]) {
    t.diagnostic(`node status.mjs ${basename(cwd)} 41001`);
  }
});

test('status requires matching job evidence and never prints malformed stored data', () => {
  const cwd = sandbox();
  attempt(cwd, 'before-effect', 71);
  const file = join(cwd, 'jobs.sqlite');
  const db = new DatabaseSync(file);
  db.exec("INSERT INTO job_conflicts SELECT key, 'other-digest' FROM jobs");
  db.close();
  checkStatus(cwd, 'pending_verification');
  const legacy = new DatabaseSync(file);
  legacy.exec('DROP TABLE job_conflicts');
  legacy.close();
  checkStatus(cwd, 'pending_verification');
  const bad = new DatabaseSync(file);
  bad.exec("UPDATE jobs SET receipt = json_object('key', 'other', 'digest', digest, 'effectId', 1, 'count', 4)");
  bad.close();
  checkStatus(cwd, 'unavailable');
});

test('standalone status accepts only a run name and numeric ID and creates no state', () => {
  const root = sandbox();
  copyFileSync(join(import.meta.dirname, 'status.mjs'), join(root, 'status.mjs'));
  const args = ['recovery-000000', '41001'];
  const before = readdirSync(root);
  query(root, args, 'no_job');
  for (const input of [[], ['../recovery-000000', '41001'], [root, '41001'],
    [args[0], '1e5'], [args[0], '-1'], [...args, '--run']]) {
    query(root, input, 'invalid_request');
  }
  assert.deepEqual(readdirSync(root), before);
  writeFileSync(join(root, 'state'), 'invalid');
  query(root, args, 'unavailable');
});

test('status refuses unexpected database files, links and sidecars', () => {
  const cwd = sandbox();
  const args = [basename(cwd), '41001'];
  const file = join(cwd, 'jobs.sqlite');
  writeFileSync(file, 'not a database');
  query(import.meta.dirname, args, 'unavailable');
  const linked = sandbox();
  attempt(linked);
  linkSync(join(linked, 'jobs.sqlite'), join(linked, 'alias'));
  query(import.meta.dirname, [basename(linked), '41001'], 'unavailable');

  const completed = sandbox();
  attempt(completed);
  writeFileSync(join(completed, 'jobs.sqlite-wal'), 'unexpected');
  checkStatus(completed, 'unavailable');
});

test('status refuses linked state and run directories', () => {
  const root = sandbox();
  const target = sandbox();
  attempt(target);
  const type = process.platform === 'win32' ? 'junction' : 'dir';
  copyFileSync(join(import.meta.dirname, 'status.mjs'), join(root, 'status.mjs'));
  const sibling = sandbox();
  const dir = join(sibling, basename(target));
  mkdirSync(dir);
  copyFileSync(join(target, 'jobs.sqlite'), join(dir, 'jobs.sqlite'));
  symlinkSync(sibling, join(root, 'state'), type);
  query(root, [basename(target), '41001'], 'unavailable');
  const other = sandbox();
  copyFileSync(join(import.meta.dirname, 'status.mjs'), join(other, 'status.mjs'));
  mkdirSync(join(other, 'state'));
  symlinkSync(target, join(other, 'state', basename(target)), type);
  query(other, [basename(target), '41001'], 'unavailable');
});
