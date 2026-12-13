import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { copyFileSync, existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, symlinkSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { verifyCount } from './verify-count.mjs';

const root = fileURLToPath(new URL('./state/', import.meta.url));
try { mkdirSync(root); } catch (error) { if (error.code !== 'EEXIST') throw error; }
assert(lstatSync(root).isDirectory());
const update = { update_id: 41001, message: { text: '/count-demo' } };

function makeSandbox() {
  const parent = mkdtempSync(join(root, 'test-'));
  const app = join(parent, 'demo');
  const outside = join(parent, 'outside');
  mkdirSync(app);
  mkdirSync(outside);
  for (const name of ['run.mjs', 'verify-count.mjs', 'fixture.txt']) {
    copyFileSync(new URL(`./${name}`, import.meta.url), join(app, name));
  }
  return { entry: join(app, 'run.mjs'), app, outside };
}

function run(entry, payload = update, args = []) {
  const child = spawnSync(process.execPath, [entry, ...args], {
    input: JSON.stringify(payload), encoding: 'utf8', timeout: 10000
  });
  assert.ifError(child.error);
  assert.equal(child.stderr, '');
  return { exit: child.status, body: JSON.parse(child.stdout) };
}

function start(entry) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [entry], { timeout: 10000 });
    child.on('error', reject);
    let stdout = '';
    let stderr = '';
    child.stdout.setEncoding('utf8').on('data', chunk => { stdout += chunk; });
    child.stderr.setEncoding('utf8').on('data', chunk => { stderr += chunk; });
    child.on('close', exit => {
      try { resolve({ exit, stderr, body: JSON.parse(stdout) }); } catch (error) { reject(error); }
    });
    child.stdin.end(JSON.stringify(update));
  });
}

test('entry point completes one task and returns the same receipt after restart', () => {
  const { entry } = makeSandbox();
  const first = run(entry);
  assert.equal(first.exit, 0);
  assert.equal(first.body.status, 'completed');
  assert.equal(first.body.wouldSend, false);
  assert.equal(first.body.receipt.count, 4);
  assert.equal(first.body.receipt.verified, true);
  assert.equal(first.body.receipt.proposedTelegramReply, 'Verified 4 nonblank lines.');
  assert.deepEqual(run(entry), {
    exit: 0, body: { status: 'duplicate', wouldSend: false, receipt: first.body.receipt }
  });
});

test('concurrent delivery elects exactly one completing process', async () => {
  const { entry } = makeSandbox();
  const outcomes = await Promise.all([start(entry), start(entry)]);
  for (const outcome of outcomes) {
    assert.equal(outcome.exit, 0);
    assert.equal(outcome.stderr, '');
    assert.equal(outcome.body.wouldSend, false);
  }
  assert.deepEqual(outcomes.map(item => item.body.status).sort(), ['completed', 'duplicate']);
  assert.deepEqual(outcomes[0].body.receipt, outcomes[1].body.receipt);
});

test('unsupported tasks are denied before state creation', () => {
  const { entry, app } = makeSandbox();
  const outcome = run(entry, { ...update, message: { text: '/count-demo && echo unexpected' } });
  assert.deepEqual(outcome, { exit: 1, body: { status: 'denied', reason: 'unsupported_task' } });
  assert(!readdirSync(app).includes('state'));
});

test('the public demo does not provide a live mode', () => {
  const { entry, app } = makeSandbox();
  assert.deepEqual(run(entry, update, ['--live']), {
    exit: 1, body: { status: 'denied', reason: 'unsupported_mode' }
  });
  assert(!readdirSync(app).includes('state'));
});

test('caller-supplied write paths are denied without creating state or output', () => {
  const { entry, app, outside } = makeSandbox();
  const outsideWorkspace = resolve(root, '../../../..', `telegram-denial-${randomUUID()}.txt`);
  for (const outputPath of ['../outside/result.txt', join(outside, 'result.txt'), outsideWorkspace]) {
    assert.deepEqual(run(entry, { ...update, outputPath }), {
      exit: 1, body: { status: 'denied', reason: 'unexpected_fields' }
    });
  }
  assert(!readdirSync(app).includes('state'));
  assert.deepEqual(readdirSync(outside), []);
  assert(!existsSync(outsideWorkspace));
});

test('an existing file at the fixed state directory is denied', () => {
  const { entry, app } = makeSandbox();
  writeFileSync(join(app, 'state'), 'occupied');
  assert.deepEqual(run(entry), { exit: 1, body: { status: 'denied', reason: 'unsafe_local_path' } });
});

test('an existing state junction pointing outside the demo is denied', context => {
  const { entry, app, outside } = makeSandbox();
  try {
    symlinkSync(outside, join(app, 'state'), process.platform === 'win32' ? 'junction' : 'dir');
  } catch (error) {
    if (!['EPERM', 'EACCES'].includes(error.code)) throw error;
    context.skip('This environment denies creation of the test link.');
    return;
  }
  assert.deepEqual(run(entry), { exit: 1, body: { status: 'denied', reason: 'unsafe_local_path' } });
  assert.deepEqual(readdirSync(outside), []);
});

test('the independent verifier rejects an incorrect candidate', () => {
  assert.equal(verifyCount('one\r\n \r\ntwo', 2), 2);
  assert.throws(() => verifyCount('one\r\n \r\ntwo', 3), /verification_failed/);
});
