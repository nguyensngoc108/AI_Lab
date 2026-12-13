import { readFileSync, lstatSync, mkdirSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { verifyCount } from './verify-count.mjs';

const route = Object.freeze({ task: 'count-demo', adapter: 'synthetic-hermes' });

function validate(update) {
  if (update === null || typeof update !== 'object' || Array.isArray(update)) return 'invalid_update';
  const message = update.message;
  if (Object.keys(update).some(key => !['update_id', 'message'].includes(key)) ||
      message === null || typeof message !== 'object' || Array.isArray(message) ||
      Object.keys(message).some(key => key !== 'text')) return 'unexpected_fields';
  if (!Number.isSafeInteger(update.update_id) || update.update_id < 0) return 'invalid_update';
  if (message.text !== '/count-demo') return 'unsupported_task';
}

function assertPlain(url, directory, missingAllowed = false) {
  const stat = lstatSync(url, { throwIfNoEntry: !missingAllowed });
  if (!stat) return;
  if (directory ? !stat.isDirectory() : !stat.isFile() || stat.nlink !== 1) {
    throw new Error('unsafe_local_path');
  }
}

function openState() {
  // All file locations are constants scoped to this demo. The demo folder is operator-owned.
  const folder = new URL('./state', import.meta.url);
  assertPlain(folder, true, true);
  try { mkdirSync(folder); } catch (error) { if (error.code !== 'EEXIST') throw error; }
  assertPlain(folder, true);
  const filename = 'tasks.sqlite';
  for (const suffix of ['', '-journal', '-wal', '-shm']) {
    assertPlain(new URL(`./state/${filename}${suffix}`, import.meta.url), false, true);
  }
  return new DatabaseSync(new URL(`./state/${filename}`, import.meta.url), { timeout: 5000 });
}

function runSyntheticCodex(task, text) {
  if (task !== route.task) throw new Error('unsupported_task');
  return text.split('\n').filter(line => line.trim() !== '').length;
}

function execute(update) {
  const denial = validate(update);
  if (denial) return { status: 'denied', reason: denial };

  const db = openState();
  try {
    db.exec('PRAGMA synchronous = FULL; CREATE TABLE IF NOT EXISTS receipt (update_id INTEGER PRIMARY KEY, body TEXT NOT NULL); BEGIN IMMEDIATE;');
    const key = update.update_id;
    const existing = db.prepare('SELECT body FROM receipt WHERE update_id = ?').get(key);
    if (existing) {
      db.exec('COMMIT');
      return { status: 'duplicate', wouldSend: false, receipt: JSON.parse(existing.body) };
    }

    const fixture = new URL('./fixture.txt', import.meta.url);
    assertPlain(fixture, false);
    const text = readFileSync(fixture, 'utf8');
    const receipt = {
      updateId: key, task: route.task, ingress: 'synthetic-telegram', hermes: route.adapter,
      worker: 'synthetic-codex'
    };
    const count = verifyCount(text, runSyntheticCodex(route.task, text));
    Object.assign(receipt, { verified: true, count, proposedTelegramReply: `Verified ${count} nonblank lines.` });
    db.prepare('INSERT INTO receipt (update_id, body) VALUES (?, ?)').run(key, JSON.stringify(receipt));
    db.exec('COMMIT');
    return { status: 'completed', wouldSend: false, receipt };
  } finally {
    // Closing the connection rolls back an interrupted or failed transaction.
    db.close();
  }
}

let result;
try {
  if (process.argv.length > 2) throw new Error('unsupported_mode');
  const chunks = [];
  let bytes = 0;
  for await (const chunk of process.stdin) {
    bytes += chunk.length;
    if (bytes > 4096) throw new Error('input_too_large');
    chunks.push(chunk);
  }
  result = execute(JSON.parse(Buffer.concat(chunks).toString('utf8')));
} catch (error) {
  const allowed = ['input_too_large', 'unsafe_local_path', 'verification_failed', 'unsupported_mode'];
  result = { status: 'denied', reason: error instanceof SyntaxError ? 'invalid_json' :
    allowed.includes(error.message) ? error.message : 'local_failure' };
}
console.log(JSON.stringify(result));
if (result.status === 'denied' || result.status === 'failed') process.exitCode = 1;
