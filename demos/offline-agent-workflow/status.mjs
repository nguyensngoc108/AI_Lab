import { lstatSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

const stat = path => lstatSync(path, { throwIfNoEntry: false });

function readJob(db, key) {
  const tables = db.prepare("SELECT name FROM sqlite_schema WHERE type='table' AND rootpage > 0").all();
  if (!tables.some(t => t.name === 'jobs')) throw new Error();
  const job = db.prepare('SELECT digest, receipt FROM jobs WHERE key = ?').get(key);
  if (!job) return 'no_job';
  if (typeof job.digest !== 'string' || !/^[a-f0-9]{64}$/.test(job.digest)) throw new Error();
  if (job.receipt !== null) {
    const receipt = JSON.parse(job.receipt);
    if (receipt.key !== key || receipt.digest !== job.digest ||
        !Number.isSafeInteger(receipt.effectId) || receipt.effectId < 1 ||
        !Number.isSafeInteger(receipt.count) || receipt.count < 0) throw new Error();
    return 'completed';
  }
  // Older runs have no conflict history. Never infer it from a missing receipt.
  if (tables.some(t => t.name === 'job_conflicts') &&
      db.prepare('SELECT 1 FROM job_conflicts WHERE key = ? AND digest = ?').get(key, job.digest)) {
    return 'conflict';
  }
  return 'pending_verification';
}

function status(args) {
  const [run, id] = args;
  if (args.length !== 2 || !/^recovery-[\w-]{6}$/.test(run) ||
      !/^(0|[1-9]\d{0,15})$/.test(id) || !Number.isSafeInteger(Number(id))) return 'invalid_request';

  const state = join(import.meta.dirname, 'state');
  const folder = join(state, run);
  for (const path of [state, folder]) {
    const info = stat(path);
    if (!info) return 'no_job';
    if (!info.isDirectory()) return 'unavailable';
  }
  const file = join(folder, 'jobs.sqlite');
  if (['-journal', '-wal', '-shm'].some(suffix => stat(file + suffix))) return 'unavailable';
  const info = stat(file);
  if (!info) return 'no_job';
  if (!info.isFile() || info.nlink !== 1 || info.size > 1024 * 1024) return 'unavailable';

  // SQLite only sees an in-memory copy of an idle, rollback-journal fixture.
  // It cannot create lock files or recover a journal in the run directory.
  const bytes = readFileSync(file);
  if (bytes[18] !== 1 || bytes[19] !== 1) return 'unavailable';
  const db = new DatabaseSync(':memory:', { readOnly: true });
  try {
    db.deserialize(bytes);
    db.exec('PRAGMA query_only = ON; PRAGMA trusted_schema = OFF; PRAGMA temp_store = MEMORY');
    return readJob(db, 'count-demo:' + id);
  } finally {
    db.close();
  }
}

let result;
try {
  result = status(process.argv.slice(2));
} catch {
  result = 'unavailable';
}
console.log(JSON.stringify({ status: result }));
if (result === 'unavailable' || result === 'invalid_request') process.exitCode = 1;
