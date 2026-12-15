import { DatabaseSync } from 'node:sqlite';

const allowed = new Map([
  ['verbosity', new Set(['short', 'detailed'])],
  ['teaching_pace', new Set(['one_question', 'overview_first'])],
  ['example_style', new Set(['concrete', 'abstract'])],
]);
const scopes = new Set(['general', 'claire']);

export function openPreferences(path) {
  const db = new DatabaseSync(path);
  try {
    db.exec('PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000; BEGIN IMMEDIATE');
    const { user_version: version } = db.prepare('PRAGMA user_version').get();
    if (version !== 0 && version !== 1) throw new Error('Unsupported memory schema');
    if (version === 0) db.exec(`
      CREATE TABLE enabled (owner TEXT PRIMARY KEY NOT NULL) STRICT;
      CREATE TABLE preferences (
        owner TEXT NOT NULL REFERENCES enabled(owner) ON DELETE CASCADE,
        scope TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
        PRIMARY KEY (owner, scope, key)
      ) STRICT;
      PRAGMA user_version = 1;
    `);
    db.exec('COMMIT');
  } catch (error) {
    db.close();
    throw error;
  }
  function ownerId(session) {
    // The trusted host constructs this session from its authenticated identity.
    // Never pass request JSON, a model response, or a claimed handle here.
    if (typeof session?.ownerId !== 'string' || !/^[A-Za-z0-9_-]{1,128}$/.test(session.ownerId)) {
      throw new TypeError('Missing host identity');
    }
    return session.ownerId;
  }
  function context(session) {
    const owner = ownerId(session);
    if (!scopes.has(session.scope)) throw new TypeError('Unknown host scope');
    return [owner, session.scope];
  }
  return {
    // Deliberately outside the model proposal API.
    setConsent(session, enabled) {
      const owner = ownerId(session);
      if (typeof enabled !== 'boolean') throw new TypeError('Expected a boolean');
      if (enabled) db.prepare('INSERT OR IGNORE INTO enabled VALUES (?)').run(owner);
      else db.prepare('DELETE FROM enabled WHERE owner = ?').run(owner);
    },
    suggest(session, proposal) {
      const [owner, scope] = context(session);
      if (!proposal || Object.getPrototypeOf(proposal) !== Object.prototype ||
          Reflect.ownKeys(proposal).length !== 2 ||
          !Object.hasOwn(proposal, 'key') || !Object.hasOwn(proposal, 'value') ||
          !allowed.get(proposal.key)?.has(proposal.value)) return false;
      const { changes } = db.prepare(`
        INSERT INTO preferences (owner, scope, key, value)
        SELECT ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM enabled WHERE owner = ?)
        ON CONFLICT (owner, scope, key) DO UPDATE SET value = excluded.value
      `).run(owner, scope, proposal.key, proposal.value, owner);
      return changes === 1;
    },
    read(session) {
      return db.prepare('SELECT key, value FROM preferences WHERE owner = ? AND scope = ? ORDER BY key').all(...context(session))
        .map(({ key, value }) => ({ key, value }));
    },
    forget(session, key) {
      if (!allowed.has(key)) return false;
      return db.prepare('DELETE FROM preferences WHERE owner = ? AND scope = ? AND key = ?')
        .run(...context(session), key).changes === 1;
    },
    close() { db.close(); },
  };
}