import { spawnSync } from 'node:child_process';
import { mkdtempSync, unlinkSync, rmdirSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert/strict';
import { test } from 'node:test';

test('fresh chats hydrate only the opted-in local account after restart', () => {
  const dir = mkdtempSync(join(tmpdir(), 'claire-chat-fixture-'));
  const db = join(dir, 'synthetic.sqlite');
  const storeUrl = new URL('./preferences.mjs', import.meta.url).href;
  const adapterUrl = new URL('./offline-chat.mjs', import.meta.url).href;
  function run(ownerId, destination, chatId, init = false, scope = 'general') {
    const source = `
      import { openPreferences } from ${JSON.stringify(storeUrl)};
      import { runOfflineChat } from ${JSON.stringify(adapterUrl)};
      const { db, ownerId, destination, chatId, init, scope } = JSON.parse(process.argv[1]);
      const store = openPreferences(db);
      const session = { ownerId, scope };
      try {
        if (init) {
          store.setConsent(session, true);
          if (!store.suggest(session, { key: 'verbosity', value: 'short' })) throw new Error('Save failed');
        }
        const result = await runOfflineChat({
          store, hostContext: { session, destination, chatId },
          request: { text: 'Synthetic request', ownerId: 'account-a', destination: 'local' },
          runLocal: data => ({ path: 'local', ...data }),
          runStateless: data => ({ path: 'stateless', ...data }),
        });
        console.log(JSON.stringify(result));
      } finally { store.close(); }
    `;
    const result = spawnSync(process.execPath, ['--input-type=module', '--eval', source,
      JSON.stringify({ db, ownerId, destination, chatId, init, scope })],
      { encoding: 'utf8', windowsHide: true, timeout: 10000 });
    assert.equal(result.status, 0, result.error?.message ?? result.stderr);
    return JSON.parse(result.stdout);
  }
  try {
    const preference = [{ key: 'verbosity', value: 'short' }];
    assert.deepEqual(run('account-a', 'local', 'chat-1', true).preferences, preference);
    assert.deepEqual(run('account-a', 'local', 'chat-2').preferences, preference);
    assert.deepEqual(run('account-b', 'local', 'chat-3').preferences, []);
    assert.deepEqual(run('account-a', 'local', 'chat-4', false, 'claire').preferences, []);
    for (const destination of ['cloud', 'unknown']) {
      assert.deepEqual(run('account-a', destination, 'chat-5'),
        { path: 'stateless', text: 'Synthetic request' });
    }
  } finally {
    if (existsSync(db)) unlinkSync(db);
    rmdirSync(dir);
  }
});