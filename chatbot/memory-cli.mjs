import { existsSync, mkdirSync } from 'node:fs';
import { userInfo } from 'node:os';
import { dirname, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { openPreferences } from '../demos/personal-memory/preferences.mjs';

const session = Object.freeze({ ownerId: 'local-owner', scope: 'general' });
const labels = new Map([
  ['verbosity:short', 'Prefer short answers.'],
  ['verbosity:detailed', 'Prefer detailed answers.'],
  ['teaching_pace:one_question', 'Ask one practice question at a time.'],
  ['teaching_pace:overview_first', 'Give an overview before practice.'],
  ['example_style:concrete', 'Prefer concrete examples.'],
  ['example_style:abstract', 'Prefer abstract examples.'],
]);

export function memoryCommand(dbPath, [command, ...args]) {
  const argumentsByCommand = { on: 0, off: 0, list: 0, context: 0, set: 2, forget: 1 };
  if (!Object.hasOwn(argumentsByCommand, command) || args.length !== argumentsByCommand[command]) {
    throw new Error('Expected on, off, list, context, set <key> <value>, or forget <key>.');
  }
  if (command === 'set' && !labels.has(args.join(':'))) throw new Error('Unsupported preference.');
  if (!existsSync(dbPath)) {
    if (command === 'on') mkdirSync(dirname(dbPath), { recursive: true, mode: 0o700 });
    else if (command === 'list') return [];
    else if (command === 'context') return '';
    else return false;
  }
  const store = openPreferences(dbPath);
  try {
    if (command === 'on' || command === 'off') {
      store.setConsent(session, command === 'on');
      return true;
    }
    if (command === 'set') return store.suggest(session, { key: args[0], value: args[1] });
    if (command === 'forget') return store.forget(session, args[0]);
    const entries = store.read(session);
    if (command === 'list') return entries;
    const lines = entries.map(({ key, value }) => labels.get(key + ':' + value)).filter(Boolean);
    return lines.length ? 'User style preferences, when compatible with the current request: ' + lines.join(' ') : '';
  } finally { store.close(); }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    const dbPath = join(userInfo().homedir, '.claire', 'preferences-v1.sqlite');
    console.log(JSON.stringify(memoryCommand(dbPath, process.argv.slice(2))));
  } catch (error) {
    console.error('Claire memory: ' + error.message);
    process.exitCode = 1;
  }
}