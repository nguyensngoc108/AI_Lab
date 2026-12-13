// Synthetic events use in-memory identities. No external input or transport.
const local = new Map([
  ['/help', '/help - Show commands. /status - Check the session. /ping - Verify one greeting.'],
  ['/status', 'This sandbox session is online.'],
]);
const greeting = 'Hello, AI Lab!';
const fields = ['update', 'message', 'sender', 'chat', 'kind', 'tick', 'text'];
const ticks = 90;
const replyLimit = 3;

function eligible(event, owner, now) {
  if (!event || Object.getPrototypeOf(event) !== Object.prototype ||
      Reflect.ownKeys(event).length !== fields.length ||
      !fields.every(key => Object.hasOwn(event, key))) return false;

  return event.sender === owner && event.chat === owner && event.kind === 'private' &&
    Number.isSafeInteger(event.update) && event.update > 0 &&
    Number.isSafeInteger(event.message) && event.message > 0 &&
    Number.isSafeInteger(event.tick) && event.tick >= 0 && event.tick <= now &&
    (local.has(event.text) || event.text === '/ping');
}

// Each poll advances the simulation by one tick. All callbacks are synchronous fakes.
export function runMenu({ owner, transport, worker }) {
  if (typeof owner !== 'symbol') throw new TypeError('Expected a synthetic owner');
  const updates = new Set();
  const messages = new Set();
  let pingUsed = false;
  let replies = 0;

  for (let now = 0; now < ticks; now++) {
    let batch;
    try {
      batch = transport.poll(now);
    } catch {
      return { reason: 'poll failed', replies };
    }
    if (!Array.isArray(batch) || batch.length > 100) return { reason: 'invalid batch', replies };

    for (const event of batch) {
      if (!eligible(event, owner, now) ||
          updates.has(event.update) || messages.has(event.message)) continue;
      updates.add(event.update);
      messages.add(event.message);

      let text = local.get(event.text);
      if (event.text === '/ping') {
        if (pingUsed) continue;
        pingUsed = true;
        try {
          // The fake worker receives no message text or identity.
          if (worker() !== greeting) return { reason: 'unverified greeting', replies };
        } catch {
          return { reason: 'worker failed', replies };
        }
        text = 'Pong! Hello, AI Lab!';
      }

      try {
        if (transport.deliver(text) !== true) return { reason: 'delivery uncertain', replies };
      } catch {
        return { reason: 'delivery uncertain', replies };
      }
      replies++;
      if (replies === replyLimit) return { reason: 'limit', replies };
    }
  }
  return { reason: 'timeout', replies };
}

if (import.meta.main) {
  const owner = Symbol('owner');
  const events = ['/help', '/status', '/ping'].map((text, tick) => ({
    update: tick + 1, message: tick + 1, sender: owner, chat: owner, kind: 'private', tick, text,
  }));
  const result = runMenu({
    owner,
    transport: {
      poll: now => events.filter(event => event.tick === now),
      deliver(text) {
        console.log(text);
        return true;
      },
    },
    worker: () => greeting,
  });
  if (result.reason !== 'limit') throw new Error('Incomplete demonstration');
}
