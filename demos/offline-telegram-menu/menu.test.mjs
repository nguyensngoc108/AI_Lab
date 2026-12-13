import test from 'node:test';
import assert from 'node:assert/strict';
import { runMenu } from './menu.mjs';

const owner = Symbol('owner');
const event = (n, text = '/ping', changes = {}) => ({
  update: n, message: n, sender: owner, chat: owner, kind: 'private', tick: 0, text, ...changes,
});
const help = '/help - Show commands. /status - Check the session. /ping - Verify one greeting.';
const status = 'This sandbox session is online.';
const pong = 'Pong! Hello, AI Lab!';

function simulate(batches, { answer = () => 'Hello, AI Lab!', ack = () => true } = {}) {
  const delivered = [];
  const calls = [];
  let polls = 0;
  const result = runMenu({
    owner,
    transport: {
      poll(now) {
        polls++;
        return batches[now] ?? [];
      },
      deliver(text) {
        delivered.push(text);
        return ack();
      },
    },
    worker(...args) {
      calls.push(args);
      return answer();
    },
  });
  return { delivered, calls, polls, result };
}

test('three exact replies, no input to the worker, no fourth reply', () => {
  const run = simulate([[event(1, '/help'), event(2, '/status'), event(3), event(4, '/help')]]);
  assert.deepEqual(run.delivered, [help, status, pong]);
  assert.deepEqual(run.calls, [[]]);
  assert.deepEqual(run.result, { reason: 'limit', replies: 3 });
});

test('local commands need no worker', () => {
  const run = simulate([[event(1, '/status'), event(2, '/help')]]);
  assert.deepEqual(run.delivered, [status, help]);
  assert.deepEqual(run.calls, []);
});

test('reject missing owner, lookalike identities and non-private messages', () => {
  for (const invalid of [null, false, 'owner', undefined]) {
    assert.throws(() => runMenu({ owner: invalid }), /synthetic owner/);
  }
  const other = Symbol('owner');
  const run = simulate([['/help', '/status', '/ping'].flatMap(text => [
    event(1, text, { sender: other }), event(2, text, { chat: other }),
    event(3, text, { kind: 'group' }), event(4, text, { kind: 'channel' }),
  ])]);
  assert.deepEqual(run.delivered, []);
  assert.deepEqual(run.calls, []);
});

test('reject stale, future, malformed, forwarded and non-command input', () => {
  const run = simulate([[null, {}, event(1, '/ping', { tick: -1 }), event(2, '/ping', { tick: 1 }),
    event(3, '/help', { attachment: true }), event(4, '/status', { forwarded: true }),
    event(5, '/ping', { edited: true }), event(6, '/ping', { message: false }),
    event(7, '/ping', { update: 0 }), event(8, '/ping extra'), event(9, '/help\n'),
    event(10, '/STATUS'), event(11, 'hello'), event(12, '/other')]]);
  assert.deepEqual(run.delivered, []);
  assert.deepEqual(run.calls, []);
});

test('duplicates by either key are suppressed across polls', () => {
  const run = simulate([[event(1, '/help')], [event(1, '/status', { message: 2 }),
    event(3, '/status', { update: 2, message: 1 }), event(4, '/status')]]);
  assert.deepEqual(run.delivered, [help, status]);
});

test('fresh repeated pings still invoke the worker only once', () => {
  const run = simulate([[event(1)], [event(2), event(3), event(4, '/status')]]);
  assert.deepEqual(run.calls, [[]]);
  assert.deepEqual(run.delivered, [pong, status]);
});

test('unexpected output or worker failure stops without forwarding anything', () => {
  for (const answer of [() => 'Hello, AI Lab! extra', () => { throw Error('synthetic fault'); }]) {
    const run = simulate([[event(1), event(2, '/help')]], { answer });
    assert.deepEqual(run.calls, [[]]);
    assert.deepEqual(run.delivered, []);
    assert.ok(['unverified greeting', 'worker failed'].includes(run.result.reason));
  }
});

test('ambiguous delivery stops immediately without retry', () => {
  for (const ack of [() => undefined, () => 'true', () => { throw Error('lost reply'); }]) {
    const run = simulate([[event(1), event(2, '/status')], [event(1)]], { ack });
    assert.deepEqual(run.delivered, [pong]);
    assert.deepEqual(run.calls, [[]]);
    assert.deepEqual(run.result, { reason: 'delivery uncertain', replies: 0 });
    assert.equal(run.polls, 1);
  }
});

test('idle session ends after a bounded number of simulated ticks', () => {
  const run = simulate([]);
  assert.deepEqual(run.result, { reason: 'timeout', replies: 0 });
  assert.equal(run.polls, 90);
});

test('malformed, excessive or failed polls stop the session', () => {
  for (const batch of [{}, Array(101).fill(event(1))]) {
    assert.deepEqual(simulate([batch]).result, { reason: 'invalid batch', replies: 0 });
  }
  const transport = { poll() { throw Error('poll error'); } };
  assert.deepEqual(runMenu({ owner, transport }), { reason: 'poll failed', replies: 0 });
});
