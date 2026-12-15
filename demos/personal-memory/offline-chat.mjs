// Offline adapter: hostContext is created by the trusted caller, never by chat input.
export async function runOfflineChat({ store, hostContext, request, runLocal, runStateless }) {
  if (typeof request?.text !== 'string') throw new TypeError('Expected chat text');
  const { session, destination } = hostContext;
  if (destination !== 'local') return runStateless({ text: request.text });
  const preferences = store.read(session);
  return runLocal({ text: request.text, preferences });
}