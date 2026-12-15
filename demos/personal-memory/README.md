# Personal memory pilot

Run from the repository root with Node.js 24:

    node --test demos/personal-memory/offline-chat.test.mjs

The test simulates two accounts, saves a typed preference after opt-in, and starts
a fresh process for each chat. Only the same account and scope on the local path
receive preferences. Cloud/unknown paths get only the supplied message text in
this fixture; no models or cloud services are called. Chat request fields cannot
choose account, scope or destination. The host must supply those independently.

This is an offline pilot, not yet wired into live chat, authentication, or
automatic preference detection. No actual chat history or personal data is used.
