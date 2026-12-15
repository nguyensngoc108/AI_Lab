# Local memory review checkpoint

This branch adds two experiments: opt-in preferences for the private Windows local
Qwen terminal chat and a separate fake-worker playbook comparison. Neither enables
automatic learning, a remote chat adapter, or changes to worker routing.

From the repo root (Node 24; the Windows terminal client also needs local Basalt):

    node --test chatbot/memory-cli.test.mjs demos/personal-memory/offline-chat.test.mjs demos/personal-memory/preferences.test.mjs demos/playbook-eval/compare.test.mjs demos/local-first-routing/route-policy.test.mjs

The fake-account test restarts the process between chats. The CLI command test uses
a temporary SQLite file rather than the Windows profile store. No model is called.

Manual feature preview, only if you want to keep these preferences:

    node chatbot/memory-cli.mjs on
    node chatbot/memory-cli.mjs set verbosity short
    node chatbot/memory-cli.mjs list
    .\chatbot\chat.ps1 -UsePersonalMemory
    node chatbot/memory-cli.mjs forget verbosity
    node chatbot/memory-cli.mjs off

Without the switch, terminal chat never reads memory. Turning off consent clears
the saved preferences. The helper uses the invoking OS user's home directory,
not any identity or path claimed in chat. An OS account shared by multiple people
is not a supported deployment. The database is separate from the repo and job
receipts. Only fixed style values are stored. No messages, clipboard text, files,
tools, or permissions are saved. The terminal sends style hints only to its
existing direct loopback endpoint, without a proxy or redirects.

Next: prepare labeled synthetic messages and independently measure whether Qwen
can propose the correct preference or abstain. Keep proposed memory private,
use explicit opt-in, and do not make its output change routing or permissions.
