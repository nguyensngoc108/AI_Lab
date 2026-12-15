# Offline Telegram menu

Run with Node.js 24.2 or newer from this directory. No package installation is needed.

```sh
node menu.mjs
node --test menu.test.mjs
```

The demo prints a help line, a session status and a verified greeting. It accepts no external input. The transport, owner and worker are synthetic and exist only in memory.

| Exact command | Behavior |
| --- | --- |
| `/help` | Return the fixed command list locally. |
| `/status` | Confirm the simulated session is online. |
| `/ping` | Call the fake worker with no arguments at most once. Return `Pong! Hello, Claire!` only if the worker returns exactly `Hello, Claire!`. |

The router checks that the sender and private chat match the same preselected symbol. It rejects stale events, extra fields and command arguments. A repeated update or message is ignored. Three confirmed replies or 90 simulated polling ticks end the session. An uncertain delivery stops processing without a retry.

The tests cover routing and failure handling within one run. They make no claims about real identity verification, delivery, persistence across restarts or wall-clock timeouts. There is no messaging client, network access, file access, model integration or command execution in the demo.
