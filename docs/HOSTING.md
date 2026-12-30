# Invite-only hosting

For a learner running CircuitLab on their own laptop, follow [local setup](../README.md#run-locally). This guide is for an operator sharing one server with multiple people.

Hosted mode adds Google sign-in, email invitations, progress per account and usage limits. Use a Linux host with Docker, [gVisor](https://gvisor.dev) registered as the `runsc` Docker runtime, uv, Python 3.12, Node.js and npm. Put an HTTPS reverse proxy in front of a single API process. The API serves the built frontend and keeps live notebook state in memory.

## Build and check the worker

Run from the repository root. Rebuild the image after updates. Use an isolated environment for sandbox tests with no active learners.

```sh
(cd frontend && npm ci && npm run build)
(cd backend && uv sync --locked --extra dev --python 3.12)
sh deploy/build-sandbox.sh
(cd backend && CIRCUIT_SANDBOX=docker uv run --locked --extra dev pytest tests/test_sandbox.py)
```

Run the sandbox tests on the target host before inviting anyone. The local app and ordinary test suite do not verify this isolation.

## Configure the service

Set the following variables in the API service environment. Keep credentials out of the repository. Configure a Google OAuth web client with the exact redirect URL `https://your-host/api/auth/callback`.

| Variable | Value |
|---|---|
| `CIRCUIT_HOSTED` | `1` enables accounts, limits and startup checks |
| `CIRCUIT_SANDBOX` | `docker` is required in hosted mode |
| `CIRCUIT_PUBLIC_URL` | The public HTTPS origin without a path, such as `https://lab.example.com` |
| `CIRCUIT_GOOGLE_CLIENT_ID`, `CIRCUIT_GOOGLE_CLIENT_SECRET` | Credentials for the Google OAuth client |
| `CIRCUIT_DB_PATH` | Optional absolute path for persistent SQLite storage. Use the same path for administration commands. |
| `CIRCUIT_MAX_NOTEBOOKS`, `CIRCUIT_MAX_JOBS`, `CIRCUIT_MAX_GRADES` | Server limits for open notebooks, simultaneous runs and simultaneous grading. Defaults are 10, 4 and 2. |
| `CIRCUIT_SANDBOX_MEMORY`, `CIRCUIT_TIME_SCALE` | Per-container memory and execution time multiplier. Defaults are `1g` and `1`. |
| `CIRCUIT_SANDBOX_SPARES` | Number of learner containers to keep ready. Defaults to 3. |

Each open notebook uses about 560 MB and each ready container about 340 MB, so plan on 12 GB of memory for ten notebooks. On an 8 GB server, set `CIRCUIT_MAX_NOTEBOOKS` to 6. When memory runs low the server refuses new work and tells the learner to try again.

Start the API in that environment.

```sh
cd backend
uv run --locked uvicorn circuit_api.main:app --host 127.0.0.1 --port 8000
```

Confirm that the public `/api/me` endpoint reports `"hosted":true` and an anonymous browser sees the sign-in screen. Keep the local runner private. If the hosted startup check fails, fix the configuration or runtime before sharing the server.

## Manage access

Run the admin CLI from `backend` with the service's database settings. For example, `uv run --locked python -m circuit_api.admin invite ada@example.com` adds an address to the invite list. Replace the example address with the intended account.

| Command | Effect |
|---|---|
| `list` | Show invitations and usage |
| `uninvite EMAIL` | Sign the person out and keep their work |
| `backup FOLDER` | Write a database backup |
| `delete EMAIL` | Remove the account, code and progress. Earlier backups still retain the data. |

## Limits

The worker configuration runs learner code inside containers with network access disabled, a read-only root filesystem and process and memory limits. The API needs Docker access, which gives it extensive control over the host. Protect the API process and its credentials accordingly.

Some results originate in the learner process. Treat scores as learning feedback. They are unsuitable as tamper-proof credentials. For the invitation and account-separation browser test, see [the test guide](WORKSPACE.md#tests).
