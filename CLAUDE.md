# CircuitLab agent guide

For a setup request, get the learner to a working local exercise. Leave both servers running and return the verified URL. Do not solve, submit or reveal a challenge in the learner’s session.

## Local setup

Run commands from the repository root unless a directory is specified. Use a macOS or Linux shell, or WSL on Windows. Keep both services in the same environment.

1. Check `git status --short --branch`, `uv --version`, `node --version` and `npm --version`. Use Python 3.12 via uv and Node.js 22+ with npm. A fresh clone of the default branch contains the checkpoints. No training, external weights, API keys, Docker, Google sign-in or database server are needed.
2. Use the local defaults in a clean shell. Leave `CIRCUIT_HOSTED` and `CIRCUIT_SANDBOX` unset. Local learner Python has the current user's permissions. Keep the API and Vite bound to 127.0.0.1. Never expose the local runner through a public tunnel or a shared network.
3. Check ports 8000 and 5173. Vite proxies `/api` to port 8000 in `frontend/vite.config.ts`. If both services are healthy and running from this checkout, skip to verification. If another app owns a port, report the conflict before stopping anything.
4. Install from the lockfiles. The import check runs outside the time limit for learner code. It can take a while on a fresh installation.

```sh
(cd backend && uv sync --locked --extra dev --python 3.12)
(cd backend && uv run --locked --extra dev python -c "import matplotlib.pyplot, transformer_lens")
(cd frontend && npm ci)
```

5. Start each missing service in its own long-running terminal session from the root. Wait for Uvicorn to finish starting before checking the web app.

```sh
cd backend
uv run --locked --extra dev uvicorn circuit_api.main:app --host 127.0.0.1 --port 8000
```

```sh
cd frontend
npm run dev -- --port 5173 --strictPort
```

## Verify before handing off

Check the API directly and through Vite. Expect `status` to be `ok` and `hosted` to be `false`. A 404 from `/api/me` can indicate an older API still running on port 8000.

```sh
curl -fsS http://127.0.0.1:8000/api/health
curl -fsS http://127.0.0.1:5173/api/me
```

Run the public starter in a separate session from the repository root. This exercises Vite, the API, the Python worker, TransformerLens and the bundled checkpoint without changing the learner’s progress. An HTTP 200 alone can still contain a Python error.

```sh
cd backend
uv run --locked --extra dev python - <<'PY'
import uuid
import httpx

with httpx.Client(base_url="http://127.0.0.1:5173/api/", timeout=90) as client:
    assert client.get("me").raise_for_status().json()["hosted"] is False
    slug = "inside-transformer"
    problem = client.get(f"challenges/{slug}").raise_for_status().json()
    run = client.post("runs", json={
        "session_id": str(uuid.uuid4()),
        "challenge_id": slug,
        "source": problem["starter_code"],
    }).raise_for_status().json()
    assert run["status"] == "complete", run.get("traceback") or run.get("error")
    print(run["stdout"])
    assert "Layers and heads 2 10" in run["stdout"]
    assert "[1, 10, 3, 3]" in run["stdout"] and "[1, 3, 10, 40]" in run["stdout"]
PY
```

The message about replacing `pass` is expected. If the first run times out, retry after the imports finish. For persistent startup timeouts on a slow computer, use `CIRCUIT_TIME_SCALE=2` on the local API command and rerun the check. If browser access is available, open the exercise and verify the editor loads. Give the learner [the first exercise](http://127.0.0.1:5173/#problem/inside-transformer) and tell them to select **Run all fresh**.

## Working on the code

- Keep the learner’s work intact. Local progress uses browser storage and `var/circuit.sqlite3`. Restarting the API clears live Python variables. Use a separate `CIRCUIT_DB_PATH` for manual QA.
- The React and Monaco workspace is in `frontend/src/`. Vite serves it locally. FastAPI starts in `backend/circuit_api/main.py`. The application launches Python workers from `worker/`.
- Foundations definitions start in `backend/circuit_api/foundations.py`. `lens.py` converts bundled checkpoints for TransformerLens. `foundation_grader.py` builds comparison values with the independent PyTorch implementation. Keep learner execution and grading separate.
- For research missions, see `palindrome_research.py` and `investigation.py`. Preserve the distinction between a measured intervention and an interpretation. Keep reference answers out of public lesson data.
- Keep setup separate from deployment. Follow [the hosting guide](docs/HOSTING.md) only for explicit hosting requests. Local test results cannot verify Docker and gVisor isolation.

## Optional development checks

Run these from the root when relevant to a change. The focused test exercises a real starter, a failing submission and a passing submission in a test database.

```sh
(cd backend && uv run --locked --extra dev pytest -q 'tests/test_foundations.py::test_public_starter_and_held_out_solution[inside-transformer]')
(cd backend && uv run --locked --extra dev pytest -q)
(cd frontend && npm run build)
```

For browser checks, see [the test guide](docs/WORKSPACE.md#tests). Keep the pinned dependency files and trained checkpoints unchanged during setup.
