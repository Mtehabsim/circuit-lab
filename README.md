# CircuitLab

Practice mechanistic interpretability by writing Python experiments on small trained transformers. Start by finding where an attention head looks. Then change what it writes and measure whether the prediction changes.

**Setting up with a coding agent?** Copy this prompt into your agent.

> Clone https://github.com/Mtehabsim/circuit-lab.git if needed. Read CLAUDE.md in the repository and set up CircuitLab locally. Start both servers, verify the first exercise runs, and give me the browser link. Leave the exercises unsolved.

The checkpoints are included and run on CPU. Local use needs no account, API key, Docker, GPU, or separate database.

## Run locally

Use macOS or Linux. On Windows, use WSL for both servers. We recommend Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Node.js](https://nodejs.org/) 22 or newer with npm. The commands below use Python 3.12, which uv can install for you.

```sh
git clone https://github.com/Mtehabsim/circuit-lab.git
cd circuit-lab
```

Start each terminal in the repository root. Leave both running while you work.

**Terminal 1 — Python API**

```sh
cd backend
uv sync --locked --extra dev --python 3.12
uv run --locked --extra dev python -c "import matplotlib.pyplot, transformer_lens"
uv run --locked --extra dev uvicorn circuit_api.main:app --host 127.0.0.1 --port 8000
```

The first install downloads PyTorch and other dependencies. The import check gives them time to initialize before the first timed exercise. Wait for `Application startup complete`.

**Terminal 2 — Web app**

```sh
cd frontend
npm ci
npm run dev -- --port 5173 --strictPort
```

Open **[CircuitLab](http://127.0.0.1:5173/)**. For future sessions, run just the last command in each directory. Stop each server with Ctrl+C.

> **Local execution runs Python with your computer’s permissions.** Run only code you trust. Keep both servers on loopback. For a shared server, read the [hosting guide](docs/HOSTING.md).

## Your first experiment

1. Open [Inspect an Attention Head](http://127.0.0.1:5173/#problem/inside-transformer) and click **Run all fresh**. You can run the starter before writing any code.
2. Look for `Layers and heads 2 10`. The attention tensor has shape `[1, 10, 3, 3]` and the head outputs have shape `[1, 3, 10, 40]`. The prompt to replace `pass` means the starter ran successfully.
3. Implement `read_head` to return the two tables for one head. **Learn** shows cache and hook examples. **Python API** explains each tensor axis.
4. Use **Run cell** (Shift+Enter) to try an idea. **Submit** checks your function in a fresh process on new inputs. Return the requested values even if you also print them.

Your drafts and progress are linked to your browser session and the local SQLite database. Use the same browser profile and address when you return.

## What to try next

| Where | What you'll practice |
|---|---|
| Eight Foundations exercises | Inspect attention with TransformerLens, ablate heads, reconstruct their outputs and patch activations. |
| [The Palindrome Machine](http://127.0.0.1:5173/#guided) | Investigate why a classifier makes mistakes and test a prediction on new examples. |
| [The Center Problem](http://127.0.0.1:5173/#center) | Design your own controlled experiment and compare two explanations. |

## If something goes wrong

- **The page opens but the problems don’t load.** Check [API health through the web app](http://127.0.0.1:5173/api/health). Look for `"status":"ok"`. If it fails, check the API terminal. The web app expects port 8000.
- **The first cell times out.** Let the import check finish and retry **Run all fresh**. On slower machines, start the API with `CIRCUIT_TIME_SCALE=2` before the `uv run` command to double the execution limits.
- **The app asks for Google sign-in.** Local mode needs no credentials. Check that you started the local API with `CIRCUIT_HOSTED` and `CIRCUIT_SANDBOX` unset.

See the [workspace and grading guide](docs/WORKSPACE.md) for notebook controls, TransformerLens examples and research criteria. The [curriculum map](docs/ARENA_SKILL_COVERAGE.md) explains how these original exercises relate to ARENA. [CLAUDE.md](CLAUDE.md) covers setup checks and development commands.
