# CircuitLab

CircuitLab is a code-first mechanistic interpretability research lab. A mission gives the learner a trained model and asks them to write Python experiments, inspect activations, test interventions, and submit a measurable causal claim.

The home page lists eight Foundations problems and two research missions in order of difficulty. Search by title or topic, filter by difficulty or progress, and bookmark problems for later. **The Palindrome Machine** guides the investigation. **The Center Problem** leaves the experimental design to you. Earlier toy challenges remain archived.

## Run locally

Requirements: Node.js 20+, Python 3.11+, and `uv`.

Start the API:

```sh
cd backend
uv sync --extra dev
uv run uvicorn circuit_api.main:app --reload --host 127.0.0.1 --port 8000
```

Start the frontend in another terminal:

```sh
cd frontend
npm install
npm run dev
```

Open the Vite address shown in the frontend terminal. In the editor, **Run** executes an ordinary Python research script in a fresh process. PyTorch, NumPy, Matplotlib, the model, tokenizer, public dataset, and replayable intervention helpers are available. Figures made by the script appear in run output. Start with Inspect an Attention Head and implement the named function in the editor. For the guided Palindrome Machine use the top-level `submission` dictionary and add each step’s requested functions to your script. Submit checks the current code. The grader imports definitions, imports and literal constants for replay. Exploration code stays in Run.

Each run is saved with its code, output, events, figures, and optional hypothesis/expected-result/notes in the research journal. You can restore a run or compare two runs side by side. Choose **Add a cell** from the editor’s ⋯ menu, or type a line starting with `# %%`, to divide the script. A script with several cells gets two buttons. **Run cell** (Shift+Enter) keeps variables from the cells you have run. **Run all fresh** clears them and runs every cell in order, stopping on errors. **Clear variables** is in the menu. Submissions always use a fresh process. Notebook variables also reset on reload, mission or checkpoint change, a guided data unlock or 15 minutes of inactivity. The local API keeps variables for four notebooks at once and replaces the longest idle one when a fifth starts, 20 seconds per guided cell, 60 per open cell and 1 MB of output. Memory checks are best effort on your own machine. Hosted mode has different limits, listed below.

Open **⋯ → Keyboard shortcuts** in the editor for the keys on your platform. Select lines and use Tab to indent or Shift+Tab to outdent. Cmd+/ (Ctrl+/ on Windows and Linux) toggles Python comments. Cmd+D (Ctrl+D) adds the next matching word to a multi-cursor edit. Press F1 for the command palette. From the editor with no selection, press Escape then Tab to move to the next control. The panel dividers move with the arrow keys.

The journal keeps code snapshots and cell outputs. Restoring a script does not restore Python objects. Use Run all fresh to rebuild them. The Center Problem keeps drafts, attempts and journal entries by checkpoint. **Record** shows individual tests with source revisions and allows exporting earlier checkpoints. Passing criteria persist even when a later prediction does worse. Earlier grading versions are archived and excluded from the updated score.

## Foundations

Open [Inspect an Attention Head](http://127.0.0.1:5173/#problem/inside-transformer) with both servers running. Choose **Run all fresh** to inspect the example. For `ABC`, read row 2, column 1 of the attention table. The weight is about 0.9034, so C gives B 90.34% of its attention. The second table has 40 numbers per letter. Those numbers are the head’s contribution to the model’s running representation.

- **Problem** gives the signature, parameter types, expected returns, worked examples and constraints. Expand the hints as needed.
- **Learn** introduces the concepts and lets you add a short experiment as a new cell. Try both a cache and a hook on the first problem.
- **Python API** documents tensor shapes, cache keys and hook sites.
- **Editorial** unlocks after a passing submission or an explicit reveal. It compares at least two implementations per problem. The first also reconstructs a head from its weights.

| Difficulty | Problems | Skills |
|---|---|---|
| Easy | Inspect an Attention Head, Previous Token, Attention Detective | Read tensors and write attention detectors |
| Medium | Zero Ablation, The Decoy, Follow the Value | Write a hook, test causality with logits and reconstruct OV writes |
| Hard | Repair the Prediction, Induction Circuit | Transfer activations and test a two-head dependency |

### Working with TransformerLens

All eight exercises supply a TransformerLens `HookedTransformer`. The backend pins TransformerLens 2.18.0 and converts the bundled weights on CPU. No model download is needed. Run this in a new [Previous Token](http://127.0.0.1:5173/#problem/previous-token) cell to compare two ways of collecting attention.

```python
from transformer_lens import utils

logits, cache = model.run_with_cache(dataset)
print(model.cfg.n_layers, model.cfg.n_heads)
print(cache["pattern", 0].shape)  # batch, head, destination, source
print(cache["result", 0].shape)   # batch, position, head, residual dimension

def see_pattern(patterns, hook):
    layer = hook.layer()
    torch.testing.assert_close(patterns, cache["pattern", layer])
    print(layer, patterns[0, :, 1, 0])  # Second letter looking at first, every head

hooks = [(utils.get_act_name("pattern", layer), see_pattern)
         for layer in range(model.cfg.n_layers)]
scores = model.run_with_hooks(dataset, fwd_hooks=hooks)
torch.testing.assert_close(scores, logits)
```

Each letter occupies one position starting at zero. There is no BOS. In mixed-length batches the tokenizer pads on the right with input-only ID 16. For string `i` with length `n`, use `patterns[i, :, :n, :n]`. Skip the first destination when measuring previous-token attention. Read-only hooks can return `None`. To intervene, return the changed tensor with its shape and dtype preserved.

The trained models use LayerNorm inside each block and a linear readout. The [TransformerLens subclasses](backend/circuit_api/lens.py) preserve that distinction for cache methods such as `logit_attrs`. Check a direct attribution by comparing `cache["resid_post", -1] @ model.W_U + model.b_U` with the logits.

If an older draft uses `model.get_attention` or an unbatched hook, save the work you want to keep and use **Load new starter** to see the updated example. Edited drafts are preserved during migration.

### Checkpoints and verification

These exercises use original two-layer, ten-head attention-only models with an A–P vocabulary. Copy training uses random length-16 strings with a previous-letter target. Induction training repeats a single cue at the end of otherwise distinct letters and predicts its first successor. Lengths range from 5 to 16. An auxiliary loss supervises attention routing, and we add a deliberate matched control to the copy model after optimization. These are teaching models. Their attention patterns do not establish what an unconstrained model would learn.

The public and transfer copy models each got 38,400 of 38,400 previous-letter predictions right on the training script's fresh draw. The induction models each got 2,560 of 2,560 continuations right. These results apply to the generators above. They do not cover ambiguous repeats or longer contexts. Seeds, sample counts and weight digests are stored beside each checkpoint. Rebuild the bundled files from `backend` with `uv run python -m circuit_api.train_foundations` and `uv run python -m circuit_api.train_foundations --transfer`.

Each submission replays the requested function on new samples, a head permutation, and a permuted second checkpoint. A separate process constructs reference tensors. Scores count matching calls, with full completion requiring all calls. Numerical checks verify results, without grading plotting style or claiming a unique explanation. The journal retains attempts. Early reveals stay marked Revealed. On your own machine these workers share your file permissions.

## The open investigation

The machine wrongly accepts many strings whose only mismatch sits near the center. The learner decides what to test. There are no suggested heads, interventions or starter solution.

Each session gets one of four replicas, trained with the same recipe and different seeds. They share an anomaly but differ in which heads matter and by how much. A forecast calibrated on one can fail on another.

Both research missions keep the original API for existing experiments. Use `model.lens` for a separate TransformerLens copy and `first_model.lens` for the comparison model in The Center Problem. Modifications to one copy stay local to that copy. The classifiers include BOS and EOS. For `logits, cache = model.lens.run_with_cache(text)`, read the two class scores at `logits[0, -1]`. In a right-padded batch use position `len(text) + 1` for each example.

1. **Explore** with `model.lens.run_with_hooks(text, fwd_hooks=hooks)`. Read or edit residuals, Q, K, V, attention scores and patterns, head outputs, neurons or MLP outputs.
2. **Design** `trial(model, rng)`, which returns two arms. Supply `fwd_hooks` with one callback per named TransformerLens site in each arm, or use the original `hooks` dictionary. See **Python API** for supported sites. `rehearse(trial)` reports how the arms differ without showing the result.
3. **Commit** a hypothesis, a rival and a predicted range for each. The script and predictions are saved before anything is measured.
4. **Test.** The learner's hooks run in a separate process that records the edited activations. The grader applies them to its own model on 40–60 distinct learner-generated pairs from a fresh seed. It never uses a number reported by learner code.
5. **Revise.** A fair test that refutes the hypothesis earns the same credit as one that supports it.

| Evidence | Points |
|---|---:|
| `predict(text)` beats a rule that only knows mismatch location | 15 |
| A sound, reproducible experiment | 5 |
| Arms that differ in exactly one respect | 10 |
| A resolved contrast between inputs | 15 |
| A resolved contrast between internal edits | 10 |
| Whether a later component carries an earlier effect | 15 |
| Reconstruct that sender’s activation change on unseen inputs | 15 |
| A narrow, correct forecast of a new design after a resolved test | 15 |

`predict(text)` runs without a model on 600 balanced cases repeated in shuffled order. Inconsistent predictions fail. Credit requires a positive lower bound on the paired gain over the best location threshold. For a directional contrast, the entire mean ±2 SE interval must exclude zero and fit in one forecast. These descriptive checks do not correct for repeated attempts or selection of examples.

A result counts as supported when its whole measured range (mean ± 2 standard errors) fits one prediction and excludes the other. This includes a prediction of little or no difference. Each prediction must make one claim: little or no difference (within ±5 logits), or a difference on one side of zero (up to 100). Wider ranges are returned untested. Causal credit also needs an edit that moves the margin by more than 1 logit.

The grader reconstructs donor rows, zero controls and downstream holds on its own checkpoint. A credited donor changes one letter at the mismatch. Keep the edited side, component and relative position fixed within each arm. For a pathway test, compare the identical copy with and without one downstream hold to the receiver baseline. The paired reduction in absolute effect must remain positive after subtracting two standard errors. Add `predict_activation(old, new, weights, sender)` to that script. A separate process receives normalized input prefixes and selected weights on 24 new center pairs and returns donor minus receiver at the sender. The Python API tab documents shapes. Arbitrary edits remain available for exploration.

The audit compares mismatch location, letters, length, starting verdict and the edit itself. It cannot see every confound, and the thresholds have not been calibrated with learners. Written explanations are not graded. The exported report ends with questions for a human reader.

**Export** saves the script, a Jupyter notebook that recreates the workspace, or the research report. The [debrief](docs/research/CENTER_REFERENCE.md) contains spoilers.

## Palindrome checkpoint

The checkpoint was trained from scratch on independently generated palindrome and non-palindrome sequences. Its training code, fixed seed/configuration, weights, and validation provenance are in `backend/circuit_api/palindrome.py` and `backend/circuit_api/checkpoints/`. It achieves 98.9% on the seeded generated validation sample, 100% on the fixed public sample, and 97.9% on the fixed hidden sample (lengths 3–12). An OOD probe at lengths 13–16 is about 50%, so those lengths are outside its supported range.

The mission verifies a frozen SHA-256 digest. Train a separate replica with the original settings using

```sh
cd backend
uv run python -m circuit_api.train_palindrome --output var/models/retrained.pt --epochs 80 --examples 10000 --seed 1729
```

The original benchmark underrepresents certain substitutions. On a controlled enumeration of short right-side edits, the model rejected 99.93% of negatives made with the generator’s preferred replacement and 74.88% of the remaining edits. The investigation starts with this gap. The checkpoint and the benchmark are unchanged.

| Step | Evidence | Points |
|---|---|---:|
| Discover | A novel false positive and a matched rejection | 10 |
| Characterize | Errors and denominators by observed symbol and length | 15 |
| Locate | Same-symbol attention contrast and paired head ablation | 15 |
| Explain | Reconstruct QK and OV changes, then isolate pattern and value effects | 20 |
| Falsify | Signed transfers in both directions and a control, across two heads | 20 |
| Defend | Predict relative transfer and which part of the write has more effect on longer prefixes | 20 |

The reference is available after completion or explicit reveal. Old run history stays in SQLite. Version 2 uses fresh milestone records as its tests have changed. A missed prediction with correct replay earns five points toward the last step. Reopening a step clears its active score and later scores while preserving the journal. A passing investigation supports a bounded comparison. It cannot establish a unique circuit or judge the accuracy of prose.

The worked solution is in this repository, so a perfect guided score shows completion, not independence. The open investigation and the [learner pilot](docs/pilot/PROTOCOL.md) exist to test that.

Read the [reassessment](docs/PALINDROME_REASSESSMENT.md) for test instructions and the outstanding learner pilot. The [reference investigation](docs/research/PALINDROME_REFERENCE_INVESTIGATION.md) contains spoilers and reproduction commands.

## Curriculum and ARENA reference

`docs/ARENA_SKILL_COVERAGE.md` maps ARENA's seven public Monthly Algorithmic Problems to future CircuitLab skills and verification. CircuitLab borrows the task category and educational inspiration, but distributes original challenge wording, generated data, model training code, checkpoints, tests, and research walkthroughs. It does not bundle ARENA notebooks, solutions, datasets, or pretrained checkpoints. Review ARENA's [materials-use policy](https://www.arena.education/using-our-materials) before organizing a program based on its materials; organizations are asked to request permission.

`docs/MIGRATION_PLAN.md` records the repository audit, completed work, remaining milestones, and release limits.

## Execution limits

On your own machine, learner Python runs in an ordinary process with time and output limits. It has your permissions and can read your files, including the hidden test files. Use it only for code you trust, and never put this mode online.

Hosted mode runs every notebook, run and graded script in its own container. [gVisor](https://gvisor.dev) keeps that container away from the server's kernel. It has no network, a read-only file system, limits on memory and processes, and no copy of the challenge files, worked solutions or database. Two limits remain:

- Some results come from the process running the learner's code, so a determined person could fake their own score. They cannot reach anyone else's work.
- The API needs permission to start containers, which is close to full control of the server. Learner code never gets it.

## Host it for invited people

Hosted mode adds Google sign-in, an invite list, saved progress per account and fair-use limits. It needs Linux with Docker and gVisor (`runsc`) registered as a Docker runtime. The server refuses to start if a setting is missing or the sandbox fails its check.

```sh
cd frontend && npm ci && npm run build && cd ..
sh deploy/build-sandbox.sh
cd backend && uv sync --frozen
uv run python -m circuit_api.admin invite ada@example.com
uv run uvicorn circuit_api.main:app --host 127.0.0.1 --port 8000
```

Run one API process only, because open notebooks live in its memory. Put a web server with HTTPS in front of it. Rebuild the image after every update.

| Setting | Meaning |
|---|---|
| `CIRCUIT_HOSTED=1` | Turns on accounts, limits and the startup checks |
| `CIRCUIT_SANDBOX=docker` | Required when hosted |
| `CIRCUIT_PUBLIC_URL` | The address people open, such as `https://lab.example.com` |
| `CIRCUIT_GOOGLE_CLIENT_ID`, `CIRCUIT_GOOGLE_CLIENT_SECRET` | From a Google OAuth web client. Its redirect address is the public address followed by `/api/auth/callback` |
| `CIRCUIT_DB_PATH` | Where the database lives |
| `CIRCUIT_MAX_NOTEBOOKS`, `CIRCUIT_MAX_JOBS` | Open notebooks (10) and runs at once (4) across the server |
| `CIRCUIT_SANDBOX_MEMORY`, `CIRCUIT_TIME_SCALE` | Memory for each container (`1g`) and a multiplier for every time limit (1) |

Look after it from `backend` with `uv run python -m circuit_api.admin`, followed by `invite`, `uninvite`, `list`, `delete` or `backup FOLDER`. Uninviting someone signs them out and keeps their work. Deleting removes their account, code and progress, but not from earlier backups.

Before inviting anyone, run the attack tests on that server with `CIRCUIT_SANDBOX=docker uv run --extra dev pytest tests/test_sandbox.py`.

## Tests

Run backend tests with `cd backend && uv run pytest`. The sandbox tests are skipped unless `CIRCUIT_SANDBOX=docker` is set. Build the frontend with `cd frontend && npm run build`.

With both servers running, use these in `frontend`. The first three support `TEST_API` for an API running against a separate `CIRCUIT_DB_PATH` database.

- `node practice-journey.mjs` checks draft migration, cache and hook submissions, mobile tabs and editorial access in Chrome.
- `node journey.mjs` checks the problem list, Previous Token and both research workspaces.
- `node editor-journey.mjs` checks keyboard editing, focus navigation, search and Shift+Enter cell execution.
- `node hosted-journey.mjs` checks sign-in, invitations and separation between two accounts on a hosted server. It signs in through `backend/tests/fake_google.py`.
