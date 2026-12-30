# CircuitLab migration and release status

## Existing architecture retained

The React/TypeScript/Monaco editor, FastAPI API, SQLite drafts/history, JSON challenge configuration, PyTorch model adapter, worker/grader subprocesses, output/time bounds, and original trained Palindrome checkpoint remain. The older hand-designed circuit challenges remain archived. The home page lists eight Foundations exercises and two research missions. The exact-ID grader has been replaced for this mission with staged Python-function checks and independent intervention replay.

## Palindrome mission: implemented

- Independently authored data generation, training code, checkpoint, and provenance.
- Real model access to weights and activation tensors; `run_with_cache()` reuses the forward trace.
- Python Run/Submit separation, generated figures, tracebacks, and local research journal with run comparison.
- Six gated milestones with 100 total points; head localization and ablation alone cap at 40.
- A separate process executes learner functions. The grader independently computes grouped errors, attention contrasts, paired ablations, QK and OV changes, and signed transfers against real checkpoint traces. It tests a recorded forecast on disjoint longer prefixes.
- Final EOS residual replacement is explicitly treated as decision localization; it cannot pass the upstream patch milestone.
- Reference walkthrough and measurement script report both findings and unresolved mechanism questions.
- Reference explanation is removed from the learner-run worker payload and is returned only after all milestones pass or explicit reveal. Reveal marks the mission as revealed rather than independently completed.
- API route, shortcut/false-evidence tests, full milestone journey simulation, and production frontend build pass.

## Open investigation: implemented

- `hooks.py` runs the model with edits at any activation. `investigation.py` audits and grades designs. `investigation_api.py` stores commitments before measurement.
- Four packaged replicas with digests and provenance. Sessions are assigned one and can move to another.
- The backend suite covers confounded, copied, empty, irreproducible and tampering experiments. `frontend/journey.mjs` covers both missions in Chrome.

## TransformerLens migration

Foundations learners use TransformerLens directly. The CPU conversion preserves learned projections, block normalization, the linear readout and the letter vocabulary. The input-only padding row lets researchers work with batches. The grader builds expected tensors independently with the training implementation. The guided and open classifiers retain the original adapter alongside a TransformerLens copy at `model.lens`. The Center Problem records supported named forward edits in the original replay layout. See [the hook and cache example](WORKSPACE.md#working-with-transformerlens).

## Current limitations and follow-up

- Run cell shares variables in a local notebook session. Run all fresh and submissions start from a clean state. The journal saves code and results separately from live objects.
- This checkpoint has not been fully reverse-engineered. Early mirrored QK sensitivity, MLP contribution, interaction, and patch evidence are measured; semantic QK decomposition and a complete causal path remain unestablished.
- The learner function runs in a bounded subprocess separate from the reference calculation. It receives evaluation inputs. The subprocess is not an OS security boundary; a determined local user can inspect accessible files or process state. Do not expose this setup to public or untrusted users. A hosted version needs OS/container isolation, a restricted filesystem/network, resource and concurrency limits, and grading assets separated from learner execution.
- Complete the [unaided transfer pilot](PALINDROME_REASSESSMENT.md) before expanding. Subsequent models need separate training provenance and investigation of the actual learned checkpoint.

## Source and content boundary

ARENA's public curriculum is a reference for research skills. CircuitLab's wording, generated dataset, model, tests, grader, and reference analysis are original. Read [`ARENA_SKILL_COVERAGE.md`](ARENA_SKILL_COVERAGE.md) and the linked [materials-use policy](https://www.arena.education/using-our-materials) before any future use of ARENA assets.
