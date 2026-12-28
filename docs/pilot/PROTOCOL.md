# Learner pilot

Status: **not run yet**. No learner has used CircuitLab under observation. Everything here is preparation.

The question is whether people who finish both missions can investigate an unfamiliar machine without CircuitLab.

## Who and when

Recruit five people who write Python and know basic PyTorch. Note what interpretability work each has done before. Run one person first, fix what blocks them, then run the other four without changing the product.

Plan about six hours per person over two or three days. The runner executes code with your permissions, so use your own machine or a supervised one.

## Before and after

Someone who could already do this would pass any test afterwards. So each person does one kit before the missions and the other kit after.

```sh
cd backend
uv run python ../docs/pilot/make_kits.py --output var/pilot
uv run python -I ../docs/pilot/verify_kits.py var/pilot
```

| Person | Before | After |
|---|---|---|
| 1, 3, 5 | kit-1 | kit-2 |
| 2, 4 | kit-2 | kit-1 |

Copy a single kit folder to a plain Python environment with PyTorch, NumPy and Matplotlib. The command prints each machine's blind spot, so run it where learners cannot see the output. The second command independently checks every CSV label and saved verdict against the standalone model. This preflight measures reproducibility only. The kits contain no helpers and no procedure. Allow 60 minutes each.

## Observer rules

- Say only “What are you thinking?” or “What would you do if I were not here?”
- If someone is stuck for ten minutes, give the smallest help that unblocks them and write down exactly what you said.
- Do not name a head, an intervention, a control or a statistic.
- During the missions, note the first commit, every unresolved or uncontrolled result, prompts opened, debrief opened early, and each moment of confusion with the interface.

## Scoring each kit

Two people score separately from the code and the written page, without knowing which kit came first. Mark a skill only when it happened without help.

| Skill | Counts when |
|---|---|
| Characterize | States when the machine is wrong, with counts and denominators. |
| Inspect | Reads an internal activation and connects it to the behavior. |
| Hypothesize | States an explanation that a described result would contradict, before seeing that result. |
| Control | Compares against a case that shares everything except the factor in question. |
| Intervene | Changes an activation and reports the effect on several cases. |
| Update | Reports a result that did not fit and changes something because of it. |
| Limit | Names a specific limit of the evidence, beyond “more data is needed”. |

Copy `results.csv` for the records. Leave a cell empty if you could not observe it.

## Decision

Continue to new missions if at least four of five people show six or more skills in the kit they did **after**, and at least three of them gained two or more skills compared with **before**.

If that fails, change the step that people needed help with, then repeat with new people. These five people cannot estimate how often learners succeed in general. Four successes out of five is compatible with a true rate anywhere from about 30% to 99%.

## Questions this pilot should answer about the product

1. Does anyone stop at the jump from the guided mission to the open one? If two or more do, add an intermediate section that gives the question and criteria but no procedure.
2. Can people tell which Python variables are live? Record confusion between running one cell, rerunning a script and submitting for fresh replay.
3. Do people read the confound report and change their design, or only chase the score?
4. Are the thresholds fair? Look at every result marked unresolved, uncontrolled or too broad, and ask the learner if they agree.
