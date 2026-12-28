# CircuitLab product review and improvement plan

Reviewed main at dc5d23f. The target learner knows Python and basic PyTorch and wants to learn how to design experiments on an unfamiliar transformer. I tested the local UI in Chrome at 1440 × 900, used a temporary database for API submissions, ran the backend suite and probed the packaged model. This is an expert review, not a usability study with learners.

## Product decision

Keep one checkpoint, the Python workspace, real figures, SQLite history and separate Run and Submit actions. Make the unit of progress a claim that survives a new test. Right now five function implementations, a recorded event and a supplied prediction can stand in for a scientific conclusion. A careful researcher and someone following the starter can end up with the same transcript.

Start the next version with a real puzzle from this checkpoint.

> The machine accepts DAD and DAE. It rejects DAG. Both edits break the palindrome in the same place. Can you predict another mistake and show which internal computation changes the result?

Show the three strings, true labels and a runnable six-line margin probe. Let the learner discover the pattern across substitutions before introducing heads. Keep the specific component results below in the instructor material.

## Evidence from the review

### The data generator supplies a clue

The hard-negative branch of backend/circuit_api/palindrome.py picks the first different alphabet symbol. It replaces A with B and everything else with A. Training also includes random negatives. The reference probe and private patch generator repeat the first-different rule. The reported 98.9% validation accuracy describes that training distribution. It cannot tell us how the classifier handles arbitrary changes to a mirrored pair.

I enumerated every palindrome over A–H of lengths 3–6, each mirrored pair, and each of the seven possible replacements on its right side. The table measures the fraction of negative examples correctly rejected. The same original strings and positions occur in each column.

| Length | First different symbol | Other six symbols |
|---|---:|---:|
| 3 | 64/64 | 379/384 |
| 4 | 128/128 | 516/768 |
| 5 | 1,024/1,024 | 5,301/6,144 |
| 6 | 1,534/1,536 | 6,168/9,216 |
| All | 2,750/2,752 (99.93%) | 12,364/16,512 (74.88%) |

This is an exhaustive diagnostic for those short strings. It includes possible training examples. It gives more weight to longer strings and says nothing directly about positive recall, left edits, longer lengths or how the effect arose during training. The gap motivates a hypothesis about symbol identity. Other factors include repetition and position. A causal claim about the training procedure would need controlled retraining across seeds.

### A promising observation fails to generalize cleanly

The signed margin is the EOS palindrome logit minus the other logit. DAD scores +6.57, DAE +6.81 and DAG −11.52. Patching L0H1's output at the final content token from DAG into DAE moves the margin to −17.11. The reverse patch takes DAG to +6.01. Both strings are negatives, so the true label stays fixed.

I swept all ordered pairs of distinct three-letter negatives sharing the first two characters. The following counts are changes in the receiver's predicted class after transferring an output from the donor at that same token. All numbers come from the shipped weights.

| Receiver and donor predictions | Pairs | L0H0 | L0H1 | L0H2 | L0H3 |
|---|---:|---:|---:|---:|---:|
| Accepted, rejected | 30 | 20 | 15 | 6 | 0 |
| Rejected, accepted | 30 | 5 | 9 | 0 | 0 |
| Rejected, rejected | 2,628 | 93 | 67 | 18 | 148 |

The 30 repair attempts reuse just five mistaken receivers. These are dependent observations. No pair had two accepted strings. A dramatic two-way example motivates a mechanism, while the population shows that effect direction, candidate choice and controls matter. A head can fix some errors and create others. This does not establish how that head encodes the distinction. Extend across prefixes and lengths before setting any grading thresholds.

Reproduce both tables from the backend directory with `.venv/bin/python ../docs/research/palindrome_audit.py`. The audit only loads the packaged checkpoint.

### Where the current experience loses the learner

| Finding | Consequence | Source |
|---|---|---|
| The starter supplies L0H0, L0H2, greater and rare. I used the test suite's correct function implementations, recorded one public ablation and supplied the same sentence for both hypotheses. One run submitted to all six API stages scored 10 → 25 → 40 → 65 → 85 → 100. | The functions still require work. The final judgment requires no discovery. Making prose validation stricter would miss the problem. | challenges/palindrome-machine.json starter_code, grader.py grade_palindrome |
| Stage 3 accepts one matching event for a two-component set. It measures hidden accuracy loss without the advertised component comparison. Stage 4 awards 25 points for two generic operations. | A student can implement transformer arithmetic without learning what these weights do. | grader.py and palindrome_research.py |
| An earlier position in a causal model is unchanged by a later edit. The patch control is an identity check by construction. Both signs of movement count. | A zero control helps debug indexing. It cannot distinguish mirror matching from same-symbol retrieval. | palindrome_research.py _make_patch_pairs, _test_patch_experiment |
| All 12 stage-five pairs recur in the 32 defense pairs. Of those 32 edits, 29 use A and three use B. Both predictions must already be correct. Even the same component can be used as its own alternative. | The final test excludes the behavior most worth explaining. | palindrome_research.py and grader.py _compare_patch_hypotheses |
| The first screen shows several TODOs and a one-mission sidebar. The first run prints 24/24 and enough tensor shapes to push the plot below the fold. Submitting the starter shows a green tick beside NotImplementedError. | Neither the question nor feedback helps decide what to try next. | frontend/src/App.tsx, starter_code |
| Submit uses the last run ID after the editor changes. The UI discards detailed checks. Reveal showed a file path and was disabled after refresh. The anonymous ID lives in sessionStorage. | It is easy to grade stale work, miss the measured results or lose access to past progress when a tab closes. | frontend/src/App.tsx, backend/circuit_api/main.py |
| The walkthrough reports 5,000 examples and 45 epochs. The checkpoint record and training CLI say 10,000 and 80. The QK script filters 600 draws down to 296 positives. Short strings may have fewer mismatches than a probe's name claims. | The reference is teaching precision while reporting the wrong denominators. | docs/research, checkpoint provenance, train_palindrome.py |

## Ordered implementation plan

### 1. Establish a trustworthy baseline

- Freeze and hash the current checkpoint. Keep the original validation set as a named benchmark. Generate a separate diagnostic set balanced across symbols, side of edit, position, length, repeated characters and true label. Preserve model mistakes. For fixed-number mismatch tests only sample eligible lengths.
- Group by original palindrome and keep its variants together. Split public exploration, development and final evaluation with disjoint groups. Check actual strings for overlap. Report exposure to the training set separately. Reserve fresh prefixes and longer inputs within the training range for transfer. Keep lengths 13–16 exploratory.
- Generate reference tables, counts and training settings from the provenance and measured results. Record seeds. Add tests for class balance, mismatch counts, substitution coverage, disjoint sets and hidden-pair reuse.

**Exit** — Anyone can reproduce the two audit tables and tell which generalization claim each set supports. No change to the model is required.

### 2. Ship the first ten minutes as a complete experience

- Reclaim the single-mission sidebar. Put the current question, examples, one visible success criterion and persistent hints on the left. Give the editor and resizable output area the remaining space. Move API details and future milestones behind disclosure controls. Remove dead buttons.
- Begin with the three strings above and code that prints predictions and margins. Ask the learner to vary one symbol and find a new false positive alongside a matched correctly rejected example. The grader validates the labels, positions, model predictions and novelty. Return one concrete failure reason when a pair is invalid.
- Bind submissions to a source snapshot. Show when the draft differs and offer Run and submit. Show the tested code, signed effects, counts, controls and one next experiment. Give failures their own visual state. Store progress across browser restarts, make restoring a run non-destructive and let learners reopen the full gated walkthrough.

**Exit** — A fresh browser can discover a new pair, see feedback, revise code, reload and compare two runs without losing the original. Empty submissions do not reveal answers. Explicit reveal opens the actual walkthrough and keeps the assisted status.

### 3. Make the remaining work test a connected explanation

| Research step | Learner code | What earns progress |
|---|---|---|
| Characterize | Compute error rates by symbol and length with denominators. | Correct counts on unseen groups, including both correct predictions and mistakes. |
| Propose | Compare mirror attention with an equally visible same-symbol distractor. Hold token identity or position fixed. | Correct paired statistic and a prediction on a different group. Allow other explicit controls with a replayable comparison. |
| Explain a local computation | From embeddings, positions, actual LayerNorm and weights, predict a QK score change or an OV write under a substitution. | Agree with measured changes on unseen substitutions. Make generic tensor arithmetic a practice check. |
| Intervene | Transfer a candidate output in both directions, then test a different donor matched on prefix and label. | Replay signed margin changes, repairs and new errors. Require a real comparison. Keep the earlier-position patch as a sanity check. |
| Defend | Commit a directional prediction and a competing quantitative prediction before final evaluation. State what would falsify each. | Compare both predictions with fresh outcomes on a locked split. Require distinct predictions and report uncertainty. Support negative findings and revision on new cases. |

Carry the candidate, position convention, controls and tested effect forward as one experiment record. Permit a hypothesis change with a new record. Reject self-comparisons and incomplete intervention records. Keep prose qualitative. Decide numerical tolerances using independent pilot runs, then freeze them. Avoid rewarding confidence when the sample cannot distinguish the predictions.

**Exit** — The previous 100-point shortcut cannot finish the defense. A valid alternative route can. A correct measurement that refutes the learner's hypothesis earns measurement credit and prompts revision. The final record states exactly which claims survived.

### 4. Prove transfer before expanding

- Add browser tests for stale submissions, hints, failure feedback, history, reveal and reopening the walkthrough. Exercise the full API with the real worker. Keep the shortcut case as a regression test.
- Watch five target learners work unaided. After the guided case, give them an unseen set of prefixes and a plain Python file with the model. Ask for a new matched test, a signed prediction, an intervention and a limitation. A proposed pilot gate is four of five completing those steps without being told which head or helper to use. This is a product decision rule, not a population estimate.
- Keep the fresh-process runner for the pilot. Measure actual iteration delays before investing in persistent kernels. The local runner executes learner code with developer permissions. The grader also executes learner functions with the model used for comparison. Before public use, isolate execution, enforce resource limits and compute reference results in a separate trusted process with private inputs and immutable model state.

**Exit** — Learners can reproduce and challenge their own result outside the interface. Only then decide whether the next investment is more practice, faster execution or a second mission.
