# Palindrome Machine reassessment

> Written before the open investigation existed. Its first remaining problem, unproven transfer, is now addressed by the Center Problem and a [revised pilot](pilot/PROTOCOL.md) that replaces the protocol below. The pilot has not been run.

## Verdict

Keep this as a guided research mission. The opening now asks a question the learner can investigate immediately. The later stages require a causal prediction that can fail even when every numerical implementation is right. Completing this guided protocol still leaves an open question about whether learners can design their own.

The comparison point is the [review of dc5d23f](PALINDROME_PRODUCT_REVIEW.md). Testing used the shipped checkpoint, temporary SQLite databases and real Chrome, FastAPI and Python workers. The test journeys use authored scripts, including a worked solution. No human learner study has taken place.

## What changed when I tried it

| Earlier problem | Observed behavior after the changes |
|---|---|
| Perfect first-run accuracy concealed the interesting failure. | The first Run produces +6.57, +6.81 and −11.52. An empty pair scores zero. A novel matched pair unlocks the next step. |
| An edit could submit stale source. | Editing changes the action to Run & submit. Chrome submitted the new source, rendered a Matplotlib plot and restored the previous draft after journal comparison. |
| An ablation event and generic tensor exercises stood in for an account. | Both siblings are ablated. The same head is followed through QK, OV, mixed writes and transfers. A last-block content write with no effect can serve as a control. It earns partial measurement credit as a primary route. |
| The grader accepted the same explanation twice and reused final examples. | Identical accounts and self-comparisons fail. Correct code plus a reversed prediction reached 85/100. Reopening step five and recording a revised prediction led to 100/100 on a second set of 36 prefixes. |
| The walkthrough disappeared after refresh. | Both the assisted and independently completed journeys reopened the rendered investigation and worked Python. The assisted flag persisted. |

## What the experiment taught me

The historical validation result remains 989/1,000. Across all 19,264 right-side single substitutions of palindromes of lengths 3–6, the rejection rates were 99.93% for the generator's first alternative and 74.88% for the remaining substitutions. This distribution shift justifies a mission built around mistakes. It does not identify a cause in training.

On 36 conditioned longer prefixes, L0H0 had a mean pattern-only shift of −16.21 logits and a values-only shift of −0.45. L1H0 had shifts of −0.02 and +0.98. Taking absolute values per example separates relative magnitude from movement toward one label. Tests accept both a pattern-dominated and a value-dominated explanation when the associated forecasts hold. Two successful comparisons do not locate the entire circuit.

The [plain Python follow-up](research/transfer_lab.py) moved the edit inward. The relative ordering of L0H0 and L0H2 persisted on 54 eligible families out of 60. However, L0H0 shifted correct controls by +8.70 logits on average and mistaken cases by −6.47. A relative advantage can coexist with substantial disruption. The grader now flags large control shifts and introduced errors. See the [walkthrough](research/PALINDROME_REFERENCE_INVESTIGATION.md) for definitions and caveats.

## Validation

- 36 backend tests passed, including a full six-stage API journey, alternative heads, incorrect tensor arithmetic, fabricated effects, broad destruction, final-state copying and incorrect forecasts. A Starlette test client deprecation warning remains.
- Two scripted Chrome journeys passed. Also inspected the initial workspace at 1440 × 900, 1280 × 720 and 390 × 844. The full mobile coding journey remains untested.
- Four consecutive starter runs via localhost took 0.86, 0.83, 0.91 and 0.90 seconds. A plot took 0.89 seconds. A deliberate assertion showed the failing source line. These are local observations, with no guarantee on another machine.
- The TypeScript and Vite production build passed. The locally bundled Monaco editor contributes to a large initial chunk (about 3.09 MB minified). Keep the fresh-process model for the pilot and measure interruption before prioritizing kernel persistence.

Run backend checks and reproduce the analysis from the backend directory.

```sh
uv run pytest -q
uv run python ../docs/research/palindrome_audit.py
uv run python ../docs/research/palindrome_experiments.py
uv run python ../docs/research/transfer_lab.py
uv run python ../docs/research/transfer_check.py
```

Start the local API and Vite as in the README. From the frontend directory with Google Chrome installed, run the following. The browser creates separate local sessions. A second API using a temporary CIRCUIT_DB_PATH can be selected via TEST_API.

```sh
npm run build
node journey.mjs
```

## Remaining problems, in priority order

1. **Transfer is unproven.** The app still specifies the statistic, site and intervention family. Test unaided generalization before adding another mission. The pilot below is ready.
2. **The defense needs calibration.** Magnitude and uncertainty thresholds are teaching heuristics. In the worked comparison, developmental and longer-prefix effects differ substantially. The gap for L0H0 against L0H2 was around −26.6 logits in development and −11.38 in the first transfer cohort. Blind extrapolation can fail. A learner may revise after seeing the outcome. Preserve attempt counts and interpret later passes as revised forecasts. An opposite-sign rival does not cover every plausible alternative. Prose is retained for discussion and receives no semantic grade.
3. **The tests verify a narrow causal question.** They do not establish selective repair across unrelated capabilities, path completeness, an MLP explanation or an algorithm for all lengths. A sensible next scientific extension would test downstream mediation, using the observed control damage to choose a meaningful contrast.
4. **Local execution remains trusted.** The reference calculation and learner functions have separate model instances and processes. Local files remain accessible under the same account. Do not expose the runner to strangers. Use supervised trusted workstations or isolate the runner before any external pilot.

## Unaided pilot protocol

Recruit five volunteers who know Python and basic PyTorch. Use a fresh local session for each. Ask them to investigate the first discrepancy in their own words, then complete the mission. Record the first independent edit, first invalid submission, confusing feedback, hint use, explicit reveal, revisions, and where assistance was necessary. Do not suggest a head. Withhold the reference and instructor check until the transfer attempt is over.

Give each learner only the model implementation, checkpoint, data generator and `transfer_lab.py` in a normal Python environment. They may inspect the model and use ordinary PyTorch documentation. Ask them to investigate one further effect. Count a transfer success when all four are present without coaching.

- A matched test with a justified control and a denominator.
- A signed prediction recorded before running the intervention.
- An executable intervention with measured effects on both groups.
- A defensible limitation, including a result that would weaken the claim.

Record one row per learner with session alias, assistance, each criterion, and the first point of confusion. Leave missing observations unscored. The proposed decision rule is four of five independently meeting all four criteria. This is a small product pilot. It cannot estimate a population learning rate. If the gate fails, revise the step that required assistance before expanding the library.
