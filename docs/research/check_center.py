"""Reproduce the open grader smoke test from backend. Contains spoilers.

These designs were explored on trial seed 7. The replay uses other cases.
This tests reachability of the criteria, not a learner's independence.
"""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
from circuit_api.investigation import credit, grade_behavior, grade_experiment
from circuit_api.runner import _ensure_checkpoint

SOURCE = Path(__file__).with_name("center_solution.py").read_text()

# Each experiment specifies the comparison, the early heads, the site and a forecast.
# In step 1 we give a rival predicting similar effects at both locations.
DESIGNS = {
    "a": [(1, 1, 3, "EOS", [-24, -4]), (2, 1, 3, "EOS", [-12, -4]), (4, 1, 3, "EOS", [-9, -1.1])],
    "b": [(1, 3, 1, "letter", [-65, -4]), (3, 2, 1, "EOS", [-36, -12]), (4, 2, 1, "EOS", [-25, -3])],
    "c": [(1, 2, 0, "EOS", [-36, -3]), (3, 2, 0, "EOS", [-18, -6]), (4, 2, 0, "EOS", [-24, -2])],
    "d": [(1, 0, 2, "EOS", [-30, -2]), (2, 2, 0, "EOS", [-22.5, -7.5]), (4, 0, 1, "letter", [-25, -2])],
}


def check(name, seed):
    checkpoint = str(_ensure_checkpoint("machine-" + name))
    behavior = grade_behavior(SOURCE, checkpoint, seed)
    results = []
    for step, route, other, site, prediction in DESIGNS[name]:
        code = SOURCE.replace("EXPERIMENT = 1\n", f"EXPERIMENT = {step}\n")
        code = code.replace("ROUTE = (0, 1)", f"ROUTE = (0, {route})").replace("OTHER = (0, 3)", f"OTHER = (0, {other})")
        code = code.replace('SITE = "EOS"', f'SITE = "{site}"')
        space = {}
        exec(code, space)
        claim = space["commitment"]
        if step == 1:
            stronger = "outer" if prediction[0] < 0 else "center"
            claim.update(hypothesis=f"The copy moves the verdict further toward rejection at the {stronger} pair.",
                         rival="The copy has comparable effects at both locations.", rival_predicts=[-1, 1])
        claim.update(predicts=prediction)
        result = grade_experiment(code, claim, checkpoint, seed + step)
        print(name, step, result["outcome"], result["interval"], result.get("activation", {}).get("max_error"))
        results.append(result)
    score = credit(results, behavior)
    print(name, score["earned_points"], [c["id"] for c in score["criteria"] if not c["met"]])
    return score["complete"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    if not all([check(machine, 917) for machine in DESIGNS]):
        raise SystemExit("Inspect the unresolved comparisons above.")
