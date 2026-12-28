"""Run a learner's trial() or predict() in a disposable process. No grading happens here."""
import ast
import contextlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch

from circuit_api.investigation import Invalid, learner_traceback, record_trials


def definitions(source):
    """Keep imports, functions and literal constants. Remember what was left out."""
    tree = ast.parse(source, "solution.py")
    body, skipped = [], set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            body.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            try:
                ast.literal_eval(node.value)
                body.append(node)
            except (ValueError, TypeError):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                skipped |= {x.id for t in targets for x in ast.walk(t) if isinstance(x, ast.Name)}
    return compile(ast.Module(body, []), "solution.py", "exec"), skipped


def main(job):
    code, skipped = definitions(job["source"])
    namespace = dict(torch=torch, np=np, math=math, random=random)
    if job["kind"] == "trial":
        from circuit_api.model import ModelAdapter
        from circuit_api.palindrome import load_checkpoint
        namespace["model"] = model = ModelAdapter(load_checkpoint(os.environ["CIRCUIT_CHECKPOINT"]))
    try:
        exec(code, namespace)
        function = namespace.get(job["kind"])
        if job["kind"] == "predict_activation":
            if not callable(function):
                raise Invalid("Define predict_activation(old, new, weights, sender) to test the sender on unseen inputs.")
            data = job["texts"]
            weights = {k: torch.tensor(v) for k,v in data["weights"].items()}
            values = []
            for old, new in data["cases"]:
                diff = function(torch.tensor(old), torch.tensor(new), weights, data["sender"])
                values.append(torch.as_tensor(diff).detach().tolist())
            return {"values": values}
        if not callable(function):
            raise Invalid("Define trial(model, rng) in your script first." if job["kind"] == "trial" else "Define predict(text) in your script first.")
        with torch.inference_mode():
            if job["kind"] == "predict":
                return {"values": [value if isinstance(value, bool) else bool(value) if isinstance(value, np.bool_) else None
                                   for value in map(function, job["texts"])]}
            trials, _, tries = record_trials(function, model, random.Random(job["seed"]), job["count"])
            repeats, _, _ = record_trials(function, model, random.Random(job["seed"]), min(job["repeats"], len(trials)))
        torch.save(dict(trials=trials, repeats=repeats, tries=tries), "trials.pt")
        return {"saved": len(trials)}
    except NameError as error:
        name = getattr(error, "name", None)
        if name in skipped:
            raise Invalid(f"{name} is computed at the top level of your script. Grading starts fresh and keeps only functions, imports and literal "
                          f"constants, so build {name} inside a function or paste its value as a literal.") from error
        if name == "model":
            raise Invalid("predict(text) must work from the string alone. The machine is not available to it.") from error
        raise


try:
    with contextlib.redirect_stdout(None):
        response = json.dumps(main(json.loads(Path("job.json").read_text())))
except Invalid as error:
    response = json.dumps({"failure": str(error)})
except BaseException as error:
    response = json.dumps({"failure": learner_traceback(error)})
print("__CIRCUIT_RESULT__=" + response)
