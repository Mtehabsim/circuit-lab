"""Execute learner functions in a disposable process. Never load reference outputs here."""
import ast
import contextlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from circuit_api.investigation import learner_traceback
from circuit_api.model import ModelAdapter
from circuit_api.palindrome import load_checkpoint
from circuit_api.tools import ExperimentTools


def definitions(source):
    tree = ast.parse(source, "solution.py")
    body = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            body.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            try:
                ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            body.append(node)
    return compile(ast.Module(body, []), "solution.py", "exec")


def plain(value):
    if isinstance(value, (torch.Tensor, np.ndarray)):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise ValueError("Return numbers, lists or tensors.")


def foundations(job):
    from circuit_api.lens import load_foundation
    from transformer_lens import utils
    name = job["function"]
    values = []
    for batch in job["batches"]:
        space = dict(torch=torch, np=np, math=math)
        exec(definitions(job["source"]), space)
        fn = space.get(name)
        if not callable(fn):
            raise ValueError(f"Define {name} in your script before submitting.")
        model = load_foundation(batch["path"], batch["order"])
        for args in batch["args"]:
            if name in ("value_path", "pattern_scores"):
                answer = fn(*(torch.tensor(x) for x in args))
            elif name == "zero_head":
                texts, layer, head = args
                def edit(outputs, hook):
                    before = outputs.clone()
                    result = fn(outputs, head)
                    if not torch.equal(before, outputs):
                        raise ValueError("Leave the input tensor unchanged. Edit a clone.")
                    if not isinstance(result, torch.Tensor):
                        raise ValueError("Return the edited tensor.")
                    if result.shape != outputs.shape or result.dtype != outputs.dtype:
                        raise ValueError("Keep the original [batch, position, head, d_model] shape and dtype.")
                    return result
                site = utils.get_act_name("result", layer)
                with model.hooks(fwd_hooks=[(site, edit)]):
                    logits, cache = model.run_with_cache(texts, names_filter=[site])
                answer = [cache[site], logits]
            else:
                answer = fn(model, *args)
            if name == "read_head" and isinstance(answer, (tuple, list)) and len(answer) == 2:
                # Sending every head on every case can overflow the worker's output
                # budget. Only two-dimensional tables can be valid here. Send the
                # shape of other tensors for diagnostics, never as a passing result.
                answer = [
                    {"invalid_shape": list(x.shape)}
                    if isinstance(x, (torch.Tensor, np.ndarray)) and x.ndim != 2 else x
                    for x in answer
                ]
            values.append(answer)
    return values


@torch.inference_mode()
def evaluate(job):
    if "batches" in job:
        return foundations(job)
    model = ModelAdapter(load_checkpoint(os.environ["CIRCUIT_CHECKPOINT"]))
    ns = dict(torch=torch, np=np, math=math, tools=ExperimentTools(model), model=model)
    exec(definitions(job["source"]), ns)
    results = []
    for name, args in job["calls"]:
        if not callable(ns.get(name)):
            raise ValueError(f"Define {name} in your script before submitting.")
        if name == "local_change":
            params = [torch.tensor(x) for x in args]
        else:
            params = [model, *args]
        results.append(ns[name](*params))
    return results


try:
    job = json.loads(Path("calls.json").read_text())
    with contextlib.redirect_stdout(None):
        response = json.dumps({"values": evaluate(job)}, default=plain, allow_nan=False)
except BaseException as error:
    shown = learner_traceback(error)
    # Without a learner frame, this is our own instruction. Show just the sentence.
    response = json.dumps({"failure": shown if shown.startswith("Traceback") or not isinstance(error, ValueError) else str(error)})
print("__CIRCUIT_RESULT__=" + response, flush=True)
