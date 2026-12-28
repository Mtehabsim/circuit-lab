"""Independent numeric replay on fresh prompts and function-preserving head permutations."""
import json
import random
import sys
import tempfile
from pathlib import Path

import torch

from .foundation_model import VOCAB, load
from .foundations import EXERCISES
from .runner import ROOT, _run_bounded, _worker_environment

LESSONS = {
    "read_head": "You returned both tables for a single head. Try A and B separately. In each case the only attention weight is 1, yet the head adds different numbers. In Previous Token you’ll use the first table to compare heads.",
    "detect_previous_token_heads": "Try plotting the weakest qualifying row and changing the threshold. A minimum tests consistency on the supplied prompts. It cannot prove a rule on all possible inputs.",
    "pattern_scores": "These patterns overlap. At query 1 the previous key is also the first key. Compare the means again on longer inputs to reduce that boundary effect.",
    "zero_head": "Verify that the remaining nine writes are unchanged at the intervention site. Downstream heads can still respond. A zero vector may be outside the natural distribution.",
    "compare_twins": "The copy checkpoint includes a deliberate control. One head duplicates another’s queries and keys but has zero output projection. Inspect the two W_O norms. The model can retain the same argmax even when its target logit moves.",
    "value_path": "A direct projection through the classifier omits changes in later attention. Compare your projected contribution to a full ablation. They should coincide for the last layer of this linear-readout model, but need not agree for layer 0.",
    "patch_logits": "Keep every other receiver write intact. Compare patching at the source, the final position and an earlier unaffected position. The result measures transfer at that site, even if other heads prevent a full repair.",
    "trace_induction": "The training objective encouraged a previous-token head and a continuation head. The first ablation tests whether the continuation pattern depends on the early computation. The second measures the late write’s contribution. Try holding other late heads fixed before claiming a unique path.",
}


def cases(name, model, rng, group):
    def text(n):
        return ''.join(rng.choices(VOCAB, k=n))
    strings = [text(n) for n in (3, 5, 8, 12, 16)]
    if name == "detect_previous_token_heads":
        for batch, threshold in [(strings, .9), (["A", "BAB", text(4)], .45), (strings, .99999), (["A"], .8)]:
            patterns = [model.run_with_trace(t).attention for t in batch if len(t) > 1]
            expected = [[l,h] for l in range(2) for h in range(10) if patterns and all(
                p[l,h,i,i-1] >= threshold for p in patterns for i in range(1, p.shape[-1]))]
            yield [batch, threshold], expected, f"Threshold {threshold} across {len(batch)} strings"
        return
    if name == "compare_twins":
        for batch in [strings, [text(7) for _ in range(8)]]:
            traces = [model.run_with_trace(t) for t in batch]
            twins = [h for h in range(10) if any(h != k and all(
                torch.allclose(tr.attention[0,h], tr.attention[0,k], atol=1e-6, rtol=0)
                for tr in traces) for k in range(10))]
            expected = []
            for h in twins:
                changes = [float((tr.logits - model(t, ablate=(0,h)))[-1,VOCAB.index(t[-2])])
                           for t,tr in zip(batch,traces)]
                expected.append([h, sum(changes)/len(changes)])
            yield [batch], expected, f"Matched attention and signed drops on {len(batch)} strings"
        return
    if name == "trace_induction":
        for n in [5, 8, 11, 16]:
            letters = rng.sample(VOCAB, n)
            source = rng.randrange(1,n-2)
            letters[-1] = letters[source-1]
            t = ''.join(letters)
            tr = model.run_with_trace(t)
            early = int(torch.stack([tr.attention[0,:,i,i-1] for i in range(1,n)]).mean(0).argmax())
            late = int(tr.attention[1,:,-1,source].argmax())
            ablated = model.run_with_trace(t, ablate=(0,early))
            drop = (tr.logits - model(t, ablate=(1,late)))[-1,VOCAB.index(t[source])]
            yield [t], [early,late,float(tr.attention[1,late,-1,source]),
                        float(ablated.attention[1,late,-1,source]),float(drop)], f"Repeated cue at length {n}"
        return

    # The hook returns every write as well as logits. Keep the serialized
    # answers bounded without increasing the shared 1 MB worker limit.
    prompts = ["A", text(4), text(7), text(11)] if name == "zero_head" else ["A", *strings]
    for i,t in enumerate(prompts):
        l, h = i % 2, (i*3+group) % 10
        tr = model.run_with_trace(t)
        pattern = tr.attention[l,h]
        label = f"Length {len(t)}, layer {l}, head {h}"
        if name == "read_head":
            yield [t,l,h], [pattern, tr.head_outputs[l,h]], label
        elif name == "pattern_scores":
            expected = [sum(float(pattern[q,k]) for q,k in zip(range(1,len(t)),keys))/max(len(t)-1,1)
                        for keys in [range(1,len(t)),range(len(t)-1),[0]*len(t)]]
            yield [pattern.tolist()], expected, label
        elif name == "zero_head":
            # Assemble a genuine [batch, position, head, d_model] hook tensor.
            # A one-item batch alone cannot catch editing only the first example.
            batch = [t, text(len(t))] if i == 2 else [t]
            writes = torch.stack([model.run_with_trace(s).head_outputs[l].transpose(0, 1) for s in batch])
            writes[:, :, h] = 0
            logits = torch.stack([model(s, ablate=(l,h)) for s in batch])
            yield [batch,l,h], [writes, logits], label
        elif name == "value_path":
            w = tr.head_outputs[l,h]
            args = [pattern, tr.head_values[l,h], model.W_O[l,h], model.unembed.weight.T]
            yield [x.tolist() for x in args], [w, model.unembed(w)-model.unembed.bias], label
        elif name == "patch_logits":
            pos = len(t)-1 if i%3 else max(0,len(t)-3)
            j = max(0, pos-1)
            replacement = rng.choice(VOCAB.replace(t[j], ""))
            changed = t if not i else t[:j] + replacement + t[j+1:]
            patched = model.run_with_trace(changed, patch=(l,h,pos,tr.head_outputs[l,h,pos]))
            yield [t,changed,l,h,pos], patched.logits, label


def matches(name, actual, target):
    def close(x, y):
        if isinstance(y, list):
            return isinstance(x,list) and len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
        if type(y) is int:
            return type(x) is int and x == y
        a,b = torch.as_tensor(x), torch.as_tensor(y)
        return a.dtype != torch.bool and a.shape == b.shape and torch.allclose(a.float(), b.float(), atol=1e-4, rtol=0)
    try:
        if name in ("detect_previous_token_heads", "compare_twins"):
            actual = sorted(actual)
        return close(actual, target)
    except (TypeError, ValueError, RuntimeError, OverflowError):
        return False


def mismatch(spec, answer, target):
    """Diagnose a returned value without showing hidden inputs or answers."""
    name = spec["submission_schema"]["function"]
    if answer is None:
        return (f"{name} returned None. Printing a value only displays it. "
                "Use return inside your function to send the result to the grader.")
    if name != "read_head":
        return spec["task_goal"]
    if not isinstance(answer, list) or len(answer) != 2:
        return "Return two tensors together, with attention first and the head output second."
    for label, value, expected in zip(("attention", "output"), answer, target):
        try:
            shape = (tuple(value["invalid_shape"]) if isinstance(value, dict) and "invalid_shape" in value
                     else tuple(torch.as_tensor(value).shape))
        except (TypeError, ValueError, RuntimeError, OverflowError):
            return f"Check {label}. It should be one rectangular table of numbers."
        if shape != tuple(expected.shape):
            message = f"Your {label} has shape {shape}. Expected {tuple(expected.shape)}. "
            if len(shape) == 4 or (len(shape) == 3 and shape[0 if label == "attention" else 1] == 10):
                return message + "You returned all ten heads. Select pattern[0, head] and result[0, :, head]."
            if len(shape) == 3 and shape[0] == 1:
                return message + "Select batch item 0 so only the two requested axes remain."
            if label == "output" and shape[-1:] == (8,):
                return message + "Those are the eight values before projection. Inspect the result hook after W_O."
            if len(shape) < 2:
                return message + "Keep a row for every letter, even on a one-letter input."
            return message + "Check the order of the tables and the axes you selected."
        if not matches(name, value, expected):
            return f"The {label} shape is right. Check that you used the supplied text, layer and head and kept full precision."
    return spec["task_goal"]


@torch.inference_mode()
def grade(payload, path):
    spec = EXERCISES[payload["challenge_id"]]
    name = spec["submission_schema"]["function"]
    rng = random.Random(payload["seed"])
    batches, expected = [], []
    for i in range(3):
        order = [rng.sample(range(10),10) for _ in range(2)] if i else None
        checkpoint = Path(path)
        if i == 2:
            checkpoint = checkpoint.with_stem(checkpoint.stem + "-transfer")
        model = load(checkpoint, order)
        tests = list(cases(name, model, rng, i))
        batches.append(dict(path=str(checkpoint), order=order, args=[args for args,_,_ in tests]))
        expected.extend((label, target) for _,target,label in tests)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        job = dict(source=payload["source"], function=name, batches=batches)
        (root/"calls.json").write_text(json.dumps(job))
        (root/"solution.py").write_text(payload["source"])
        response = _run_bounded([sys.executable, str(ROOT/"worker/research_entrypoint.py")], 14,
                                env=_worker_environment(root,Path(path)), cwd=root)
    error = response.get("failure") or response.get("error")
    answers = response.get("values")
    if not isinstance(answers,list) or len(answers)!=len(expected):
        error = error or "Return a result for each call."
    failed = [j for j,(_,target) in enumerate(expected) if error or not matches(name,answers[j],target)]
    count = len(expected)
    points = round(100*(count-len(failed))/count)
    if error:
        feedback = [error]
    elif failed:
        first = failed[0]
        label, target = expected[first]
        feedback = [f"First mismatch · {label}", mismatch(spec, answers[first], target), spec["hints"][0]]
    else:
        feedback = [LESSONS[name]]
    return dict(score=points, earned_points=points, passed=not failed, milestone_id="practice",
                feedback=feedback, checks=dict(passed=count-len(failed), total=count, seed=payload["seed"]))
