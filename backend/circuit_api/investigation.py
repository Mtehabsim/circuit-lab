"""Grade experiments that learners design themselves.

A learner supplies trial(model, rng), which returns two arms. Each arm is a text and
some activation hooks. Their hooks run in a separate process that records the edited
activations. This module applies those activations to its own copy of the model and
measures both arms, so no number reported by learner code is ever trusted.
"""
from __future__ import annotations

import base64
import json
import math
import statistics
import sys
import traceback
from collections import Counter
from pathlib import Path
from random import Random

import torch

from .hooks import SITES
from .palindrome import ALPHABET, load_checkpoint

TRIALS = 60
MIN_TRIALS = 40
MEANINGFUL = 1.0  # Logits. Verdict margins are usually 3 to 50, so smaller shifts explain nothing here.
LARGEST = 100.0  # Logits. Beyond any contrast these machines produce.
NEAR_ZERO = 5.0  # A "little or no difference" prediction may reach this far from zero.
REPEATS = 8  # Rerun this many trials from the same seed to check reproducibility.
TIME_LIMIT = 90
CRITERIA = (
    ("behavior", 15, "Characterize the behavior", "predict(text) beats a rule that only knows mismatch location."),
    ("sound", 5, "Run a sound experiment", "The trial reproduces from its seed, edits something, and does more than copy a whole decision."),
    ("controlled", 10, "Isolate one difference", "Hold the other audited factors fixed. Unmeasured differences can still matter."),
    ("condition", 15, "Test when it happens", "A controlled contrast between inputs separates your two accounts, and a donor transfer moves the mean margin by more than 1 logit and 2 SE. Either account may win."),
    ("component", 10, "Test where it happens", "A controlled contrast between internal edits separates your two accounts, and a donor transfer moves the mean margin by more than 1 logit and 2 SE. Either account may win."),
    ("path", 15, "Follow it onward", "Repeat the identical donor transplant and restore one downstream component to its unedited value. Show reliable attenuation. Either account may win."),
    ("activation", 15, "Predict a natural write", "Reconstruct the sender of a verified pathway on fresh matched strings using only its normalized inputs and weights."),
    ("forecast", 15, "Predict a new result", "After an earlier result, your hypothesis predicts the size of a contrast you have not tested before. The range must exclude zero and be no wider than its midpoint's distance from zero."),
)
POINTS = {key: points for key, points, *_ in CRITERIA}
INPUT_FACTORS = {"mismatch location", "receiver letter", "donor letter", "length", "starting verdict"}


class Invalid(ValueError):
    """The learner can fix this. It never consumes a commitment."""


def check_commitment(claim):
    if not isinstance(claim, dict) or not claim:
        raise Invalid("Define a top-level dictionary named commitment. The Python API tab lists its fields.")
    for key in ("question", "hypothesis", "rival"):
        if not isinstance(claim.get(key), str) or not claim[key].strip():
            raise Invalid(f"Write commitment['{key}'] as a sentence.")
    if claim["hypothesis"].strip().casefold() == claim["rival"].strip().casefold():
        raise Invalid("Your hypothesis and rival say the same thing. Give an account that could really be true instead.")
    ranges = []
    for key in ("predicts", "rival_predicts"):
        value = claim.get(key)
        if not (isinstance(value, (list, tuple)) and len(value) == 2 and all(type(x) in (int, float) and math.isfinite(x) for x in value)
                and value[0] < value[1]):
            raise Invalid(f"Set commitment['{key}'] to [low, high] for the contrast, in logits.")
        low, high = float(value[0]), float(value[1])
        # A range should make one claim: less, about the same, or more. Otherwise it wins by covering everything.
        if max(abs(low), abs(high)) > LARGEST:
            raise Invalid(f"commitment['{key}'] reaches past {LARGEST:g} logits. Verdict margins here are usually 3 to 50, "
                          "so nobody would expect that result. Predict sizes this machine could produce.")
        if low < 0 < high and max(-low, high) > NEAR_ZERO:
            raise Invalid(f"commitment['{key}'] covers both “about the same” and a large difference, so it would be hard to prove wrong. "
                          f"For little or no difference stay within ±{NEAR_ZERO:g}. For a real difference, keep the range on one side of zero.")
        ranges.append([low, high])
    (a, b), (c, d) = ranges
    if a < d and c < b:
        raise Invalid("Your two predicted ranges overlap. A result in the overlap would not tell the accounts apart.")
    return ranges


def margin(logits):
    return float(logits[-1, 1] - logits[-1, 0])


def mismatches(text):
    return [i for i in range(len(text) // 2) if text[i] != text[-1 - i]]


def location(text):
    wrong = mismatches(text)
    if not wrong:
        return "no mismatch"
    if len(wrong) > 1:
        return "several mismatches"
    if len(text) // 2 == 1:
        return "only pair"
    return "center" if wrong[0] == len(text) // 2 - 1 else "outer pair" if wrong[0] == 0 else "in between"


def edited_site(text, donor):
    """The content index the experiment turns on: where texts differ, else the right side of a lone mismatch."""
    if donor is not None and len(donor) == len(text):
        different = [i for i, (x, y) in enumerate(zip(text, donor)) if x != y]
        if len(different) == 1:
            return different[0]
    wrong = mismatches(text)
    return len(text) - 1 - wrong[0] if len(wrong) == 1 else None


def roles(positions, text, site):
    names = set()
    for p in positions:
        if p == 0:
            names.add("BOS")
        elif p == len(text) + 1:
            names.add("EOS")
        elif site is not None and p == site + 1:
            names.add("changed letter")
        elif site is not None and p == len(text) - site:
            names.add("its mirror")
        else:
            names.add("other letters")
    return " + ".join(sorted(names))


def footprint(site_name, layer, before, after, text, site):
    """Describe what an edit touched, in positions relative to the mismatch."""
    a, b = [torch.nan_to_num(x, neginf=-1e9) for x in (before, after)]
    changed = (a - b).abs() > 1e-5
    if not changed.any():
        return []
    short = {"head_out": "output", "pattern": "attention pattern", "scores": "attention scores",
             "q": "query", "k": "key", "v": "value"}
    if before.ndim == 3:
        return [f"L{layer}H{h} {short[site_name]} at {roles(changed[h].any(-1).nonzero().flatten().tolist(), text, site)}"
                for h in range(len(before)) if changed[h].any()]
    where = roles(changed.any(-1).nonzero().flatten().tolist(), text, site)
    if site_name == "mlp_post":
        units = changed.any(0).nonzero().flatten().tolist()
        label = f"{len(units)} neurons" if len(units) > 4 else "neurons " + ", ".join(map(str, units))
        return [f"MLP{layer} {label} at {where}"]
    return [f"{'MLP' + str(layer) + ' output' if site_name == 'mlp_out' else site_name.replace('_', ' ') + ' ' + str(layer)} at {where}"]


def _selection(x, site):
    # A row is one head at one query, or one MLP vector. Neurons may be
    # intervened on individually at mlp_post.
    return x if site == "mlp_post" else x.any(-1, keepdim=True)


def _same(a, b):
    return a.shape == b.shape and torch.allclose(a, b, rtol=0, atol=1e-5)


def _same_edits(left, right):
    """Compare the selected coordinates as well as the values for replay."""
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if a[:2] != b[:2] or len(a) != len(b):
            return False
        if len(a) == 4 and not torch.equal(a[3], b[3]):
            return False
        if a[2].shape != b[2].shape or not torch.allclose(a[2], b[2], atol=1e-5):
            return False
    return True


def measure(model, arm):
    """Replay a whole donor row, a zero ablation or a downstream hold.
    Free-form edits remain measurable, but cannot earn mechanistic credit.
    """
    text, donor = arm["text"], arm["donor"]
    site = edited_site(text, donor)
    original, own = model.run_with_hooks(text)
    before = margin(original)
    other = None
    if donor and len(text) == len(donor) and sum(a != b for a,b in zip(text, donor)) == 1:
        wrong = mismatches(text)
        if len(wrong) == 1 and site in (wrong[0], len(text) - 1 - wrong[0]):
            other = model.run_with_hooks(donor)
    touched, changes = [], []
    decision = False

    def replace(name, layer, recorded, selected=None):
        def edit(x):
            nonlocal decision
            # Native Lens and the PyTorch reference can differ by a few ulps.
            # Keep the reference's own values everywhere the hook did nothing.
            # Compare shapes first. torch.where would stretch mismatched ones, to any size.
            fits = recorded.shape == x.shape and (selected is None or selected.shape == x.shape)
            value = recorded if selected is None or not fits else torch.where(selected, recorded, x)
            if not fits or value.shape != x.shape or torch.isnan(value).any() or (name != "scores" and not torch.isfinite(value).all()):
                raise Invalid(f"The {name} edit on layer {layer} must keep shape {list(x.shape)} and finite values.")
            if layer == model.n_layers - 1 and name in ("resid_mid", "resid_post") and not _same(x[-1], value[-1]):
                decision = True
            names = footprint(name, layer, x, value, text, site)
            touched.extend(names)
            if not names:
                return x
            key = (name, layer)
            mask = _selection(~torch.isclose(x, value, atol=1e-5, rtol=0), name)
            options = [("hold", own[key]), ("zero", torch.zeros_like(x))]
            if other is not None:
                options.insert(0, ("donor", other[1][key]))
            mode, rebuilt = "custom", value
            for label, ref in options:
                proposal = torch.where(mask, ref, x)
                if _same(proposal, value):
                    mode, rebuilt = label, proposal
                    break
            locations = mask.nonzero().tolist()
            positions = {row[1 if x.ndim == 3 else 0] for row in locations}
            indices = tuple(sorted({row[0] for row in locations})) if x.ndim == 3 else ()
            if name == "mlp_post":
                indices = tuple(sorted({row[1] for row in locations}))
            role = roles(positions, text, site)
            if (name.startswith("resid") or len(positions) != 1 or role in ("BOS", "other letters")
                    or (name == "pattern" and mode == "zero")):
                mode = "custom"
            changes.append((key, mode, indices, role, rebuilt))
            return rebuilt
        return edit

    after = margin(model.run_with_hooks(text, {(e[0], e[1]): replace(*e) for e in arm["edits"]})[0])
    if not math.isfinite(after):
        raise Invalid("An edit produced a non-finite margin.")
    copied = other is not None and abs(after - margin(other[0])) < 1e-3 and abs(after - before) > 1e-3
    return {"length": len(text), "mismatch location": location(text),
            "receiver letter": text[site] if site is not None else "several",
            "donor letter": "not named" if donor is None else donor[site] if site is not None and len(donor) == len(text) else "several",
            "starting verdict": "accepted" if before > 0 else "rejected",
            "internal edit": "; ".join(sorted(touched)) or "nothing changed",
            "changes": changes, "effect": after - before, "before": before, "flipped": (before > 0) != (after > 0),
            "decision": decision or copied}


def mediation(trial, pair):
    """Verify the intervention, not merely the names of the touched sites."""
    i = 0 if len(pair[0]["changes"]) == 1 else 1
    plain, held = pair[i]["changes"], pair[1-i]["changes"]
    a,b = trial["arms"]
    if len(plain) != 1 or len(held) != 2 or (a["text"], a["donor"]) != (b["text"], b["donor"]):
        return None
    key, mode, indices, role, value = plain[0]
    downstream, hold, _, _, _ = held[1]
    if (mode != "donor" or held[0][:4] != plain[0][:4] or not _same(held[0][4], value)
            or hold != "hold" or downstream[0] not in ("mlp_out", "mlp_post", "head_out", "pattern", "q", "k", "v", "scores")):
        return None
    # Q, K and V are parallel projections. A later hook in the file need
    # not be downstream. A genuine hold must differ from the patched state.
    order = lambda k: (k[1], SITES.index(k[0]))
    if order(downstream) <= order(key):
        return None
    return i


def evaluate_design(trials, rows, problems):
    """Require a consistent intervention recipe and matched cases throughout."""
    recipes = set()
    sides = set()
    directions = set()
    for trial, pair in zip(trials, rows):
        for arm in trial["arms"]:
            pos = edited_site(arm["text"], arm["donor"])
            if pos is not None and arm["donor"]:
                directions.add("left" if pos < len(arm["text"]) // 2 else "right")
        edits = [r["changes"] for r in pair]
        recipe = tuple(tuple(change[:4] for change in arm) for arm in edits)
        recipes.add(recipe)
        if any(len(arm) != 1 for arm in edits):
            idx = mediation(trial, pair)
            if idx is None:
                problems.append("For mediation, repeat exactly the same donor edit on the same receiver and restore only a later component to its original value.")
                return None
            sides.add(idx)
        elif any(arm[0][1] not in ("donor", "zero") for arm in edits):
            problems.append("Copy a whole activation row from a named donor differing only at the mismatch, or zero it as a control. Arbitrary shifts and residual overwrites are exploratory only.")
            return None
    if len(directions) > 1:
        problems.append("Keep the changed letter on the same side of the mismatch across both arms and across trials.")
    if len(recipes) != 1:
        problems.append("Keep the same component, operation and relative position in each arm across trials.")
        return None
    if len(sides) != 1:
        return None
    side = sides.pop()
    effects = [pair[side]["effect"] for pair in rows]
    held = [pair[1-side]["effect"] for pair in rows]
    attenuation = [abs(a)-abs(b) for a,b in zip(effects, held)]
    mean, se, _ = interval(effects)
    drop, error, bounds = interval(attenuation)
    return dict(unheld=mean, held=statistics.mean(held), attenuation=drop,
                attenuation_interval=bounds, se=error, verified=abs(mean)>max(MEANINGFUL,2*se) and bounds[0]>0)



def distance(a, b):
    """Total variation distance between two samples of categories. 0 same, 1 disjoint."""
    a, b = Counter(a), Counter(b)
    return sum(abs(a[k] / a.total() - b[k] / b.total()) for k in a.keys() | b.keys()) / 2


def differs(a, b, shuffles=2000):
    """Do two samples of categories come from different distributions? Permutation test at 0.2%.

    Small shifts count: 60 of 60 against 46 of 60 is a confound even though most cases match.
    """
    observed = distance(a, b)
    if observed < 0.05:
        return False
    if min(len(set(a)), len(set(b))) == 1:
        return True  # Held constant in one arm and left free in the other. That is a design choice, not chance.
    rng, pool, extreme = Random(0), list(a) + list(b), 0
    for _ in range(shuffles):
        rng.shuffle(pool)
        extreme += distance(pool[:len(a)], pool[len(a):]) >= observed - 1e-12
        if extreme > 0.002 * shuffles:
            return False
    return True


def interval(values):
    mean = statistics.mean(values)
    error = statistics.stdev(values) / len(values) ** 0.5
    return mean, error, [mean - 2 * error, mean + 2 * error]


def summarize(rows, label):
    top = lambda key, k=3: [[value, count] for value, count in Counter(str(r[key]) for r in rows).most_common(k)]
    mean, error, _ = interval([r["effect"] for r in rows])
    return {"label": label, "effect": mean, "se": error, "flipped": sum(r["flipped"] for r in rows),
            "starting_margin": statistics.mean(r["before"] for r in rows),
            **{key.replace(" ", "_"): top(key) for key in ("mismatch location", "receiver letter", "donor letter", "starting verdict", "length", "internal edit")}}


def audit(model, trials, labels=("first arm", "second arm")):
    """Describe a design without judging its result. rehearse() shows learners this part."""
    with torch.inference_mode():
        rows = [[measure(model, arm) for arm in trial["arms"]] for trial in trials]
    first, second = [[r[i] for r in rows] for i in (0, 1)]
    factors = [key for key in ("mismatch location", "receiver letter", "donor letter", "length", "starting verdict", "internal edit")
               if differs([r[key] for r in first], [r[key] for r in second])]
    if not factors and any(
            a["text"] != b["text"] or not _same_edits(a["edits"], b["edits"])
            for a, b in (t["arms"] for t in trials)):
        same_text = all(t["arms"][0]["text"] == t["arms"][1]["text"] for t in trials)
        factors = ["internal edit"] if same_text else []
    problems = []
    for rows_, label in ((first, labels[0]), (second, labels[1])):
        idle = sum(r["internal edit"] == "nothing changed" for r in rows_)
        if idle > len(rows_) / 10:
            problems.append(f"The edit in “{label}” changed nothing in {idle} of {len(rows_)} trials. Check the position, and that the donor differs there.")
        if sum(r["decision"] for r in rows_) > len(rows_) / 10:
            problems.append(f"The edit in “{label}” hands over the donor's whole decision. That shows the model is deterministic. It does not locate a step.")
    central = any(sum(r["mismatch location"] == "center" for r in side) >= 0.9 * len(side) for side in (first, second))
    evidence = evaluate_design(trials, rows, problems)
    operations = [tuple(c[:4] for c in r["changes"]) for r in rows[0]]
    if factors == ["internal edit"]:
        if any((a["text"], a["donor"]) != (b["text"], b["donor"])
               for a,b in (t["arms"] for t in trials)):
            problems.append("Use the identical receiver and donor for an internal comparison.")
    elif len(factors) == 1 and factors[0] in INPUT_FACTORS:
        if operations[0] != operations[1]:
            problems.append("An input contrast needs the same edit in both arms.")
        if any(a[k] != b[k] for a,b in rows for k in INPUT_FACTORS if k != factors[0]):
            problems.append("Match the remaining input factors within each pair.")
    path = bool(evidence and evidence["verified"] and factors == ["internal edit"] and not problems)
    sender = None
    if evidence:
        (name, layer), _, heads, role = operations[0][0]
        arm = trials[0]["arms"][0]
        side = "left" if edited_site(arm["text"], arm["donor"]) < len(arm["text"]) // 2 else "right"
        sender = dict(site=name, layer=layer, indices=list(heads), position=role, side=side)
    return rows, dict(trials=len(rows), factors=factors, problems=problems, central=central, path=path,
                      mediation=evidence, sender=sender, intervention=operations,
                      arms=[summarize(first, labels[0]), summarize(second, labels[1])])


def sharp(predicted):
    """A range this narrow is unlikely to be right by guessing a direction."""
    low, high = predicted
    return low * high > 0 and high - low <= abs(low + high) / 2


def outcome(values, predicted, rival):
    mean, error, (low, high) = interval(values)
    allows = lambda r: low <= r[1] and high >= r[0]
    mine, theirs = allows(predicted), allows(rival)
    # A point estimate touching a range is not confirmation. Require the entire descriptive
    # interval to fit and to exclude the competing account. "No difference" is a range around
    # zero and is judged the same way, so a noisy measurement cannot confirm it.
    if not mine and not theirs:
        result = "neither"
    elif mine and theirs:
        result = "unresolved"
    elif predicted[0] <= low and high <= predicted[1]:
        result = "supported"
    elif rival[0] <= low and high <= rival[1]:
        result = "rival supported"
    else:
        result = "compatible"
    return dict(contrast=mean, se=error, interval=[low, high], outcome=result)


DTYPES = {str(t): t for t in (torch.bool, torch.int32, torch.int64, torch.float32, torch.float64)}


def pack(value):
    """Turn nested lists, dictionaries and tensors into plain JSON values."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().contiguous()
        return {"tensor": base64.b64encode(value.numpy().tobytes()).decode(), "dtype": str(value.dtype), "shape": list(value.shape)}
    if isinstance(value, dict):
        return {"items": {key: pack(x) for key, x in value.items()}}
    return [pack(x) for x in value] if isinstance(value, (list, tuple)) else value


def unpack(value):
    """Undo pack(). The input comes from learner code, so accept only what pack() can write."""
    if isinstance(value, list):
        return [unpack(x) for x in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"items"}:
        return {key: unpack(x) for key, x in value["items"].items()}
    data = bytearray(base64.b64decode(value["tensor"], validate=True))
    shape = [int(n) for n in value["shape"]]
    if min(shape, default=0) < 0 or not data:
        raise ValueError("invalid tensor")
    return torch.frombuffer(data, dtype=DTYPES[value["dtype"]]).reshape(shape).clone()


def check_recorded(data, count, repeats):
    """Trials arrive from learner code, which can bypass record_trials. Apply its rules again on this side."""
    def text(value):
        return isinstance(value, str) and 3 <= len(value) <= 12 and set(value) <= set(ALPHABET)

    def edit(value):
        site, layer, tensor, *selected = value
        return (site in SITES and type(layer) is int and 0 <= layer < 64 and isinstance(tensor, torch.Tensor)
                and len(selected) <= 1 and all(isinstance(x, torch.Tensor) and x.dtype == torch.bool and x.shape == tensor.shape for x in selected))

    def arm(value):
        return (set(value) == {"text", "donor", "edits"} and text(value["text"]) and (value["donor"] is None or text(value["donor"]))
                and isinstance(value["edits"], list) and 1 <= len(value["edits"]) <= 200 and all(map(edit, value["edits"])))

    if not (set(data) == {"trials", "repeats", "tries"} and type(data["tries"]) is int
            and len(data["trials"]) <= count and len(data["repeats"]) <= repeats
            and all(set(t) == {"arms"} and len(t["arms"]) == 2 and all(map(arm, t["arms"])) for t in [*data["trials"], *data["repeats"]])):
        raise ValueError("unexpected trials")
    return data


def collect(source, checkpoint, seed, *, count=TRIALS, repeats=REPEATS, job_kind="trial", texts=None):
    """Run learner code in its own process. Returns recorded arms or predictions."""
    from .runner import job_folder, run_learner
    from .sandbox import seen
    with job_folder("trials-") as folder:
        job = Path(folder)
        (job / "job.json").write_text(json.dumps(dict(source=source, seed=seed, count=count, repeats=repeats,
                                                      kind=job_kind, texts=texts)))
        (job / "solution.py").write_text(source)
        # Predictions must come from the string or the numbers alone, so only trials get the machine.
        machine = dict(models=(Path(checkpoint),), CIRCUIT_CHECKPOINT=seen(checkpoint)) if job_kind == "trial" else {}
        response = run_learner("investigation_entrypoint.py", job, TIME_LIMIT - 15, limit=48_000_000, **machine)
        if response.get("failure") or response.get("error"):
            raise Invalid(response.get("failure") or response["error"])
        if job_kind != "trial":
            return response["values"]
        # Plain text only. A pickle or a file written by the learner's process could attack the grader.
        try:
            return check_recorded(unpack(response["trials"]), count, repeats)
        except Exception as error:
            raise Invalid("The experiment did not return its trials. Remove anything that prints results in the platform's own format.") from error


@torch.inference_mode()
def natural_prediction(source, checkpoint, model, sender, seed):
    """Predict donor-minus-receiver activation on independently sampled center edits.
    Only upstream normalized activations and parameter blocks go to a fresh worker.
    """
    layer, name = sender["layer"], sender["site"]
    mlp = name.startswith("mlp")
    weights = ({"up": model.mlp_in[layer], "down": model.mlp_out[layer]} if mlp else
               {k: getattr(model, k + "_proj")[layer, sender["indices"]] for k in "qkvo"})
    rng = Random(seed ^ 32707)
    cases, expected = [], []
    for n in (7, 8, 9, 10, 11, 12):
        for _ in range(4):
            half = rng.choices(ALPHABET, k=(n+1)//2)
            text = half + half[:n//2][::-1]
            i = n//2 - 1 if sender["side"] == "left" else n - n//2
            choices = rng.sample([x for x in ALPHABET if x != text[i]], 2)
            pos = {"EOS": n+1, "changed letter": i+1, "its mirror": n-i}[sender["position"]]
            inputs, targets = [], []
            for char in choices:
                text[i] = char
                _, cache = model.run_with_hooks(text)
                x = (model.ln_mlp[layer](cache["resid_mid",layer]) if mlp else
                     model.ln_attn[layer](cache["resid_pre",layer]))
                inputs.append(x[:pos+1].tolist())
                z = cache[name,layer]
                if mlp:
                    value = z[pos, sender["indices"]] if name == "mlp_post" else z[pos]
                else:
                    value = z[sender["indices"], pos]
                    if name in ("scores", "pattern"):
                        value = value[:, :pos+1]
                targets.append(value)
            cases.append(inputs)
            expected.append(targets[1] - targets[0])
    if max(float(t.abs().max()) for t in expected) <= 1e-4:
        return dict(passed=False, feedback="This site is invariant to the sampled edits. Choose a responsive sender.")
    try:
        answers = collect(source, checkpoint, None, job_kind="predict_activation",
                          texts=dict(cases=cases, weights={k:v.tolist() for k,v in weights.items()}, sender=sender))
        if len(answers) != len(expected):
            raise Invalid("Return one prediction for each activation pair.")
        errors = []
        for guess, actual in zip(answers, expected, strict=True):
            guess = torch.as_tensor(guess, dtype=actual.dtype)
            if guess.shape != actual.shape or not torch.isfinite(guess).all():
                raise Invalid(f"Expected a finite activation change of shape {list(actual.shape)}. Keep the selected head axis.")
            errors.append(float((actual-guess).abs().max()))
        good = max(errors) <= 1e-4
        return dict(passed=good, examples=len(errors), max_error=max(errors),
                    feedback=f"Natural activation prediction on {len(errors)} pairs. Maximum absolute error {max(errors):.3g}. "
                             + ("The sender calculation reproduces." if good else "Check donor minus receiver, scaling and output projection."))
    except (Invalid, RuntimeError, TypeError, ValueError) as exc:
        return dict(passed=False, feedback=f"Activation prediction needs work. {exc}")



def grade_experiment(source, claim, checkpoint, seed):
    ranges = check_commitment(claim)
    labels = claim.get("arms")
    if not (isinstance(labels, (list, tuple)) and len(labels) == 2 and all(isinstance(x, str) and x.strip() for x in labels)):
        labels = ("first arm", "second arm")
    recorded = collect(source, checkpoint, seed)
    trials, repeats = recorded["trials"], recorded["repeats"]
    if len(trials) < MIN_TRIALS:
        raise Invalid(f"trial() produced {len(trials)} distinct cases in {recorded['tries']} tries. At least {MIN_TRIALS} are needed. "
                      "Widen the sampling, or return None only for cases that do not fit.")
    same = lambda a, b: all(x["text"] == y["text"] and x["donor"] == y["donor"] and _same_edits(x["edits"], y["edits"])
                            for x, y in zip(a["arms"], b["arms"]))
    if len(repeats) != min(REPEATS, len(trials)) or not all(same(a, b) for a, b in zip(trials, repeats)):
        raise Invalid("trial() gave different cases from the same seed. Draw all randomness from the rng argument.")
    model = load_checkpoint(checkpoint)
    rows, checks = audit(model, trials, labels)
    if checks["path"]:
        checks["activation"] = natural_prediction(source, checkpoint, model, checks["sender"], seed)
    checks.update(outcome([a["effect"] - b["effect"] for a, b in rows], *ranges), tries=recorded["tries"],
                  predicts=ranges[0], rival_predicts=ranges[1])
    checks["sound"] = not checks["problems"]
    checks["controlled"] = checks["sound"] and len(checks["factors"]) == 1
    checks["moved"] = any(abs(arm["effect"]) > max(MEANINGFUL, 2 * arm["se"]) for arm in checks["arms"])
    checks["precise"] = sharp(ranges[0])
    ops = checks.pop("intervention")
    checks["natural"] = any(
        arm and arm[0][1] == "donor" and abs(summary["effect"]) > max(MEANINGFUL, 2 * summary["se"])
        for arm, summary in zip(ops, checks["arms"])
    )
    checks["design"] = repr((checks["factors"], sorted((r["mismatch_location"][0][0], op)
                                                        for r, op in zip(checks["arms"], ops))))
    return {**checks, "feedback": feedback(checks)}


def feedback(c):
    notes = list(c["problems"])
    names = [arm["label"] for arm in c["arms"]]
    if c["mediation"]:
        m = c["mediation"]
        a, b = m["attenuation_interval"]
        notes.append(f"Mean absolute effect reduction under the hold was {m['attenuation']:+.2f} logits ({a:+.2f} to {b:+.2f}, ±2 SE). " +
                     ("This supports dependence on the held component in these cases." if c["path"] else
                      "No reliable attenuation was established for pathway credit."))
    if c.get("activation"):
        notes.append(c["activation"]["feedback"])
    if not c["factors"]:
        notes.append("Your two arms look the same to the audit, so the contrast compares nothing. Change one respect between them.")
    elif len(c["factors"]) > 1:
        notes.append(f"Your arms differ in {' and '.join([', '.join(c['factors'][:-1]), c['factors'][-1]])}. "
                     "The contrast could come from any one of them. Hold all but one fixed.")
    low, high = c["interval"]
    size = f"“{names[0]}” minus “{names[1]}” measured {c['contrast']:+.2f} logits (plausible range {low:+.2f} to {high:+.2f})"
    notes.append({
        "supported": f"{size}. That is inside your predicted range and rules out the rival range.",
        "rival supported": f"{size}. That rules out your hypothesis and fits the rival. Refuting your own account with a fair test is a result. It earns the same credit as a confirmation.",
        "neither": f"{size}. That rules out both accounts. What would have to be true for this number to make sense?",
        "unresolved": f"{size}. That overlaps both predictions, so it cannot separate them. Use a design with a larger or steadier effect, or predictions that sit further apart.",
        "compatible": f"{size}. Only part of that fits a predicted range, so it supports neither account yet.",
    }[c["outcome"]] if c["controlled"] else f"{size}. Until the comparison is controlled, that number supports neither account.")
    if c["moved"] and not c["natural"]:
        notes.append("For causal and prediction credit, a donor transfer itself must move the mean margin by more than 1 logit and 2 SE. A destructive control cannot substitute.")
    if not c["moved"]:
        notes.append("Neither edit moved the margin by more than 1 logit. That can rule a place out, but it does not explain the anomaly, so it earns no credit for when or where.")
    flat = c["predicts"][0] <= 0 <= c["predicts"][1]
    if c["controlled"] and c["outcome"] == "supported" and flat and c["moved"]:
        notes.append("A prediction of little or no difference can be supported, but the forecast criterion needs one that commits to a direction and size.")
    if c["controlled"] and c["outcome"] == "supported" and not c["precise"] and not flat:
        notes.append("Your range was too broad to count as a forecast of size. Use what you have measured to commit to a narrower one on a new design.")
    if not c["central"]:
        notes.append("Neither arm tests mismatches at the center, so this does not yet bear on the anomaly.")
    if any(str(value) == "not named" for arm in c["arms"] for value, _ in arm["donor_letter"]):
        notes.append("An arm names no donor. If its hooks use activations from another text, name that text so its letters can be audited too.")
    return notes


def learner_traceback(error):
    """Start at the learner's own code. Frames from the platform only hide the line that matters."""
    stack = traceback.extract_tb(error.__traceback__)
    frames = [f for f in stack if f.filename == "solution.py"]
    text = "".join(traceback.format_exception_only(error))
    if (isinstance(error, TypeError) and "unexpected keyword argument 'hook'" in str(error)
            and any(Path(frame.filename).name == "hook_points.py" for frame in stack)):
        text += ("TransformerLens passes the activation first and the HookPoint by keyword. "
                 "Use def see_pattern(patterns, hook) and read the layer with hook.layer().\n")
    return ("Traceback (most recent call last):\n" + "".join(traceback.format_list(frames[-6:])) if frames else "") + text


# ---- Behavior ---------------------------------------------------------------------------

def verdicts(model, texts):
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), 500):
            out += [bool(x) for x in model.forward_batch([list(t) for t in texts[i:i + 500]]).argmax(-1).tolist()]
    return out


def mismatch_sample(rng, count, lengths=range(6, 13)):
    """Distinct strings with one mismatch. Location, side and replacement letter are uniform."""
    seen = []
    while len(seen) < count:
        n = rng.choice(list(lengths))
        half = rng.choices(ALPHABET, k=(n + 1) // 2)
        text = half + half[:n // 2][::-1]
        i = rng.randrange(n // 2)
        i = rng.choice((i, n - 1 - i))
        text[i] = rng.choice([x for x in ALPHABET if x != text[i]])
        seen.append("".join(text))
    return list(dict.fromkeys(seen))


def balanced(model, seed, size=300):
    """Equal numbers of wrongly accepted and correctly rejected strings."""
    texts = mismatch_sample(Random(seed), 6000)
    groups = {True: [], False: []}
    for text, verdict in zip(texts, verdicts(model, texts)):
        if len(groups[verdict]) < size:
            groups[verdict].append(text)
    if any(len(g) != size for g in groups.values()):
        raise Invalid("Could not form a balanced sample. Retry with a fresh draw.")
    pairs = [(text, label) for label, group in groups.items() for text in group]
    Random(seed ^ 0x21A).shuffle(pairs)
    return [t for t, _ in pairs], [y for _, y in pairs]


def grade_behavior(source, checkpoint, seed):
    model = load_checkpoint(checkpoint)
    texts, truth = balanced(model, seed)
    # Repeat every case interleaved with the others. Never send labels or the sampler seed.
    order = list(range(len(texts))) * 2
    Random(seed ^ 0x552).shuffle(order)
    answers = collect(source, checkpoint, None, job_kind="predict", texts=[texts[i] for i in order])
    guesses = [None] * len(texts)
    if not isinstance(answers, list) or len(answers) != len(order):
        raise Invalid("Return one prediction per text.")
    for i, answer in zip(order, answers):
        if type(answer) is not bool:
            raise Invalid("predict(text) must return True or False.")
        if guesses[i] is not None and guesses[i] != answer:
            raise Invalid("The same text got different verdicts in shuffled repeats. Use the text alone, independent of call order.")
        guesses[i] = answer
    if None in guesses:
        raise Invalid("predict(text) must return True if you expect the machine to accept the string, and False otherwise.")
    depth = [len(t) // 2 - 1 - mismatches(t)[0] for t in texts]
    best = max(range(6), key=lambda cut: sum((d <= cut) == y for d, y in zip(depth, truth)))
    baseline = statistics.mean((d <= best) == y for d, y in zip(depth, truth))
    score = statistics.mean(g == y for g, y in zip(guesses, truth))
    gain = [int(g == y) - int((d <= best) == y) for g, d, y in zip(guesses, depth, truth)]
    _, _, (low, _) = interval(gain)
    by_location = {name: [sum(g == y for g, y, t in zip(guesses, truth, texts) if location(t) == name),
                          sum(location(t) == name for t in texts)] for name in ("outer pair", "in between", "center")}
    passed = low > 0
    note = (f"predict() matches {score:.0%} of {len(texts)} fresh verdicts. Knowing only the mismatch location gets {baseline:.0%}. "
            + ("Your rule captures something beyond the anomaly you were given." if passed else
               "Your rule does not reliably beat that yet. What else differs between strings it accepts and strings it rejects?"))
    return dict(passed=passed, accuracy=score, location_only=baseline, examples=len(texts), correct_by_location=by_location, feedback=[note])


# ---- Progress ---------------------------------------------------------------------------

def credit(experiments, behavior=None):
    """Points depend on the record as a whole. Nothing is lost by testing a wrong idea."""
    earned, seen, resolved_before = set(), set(), False
    if behavior and behavior.get("passed"):
        earned.add("behavior")
    for c in experiments:
        resolved = c.get("natural") and c["controlled"] and c["central"] and c["moved"] and c["outcome"] in ("supported", "rival supported")
        new = c["design"] not in seen
        seen.add(c["design"])
        gained = set()
        if c["sound"]:
            gained.add("sound")
        if c["controlled"]:
            gained.add("controlled")
        if resolved:
            factor = c["factors"][0]
            if factor in INPUT_FACTORS:
                gained.add("condition")
            else:
                if c["path"]:
                    gained.add("path")
                    if c.get("activation", {}).get("passed"):
                        gained.add("activation")
                elif not c["mediation"]:
                    gained.add("component")
            if resolved_before and new and c["precise"] and c["outcome"] == "supported":
                gained.add("forecast")
            resolved_before = True
        earned |= gained
    return dict(earned_points=sum(POINTS[k] for k in earned), possible_points=sum(POINTS.values()),
                criteria=[dict(id=k, points=p, title=t, description=d, met=k in earned) for k, p, t, d in CRITERIA],
                complete=len(earned) == len(CRITERIA))


def describe_design(function, model, seed=0, count=TRIALS):
    """Shared by rehearse(): record a few trials in this process and audit them."""
    trials, _, tries = record_trials(function, model, Random(seed), count)
    if len(trials) < 8:
        raise Invalid(f"trial() produced {len(trials)} distinct cases in {tries} tries.")
    _, checks = audit(getattr(model, "inner", model), trials)
    return checks, tries


def _lens_edits(machine, text, fwd_hooks):
    """Record native hook outputs in the independent replay model's layout."""
    from transformer_lens import utils

    aliases = {"head_out": "result", "scores": "attn_scores", "mlp_post": "post"}
    sites = {utils.get_act_name(aliases.get(site, site), layer): (site, layer)
             for layer in range(machine.cfg.n_layers) for site in SITES}
    edits, seen = [], set()

    def capture(name, callback):
        site, layer = sites[name]

        def record(x, hook):
            before = x.detach().clone()
            result = callback(x, hook=hook)
            y = x if result is None else result
            if not isinstance(y, torch.Tensor) or y.shape != before.shape or y.dtype != before.dtype:
                raise Invalid(f"{name} must keep its original shape {tuple(before.shape)} and dtype.")
            value = y[0]
            selected = value != before[0]
            if site in ("q", "k", "v", "head_out"):
                value, selected = value.transpose(0, 1), selected.transpose(0, 1)
            if site == "scores" and selected.triu(1).any():
                raise Invalid("Keep future attention scores masked so the replay stays causal.")
            edits.append([site, layer, value.detach().clone(), selected])
            return y
        return record

    if not isinstance(fwd_hooks, (tuple, list)):
        raise Invalid("fwd_hooks must be a list of (hook name, callback) pairs.")
    hooks = []
    for pair in fwd_hooks:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise Invalid("Give each forward hook as (hook name, callback).")
        name, callback = pair
        if not isinstance(name, str) or name not in sites or not callable(callback):
            raise Invalid(f"Cannot replay {name!r}. Use a named attention, residual or MLP site and a callback.")
        if name in seen:
            raise Invalid(f"Combine edits to {name} in a single callback for replay.")
        seen.add(name)
        hooks.append((name, capture(name, callback)))
    machine.run_with_hooks(text, fwd_hooks=hooks)
    if len(edits) != len(hooks):
        raise Invalid("A requested hook did not fire. Check the model configuration.")
    return edits


def record_trials(function, model, rng, count, max_tries=6000):
    """Run the learner's function. Keep only strings and edited activations."""
    trials, seen, tries = [], set(), 0
    while len(trials) < count and tries < max_tries:
        tries += 1
        arms = function(model, rng)
        if arms is None:
            continue
        if not (isinstance(arms, (list, tuple)) and len(arms) == 2 and all(isinstance(a, dict) for a in arms)):
            raise Invalid("trial(model, rng) must return two arms, or None to skip an unsuitable case.")
        row = []
        for arm in arms:
            unknown = set(arm) - {"text", "donor", "hooks", "fwd_hooks"}
            if unknown:
                raise Invalid(f"Unknown arm field {sorted(unknown)[0]!r}. Use text, donor and either hooks or fwd_hooks.")
            text, donor = [None if arm.get(k) is None else "".join(arm[k]) for k in ("text", "donor")]
            for value in (text, donor):
                if value is not None and not (3 <= len(value) <= 12 and set(value) <= set(ALPHABET)):
                    raise Invalid("Texts and donors must be 3–12 letters from A–H. Longer strings are outside the training range.")
            if text is None or not (arm.get("hooks") or arm.get("fwd_hooks")):
                raise Invalid("Each arm needs a text and at least one hook. To compare with an unedited run, remember effects are already measured against it.")
            if "fwd_hooks" in arm:
                if "hooks" in arm:
                    raise Invalid("Choose either hooks or fwd_hooks in each arm.")
                edits = _lens_edits(model.lens, text, arm["fwd_hooks"])
                row.append(dict(text=text, donor=donor, edits=edits))
                continue
            edits = []

            def keep(site, layer, hook):
                def wrapped(x):
                    returned = hook(x)
                    value = x if returned is None else returned
                    edits.append([site, layer, torch.as_tensor(value).detach().clone()])
                    return value
                return wrapped
            model.run_with_hooks(list(text), {key: keep(*key, hook) if isinstance(key, tuple) and len(key) == 2 else hook
                                              for key, hook in arm["hooks"].items()})
            row.append(dict(text=text, donor=donor, edits=edits))
        key = tuple((a["text"], a["donor"]) for a in row)
        if key in seen:
            continue
        seen.add(key)
        trials.append(dict(arms=row))
    return trials, seen, tries
