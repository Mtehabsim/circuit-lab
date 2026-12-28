"""Why do mismatches near the center get through? Instructor study. Contains spoilers.

Run from backend. Add --retrained DIR to include machines from center_retrain.py.

    uv run python ../docs/research/center_study.py --retrained var/models
"""
import argparse
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import torch

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))
from circuit_api.palindrome import ALPHABET, load_checkpoint

CHECKPOINTS = BACKEND / "circuit_api/checkpoints"
MACHINES = {"shipped": CHECKPOINTS / "palindrome-machine.pt",
            **{f"machine-{x}": CHECKPOINTS / f"replicas/machine-{x}.pt" for x in "abcd"}}


def margin(logits):
    return float(logits[-1, 1] - logits[-1, 0])


def margins(model, texts):
    out = []
    for i in range(0, len(texts), 512):
        z = model.forward_batch(texts[i:i + 512])
        out += (z[:, 1] - z[:, 0]).tolist()
    return out


def palindrome(rng, n):
    half = rng.choices(ALPHABET, k=(n + 1) // 2)
    return half + half[:n // 2][::-1]


def false_positives(model, n, offset, count=1500, letter=None, seed=5):
    """One right-hand mismatch, offset 0 is the outer pair. Replacement uniform unless given."""
    rng = random.Random(seed * 1000 + n * 10 + offset)
    rows = []
    while len(rows) < count:
        s = palindrome(rng, n)
        i = n - 1 - offset
        new = letter or rng.choice([x for x in ALPHABET if x != s[i]])
        if new != s[i]:
            s[i] = new
            rows.append(s)
    return sum(x > 0 for x in margins(model, rows)) / count


def behavior(model):
    by_offset = {n: [round(false_positives(model, n, o), 3) for o in range(n // 2)] for n in range(4, 13)}
    by_letter = {where: {x: round(st.mean(false_positives(model, n, 0 if where == "outer" else n // 2 - 1, 600, x)
                                           for n in (8, 10, 12)), 3) for x in ALPHABET}
                 for where in ("outer", "center")}
    rng = random.Random(1)
    positives = [palindrome(rng, n) for n in range(4, 13) for _ in range(200)]
    return dict(false_positive_rate_outer_to_center=by_offset, false_positive_rate_by_letter=by_letter,
                recall=round(sum(x > 0 for x in margins(model, positives)) / len(positives), 4))


def pairs(model, where, count, seed, donor="A"):
    """Receiver and donor share every letter except the same mismatched site.

    The receiver is wrongly accepted and the donor correctly rejected. Fixing the
    donor letter matters: at the center almost every rejected donor contains A.
    donor=None draws any other letter than A.
    """
    rng = random.Random(seed)
    rows, tries = [], 0
    while len(rows) < count and tries < 40_000:
        tries += 1
        n = rng.choice((10, 11, 12))
        s = palindrome(rng, n)
        i = n - 1 - (0 if where == "outer" else n // 2 - 1)
        if s[i] == "A":
            continue
        good = donor or rng.choice([x for x in ALPHABET if x not in ("A", s[i])])
        bad = rng.choice([x for x in ALPHABET if x not in ("A", good, s[i])])
        a, b = [s[:i] + [x] + s[i + 1:] for x in (bad, good)]
        before, target = margins(model, [a, b])
        if before > 0 > target:
            rows.append((a, b, i + 1))
    return rows, tries


def sites(model):
    """Single-site donor patches at the edited token and at EOS."""
    for layer in range(model.n_layers):
        for where in ("token", "EOS"):
            if where == "token" and layer == model.n_layers - 1:
                continue  # Nothing after the last block can carry this position to EOS.
            for head in range(model.n_heads):
                yield f"L{layer}H{head} at {where}", "head_out", layer, head, where
            yield f"MLP{layer} at {where}", "mlp_out", layer, None, where


def transplant(model, rows, site, layer, head, where):
    shifts, flips = [], 0
    for a, b, p in rows:
        before, _ = model.run_with_hooks(a)
        _, donor = model.run_with_hooks(b)
        pos = p if where == "token" else len(a) + 1
        index = pos if head is None else (head, pos)

        def edit(x):
            x[index] = donor[site, layer][index]
        after, _ = model.run_with_hooks(a, {(site, layer): edit})
        shifts.append(margin(after) - margin(before))
        flips += margin(after) < 0
    return dict(mean=round(st.mean(shifts), 2), se=round(st.stdev(shifts) / len(shifts) ** .5, 2),
                repaired=flips, n=len(rows))


def pathways(model, count=80):
    """Choose sites on one sample. Report them on another."""
    result = {}
    explore = {w: pairs(model, w, 40, seed=1)[0] for w in ("outer", "center")}
    confirm = {w: pairs(model, w, count, seed=2) for w in ("outer", "center")}
    chosen = set()
    for where, rows in explore.items():
        ranked = sorted(sites(model), key=lambda s: transplant(model, rows, *s[1:])["mean"])
        chosen.update(ranked[:5])
    for name, *site in sorted(chosen):
        result[name] = {w: transplant(model, confirm[w][0], *site) for w in confirm}
    return dict(eligible={w: [len(rows), tries] for w, (rows, tries) in confirm.items()}, sites=result)


DOWNSTREAM = (("MLP0", "mlp_out", 0), ("layer 1 heads", "head_out", 1), ("MLP1", "mlp_out", 1),
              ("layer 2 heads", "head_out", 2), ("MLP2", "mlp_out", 2))


def mediation(model, head, where, count=80):
    """Copy one layer-0 head, then hold a later component at EOS to its original value.

    If the effect shrinks, that component carries part of it. Shares need not add to 100%.
    """
    rows, _ = pairs(model, where, count, seed=3)
    effects = defaultdict(list)
    for a, b, p in rows:
        before, own = model.run_with_hooks(a)
        _, donor = model.run_with_hooks(b)
        eos = len(a) + 1
        pos = p if head[1] == "token" else eos

        def copy(x):
            x[head[0], pos] = donor["head_out", 0][head[0], pos]
        base = {("head_out", 0): copy}
        effects["nothing held"].append(margin(model.run_with_hooks(a, base)[0]) - margin(before))
        for name, site, layer in DOWNSTREAM:
            def hold(x, site=site, layer=layer):
                x[..., eos, :] = own[site, layer][..., eos, :]
            effects[name].append(margin(model.run_with_hooks(a, {**base, (site, layer): hold})[0]) - margin(before))
    return {name: dict(mean=round(st.mean(v), 2), se=round(st.stdev(v) / len(v) ** .5, 2)) for name, v in effects.items()}


def routes(model):
    """Strongest layer-0 head for each location, chosen on the exploration sample."""
    out = {}
    for where in ("outer", "center"):
        rows, _ = pairs(model, where, 40, seed=1)
        early = [s for s in sites(model) if s[1] == "head_out" and s[2] == 0]
        name, _, _, head, spot = min(early, key=lambda s: transplant(model, rows, *s[1:])["mean"])
        out[where] = dict(site=name, effect_when_held=mediation(model, (head, spot), where))
    return out


def letter_route(model, count=80):
    """Is the direct EOS read of the shipped machine about the letter A or any mismatch?"""
    out = {}
    for label, donor in (("donor A", "A"), ("donor not A", None)):
        rows, tries = pairs(model, "outer", count, seed=4, donor=donor)
        out[label] = dict(eligible=[len(rows), tries],
                          **{name: transplant(model, rows, "head_out", 0, h, where)
                             for name, h, where in (("L0H3 at EOS", 3, "EOS"), ("L0H0 at token", 0, "token"),
                                                    ("L0H1 at token", 1, "token"))})
    return out


def pruning(model, tolerance=0.03):
    """Greedily replace heads and MLPs with their mean output while task accuracy holds."""
    from circuit_api.palindrome_data import diagnostic
    rows = diagnostic("transfer")[::4] + diagnostic("development")[::4]
    parts = [("head_out", l, h) for l in range(3) for h in range(4)] + [("mlp_out", l, None) for l in range(3)]
    total = defaultdict(list)
    for row in rows:
        _, cache = model.run_with_hooks(row["tokens"])
        for site, l, h in parts:
            total[site, l, h].append(cache[site, l][h].mean(0) if h is not None else cache[site, l].mean(0))
    mean = {k: torch.stack(v).mean(0) for k, v in total.items()}

    def accuracy(dropped):
        def edit(site, l):
            def f(x):
                for part in dropped:
                    if part[:2] == (site, l):
                        x[slice(None) if part[2] is None else part[2]] = mean[part]
            return f
        hooks = {(site, l): edit(site, l) for site, l, _ in dropped}
        return st.mean((margin(model.run_with_hooks(r["tokens"], hooks)[0]) > 0) == bool(r["label"]) for r in rows)

    full, dropped = accuracy([]), []
    while True:
        best, part = max((accuracy(dropped + [x]), str(x), x) for x in parts if x not in dropped)[::2]
        if best < full - tolerance:
            break
        dropped.append(part)
    kept = [x for x in parts if x not in dropped]
    return dict(examples=len(rows), accuracy=round(full, 3), accuracy_after=round(accuracy(dropped), 3),
                heads_kept=sum(x[0] == "head_out" for x in kept), mlps_kept=sum(x[0] == "mlp_out" for x in kept),
                removed=[f"{'L%dH%d' % x[1:] if x[2] is not None else 'MLP%d' % x[1]}" for x in dropped])


def retrained(folder):
    out = {}
    for seed, letter in zip((11, 22, 33, 44), "abcd"):
        path = Path(folder) / f"uniform-{seed}.pt"
        if path.exists():
            models = {"preferred letter": load_checkpoint(str(MACHINES[f"machine-{letter}"])),
                      "uniform letter": load_checkpoint(str(path))}
            out[seed] = {k: dict(outer=round(st.mean(false_positives(m, n, 0) for n in (8, 10, 12)), 3),
                                 center=round(st.mean(false_positives(m, n, n // 2 - 1) for n in (8, 10, 12)), 3))
                         for k, m in models.items()}
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrained")
    args = parser.parse_args()
    torch.set_num_threads(2)
    target = Path(__file__).parent / "generated/center_measurements.json"
    previous = json.loads(target.read_text()) if target.exists() else {}
    results = {"machines": {}}
    for name, path in MACHINES.items():
        model = load_checkpoint(str(path))
        results["machines"][name] = dict(behavior=behavior(model), pathways=pathways(model), routes=routes(model))
        print(name, json.dumps(results["machines"][name]), flush=True)
    results["shipped_letter_route"] = letter_route(load_checkpoint(str(MACHINES["shipped"])))
    results["shipped_pruning"] = pruning(load_checkpoint(str(MACHINES["shipped"])))
    results["retraining"] = retrained(args.retrained) if args.retrained else previous.get("retraining", {})
    print(json.dumps({k: results[k] for k in ("shipped_letter_route", "shipped_pruning", "retraining")}, indent=1))
    target.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
