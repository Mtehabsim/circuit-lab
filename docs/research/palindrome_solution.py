"""A reproducible submission script. In CircuitLab, model, dataset and triples are provided."""
import torch


def error_counts(model, rows):
    counts = {}
    for row in rows:
        text = row["tokens"]
        key = f"{len(text)}/{text[row['position']]}"
        bucket = counts.setdefault(key, [0, 0])
        bucket[0] += int(model(text)[-1].argmax()) != row["label"]
        bucket[1] += 1
    return counts


def contrast(model, text, other, head):
    pattern = model.get_attention(list(text), *head)
    return float(pattern[-2, 1] - pattern[-2, other + 1])


def ablate_pair(model, mistake, control, head):
    def shift(text):
        before = model(list(text))[-1]
        after = model(list(text), ablate=tuple(head))[-1]
        return float((after[1]-after[0]) - (before[1]-before[0]))
    return [shift(mistake), shift(control)]


def local_change(old, new, wq, wk, wv, wo):
    def calculate(x):
        q = x[-1] @ wq
        scores = (x @ wk) @ q / q.numel()**0.5
        write = scores.softmax(0) @ (x @ wv) @ wo
        return scores, write
    return [b-a for a,b in zip(calculate(old), calculate(new))]


def isolate(model, a, b, head):
    dest, donor = [model.run_with_trace(list(t)) for t in (a, b)]
    index = tuple(head)
    pos = len(a)
    def delta(pattern, values):
        write = pattern.attention[index][pos] @ values.head_values[index] @ model.W_O[index]
        patched = model.run_with_trace(list(a), patch=(*head, pos, write))
        diff = patched.logits[-1] - dest.logits[-1]
        return float(diff[1] - diff[0])
    return [delta(donor, dest), delta(dest, donor)]


def transfer(model, a, b, c, head):
    def margin(t):
        return float(t.logits[-1, 1] - t.logits[-1, 0])

    def shift(source, target):
        i = len(source)
        donor = model.run_with_trace(list(source))
        replacement = donor.head_outputs[head[0], head[1], i]
        patched = model.run_with_trace(list(target), patch=(*head, i, replacement))
        return margin(patched) - margin(model.run_with_trace(list(target)))

    return [shift(b, a), shift(a, b), shift(b, c)]


submission = dict(mistake="HGG", control="HGC", head=[0, 0], attention_sign="positive",
                  alternative=[0, 2], forecast=-14, rival_forecast=8,
                  hybrid_sign="positive",
                  hypothesis="The first route transfers stronger rejection evidence on false positives than on the matched control. The pattern-only swap should move margins more in absolute terms than the values-only swap.",
                  alternative_hypothesis="The second route dominates the selective change in rejection evidence.",
                  falsifier="A positive difference on new prefixes would reverse my proposed ordering.")

if "triples" in globals():
    for candidate in (submission["head"], submission["alternative"]):
        shifts = torch.tensor([transfer(model, *group, candidate) for group in triples])
        print(candidate, "mean signed shifts", shifts.mean(0).tolist())
