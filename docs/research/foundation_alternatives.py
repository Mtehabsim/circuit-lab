"""Alternative investigations for the gated Foundations editorials."""
import torch


def read_head(model, text, layer, head):
    from transformer_lens import utils

    saved = {}

    def see_pattern(patterns, hook):
        saved["attention"] = patterns[0, head]

    def see_output(outputs, hook):
        saved["output"] = outputs[0, :, head]

    model.run_with_hooks(text, fwd_hooks=[
        (utils.get_act_name("pattern", layer), see_pattern),
        (utils.get_act_name("result", layer), see_output),
    ])
    return saved["attention"], saved["output"]


def read_head_from_weights(model, text, layer, head):
    _, cache = model.run_with_cache(text)
    residual = cache["resid_pre", layer]
    x = model.blocks[layer].ln1(residual)[0]

    q = x @ model.W_Q[layer, head] + model.b_Q[layer, head]
    k = x @ model.W_K[layer, head] + model.b_K[layer, head]
    v = x @ model.W_V[layer, head] + model.b_V[layer, head]
    scores = (q @ k.T) / (q.shape[-1] ** 0.5)
    future = torch.ones_like(scores).triu(1).bool()
    scores = scores.masked_fill(future, -torch.inf)
    attention = scores.softmax(dim=-1)
    output = (attention @ v) @ model.W_O[layer, head]
    return attention, output


def detect_previous_token_heads(
    model, dataset, threshold=0.9
):
    from transformer_lens import utils

    texts = [t for t in dataset if len(t) > 1]
    if not texts:
        return []

    matches = []

    def see_pattern(patterns, hook):
        for head in range(model.cfg.n_heads):
            for batch, text in enumerate(texts):
                n = len(text)
                attention = patterns[batch, head, :n, :n]
                if (attention.diagonal(-1) < threshold).any():
                    break
            else:
                matches.append((hook.layer(), head))

    hooks = [
        (utils.get_act_name("pattern", layer), see_pattern)
        for layer in range(model.cfg.n_layers)
    ]
    model.run_with_hooks(texts, fwd_hooks=hooks)
    return matches


def pattern_scores(attention):
    n = len(attention) - 1
    if n == 0:
        return 0., 0., 0.

    same = previous = first = 0.
    for i in range(1, len(attention)):
        same = same + attention[i, i]
        previous = previous + attention[i, i-1]
        first = first + attention[i, 0]
    return same / n, previous / n, first / n


def zero_head(outputs, head):
    ids = torch.arange(outputs.shape[2], device=outputs.device)
    mask = (ids == head)[None, None, :, None]
    return outputs.masked_fill(mask, 0)


def compare_twins(model, dataset):
    from transformer_lens import utils

    n = model.cfg.n_heads
    logits, cache = model.run_with_cache(dataset)
    patterns = cache["pattern", 0]
    twins = ~torch.eye(n, dtype=torch.bool, device=logits.device)
    for batch, text in enumerate(dataset):
        length = len(text)
        p = patterns[batch, :, :length, :length]
        differences = (p[:, None] - p[None, :]).abs()
        twins &= differences.amax(dim=(-2, -1)) <= 1e-6

    rows = torch.arange(len(dataset))
    last = [len(t) - 1 for t in dataset]
    target = [model.to_single_token(t[-2]) for t in dataset]
    before = logits[rows, last, target]
    pairs = []
    for head in twins.any(dim=1).nonzero().flatten().tolist():
        def zero(outputs, hook):
            edited = outputs.clone()
            edited[:, :, head] = 0
            return edited

        hooks = [(utils.get_act_name("result", 0), zero)]
        after = model.run_with_hooks(dataset, fwd_hooks=hooks)
        drops = before - after[rows, last, target]
        pairs.append((head, float(drops.mean())))
    return pairs


def value_path(attention, values, W_O, W_U):
    source_writes = values @ W_O
    source_logits = source_writes @ W_U
    return attention @ source_writes, attention @ source_logits


def patch_logits(
    model, clean, corrupted, layer, head, position
):
    from transformer_lens import utils

    def transfer(outputs, hook):
        edited = outputs.clone()
        edited[1, position, head] = outputs[0, position, head]
        return edited

    hooks = [(utils.get_act_name("result", layer), transfer)]
    logits = model.run_with_hooks([clean, corrupted], fwd_hooks=hooks)
    return logits[1]


def trace_induction(model, text):
    from transformer_lens import utils

    logits, cache = model.run_with_cache(text)
    source = text.index(text[-1]) + 1
    rows = torch.arange(1, len(text))
    first = cache["pattern", 0][0]
    second = cache["pattern", 1][0]
    early = int(first[:, rows, rows-1].mean(-1).argmax())
    late = int(second[:, -1, source].argmax())
    before = second[late, -1, source]

    def zero_z(z, hook):
        head = early if hook.layer() == 0 else late
        edited = z.clone()
        edited[:, :, head] = 0
        return edited

    saved = {}

    def observe(pattern, hook):
        saved["after"] = float(pattern[0, late, -1, source])

    model.run_with_hooks(text, fwd_hooks=[
        (utils.get_act_name("z", 0), zero_z),
        (utils.get_act_name("pattern", 1), observe),
    ])
    ablated = model.run_with_hooks(text, fwd_hooks=[
        (utils.get_act_name("z", 1), zero_z),
    ])
    target = model.to_single_token(text[source])
    drop = logits[0, -1, target] - ablated[0, -1, target]
    return early, late, float(before), saved["after"], float(drop)
