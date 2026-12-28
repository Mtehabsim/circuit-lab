"""Worked examples for review after an attempt. Each function stands alone."""
import torch


def read_head(model, text, layer, head):
    _, cache = model.run_with_cache(text)
    attention = cache["pattern", layer][0, head]
    output = cache["result", layer][0, :, head]
    return attention, output


def detect_previous_token_heads(
    model, dataset, threshold=0.9
):
    patterns = []
    for text in dataset:
        if len(text) > 1:
            _, cache = model.run_with_cache(text)
            patterns.append(torch.stack([
                cache["pattern", layer][0].diagonal(-1, -2, -1)
                for layer in range(model.cfg.n_layers)
            ]))
    if not patterns:
        return []
    scores = torch.cat(patterns, dim=-1).amin(-1)
    matches = (scores >= threshold).nonzero()
    return [tuple(pair) for pair in matches.tolist()]


def pattern_scores(attention):
    if len(attention) == 1:
        return 0., 0., 0.
    same = attention.diagonal()[1:].mean()
    previous = attention.diagonal(-1).mean()
    first = attention[1:, 0].mean()
    return same, previous, first


def zero_head(outputs, head):
    result = outputs.clone()
    result[:, :, head, :] = 0
    return result


def compare_twins(model, dataset):
    from transformer_lens import utils

    patterns = []
    targets = []
    for text in dataset:
        logits, cache = model.run_with_cache(text)
        patterns.append(cache["pattern", 0][0])
        target = model.to_single_token(text[-2])
        targets.append((text, target, logits[0, -1, target]))

    def mean_drop(head):
        def zero(outputs, hook):
            edited = outputs.clone()
            edited[:, :, head] = 0
            return edited

        hooks = [(utils.get_act_name("result", 0), zero)]
        drops = []
        for text, target, before in targets:
            after = model.run_with_hooks(text, fwd_hooks=hooks)
            drops.append(float(before - after[0, -1, target]))
        return sum(drops) / len(drops)

    for a in range(model.cfg.n_heads):
        for b in range(a):
            if all(torch.allclose(p[a], p[b], atol=1e-6, rtol=0)
                   for p in patterns):
                return [(h, mean_drop(h)) for h in (a, b)]
    return []


def value_path(attention, values, W_O, W_U):
    writes = (attention @ values) @ W_O
    return writes, writes @ W_U


def patch_logits(
    model, clean, corrupted, layer, head, position
):
    from transformer_lens import utils

    _, donor = model.run_with_cache(clean)
    vector = donor["result", layer][0, position, head]

    def patch(outputs, hook):
        edited = outputs.clone()
        edited[0, position, head] = vector
        return edited

    site = utils.get_act_name("result", layer)
    logits = model.run_with_hooks(corrupted, fwd_hooks=[(site, patch)])
    return logits[0]


def trace_induction(model, text):
    from transformer_lens import utils

    logits, cache = model.run_with_cache(text)
    source = text.index(text[-1]) + 1
    prev = cache["pattern", 0][0].diagonal(-1, -2, -1)
    early = int(prev.mean(-1).argmax())
    weights = cache["pattern", 1][0, :, -1, source]
    late = int(weights.argmax())

    def ablate(layer, head):
        def zero(outputs, hook):
            edited = outputs.clone()
            edited[:, :, head] = 0
            return edited
        return (utils.get_act_name("result", layer), zero)

    with model.hooks(fwd_hooks=[ablate(0, early)]):
        _, changed = model.run_with_cache(text)
    after = changed["pattern", 1][0, late, -1, source]

    target = model.to_single_token(text[source])
    ablated = model.run_with_hooks(text, fwd_hooks=[ablate(1, late)])
    drop = logits[0, -1, target] - ablated[0, -1, target]
    return early, late, float(weights[late]), float(after), float(drop)
