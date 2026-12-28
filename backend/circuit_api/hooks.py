"""One general intervention mechanism for the palindrome transformers.

A hook is ordinary Python. It receives a copy of one activation and may edit it in
place or return a replacement. Every named intervention (Q/K/V patching, pattern
replacement, neuron edits, projections, path patching) is a few lines on top of it.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

# In the order a forward pass computes them within a layer.
SITES = ("resid_pre", "q", "k", "v", "scores", "pattern", "head_out",
         "resid_mid", "mlp_post", "mlp_out", "resid_post")


def run_with_hooks(model, tokens, hooks=None):
    """Return (logits, cache). hooks maps (site, layer) to a function of that activation.

    cache[site, layer] holds the activation after any edit. Positions count BOS as 0.
    Head sites are [head, position, ...]; residual and MLP sites are [position, ...].
    """
    hooks = dict(hooks or {})
    for key in hooks:
        if not (isinstance(key, tuple) and len(key) == 2 and key[0] in SITES and key[1] in range(model.n_layers)):
            raise ValueError(f"Unknown hook {key!r}. Use (site, layer) with a site from {', '.join(SITES)}.")
    ids = model.encode(tokens)
    n = len(ids)
    cache = {}

    def at(site, layer, value):
        edit = hooks.get((site, layer))
        if edit is not None:
            draft = value.clone()
            returned = edit(draft)
            changed = draft if returned is None else returned
            if not isinstance(changed, torch.Tensor) or changed.shape != value.shape:
                raise ValueError(f"The {site} hook on layer {layer} must keep shape {list(value.shape)}.")
            value = changed.to(value.dtype)
        cache[site, layer] = value
        return value

    causal = model.causal_mask[:n, :n]
    x = model.embedding(ids) + model.position(torch.arange(n, device=ids.device))
    for layer in range(model.n_layers):
        x = at("resid_pre", layer, x)
        z = model.ln_attn[layer](x)
        q, k, v = [at(name, layer, torch.einsum("td,hdf->htf", z, weight[layer]))
                   for name, weight in (("q", model.q_proj), ("k", model.k_proj), ("v", model.v_proj))]
        scores = torch.einsum("htd,hsd->hts", q, k) / math.sqrt(q.shape[-1])
        scores = at("scores", layer, scores.masked_fill(causal, -torch.inf)).masked_fill(causal, -torch.inf)
        pattern = at("pattern", layer, scores.softmax(-1))
        if ("pattern", layer) in hooks and pattern.masked_select(causal).abs().max() > 1e-6:
            raise ValueError("This pattern lets a position read a later token. Keep attention causal.")
        out = torch.einsum("htd,hdf->htf", torch.einsum("hts,hsd->htd", pattern, v), model.o_proj[layer])
        x = at("resid_mid", layer, x + at("head_out", layer, out).sum(0))
        neurons = at("mlp_post", layer, F.gelu(model.ln_mlp[layer](x) @ model.mlp_in[layer]))
        x = at("resid_post", layer, x + at("mlp_out", layer, neurons @ model.mlp_out[layer]))
    return model.unembed(x), cache
