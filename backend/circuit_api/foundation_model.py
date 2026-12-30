"""Small attention-only teaching transformers. See train_foundations for provenance."""
import math
from pathlib import Path

import torch
from torch import nn

from .model import ModelAdapter, RunTrace

VOCAB = "ABCDEFGHIJKLMNOP"
MODELS = ("foundation-copy", "foundation-induction")
ROOT = Path(__file__).parent / "checkpoints"


class LetterTokenizer:
    def encode(self, tokens):
        if not 1 <= len(tokens) <= 16:
            raise ValueError("Use 1–16 letters, A through P.")
        return torch.tensor([VOCAB.index(t) for t in tokens])

    def decode_id(self, token_id):
        return VOCAB[int(token_id)]


class AttentionLab(nn.Module):
    n_layers, n_heads, d_model, d_head = 2, 10, 40, 8
    behavior = "letters"

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 40)
        self.position = nn.Embedding(16, 40)
        for key in "qkv":
            setattr(self, key + "_proj", nn.Parameter(torch.randn(2, 10, 40, 8) * 0.12))
        self.o_proj = nn.Parameter(torch.randn(2, 10, 8, 40) * 0.08)
        self.ln_attn = nn.ModuleList([nn.LayerNorm(40) for _ in range(2)])
        self.unembed = nn.Linear(40, 16)
        self.register_buffer("causal_mask", torch.ones(16, 16, dtype=torch.bool).triu(1))

    def encode(self, tokens):
        return LetterTokenizer().encode(tokens)

    def batch(self, ids, hooks=None):
        """Use the same computation for training, caching, and hook interventions."""
        hooks = hooks or {}
        cache = {}

        def at(name, value):
            key = (name, layer)
            if key in hooks:
                draft = value[0].clone()
                result = hooks[key](draft)
                changed = draft if result is None else result
                if not isinstance(changed, torch.Tensor) or changed.shape != value[0].shape:
                    raise ValueError(f"{key} must keep shape {tuple(value[0].shape)}")
                value = changed.unsqueeze(0)
            cache[key] = value
            return value

        n = ids.size(1)
        x = self.embedding(ids) + self.position(torch.arange(n))
        for layer in range(2):
            x = at("resid_pre", x)
            z = self.ln_attn[layer](x)
            q, k, v = [at(name, torch.einsum("btd,hdf->bhtf", z, weight[layer]))
                       for name, weight in zip("qkv", (self.q_proj, self.k_proj, self.v_proj))]
            scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
            scores = at("scores", scores.masked_fill(self.causal_mask[:n, :n], -torch.inf))
            pattern = at("pattern", scores.softmax(-1))
            writes = at("head_out", (pattern @ v) @ self.o_proj[layer])
            x = at("resid_post", x + writes.sum(1))
        if hooks.keys() - cache.keys():
            raise ValueError(f"Unknown hook {hooks.keys() - cache.keys()}")
        return self.unembed(x), cache

    def run_with_hooks(self, tokens, hooks=None):
        logits, cache = self.batch(self.encode(tokens)[None], hooks)
        return logits[0], {key: x[0] for key, x in cache.items()}

    def run_with_trace(self, tokens, *, ablate=None, patch=None):
        def intervention(layer):
            def edit(x):
                if ablate is not None:
                    for l, h in ([ablate] if isinstance(ablate, tuple) else ablate):
                        if layer == l:
                            x[h] = 0
                if patch is not None and patch[0] == layer:
                    x[patch[1], patch[2]] = patch[3]
            return edit
        hooks = {("head_out", i): intervention(i) for i in range(2)} if ablate is not None or patch else {}
        logits, cache = self.run_with_hooks(tokens, hooks)
        def stack(name):
            return torch.stack([cache[name, i] for i in range(2)])
        residual = torch.stack([cache["resid_pre", 0], *stack("resid_post")])
        return RunTrace(logits, stack("pattern"), residual[-1], stack("v"), stack("head_out"),
                        residual, stack("q"), stack("k"), stack("scores"))

    def forward(self, tokens, *, ablate=None):
        return self.run_with_trace(tokens, ablate=ablate).logits


def load(path, permutation=None):
    model = AttentionLab()
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if permutation is not None:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weights[name] = torch.stack([layer[order] for layer, order in zip(weights[name], permutation)])
    model.load_state_dict(weights)
    return ModelAdapter(model.eval().requires_grad_(False))

