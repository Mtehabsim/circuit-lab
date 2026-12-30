"""Convert the trained CircuitLab weights into native TransformerLens models.

The training implementation stays separate so the grader can independently
recompute targets without going through this conversion or the learner's hooks.
"""
from pathlib import Path

import torch
from torch import nn
from transformer_lens import ActivationCache, HookedTransformer, HookedTransformerConfig
from transformer_lens.utils import Slice
from transformers import PreTrainedTokenizer

from .foundation_model import VOCAB, load as load_reference
from .palindrome import ALPHABET, BOS, EOS, PalindromeTransformer


class LinearReadoutCache(ActivationCache):
    """These models normalize block inputs but read logits from the raw residual."""

    def apply_ln_to_stack(self, residual_stack, layer=None, mlp_input=False, pos_slice=None,
                          batch_slice=None, has_batch_dim=True, recompute_ln=False):
        if layer not in (None, -1, self.model.cfg.n_layers):
            return super().apply_ln_to_stack(residual_stack, layer, mlp_input, pos_slice,
                                             batch_slice, has_batch_dim, recompute_ln)
        # For the identity readout only batch selection remains. As in Lens,
        # the caller has already selected the positions in residual_stack.
        if has_batch_dim and batch_slice is not None:
            selection = batch_slice if isinstance(batch_slice, Slice) else Slice(batch_slice)
            return selection.apply(residual_stack, dim=1)
        return residual_stack

    def apply_slice_to_batch_dim(self, batch_slice):
        sliced = super().apply_slice_to_batch_dim(batch_slice)
        return type(self)(sliced.cache_dict, self.model, has_batch_dim=sliced.has_batch_dim)


class LinearReadoutTransformer(HookedTransformer):
    """Use native hooks and cache collection with a checkpoint-specific readout."""

    def run_with_cache(self, *args, return_cache_object=True, remove_batch_dim=False, **kwargs):
        output, cache = super().run_with_cache(
            *args, return_cache_object=False, remove_batch_dim=remove_batch_dim, **kwargs
        )
        if return_cache_object:
            cache = LinearReadoutCache(cache, self, has_batch_dim=not remove_batch_dim)
        return output, cache


class LetterTokenizer(PreTrainedTokenizer):
    """A local Hugging Face tokenizer with one token per letter and right padding."""

    def __init__(self, context_length, *, classifier=False):
        self.letters = "".join(ALPHABET) if classifier else VOCAB
        self.boundaries = classifier
        self.alphabet = {letter: i for i, letter in enumerate(self.letters)}
        special = {}
        if classifier:
            self.alphabet.update({BOS: len(ALPHABET), EOS: len(ALPHABET) + 1})
            special.update(bos_token=BOS, eos_token=EOS)
        self.alphabet["<pad>"] = len(self.alphabet)
        self.symbols = tuple(self.alphabet)
        # TransformerLens accepts a tokenizer configured for BOS, then checks
        # encode("") to see whether one is inserted.
        super().__init__(name_or_path="circuitlab-letters", add_bos_token=True,
                         model_max_length=context_length, pad_token="<pad>",
                         clean_up_tokenization_spaces=False, **special)

    @property
    def vocab_size(self):
        return len(self.alphabet)

    def get_vocab(self):
        return {**self.alphabet, **self.added_tokens_encoder}

    def _tokenize(self, text):
        limit = self.model_max_length - (2 if self.boundaries else 0)
        if len(text) > limit or any(c not in self.letters for c in text):
            raise ValueError(f"Use at most {limit} letters, A through {self.letters[-1]}.")
        return list(text)

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        if token_ids_1 is not None:
            raise ValueError("Use a batch of strings instead of a paired sequence.")
        if self.boundaries:
            return [self.bos_token_id, *token_ids_0, self.eos_token_id]
        return list(token_ids_0)

    def _convert_token_to_id(self, token):
        return self.alphabet[token]

    def _convert_id_to_token(self, index):
        return self.symbols[index]

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens)


def load_foundation(path: str | Path, permutation=None) -> HookedTransformer:
    return convert(load_reference(path, permutation).inner)


@torch.no_grad()
def convert(source) -> HookedTransformer:
    classifier = isinstance(source, PalindromeTransformer)
    tokenizer = LetterTokenizer(source.position.num_embeddings, classifier=classifier)
    config = HookedTransformerConfig(
        n_layers=source.n_layers, n_heads=source.n_heads, d_head=source.q_proj.size(-1),
        n_ctx=source.position.num_embeddings, d_model=source.d_model,
        d_vocab=tokenizer.vocab_size, d_vocab_out=source.unembed.out_features,
        attn_only=not classifier, normalization_type="LN", eps=source.ln_attn[0].eps,
        d_mlp=source.mlp_in.size(-1) if classifier else None,
        act_fn="gelu" if classifier else None,
        default_prepend_bos=classifier, use_attn_result=True, init_weights=False, device="cpu",
    )
    model = LinearReadoutTransformer(config, tokenizer=tokenizer)
    # The source has a pre-attention LayerNorm in each block and a *linear*
    # readout. Drop the extra final normalization and rebuild the hook registry.
    model.ln_final = nn.Identity()
    model.setup()
    model.embed.W_E[:-1].copy_(source.embedding.weight)
    model.embed.W_E[-1].zero_()  # Input-only padding cannot affect earlier causal positions.
    model.pos_embed.W_pos.copy_(source.position.weight)
    model.unembed.W_U.copy_(source.unembed.weight.T)
    model.unembed.b_U.copy_(source.unembed.bias)
    for i, block in enumerate(model.blocks):
        block.ln1.w.copy_(source.ln_attn[i].weight)
        block.ln1.b.copy_(source.ln_attn[i].bias)
        for name in "QKVO":
            getattr(block.attn, f"W_{name}").copy_(getattr(source, f"{name.lower()}_proj")[i])
            getattr(block.attn, f"b_{name}").zero_()
        if classifier:
            block.ln2.w.copy_(source.ln_mlp[i].weight)
            block.ln2.b.copy_(source.ln_mlp[i].bias)
            block.mlp.W_in.copy_(source.mlp_in[i])
            block.mlp.W_out.copy_(source.mlp_out[i])
            block.mlp.b_in.zero_()
            block.mlp.b_out.zero_()
    return model.eval().requires_grad_(False)
