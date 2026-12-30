import hashlib
import json
import runpy
from itertools import combinations
from pathlib import Path

import pytest
import torch

from circuit_api.challenge_store import get_challenge
from circuit_api.grader import grade_palindrome
from circuit_api.model import ModelAdapter
from circuit_api.palindrome import generate_examples, load_checkpoint
from circuit_api.palindrome_data import ALPHABET, DIGEST, LENGTHS, diagnostic, families

DOCS = Path(__file__).resolve().parents[2] / "docs/research"
SOURCE = (DOCS / "palindrome_solution.py").read_text()
CLAIM = runpy.run_path(str(DOCS / "palindrome_solution.py"))["submission"]
CHECKPOINT = Path(__file__).parents[1] / "circuit_api/checkpoints/palindrome-machine.pt"


def challenge():
    return get_challenge("palindrome-machine")


def grade(stage, claim=CLAIM, source=SOURCE, record=None):
    return grade_palindrome(claim, {}, [], [], str(CHECKPOINT), milestone_id=stage, source=source,
                            record=record or {"head": claim.get("head"), "claim": claim})


def test_checkpoint_provenance_and_documented_behavior_are_real():
    model = ModelAdapter(load_checkpoint(str(CHECKPOINT)))
    item = challenge()
    provenance = json.loads(CHECKPOINT.with_suffix(".provenance.json").read_text())
    assert provenance["seed"] == 1729
    assert provenance["validation_accuracy"] >= 0.98
    assert model.n_layers == 3 and model.n_heads == 4
    public = [int(model(tokens)[-1].argmax()) == model.target_id(tokens) for tokens in item["public_dataset"]]
    hidden = [int(model(tokens)[-1].argmax()) == model.target_id(tokens) for tokens in item["hidden_dataset"]]
    assert sum(public) / len(public) == 1.0
    assert sum(hidden) / len(hidden) >= 0.97
    assert any(not correct for correct in hidden)
    assert sum(int(model(tokens)[-1].argmax()) == model.target_id(tokens)
               for tokens, _ in generate_examples(200, seed=992, lengths=range(13, 17))) / 200 < 0.7


def test_cached_trace_is_reused_and_exposes_real_tensor_shapes(monkeypatch):
    model = ModelAdapter(load_checkpoint(str(CHECKPOINT)))
    calls = 0
    original = model.run_with_trace

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "run_with_trace", counted)
    logits, cache = model.run_with_cache(list("ABCCBA"))
    assert calls == 1
    assert logits.shape == (8, 2)
    assert cache["blocks.0.attn.pattern"].shape == (4, 8, 8)
    assert cache["blocks.2.mlp.hook_post"].shape[-1] == 96
    assert model.W_Q.shape[:2] == (3, 4)



def test_frozen_weights_and_controlled_groups():
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == DIGEST
    groups = []
    for split, lengths in LENGTHS.items():
        rows = diagnostic(split)
        assert sum(row["label"] for row in rows) == len(rows) // 2
        assert all(row["label"] == (row["tokens"] == row["tokens"][::-1]) for row in rows)
        groups.append({"".join(r["tokens"]) for r in rows})
        for n in lengths:
            for i in range(n):
                if i == n-1-i:
                    continue
                for repeated in [True, False]:
                    values = [r["tokens"][i] for r in rows if not r["label"] and r["position"] == i
                              and len(r["tokens"]) == n and r["repeated"] == repeated]
                    assert sorted(values) == list(ALPHABET)
    assert all(a.isdisjoint(b) for a,b in combinations(groups, 2))
    sets = runpy.run_path(str(DOCS/"palindrome_experiments.py"))["build_controlled_sets"](count=100)
    for n,key in enumerate(("single_mismatch","two_mismatch","three_mismatch"),1):
        assert all(sum(a!=b for a,b in zip(t,t[::-1])) == 2*n for t,_ in sets[key])


@torch.inference_mode()
def test_real_controls_and_fresh_revisions():
    model = load_checkpoint(str(CHECKPOINT))
    all_prefixes = set()
    for split, count, seed, attempt in [("public",3,147,0), ("development",8,147,0),
                                        ("transfer",12,2901,0), ("transfer",12,2901,1)]:
        groups = families(model, split, count, seed, attempt)
        assert len(groups) == count * len(LENGTHS[split])
        for group in groups:
            prefix = group[0][:-1]
            assert prefix not in all_prefixes
            all_prefixes.add(prefix)
            assert len(set(group)) == 3 and all(s[:-1] == prefix and s != s[::-1] for s in group)
            assert [int(model(s)[-1].argmax()) for s in group] == [1,0,0]


def test_old_shortcuts_fail_and_qualitative_claims_are_distinct():
    shortcut = {"components":[{"layer":0,"head":0}], "score":1e20}
    assert not grade("discover", shortcut)["passed"]
    assert not grade("discover", dict(mistake="DAE",control="DAG"))["passed"]
    assert not grade("discover", dict(mistake="HGGH",control="HGGA"))["passed"]
    for claim in [dict(alternative=CLAIM["head"]), dict(alternative_hypothesis=CLAIM["hypothesis"]),
                  dict(rival_forecast=-1),dict(falsifier="")]:
        assert not grade("falsify", CLAIM | claim)["passed"]
    assert not grade("defense", record={"head":[0,0],"claim":CLAIM | {"forecast":1}})["passed"]


@pytest.mark.parametrize("stage,source", [
    ("characterize", "def error_counts(model, rows): return {}"),
    ("locate", "def contrast(*args): return 0"),
    ("explain", SOURCE.replace("q.numel()**0.5", "1")),
    ("explain", SOURCE.replace("delta(donor, dest)", "delta(dest, donor)")),
    ("falsify", "def transfer(model,a,b,c,head): return [1e10,0,0]"),
    ("falsify", """def transfer(model,a,b,c,head):
    for p in model.parameters(): p.zero_()
    return [0,0,0]"""),
    ("falsify", """def transfer(model,a,b,c,head):
    def m(text): return float(model(text)[-1,1]-model(text)[-1,0])
    # Copying EOS into a linear readout simply substitutes the donor margin.
    return [m(b)-m(a),m(a)-m(b),m(b)-m(c)]"""),
])
def test_incorrect_computations_and_destructive_shortcuts(stage,source):
    assert not grade(stage, source=source)["passed"]


def test_negative_result_retains_measurement_credit_and_another_route_passes():
    wrong = grade("defense", CLAIM | {"forecast":14,"rival_forecast":-8})
    assert not wrong["passed"] and wrong["score"] == 5
    assert wrong["checks"]["contrast"] < 0 and wrong["checks"]["standard_error"] > 0
    assert "comparison head" in wrong["feedback"][1]
    wrong_mechanism = grade("defense", CLAIM | {"hybrid_sign":"negative"})
    assert not wrong_mechanism["passed"] and "opposite sign" in wrong_mechanism["feedback"][0]
    other = grade("defense", CLAIM | {"head":[0,1],"alternative":[0,3],"forecast":-7})
    assert other["passed"], other
    values_route = grade("defense", CLAIM | {"head":[1,0], "alternative":[0,0], "forecast":12,
                                             "rival_forecast":-6, "hybrid_sign":"negative"})
    assert values_route["passed"], values_route


def test_zero_last_block_route_can_be_a_control_but_cannot_explain_the_decision():
    null = grade("falsify", CLAIM | {"head":[2,1],"alternative":[0,0]})
    assert not null["passed"] and null["score"] == 5 and null["checks"]["null_route"]
    assert grade("falsify", CLAIM | {"alternative":[2,1]})["passed"]


@pytest.mark.parametrize("name", ["palindrome-machine", "replicas/machine-a", "replicas/machine-b",
                                  "replicas/machine-c", "replicas/machine-d"])
def test_research_transformerlens_copy_preserves_classifier_and_activations(name):
    from transformer_lens import HookedTransformer, utils

    original = ModelAdapter(load_checkpoint(str(CHECKPOINT.parent / (name + ".pt"))))
    lens = original.lens
    assert isinstance(lens, HookedTransformer) and original.lens is lens
    assert (original.cfg.n_layers, original.cfg.n_heads, lens.cfg.d_mlp) == (3, 4, 96)
    assert lens.to_str_tokens("DAD") == ["<BOS>", "D", "A", "D", "<EOS>"]
    texts = ["DAD", "DAG", "HABAAACBCAAB"]
    logits, cache = lens.run_with_cache(texts)
    for b, text in enumerate(texts):
        n = len(text) + 2
        trace = original.run_with_trace(text)
        torch.testing.assert_close(logits[b, :n], trace.logits, atol=4e-5, rtol=1e-5)
        for i in range(lens.cfg.n_layers):
            for site, original_output in (("post", trace.mlp_activations), ("mlp_out", trace.mlp_outputs),
                                          ("resid_post", trace.residual_by_layer[1:])):
                torch.testing.assert_close(cache[site, i][b, :n], original_output[i], atol=2e-5, rtol=1e-5)
            torch.testing.assert_close(cache["pattern", i][b, :, :n, :n], trace.attention[i], atol=3e-6, rtol=1e-5)

    def zero(x, hook):
        return torch.zeros_like(x)
    altered = lens.run_with_hooks("DAG", fwd_hooks=[(utils.get_act_name("mlp_out", 1), zero)])
    torch.testing.assert_close(altered[0], original("DAG", ablate_mlp=1), atol=4e-5, rtol=1e-5)


def test_guided_grader_accepts_native_lens_hooks():
    source = """from transformer_lens import utils

def contrast(model, text, other, head):
    _, cache = model.lens.run_with_cache(text)
    p = cache['pattern', head[0]][0, head[1], -2]
    return p[1] - p[other + 1]

def ablate_pair(model, mistake, control, head):
    def remove(x, hook):
        x[:, :, head[1]] = 0
    lens = model.lens
    before = lens([mistake, control])
    after = lens.run_with_hooks([mistake, control], fwd_hooks=[(utils.get_act_name("result", head[0]), remove)])
    delta = (after - before)[:, -1]
    return delta[:, 1] - delta[:, 0]
"""
    report = grade("locate", source=source)
    assert report["passed"], report


@pytest.mark.parametrize("challenge_id", ["palindrome-machine", "center-mismatch"])
def test_research_lens_examples_in_real_worker(challenge_id):
    from circuit_api.runner import run_code

    item = get_challenge(challenge_id)
    if challenge_id == "center-mismatch":
        item["model"]["name"] = "machine-a"
    snippets = [t["example"] for t in item["tool_reference"]
                if "lens" in t["name"] or "Forward hooks" in t["name"]]
    result = run_code("\n".join([item["starter_code"], *snippets]), challenge_id, item)
    assert result["status"] == "complete", result
    assert "blocks.1.hook_mlp_out" in result["stdout"]
    assert "torch.Size([1, 4, 5, 5])" in result["stdout"]
