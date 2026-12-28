import json

import pytest
import torch
from fastapi.testclient import TestClient

from circuit_api import db, main
from circuit_api.foundations import EXERCISES
from circuit_api.foundation_model import MODELS, ROOT, load as reference_model
from circuit_api.lens import load_foundation
from circuit_api.runner import run_grade

USER = {"session_id":"foundations"}


@pytest.mark.parametrize("slug", EXERCISES)
def test_public_starter_and_held_out_solution(tmp_path, monkeypatch, slug):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "tests.sqlite3")
    with TestClient(main.app) as client:
        challenge = client.get("/api/challenges/"+slug).json()
        assert "explanation" not in challenge
        def submit(source):
            run = client.post("/api/runs", json=dict(**USER, challenge_id=slug, source=source)).json()
            assert run["status"] == "complete", run
            response = client.post("/api/submissions", json=dict(**USER, run_id=run["run_id"]))
            assert response.is_success, response.text
            return response.json()
        starter = challenge["starter_code"]
        failed = submit(starter)
        assert not failed["passed"] and "explanation" not in failed, failed
        reference = main.reference(challenge)["canonical_solution"].split("```python")[1].split("```")[0]
        grade = submit(reference + "\n" + starter.split("# %%")[1].split("\n",1)[1])
        assert grade["passed"] and grade["progress"]["completed_independently"], grade
        assert grade["score"] == 100 and grade["explanation"]
        problems = client.get("/api/challenges", params=USER).json()
        assert next(row for row in problems if row["id"]==slug)["progress"] == "Solved"


@pytest.mark.parametrize("slug,source", [
    ("previous-token", "def detect_previous_token_heads(*args): return [(0,4),(0,7)]"),
    ("zero-ablation", "def zero_head(x,h): return torch.zeros_like(x)"),
    ("the-decoy", "def compare_twins(*args): return [(4, 1000),(7, 0)]"),
    ("repair-prediction", "def patch_logits(model, clean, *args): return model(clean)"),
    ("induction", "def trace_induction(*args): return (4,6,1,0,7)"),
])
def test_shortcuts_do_not_pass(slug,source):
    grade = run_grade(dict(challenge_id=slug, model_name=EXERCISES[slug]["model"]["name"],
                           source=source, seed=33))
    assert not grade["passed"] and grade["score"] < 100


def test_model_invariants_and_export(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path/"export.sqlite3")
    monkeypatch.setenv("CIRCUITLAB",str(ROOT.parents[2]))
    for name in MODELS:
        path = ROOT / (name+".pt")
        model = load_foundation(path)
        test = load_foundation(path, [list(reversed(range(10)))]*2)
        assert torch.allclose(model("ABCDEA"),test("ABCDEA"),atol=1e-4)
        assert int(model("ABCDEA")[0, -1].argmax()) == (4 if name == MODELS[0] else 1)
    with TestClient(main.app) as client:
        slug = "previous-token"
        body = dict(**USER, challenge_id=slug, source="print(model(dataset[0]).shape)")
        book = json.loads(client.post("/api/investigation/notebook",json=body).json()["content"])
        space = {}
        for cell in book["cells"]:
            exec(cell["source"], space)
        assert space["model"].cfg.n_heads == 10
        assert space["model"].tokenizer is space["tokenizer"]
        result = client.post("/api/missions/previous-token/reveal",json=USER).json()
        assert result["progress"]["solution_revealed"]
        assert "def compare_twins" not in result["explanation"]["canonical_solution"]
        assert client.get("/api/challenges",params=USER).json()[1]["progress"] == "Revealed"



@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive:UserWarning")
@pytest.mark.parametrize("slug", EXERCISES)
def test_problem_examples_match_public_model_and_documented_inputs(slug, capsys):
    """Execute the exact snippets that a learner can copy into their editor."""
    import inspect
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from circuit_api.challenge_store import get_challenge

    spec = get_challenge(slug)
    lesson = spec["lesson"]
    model = load_foundation(ROOT / (spec["model"]["name"] + ".pt"))
    base = dict(torch=torch, model=model, tokenizer=model.tokenizer, plt=plt,
                dataset=["".join(t) for t in spec["public_dataset"]])
    worked = main.reference(spec)["canonical_solution"]
    primary = worked.split("```python")[1].split("```")[0]
    scope = base.copy()
    exec(primary, scope)
    schema = spec["submission_schema"]
    assert list(inspect.signature(scope[schema["function"]]).parameters) == [
        p["name"] for p in lesson["parameters"]]
    assert len(lesson["practice_examples"]) >= 2
    for example in lesson["practice_examples"]:
        capsys.readouterr()
        exec(example["code"], scope.copy())
        assert capsys.readouterr().out.strip() == example["output"]
    if slug == "inside-transformer":
        example = lesson["practice_examples"][0]
        _, cache = model.run_with_cache("".join(example["attention_labels"]))
        attention = cache["pattern", 0][0, 0]
        assert torch.equal(attention.round(decimals=4), torch.tensor(example["attention_weights"]))
    for concept in lesson["concepts"]:
        exec(concept["code"], base.copy())
    for tool in spec["tool_reference"]:
        exec(tool.get("example", ""), base.copy())
    plt.close("all")


@pytest.mark.parametrize("slug", EXERCISES)
def test_editorial_paths_are_independent_solutions(slug):
    import re

    spec = EXERCISES[slug]
    worked = main.reference(spec)["canonical_solution"]
    methods = re.findall(r"```python\n(.*?)\n```", worked, flags=re.S)
    assert len(methods) >= 2
    if slug == "inside-transformer":
        assert len(methods) == 3
        assert "run_with_hooks" in methods[1] and "result" in methods[1]
    # The first method already goes through Run and Submit in the API test.
    for method in methods[1:]:
        grade = run_grade(dict(challenge_id=slug, model_name=spec["model"]["name"],
                               source=method, seed=832))
        assert grade["passed"], grade


@pytest.mark.parametrize("body,diagnosis", [
    ("print(cache['pattern', layer].shape)", "returned None"),
    ("return cache['pattern', layer], cache['result', layer]", "all ten heads"),
    ("return cache['pattern', layer][0,head], cache['v', layer][0,:,head]", "eight values"),
    ("return cache['pattern', layer][:,head], cache['result', layer][:,:,head]", "batch item 0"),
])
def test_first_exercise_diagnoses_common_mistakes(body, diagnosis):
    source = ("def read_head(model, text, layer, head):\n"
              "    _, cache = model.run_with_cache(text)\n    " + body)
    grade = run_grade(dict(challenge_id="inside-transformer", model_name="foundation-copy",
                           source=source, seed=481))
    assert not grade["passed"]
    assert diagnosis in " ".join(grade["feedback"])


@pytest.mark.parametrize("checkpoint", [m + suffix for m in MODELS for suffix in ("", "-transfer")])
def test_native_lens_is_faithful_on_mixed_length_batches(checkpoint):
    from transformer_lens import ActivationCache, HookedTransformer, utils

    path = ROOT / (checkpoint + ".pt")
    reference = reference_model(path)
    model = load_foundation(path)
    assert isinstance(model, HookedTransformer)
    assert (model.cfg.n_layers, model.cfg.n_heads, model.cfg.d_head) == (2, 10, 8)
    assert model.cfg.default_prepend_bos is False and model.cfg.use_attn_result
    texts = ["A", "ABC", "BAACBA", "ABCDEFGHIJKLMNOP"]
    ids = model.to_tokens(texts)
    assert model.to_str_tokens("ABC") == list("ABC")
    assert ids[0, 1:].eq(model.tokenizer.pad_token_id).all()
    assert model.to_single_token("P") == 15
    with pytest.raises(ValueError):
        model.to_tokens("ABCQ")
    with pytest.raises(ValueError):
        model.to_tokens("A" * 17)

    logits, cache = model.run_with_cache(ids)
    assert isinstance(cache, ActivationCache)
    assert logits.shape == (4, 16, 16)
    seen = {}

    def observe(patterns, hook):
        seen[hook.layer()] = patterns.clone()

    hooks = [(utils.get_act_name("pattern", i), observe) for i in range(model.cfg.n_layers)]
    assert torch.equal(model.run_with_hooks(texts, fwd_hooks=hooks), logits)
    assert set(seen) == {0, 1}
    for i, text in enumerate(texts):
        n = len(text)
        trace = reference.run_with_trace(text)
        torch.testing.assert_close(logits[i, :n], trace.logits, atol=3e-5, rtol=1e-5)
        for layer in range(model.cfg.n_layers):
            assert torch.equal(cache["pattern", layer], seen[layer])
            torch.testing.assert_close(seen[layer][i, :, :n, :n], trace.attention[layer], atol=3e-6, rtol=1e-5)
            for name, original in (("q", trace.query), ("k", trace.key), ("v", trace.head_values),
                                   ("result", trace.head_outputs)):
                torch.testing.assert_close(cache[name, layer][i, :n].transpose(0, 1),
                                           original[layer], atol=2e-5, rtol=1e-5)
            torch.testing.assert_close(cache["resid_post", layer][i, :n],
                                       trace.residual_by_layer[layer + 1], atol=2e-5, rtol=1e-5)

    def zero(result, hook):
        result[:, :, 0] = 0

    altered = model.run_with_hooks(texts, fwd_hooks=[(utils.get_act_name("result", 0), zero)])
    for i, text in enumerate(texts):
        torch.testing.assert_close(altered[i, :len(text)], reference(text, ablate=(0, 0)), atol=3e-5, rtol=1e-5)
    assert torch.equal(model(ids), logits)  # Hooks are scoped to one call.


def test_logit_attribution_respects_block_norms_and_linear_readout():
    model = load_foundation(ROOT / "foundation-copy.pt")
    logits, cache = model.run_with_cache(["ABC", "DEF"])
    stack = cache.decompose_resid(apply_ln=True)
    torch.testing.assert_close(stack.sum(0), cache["resid_post", -1])
    attrs = cache.logit_attrs(stack, "A", "B")
    torch.testing.assert_close(attrs.sum(0) + model.b_U[0] - model.b_U[1],
                               logits[:, :, 0] - logits[:, :, 1], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(cache.logit_attrs(stack, "A", "B", batch_slice=1), attrs[:, 1])
    one = cache.apply_slice_to_batch_dim(1)
    torch.testing.assert_close(one.decompose_resid(apply_ln=True), stack[:, 1])
    inputs = cache["resid_pre", 0]
    normalized = (inputs - inputs.mean(-1, keepdim=True)) / cache["blocks.0.ln1.hook_scale"]
    torch.testing.assert_close(cache.apply_ln_to_stack(inputs[None], layer=0)[0], normalized)
    _, raw = model.run_with_cache("ABC", return_cache_object=False, remove_batch_dim=True)
    assert isinstance(raw, dict) and raw["hook_embed"].shape == (3, 40)


def test_single_argument_hook_reports_the_callback_contract():
    from circuit_api.runner import run_code

    result = run_code("""from transformer_lens import utils
def see_pattern(patterns):
    print(patterns.shape)
model.run_with_hooks(dataset, fwd_hooks=[(utils.get_act_name("pattern", 0), see_pattern)])
""", "previous-token", EXERCISES["previous-token"])
    assert "unexpected keyword argument 'hook'" in result["error"]
    assert "solution.py" in result["traceback"]
    assert "see_pattern(patterns, hook)" in result["traceback"]


def test_previous_token_native_hook_replays_only_real_positions():
    source = """from transformer_lens import HookedTransformer, utils

def detect_previous_token_heads(model, dataset, threshold=0.9):
    assert isinstance(model, HookedTransformer)
    if not any(len(t) > 1 for t in dataset):
        return []
    valid = torch.ones(model.cfg.n_layers, model.cfg.n_heads, dtype=torch.bool)

    def see_pattern(patterns, hook):
        for b, text in enumerate(dataset):
            n = len(text)
            stripe = patterns[b, :, :n, :n].diagonal(-1, -2, -1)
            valid[hook.layer()] &= (stripe >= threshold).all(-1)

    hooks = [(utils.get_act_name("pattern", i), see_pattern) for i in range(model.cfg.n_layers)]
    model.run_with_hooks(dataset, fwd_hooks=hooks)
    return valid.nonzero().tolist()
"""
    job = dict(challenge_id="previous-token", model_name="foundation-copy", seed=845)
    verified = run_grade(dict(job, source=source))
    assert verified["passed"] and verified["checks"]["passed"] == 12
    padded = run_grade(dict(job, source=source.replace("n = len(text)", "n = patterns.size(-1)")))
    assert not padded["passed"]
