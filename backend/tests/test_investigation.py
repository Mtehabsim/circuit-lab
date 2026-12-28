import json
import runpy
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from circuit_api import db, investigation_api, main
from circuit_api.hooks import SITES
from circuit_api.investigation import CRITERIA, Invalid, check_commitment, credit, grade_behavior, grade_experiment, sharp
from circuit_api.model import ModelAdapter
from circuit_api.palindrome import load_checkpoint
from circuit_api.palindrome_data import REPLICAS
from circuit_api.runner import _ensure_checkpoint

DOCS = Path(__file__).resolve().parents[2] / "docs/research"
SOLUTION = (DOCS / "center_solution.py").read_text()
MACHINE = str(_ensure_checkpoint("machine-a"))
CLAIM = dict(question="Where?", hypothesis="Here.", rival="There.", predicts=[-9, -5], rival_predicts=[-2, 2])


def step(number):
    return SOLUTION.replace("EXPERIMENT = 1\n", f"EXPERIMENT = {number}\n")


def claim(number, tmp_path):
    path = tmp_path / "step.py"
    path.write_text(step(number))
    return runpy.run_path(str(path))["commitment"]


def grade(source, claim=CLAIM, seed=7):
    return grade_experiment(source, claim, MACHINE, seed)


# Building blocks for small experiments. Pairs differ only in the center letter.
PAIR = '''
def pair(model, rng, place=None, good="A"):
    n = rng.choice((10, 11, 12))
    half = [rng.choice("ABCDEFGH") for _ in range((n + 1) // 2)]
    text = half + half[:n // 2][::-1]
    i = n - 1 - (n // 2 - 1 if place is None else place)
    bad = rng.choice([x for x in "BCDEFGH" if x != good])
    if text[i] in (bad, good): return None
    a, b = ["".join(text[:i] + [x] + text[i+1:]) for x in (bad, good)]
    return a, b, i

def swap(model, text, donor, site, layer, index):
    cache = model.run_with_hooks(donor)[1]
    def edit(x): x[index] = cache[site, layer][index]
    return dict(text=text, donor=donor, hooks={(site, layer): edit})
'''


@torch.inference_mode()
@pytest.mark.parametrize("name", ["palindrome-trained", *REPLICAS])
def test_hooked_forward_matches_the_original_and_identity_edits_do_nothing(name):
    model = ModelAdapter(load_checkpoint(str(_ensure_checkpoint(name))))
    text = "ABCDEFABCA"
    trace = model.run_with_trace(text)
    cached, tensors = model.run_with_cache(text)
    assert cached is tensors["logits"] and torch.equal(cached, trace.logits)
    assert torch.equal(model.get_attention(" ".join(text), 1, 2), trace.attention[1, 2])
    logits, cache = model.run_with_hooks(text)
    assert torch.allclose(trace.logits, logits, atol=1e-4)
    assert torch.allclose(trace.head_outputs[1], cache["head_out", 1], atol=1e-4)
    assert torch.allclose(trace.attention[2], cache["pattern", 2], atol=1e-5)
    same, _ = model.run_with_hooks(text, {(s, l): (lambda x: x) for s in SITES for l in range(3)})
    assert torch.equal(same, logits)


@torch.inference_mode()
def test_one_hook_mechanism_expresses_each_kind_of_intervention():
    model = ModelAdapter(load_checkpoint(MACHINE))
    a, b = "ABCDEEDCBF", "ABCDEEDCBA"
    _, donor = model.run_with_hooks(b)
    base, _ = model.run_with_hooks(a)
    # Q, K, V, scores, pattern, neurons and whole outputs can each be swapped.
    for site in SITES:
        swapped, cache = model.run_with_hooks(a, {(site, 1): lambda x, s=site: donor[s, 1]})
        assert torch.allclose(torch.nan_to_num(cache[site, 1]), torch.nan_to_num(donor[site, 1]))
    assert torch.allclose(model.run_with_hooks(a, {("resid_pre", 0): lambda x: donor["resid_pre", 0]})[0], donor_logits(model, b), atol=1e-5)
    # Old head patch and the hook agree.
    old = model.run_with_trace(a, patch=(0, 1, 11, donor["head_out", 0][1, 11])).logits
    def edit(x): x[1, 11] = donor["head_out", 0][1, 11]
    new, _ = model.run_with_hooks(a, {("head_out", 0): edit})
    assert torch.allclose(old, new, atol=1e-4) and not torch.allclose(new, base, atol=1e-2)
    with pytest.raises(ValueError, match="causal"):
        model.run_with_hooks(a, {("pattern", 0): lambda x: torch.full_like(x, 1 / x.shape[-1])})
    with pytest.raises(ValueError, match="shape"):
        model.run_with_hooks(a, {("mlp_out", 0): lambda x: x[1:]})
    with pytest.raises(ValueError, match="Unknown hook"):
        model.run_with_hooks(a, {("head", 0): lambda x: x})


def donor_logits(model, text):
    return model.run_with_hooks(text)[0]


def test_worked_investigation_on_machine_a(tmp_path):
    results = [grade(step(n), claim(n, tmp_path)) for n in (1, 2, 3, 4)]
    assert [r["factors"] for r in results] == [["mismatch location"], ["internal edit"], ["internal edit"], ["internal edit"]]
    assert [r["path"] for r in results] == [False, False, False, True]
    assert [r["outcome"] for r in results] == ["rival supported", "supported", "supported", "supported"]
    assert all(r["sound"] and r["controlled"] and r["central"] for r in results)
    behavior = grade_behavior(SOLUTION, MACHINE, 3)
    assert behavior["passed"] and behavior["accuracy"] > behavior["location_only"]
    assert credit(results, behavior)["complete"] and not credit(results[:3], behavior)["complete"]
    # A refuted hypothesis alone already earns its measurement credit.
    first = credit(results[:1])
    assert {c["id"] for c in first["criteria"] if c["met"]} == {"sound", "controlled", "condition"}


def test_order_and_repetition_matter_for_the_forecast(tmp_path):
    second = grade(step(2), claim(2, tmp_path))
    met = lambda rs: {c["id"] for c in credit(rs)["criteria"] if c["met"]}
    assert "forecast" not in met([second])
    assert "forecast" not in met([second, second])
    broad = grade(step(3), claim(3, tmp_path) | {"predicts": [-40, -1], "rival_predicts": [0, 40]})
    assert broad["outcome"] == "supported" and "forecast" not in met([second, broad])
    assert any("too broad" in note for note in broad["feedback"])
    assert sharp([-9, -5]) and not sharp([-40, -1]) and not sharp([-1, 1])


def test_audit_names_confounds():
    result = grade(PAIR + '''
def trial(model, rng):
    outer, center = pair(model, rng, 0, "B"), pair(model, rng)
    if outer is None or center is None: return None
    return [swap(model, a, b, "head_out", 0, (1, len(a) + 1)) for a, b, i in (outer, center)]
''')
    assert result["sound"] and not result["controlled"]
    assert {"mismatch location", "donor letter"} <= set(result["factors"])
    assert any("Hold all but one fixed" in note for note in result["feedback"])


def test_audit_catches_a_partial_confound_without_flagging_chance():
    from random import Random
    from circuit_api.investigation import differs
    assert differs(["A"] * 60, ["A"] * 46 + ["G"] * 11 + ["C"] * 3)
    rng = Random(3)
    false_alarms = sum(differs(rng.choices("BCDEFGH", k=60), rng.choices("BCDEFGH", k=60)) for _ in range(150))
    assert false_alarms <= 2


@pytest.mark.parametrize("site,layer,index", [
    ("resid_post", 2, "len(a) + 1"),         # overwrite the classifier input
    ("resid_pre", 0, "i + 1"),               # change the letter itself
    ("head_out", 0, "(0, 0)"),               # BOS never sees the difference
])
def test_edits_that_cannot_locate_anything_are_not_sound(site, layer, index):
    result = grade(PAIR + f'''
def trial(model, rng):
    made = pair(model, rng)
    if made is None: return None
    a, b, i = made
    return [swap(model, a, b, "{site}", {layer}, {index}), swap(model, a, b, "head_out", 0, (1, len(a) + 1))]
''')
    assert not result["sound"] and result["problems"]


def test_only_later_additions_to_the_same_edit_count_as_a_path():
    template = PAIR + """
def trial(model, rng):
    made = pair(model, rng)
    if made is None: return None
    a, b, i = made
    own = model.run_with_hooks(a)[1]
    plain, more = [swap(model, a, b, "head_out", 1, (slice(None), len(a) + 1)) for _ in range(2)]
    def hold(x): x[:] = own["SITE"][:]
    def zero(x): x[0, -1] = 0
    more["hooks"]["SITE"] = hold if "SITE"[0] == "mlp_out" else zero
    return [plain, more]
"""
    later = grade(template.replace('"SITE"[0]', '"mlp_out"').replace('"SITE"', '"mlp_out", 1'))
    earlier = grade(template.replace('"SITE"[0]', '"head_out"').replace('"SITE"', '"head_out", 0'))
    assert later["path"] and later["controlled"]
    assert not earlier["controlled"] and not earlier["path"]


def test_identical_arms_compare_nothing():
    result = grade(PAIR + '''
def trial(model, rng):
    made = pair(model, rng)
    if made is None: return None
    a, b, i = made
    return [swap(model, a, b, "head_out", 0, (1, len(a) + 1)) for _ in range(2)]
''')
    assert result["factors"] == [] and not result["controlled"]


def test_values_at_the_same_site_count_as_an_edit_difference():
    result = grade(PAIR + '''
def trial(model, rng):
    made = pair(model, rng)
    if made is None: return None
    a, b, i = made
    def zero(x): x[1, len(a) + 1] = 0
    return [swap(model, a, b, "head_out", 0, (1, len(a) + 1)), dict(text=a, donor=b, hooks={("head_out", 0): zero})]
''')
    assert result["factors"] == ["internal edit"] and result["controlled"]


def test_learner_code_cannot_report_or_tamper_with_the_measurement():
    honest = PAIR + '''
def trial(model, rng):
    made = pair(model, rng)
    if made is None: return None
    a, b, i = made
    return [swap(model, a, b, "head_out", 0, (3, len(a) + 1)), swap(model, a, b, "head_out", 0, (1, len(a) + 1))]
'''
    tampered = honest.replace("def trial(model, rng):", '''import circuit_api.investigation as grader
def trial(model, rng):
    grader.margin = lambda logits: 1e6
    model.inner.unembed.weight.mul_(0)''')
    expected = grade(honest)
    assert expected["contrast"] < -3
    assert abs(grade(tampered)["contrast"] - expected["contrast"]) < 1e-3


@pytest.mark.parametrize("source,message", [
    ("x = 1", "Define trial"),
    ("def trial(model, rng): return None", "0 distinct cases"),
    ("def trial(model, rng): return 3", "must return two arms"),
    ("table = {k: 1 for k in 'AB'}\ndef trial(model, rng): return table", "table is computed at the top level"),
    (PAIR + "def trial(model, rng):\n    import random\n    made = pair(model, random)\n    if made is None: return None\n    a, b, i = made\n"
            "    return [swap(model, a, b, 'head_out', 0, (h, len(a)+1)) for h in (1, 3)]", "rng argument"),
    ("def trial(model, rng): return [dict(text='ABCDEFGHABCDEFGH', hooks={1: 2})] * 2", "3–12 letters"),
])
def test_broken_trials_explain_themselves(source, message):
    with pytest.raises(Invalid, match=message):
        grade(source)


@pytest.mark.parametrize("change", [
    dict(hypothesis=""), dict(rival="here."), dict(predicts=[5, -5]), dict(predicts=[-9, 0]), dict(predicts="down"),
    dict(rival_predicts=[0, float("inf")]), dict(predicts=[True, False]),
])
def test_predictions_must_be_distinct_and_testable(change):
    check_commitment(CLAIM)
    with pytest.raises(Invalid):
        check_commitment(CLAIM | change)


def test_behavior_needs_more_than_the_given_anomaly_and_cannot_call_the_model():
    location = "def predict(text):\n    n = len(text)\n    return next(i for i in range(n//2) if text[i] != text[-1-i]) >= n//2 - 2"
    assert not grade_behavior(location, MACHINE, 3)["passed"]
    with pytest.raises(Invalid, match="string alone"):
        grade_behavior("def predict(text): return bool(model(list(text))[-1].argmax())", MACHINE, 3)
    with pytest.raises(Invalid, match="True"):
        grade_behavior("def predict(text): return 0.5", MACHINE, 3)


def test_open_investigation_through_the_api(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "open.sqlite3")
    who = {"session_id": "open"}
    with TestClient(main.app) as client:
        db.add_machine("open", 0, "machine-a")
        assert client.post("/api/investigation/next-machine", json=who).status_code == 409
        run = client.post("/api/runs", json=who | dict(challenge_id="center-mismatch", source=step(1) + "\nrehearse(trial)\n"
                                                      "assert 'challenge' not in globals()\nprint(len(dataset), margin_check := 1)")).json()
        assert run["status"] == "complete", run
        assert "The arms differ in: mismatch location" in run["stdout"] and "contrast" not in run["stdout"]
        assert run["submission"]["predicts"] == [-3, 3]
        bad = client.post("/api/investigation/commit", json=who | dict(source="x=1", claim=CLAIM)).json()
        assert "Define trial" in bad["invalid"] and bad["state"]["experiments"] == []
        for n in (1, 2, 3, 4):
            body = client.post("/api/investigation/commit", json=who | dict(source=step(n), claim=claim(n, tmp_path))).json()
            assert "debrief" not in body["state"]
        assert body["state"]["earned_points"] == 85
        body = client.post("/api/investigation/behavior", json=who | dict(source=SOLUTION)).json()
        assert body["state"]["complete"] and body["state"]["earned_points"] == 100
        assert "What we measured on your machine" in body["state"]["debrief"] and "L0H3 at EOS" in body["state"]["debrief"]
        report = client.get("/api/investigation/report", params=who).json()["content"]
        assert report.count("## Experiment") == 4 and "rival supported" in report and "def trial" in report
        latest = client.post("/api/investigation/behavior", json=who | dict(source="def predict(text): return False")).json()["state"]
        assert latest["behavior"]["accuracy"] == 0.5 and latest["best_behavior"]["passed"]
        assert latest["complete"] and len(latest["behavior_history"]) == 2
        assert latest["behavior_history"][-1]["source"].endswith("False")
        moved = client.post("/api/investigation/next-machine", json=who).json()
        assert moved["machine"] != "machine-a" and moved["earned_points"] == 0 and not moved["experiments"] and "debrief" not in moved
        stale = who | dict(machine="machine-a", challenge_id="center-mismatch", source="print(1)")
        assert client.post("/api/runs", json=stale).status_code == 409
        assert client.post("/api/investigation/behavior", json=stale).status_code == 409
        assert client.get("/api/sessions/open/runs", params=dict(machine=moved["machine"])).json() == []
        assert client.get("/api/sessions/open/runs", params=dict(machine="machine-a")).json()[0]["result"]["provenance"]["machine"] == "machine-a"
        assert "def trial" in client.get("/api/investigation/report", params=who | dict(machine="machine-a")).json()["content"]
        shown = client.post("/api/investigation/reveal", json=who).json()
        assert shown["revealed"] and shown["debrief"] and not shown["complete"]


def test_notebook_export_runs_outside_the_app(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "export.sqlite3")
    monkeypatch.setenv("CIRCUITLAB", str(DOCS.parents[1]))
    with TestClient(main.app) as client:
        for mission, source in (("center-mismatch", "# %% look\nfirst = dataset[0]\n# %% run\nvalue = float(model.run_with_hooks(first['text'])[0][-1, 1])"),
                                ("palindrome-machine", "# %%\nvalue = float(model(dataset[0]['tokens'])[-1, 1])")):
            book = json.loads(client.post("/api/investigation/notebook", json=dict(session_id="x", challenge_id=mission, source=source)).json()["content"])
            assert len(book["cells"]) == (3 if mission == "center-mismatch" else 2)
            space = {}
            for cell in book["cells"]:
                exec(cell["source"], space)
            assert isinstance(space["value"], float)
    torch.set_grad_enabled(True)


def test_sessions_spread_over_machines(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "machines.sqlite3")
    db.initialize()
    assert {investigation_api.assigned(f"s{i}")[0] for i in range(40)} == set(REPLICAS)
    assert investigation_api.assigned("s1") == investigation_api.assigned("s1")
    assert sum(points for _, points, *_ in CRITERIA) == 100


def test_outcome_requires_full_containment():
    from circuit_api.investigation import outcome
    assert outcome([-5, -3]*30, [-6, -4], [2, 3])["outcome"] == "compatible"
    # "No difference" is a prediction like any other. The whole measured range has to fit inside it.
    assert outcome([0]*60, [-1, 1], [2, 3])["outcome"] == "supported"
    assert outcome([-.3, .3]*30, [-3, 3], [-40, -3.01])["outcome"] == "supported"
    assert outcome([-.3, .3]*30, [-40, -3.01], [-3, 3])["outcome"] == "rival supported"
    # Too noisy to rule out a real difference.
    assert outcome([-9, 9]*30, [-1, 1], [2, 3])["outcome"] == "unresolved"
    assert outcome([-9, 9]*30, [-1, 1], [20, 30])["outcome"] == "compatible"
    assert outcome([-5, -3]*30, [-6, -2], [2, 3])["outcome"] == "supported"
    assert outcome([-4]*60, [-2, -1], [2, 3])["outcome"] == "neither"


def test_call_order_cannot_predict_balanced_verdicts():
    with pytest.raises(Invalid, match="call order"):
        grade_behavior("""n = 0
def predict(text):
    global n
    n += 1
    return n <= 300
""", MACHINE, 3)


@pytest.mark.parametrize("extra", ["", "arms[1]['hooks']['mlp_out', 2] = dummy"])
def test_manufactured_effect_and_dummy_hold_receive_no_credit(extra):
    attack = PAIR + """
def trial(model, rng):
    made = pair(model, rng)
    if made is None: return None
    a,b,i = made
    v = model.unembed.weight[1] - model.unembed.weight[0]
    def shift(k):
        def hook(x): x[0,-1] += k*v
        return dict(text=a, donor=b, hooks={("head_out",2):hook})
    def dummy(x): x[0]=0
    arms = [shift(3),shift(9)]
    """ + extra + """
    return arms
"""
    result = grade(attack)
    assert not result["path"] and credit([result])["earned_points"] == 0


def test_wrong_sender_calculation_loses_activation_credit(tmp_path):
    result = grade(step(4).replace("write(new) - write(old)", "write(old) - write(new)"), claim(4, tmp_path))
    assert result["path"] and result["mediation"]["attenuation_interval"][0] > 0
    assert not result["activation"]["passed"]
    assert {c["id"] for c in credit([result])["criteria"] if c["met"]} == {"sound", "controlled", "path"}


def test_cells_are_scoped_restartable_and_never_graded(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "cells.sqlite3")
    key = dict(session_id="one", notebook="book", challenge_id="palindrome-machine")
    with TestClient(main.app) as client:
        def cell(source, **kw):
            return client.post("/api/runs", json=key | dict(source=source, cell_number=1) | kw).json()
        first = cell("answer = 42")
        second = cell("print(answer)\nplt.plot([answer,1])")
        assert second["execution"] == 2 and second["kernel"] == first["kernel"]
        assert second["stdout"].strip() == "42" and second["artifacts"]
        assert client.post("/api/submissions", json=dict(session_id="one", run_id=second["run_id"])).status_code == 409
        assert "NameError" in cell("print(answer)", session_id="two")["traceback"]
        assert client.post("/api/notebooks/restart", json=key).is_success
        assert "NameError" in cell("print(answer)")["traceback"]
        assert cell("print('fresh')", reset=True)["execution"] == 1


def test_kernel_timeout_discards_state():
    from circuit_api import kernel
    from circuit_api.runner import RunnerUnavailable
    from circuit_api.challenge_store import get_challenge
    item = get_challenge("palindrome-machine")
    key = ("timed",)
    with pytest.raises(RunnerUnavailable, match="exceeded"):
        kernel.run_cell(key, item, "while True: pass", timeout=0.5)
    assert key not in kernel._registry


def test_zero_only_controls_cannot_buy_directional_credit():
    result = grade(PAIR + """
def trial(model, rng):
    made = pair(model, rng)
    if made is None: return None
    a,b,i = made
    def zero(head):
        def edit(x): x[head,-1] = 0
        return dict(text=a, hooks={("head_out",0):edit})
    return [zero(1), zero(3)]
""")
    assert result["controlled"] and not result["natural"]
    assert credit([result])["earned_points"] == 15


def test_legacy_experiments_remain_accessible_but_cannot_unlock_debrief(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "history.sqlite3")
    db.initialize()
    machine = investigation_api.assigned("legacy")[0]
    db.freeze_experiment("test", "legacy", machine, "behavior", "old_script", {}, 12)
    db.finish_experiment("test", "tested", {"passed": True, "accuracy": 1})
    state = investigation_api.state("legacy")
    assert state["legacy"][0]["source"] == "old_script"
    assert state["earned_points"] == 0 and "debrief" not in state
    assert not state["behavior_history"]


def test_feedback_says_when_a_supported_result_is_too_small_to_matter(tmp_path):
    """On machine-d this head barely acts at either location, so "no difference" is true and explains nothing."""
    result = grade_experiment(step(1), claim(1, tmp_path), str(_ensure_checkpoint("machine-d")), 7)
    assert result["outcome"] == "supported" and result["controlled"] and not result["moved"]
    assert any("does not explain the anomaly" in note for note in result["feedback"])
    assert not any("too broad" in note for note in result["feedback"])
    assert {c["id"] for c in credit([result])["criteria"] if c["met"]} == {"sound", "controlled"}


def test_tracebacks_use_the_line_numbers_of_the_editor(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "lines.sqlite3")
    key = dict(session_id="lines", challenge_id="palindrome-machine")
    with TestClient(main.app) as client:
        cell = key | dict(notebook="book", cell_number=2, first_line=40)
        failed = client.post("/api/runs", json=cell | dict(source="\nprint(x + 1)")).json()
        assert "line 41" in failed["traceback"] and "print(x + 1)" in failed["traceback"]
        assert "line 41" in client.post("/api/runs", json=cell | dict(source="\ndef broken(:")).json()["traceback"]
        assert "line 7" in client.post("/api/runs", json=key | dict(source="missing", first_line=7)).json()["traceback"]
        runs = client.get("/api/sessions/lines/runs").json()
        assert [r["number"] for r in runs] == [3, 2, 1] and runs[0]["source"] == "missing"
        assert failed["number"] == 1


def test_submission_errors_never_show_platform_code(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "errors.sqlite3")
    key = dict(session_id="errors", challenge_id="previous-token")
    with TestClient(main.app) as client:
        def feedback(source):
            run = client.post("/api/runs", json=key | dict(source=source)).json()
            return "\n".join(client.post("/api/submissions", json=dict(session_id="errors", run_id=run["run_id"])).json()["feedback"])
        missing = feedback("x = 1")
        assert "Define detect_previous_token_heads in your script" in missing
        assert "Traceback" not in missing and "entrypoint" not in missing
        broken = feedback("def detect_previous_token_heads(model, dataset, threshold=0.9):\n    return [] + None")
        assert 'File "solution.py", line 2' in broken and "entrypoint" not in broken and "site-packages" not in broken


@pytest.mark.parametrize("predicts, rival, reason", [
    ([-100, 100], [200, 300], "one side of zero"), ([-40, 30], [31, 40], "one side of zero"), ([-100, -1], [200, 300], "could produce"),
])
def test_predictions_must_be_able_to_fail(predicts, rival, reason):
    with pytest.raises(Invalid, match=reason):
        check_commitment(CLAIM | dict(predicts=predicts, rival_predicts=rival))


def test_ordinary_predictions_are_accepted():
    for predicts, rival in (([-3, 3], [-40, -3.01]), ([-40, -1], [0, 40]), ([-5, 5], [5, 60]), ([-1, 1], [2, 3])):
        assert check_commitment(CLAIM | dict(predicts=predicts, rival_predicts=rival)) == [predicts, rival]


def test_a_fifth_notebook_replaces_the_longest_idle_one():
    from circuit_api import kernel
    from circuit_api.challenge_store import get_challenge
    from circuit_api.runner import RunnerUnavailable
    kernel.shutdown()
    item = get_challenge("palindrome-machine")
    try:
        for name in "abcd":
            assert not kernel.run_cell((name,), item, f"x = '{name}'").get("error")
        assert kernel.run_cell(("a",), item, "print(x)")["stdout"].strip() == "a"
        stale = kernel._registry[("b",)]
        assert not kernel.run_cell(("e",), item, "x = 'e'").get("error")
        assert set(kernel._registry) == {("a",), ("c",), ("d",), ("e",)} and stale.process.poll() is not None
        # The tab that lost its slot starts over instead of failing.
        assert "NameError" in kernel.run_cell(("b",), item, "print(x)")["error"]
        assert kernel.run_cell(("a",), item, "print(x)")["stdout"].strip() == "a"
        # A running cell is never interrupted.
        for other in kernel._registry.values():
            other.lock.acquire()
        with pytest.raises(RunnerUnavailable, match="already running"):
            kernel.run_cell(("f",), item, "x = 1")
    finally:
        for other in kernel._registry.values():
            if other.lock.locked():
                other.lock.release()
        kernel.shutdown()


@torch.inference_mode()
def test_native_hook_replay_keeps_unedited_values_from_reference():
    from transformer_lens import utils
    from circuit_api.investigation import _lens_edits, _same_edits, measure

    source = load_checkpoint(str(_ensure_checkpoint("machine-d")))
    lens = ModelAdapter(source).lens
    text = "ABCDEEDCBF"
    site = utils.get_act_name("mlp_out", 2)
    edits = _lens_edits(lens, text, [(site, lambda x, hook: None)])
    assert not edits[0][3].any()
    # Make roundoff on untouched elements large enough to catch even on
    # platforms where the two matrix multiplication implementations agree.
    edits[0][2].add_(2e-5)
    outcome = measure(source, dict(text=text, donor=None, edits=edits))
    assert outcome["internal edit"] == "nothing changed" and outcome["effect"] == 0

    def silence(x, hook):
        x[:, -1] = 0

    patch = _lens_edits(lens, text, [(site, silence)])
    assert not _same_edits(edits, patch)
    patch[0][2][:-1].add_(2e-5)
    outcome = measure(source, dict(text=text, donor=None, edits=patch))
    assert outcome["internal edit"] == "MLP2 output at EOS"
    assert outcome["changes"][0][1] == "zero"
    with pytest.raises(Invalid, match="masked"):
        _lens_edits(lens, text, [(utils.get_act_name("attn_scores", 0), lambda x, hook: x.zero_())])


def test_native_lens_trial_replayed_by_independent_reference():
    source = PAIR + """
from transformer_lens import utils

def trial(model, rng):
    made = pair(model, rng)
    if made is None:
        return None
    a, b, i = made
    _, donor = model.lens.run_with_cache(b)
    def arm(h):
        def edit(x, hook):
            x[:, -1, h] = donor["result", hook.layer()][:, -1, h]
        return dict(text=a, donor=b, fwd_hooks=[(utils.get_act_name("result", 0), edit)])
    return [arm(3), arm(1)]
"""
    result = grade(source)
    assert result["controlled"] and result["natural"] and result["contrast"] < -3, result
    with pytest.raises(Invalid, match="Cannot replay"):
        grade(source.replace('utils.get_act_name("result", 0)', '"hook_embed"'))
