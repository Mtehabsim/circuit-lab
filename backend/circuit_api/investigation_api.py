"""Endpoints for the open investigation."""
import hashlib
import json
import secrets
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from . import db, limits
from .identity import Owner
from .investigation import TIME_LIMIT, Invalid, check_commitment, credit
from .palindrome_data import REPLICAS
from .runner import RunnerUnavailable, run_grade

ID = "center-mismatch"
DOCS = Path(__file__).resolve().parents[2] / "docs"
router = APIRouter(prefix="/api/investigation")


VERSION = 3


def provenance(machine, source):
    from .palindrome_data import DIGEST
    from .runner import _ensure_checkpoint
    path = _ensure_checkpoint(machine)
    return dict(machine=machine, checkpoint_sha256=REPLICAS.get(machine, DIGEST),
                training_seed=json.loads(path.with_suffix(".provenance.json").read_text())["seed"],
                source_sha256=hashlib.sha256(source.encode()).hexdigest())


class Session(BaseModel):
    machine: str | None = None
    session_id: Owner


class Test(Session):
    source: str = Field(min_length=1, max_length=100_000)
    claim: dict = Field(default_factory=dict)

    @field_validator("claim")
    @classmethod
    def brief(cls, value):
        if len(json.dumps(value)) > 100_000:
            raise ValueError("Keep the commitment under 100 KB.")
        return value


class Export(Session):
    source: str = Field(max_length=100_000)
    challenge_id: str = Field(max_length=80)


def assigned(session_id):
    """Each session starts on a different machine, so a published answer need not fit yours."""
    machines = db.list_machines(session_id)
    if not machines:
        names = sorted(REPLICAS)
        start = int(hashlib.sha256(session_id.encode()).hexdigest(), 16) % len(names)
        db.add_machine(session_id, 0, names[start])
        machines = db.list_machines(session_id)
    return machines


def current_machine(session_id, expected=None):
    active = assigned(session_id)[-1]
    if expected and active != expected:
        raise HTTPException(409, "The active checkpoint changed. Reload before running or testing.")
    return active


def state(session_id, machine=None):
    machines = assigned(session_id)
    machine = machine or machines[-1]
    if machine not in machines:
        raise HTTPException(404, "Unknown checkpoint for this session.")
    history = db.list_experiments(session_id, machine)
    tested = [e for e in history if e["result"].get("version") == VERSION]
    for e in tested:
        e["revision"] = hashlib.sha256(e["source"].encode()).hexdigest()[:10]
    experiments = [e for e in tested if e["kind"] == "experiment"]
    behavior = [e for e in tested if e["kind"] == "behavior"]
    latest = behavior[-1]["result"] if behavior else None
    best = max((e["result"] for e in behavior), key=lambda r:r["accuracy"], default=None)
    passed = next((e["result"] for e in behavior if e["result"]["passed"]), None)
    progress = credit([e["result"] for e in experiments], passed)
    revealed = db.has_revealed_solution(session_id, f"{ID}:{machine}")
    value = dict(machine=machine, machines=machines, machine_number=machines.index(machine)+1,
                 machines_left=len(REPLICAS)-len(machines), revealed=revealed, behavior=latest,
                 best_behavior=best, behavior_history=behavior, behavior_attempts=len(behavior),
                 legacy=[e for e in history if e["result"].get("version") != VERSION],
                 latest_kind=tested[-1]["kind"] if tested else None, experiments=experiments, **progress)
    if progress["complete"] or revealed:
        value["debrief"] = debrief(machine)
    return value


def debrief(machine):
    text = (DOCS / "research/CENTER_REFERENCE.md").read_text()
    measured = json.loads((DOCS / "research/generated/center_measurements.json").read_text())["machines"][machine]
    sites, routes = measured["pathways"]["sites"], measured["routes"]
    table = "\n".join(f"| {name} | {s['outer']['mean']:+.1f} ± {2 * s['outer']['se']:.1f} | {s['center']['mean']:+.1f} ± {2 * s['center']['se']:.1f} |"
                      for name, s in sites.items())
    held = "\n".join(f"| {name} | " + " | ".join(f"{routes[w]['effect_when_held'][name]['mean']:+.1f}" for w in ("outer", "center")) + " |"
                     for name in routes["outer"]["effect_when_held"])
    onward = (f"\n\nThe strongest early copy was {routes['outer']['site']} for the outer pair and {routes['center']['site']} for the center. "
              f"This is its effect while one later component is held at EOS.\n\n| Held | Outer pair | Center pair |\n|---|---:|---:|\n{held}")
    return text.replace("<!-- MACHINE -->", f"## What we measured on your machine\n\nMean change in margin when a rejected twin's activation is copied into a "
                        f"wrongly accepted string. Both donors contain A at the changed letter. Ranges are two standard errors.\n\n"
                        f"| Site | Outer pair | Center pair |\n|---|---:|---:|\n{table}{onward}")


@router.get("")
def read(session_id: Owner, machine: str | None = None):
    return state(session_id, machine)


def test(request, kind, claim):
    machine = current_machine(request.session_id, request.machine)
    experiment_id, seed = uuid.uuid4().hex, secrets.randbelow(2 ** 31)
    try:
        with limits.turn(request.session_id, "submission"):
            db.freeze_experiment(experiment_id, request.session_id, machine, kind, request.source, claim, seed)
            result = run_grade(dict(challenge_id=ID, model_name=machine, kind=kind, source=request.source, claim=claim, seed=seed), TIME_LIMIT)
    except RunnerUnavailable as error:
        db.finish_experiment(experiment_id, "unavailable", {"error": str(error)})
        raise HTTPException(503, str(error)) from error
    if "invalid" in result:
        db.finish_experiment(experiment_id, "invalid", result)
        return dict(invalid=result["invalid"], state=state(request.session_id))
    result.update(version=VERSION, provenance=provenance(machine, request.source))
    db.finish_experiment(experiment_id, "tested", result)
    return dict(id=experiment_id, result=result, state=state(request.session_id))


@router.post("/behavior")
def behavior(request: Test):
    return test(request, "behavior", {})


@router.post("/commit")
def commit(request: Test):
    try:
        check_commitment(request.claim)
    except Invalid as error:
        return dict(invalid=str(error), state=state(request.session_id))
    return test(request, "experiment", request.claim)


@router.post("/reveal")
def reveal(request: Session):
    current = state(request.session_id, current_machine(request.session_id, request.machine))
    if not current["complete"]:
        db.reveal_solution(request.session_id, f"{ID}:{current['machine']}")
    return state(request.session_id)


@router.post("/next-machine")
def next_machine(request: Session):
    current = state(request.session_id, current_machine(request.session_id, request.machine))
    if not (current["complete"] or current["revealed"]):
        raise HTTPException(409, "Finish this machine or read its debrief first.")
    used = assigned(request.session_id)
    remaining = [m for m in sorted(REPLICAS) if m not in used]
    if not remaining:
        raise HTTPException(409, "You have investigated every packaged machine.")
    db.add_machine(request.session_id, len(used), remaining[0])
    return state(request.session_id)


RUBRIC = """## Review this report

A reader who did not run the experiments should answer each question with evidence from above.

- Does the conclusion claim more than the tested lengths, letters and locations support?
- Could the winning contrast have another reading that the audit cannot see?
- Which result would have changed the author's mind, and was it possible for that result to occur?
- Was a wrong prediction reported as plainly as a right one?
- What is the next experiment, and what would each outcome mean?
"""


@router.get("/report")
def report(session_id: Owner, machine: str | None = None):
    s = state(session_id, machine)
    lines = [f"# Investigation of {s['machine']}", "", f"{s['earned_points']} of {s['possible_points']} evidence points."
             + (" The debrief was opened before completion." if s["revealed"] else ""), ""]
    if s["behavior"]:
        lines += ["## Behavior history", "", f"Best accuracy {s['best_behavior']['accuracy']:.1%}", ""]
        for test in s["behavior_history"]:
            lines += [f"Seed {test['seed']} · revision {test['revision']}", *test["result"]["feedback"],
                      "```python", test["source"], "```", ""]
    for old in s["legacy"]:
        lines += ["## Earlier grading version (unscored)", "```python", old["source"], "```", ""]
    meta = provenance(s["machine"], "")
    lines.insert(2, f"Checkpoint {meta['checkpoint_sha256']} · training seed {meta['training_seed']}")
    for number, e in enumerate(s["experiments"], 1):
        claim, r = e["claim"], e["result"]
        lines += [f"## Experiment {number}: {claim['question']}", "", f"Frozen {e['created_at']} UTC, before measurement. Seed {e['seed']} · revision {e['revision']}.", "",
                  f"- **Hypothesis** {claim['hypothesis']} Predicted {r['predicts'][0]:+g} to {r['predicts'][1]:+g} logits.",
                  f"- **Rival** {claim['rival']} Predicted {r['rival_predicts'][0]:+g} to {r['rival_predicts'][1]:+g} logits.",
                  f"- **Measured** {r['contrast']:+.2f} logits, plausible range {r['interval'][0]:+.2f} to {r['interval'][1]:+.2f}, {r['trials']} cases.",
                  f"- **Outcome** {r['outcome'] if r['controlled'] else 'not a controlled comparison'}{'' if r.get('moved', True) else ', but neither edit moved the margin by more than 1 logit'}", f"- **Arms differ in** {', '.join(r['factors']) or 'nothing'}", ""]
        for arm in r["arms"]:
            lines.append(f"- {arm['label']}: {arm['internal_edit'][0][0]}. Effect {arm['effect']:+.2f} ± {2 * arm['se']:.2f}, verdict changed in {arm['flipped']}.")
        lines += ["", *r["feedback"], "", "```python", e["source"], "```", ""]
    lines += ["## Conclusion", "", "_State what you now believe, how far the evidence reaches, and what remains open._", "", RUBRIC]
    return {"filename": f"{s['machine']}-report.md", "content": "\n".join(lines)}


SETUP = '''# Set this to your CircuitLab folder, or start Jupyter inside it.
import math, os, random, sys
from pathlib import Path
ROOT = Path(os.environ.get("CIRCUITLAB", ".")).resolve()
sys.path.insert(0, str(ROOT / "backend"))

import matplotlib.pyplot as plt
import numpy as np
import torch
from circuit_api.model import ModelAdapter
from circuit_api.palindrome import load_checkpoint

torch.set_grad_enabled(False)
model = ModelAdapter(load_checkpoint(str(ROOT / "backend/circuit_api/checkpoints/{checkpoint}.pt")))
'''
SETUP_OPEN = '''sys.path.insert(0, str(ROOT / "worker"))
os.environ["CIRCUIT_FIRST_MODEL"] = str(ROOT / "backend/circuit_api/checkpoints/palindrome-machine.pt")
from entrypoint import open_namespace
from circuit_api.tools import ExperimentTools
globals().update(open_namespace(model, ExperimentTools(model)))
'''
SETUP_GUIDED = '''from circuit_api.palindrome_data import diagnostic, families
from circuit_api.tools import ExperimentTools
tools, dataset, triples = ExperimentTools(model), diagnostic("public"), families(model, "public", 3)
'''


@router.post("/notebook")
def notebook(request: Export):
    """Split the script at '# %%' lines. The setup cell recreates the workspace."""
    from .foundations import EXERCISES
    if request.challenge_id in EXERCISES:
        spec = EXERCISES[request.challenge_id]
        setup = SETUP.split("from circuit_api.model")[0] + (
            "from circuit_api.lens import load_foundation\n"
            f"model = load_foundation(ROOT / 'backend/circuit_api/checkpoints/{spec['model']['name']}.pt')\n"
            "tokenizer = model.tokenizer\n"
            f"dataset = {[''.join(t) for t in spec['public_dataset']]!r}\n")
    elif request.challenge_id == ID:
        setup = SETUP.replace("{checkpoint}", f"replicas/{current_machine(request.session_id, request.machine)}") + SETUP_OPEN
    else:
        setup = SETUP.replace("{checkpoint}", "palindrome-machine") + SETUP_GUIDED
    cells, current = [], []
    for line in request.source.splitlines():
        if line.startswith("# %%") and any(x.strip() for x in current):
            cells.append("\n".join(current))
            current = []
        current.append(line)
    cells.append("\n".join(current))
    cell = lambda i, text: dict(cell_type="code", id=f"cell-{i}", execution_count=None, metadata={}, outputs=[], source=text.strip("\n"))
    return {"filename": f"{request.challenge_id}.ipynb", "content": json.dumps(dict(
        cells=[cell(i, text) for i, text in enumerate([setup, *cells])], nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"))), indent=1)}
