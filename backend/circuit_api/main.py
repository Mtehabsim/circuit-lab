from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
import shutil
import uuid
import secrets
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware
from starlette.staticfiles import StaticFiles

from . import accounts, db, investigation_api, kernel, limits, sandbox
from .challenge_store import get_challenge, list_challenges, validate_challenges
from .foundations import EXERCISES
from .identity import Gate, Owner, hosted, origin_is_valid
from .runner import RunnerUnavailable, run_code, run_grade


log = logging.getLogger("circuit")
FRONTEND = sandbox.ROOT / "frontend" / "dist"


def ready_to_host() -> None:
    """Stop here rather than go online half protected."""
    missing = [name for name in ("CIRCUIT_GOOGLE_CLIENT_ID", "CIRCUIT_GOOGLE_CLIENT_SECRET") if not os.environ.get(name)]
    if not origin_is_valid():
        missing.append("CIRCUIT_PUBLIC_URL (the https address people will open, with no path)")
    if not (FRONTEND / "index.html").is_file():
        missing.append("the web page (run npm run build in frontend)")
    if missing:
        raise RuntimeError("Hosted mode is missing: " + ", ".join(missing))
    sandbox.check()
    sandbox.sweep()
    shutil.rmtree(sandbox.ROOT / "var" / "jobs", ignore_errors=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.initialize()
    validate_challenges()
    if hosted():
        ready_to_host()
        sandbox.keep_spares(int(os.environ.get("CIRCUIT_SANDBOX_SPARES", "3")))
    try:
        yield
    finally:
        kernel.shutdown()
        sandbox.drop_spares()


docs = {} if not hosted() else dict(docs_url=None, redoc_url=None, openapi_url=None)
app = FastAPI(title="Circuit Challenge API", version="0.1.0", lifespan=lifespan, **docs)
if not hosted():
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_methods=["GET", "POST", "PUT"],
        allow_headers=["content-type"],
    )
# Holds only the few minutes of state that Google sign-in needs, so a new key at each start is fine.
app.add_middleware(SessionMiddleware, secret_key=secrets.token_urlsafe(32), session_cookie="circuit-sign-in",
                   max_age=600, https_only=True, same_site="lax")
app.add_middleware(Gate)
app.include_router(accounts.router)
app.include_router(investigation_api.router)


class NotebookRequest(investigation_api.Session):
    notebook: str = Field(min_length=1, max_length=80)
    challenge_id: str


def has_notebook(request):
    return request.challenge_id in (investigation_api.ID, "palindrome-machine") or request.challenge_id in EXERCISES


def run_in_container(request, item, source, options):
    """Use the container this person already has open. Its libraries are loaded, so even a fresh start is quick."""
    try:
        if request.notebook:
            return kernel.run_cell(notebook_key(request, item), item, source, notebook=request.notebook, fresh=request.reset, **options)
        result = kernel.run_cell(notebook_key(request, item), item, source, script=True, **options)
        return {key: value for key, value in result.items() if key not in ("kernel", "execution")}
    except kernel.Full:
        if request.notebook:
            raise
        return run_code(source, request.challenge_id, item, **options)


def notebook_key(request, item):
    if not has_notebook(request):
        raise HTTPException(404, "No notebook for this challenge.")
    # A container serves all of one person's runs on a problem, so it does not belong to one page.
    return (request.session_id, None if sandbox.mode() == "docker" else request.notebook, request.challenge_id, item["model"]["name"], item.get("allow_triples"))


@app.post("/api/notebooks/restart")
def restart(request: NotebookRequest):
    item = get_challenge(request.challenge_id)
    if not item:
        raise HTTPException(404, "Challenge not found")
    if request.challenge_id == investigation_api.ID:
        assigned = investigation_api.assigned(request.session_id)
        if request.machine and request.machine not in assigned:
            raise HTTPException(409, "Unknown checkpoint for this notebook.")
        item["model"]["name"] = request.machine or assigned[-1]
    try:
        key = notebook_key(request, item)
        for flag in (None, False, True):
            kernel.restart((*key[:-1], flag), notebook=request.notebook)
    except RunnerUnavailable as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"restarted": True}


class RunRequest(BaseModel):
    machine: str | None = None
    notebook: str | None = Field(default=None, min_length=1, max_length=80)
    reset: bool = False
    cell_number: int | None = Field(default=None, ge=1)
    first_line: int = Field(default=1, ge=1, le=100_000)
    document: str | None = Field(default=None, max_length=100_000)
    challenge_id: str = Field(min_length=1, max_length=80)
    session_id: Owner
    source: str = Field(min_length=1, max_length=100_000)


class SubmitRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=80)
    session_id: Owner
    milestone_id: str | None = Field(default=None, max_length=80)


class DraftRequest(BaseModel):
    session_id: Owner
    source: str = Field(max_length=100_000)


class RevealRequest(BaseModel):
    session_id: Owner


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "circuit-api"}


@app.get("/api/challenges")
def challenges(session_id: Owner | None = None) -> list[dict[str, Any]]:
    problems = list_challenges()
    if session_id:
        started = db.started_challenges(session_id)
        for problem in problems:
            key = problem["id"]
            solved = assisted = False
            if key == investigation_api.ID:
                for machine in db.list_machines(session_id):
                    state = investigation_api.state(session_id, machine)
                    assisted |= state["revealed"]
                    solved |= state["complete"] and not state["revealed"]
            else:
                progress = _mission_progress(session_id, get_challenge(key))
                solved = progress["completed_independently"]
                assisted = progress["solution_revealed"]
            problem["progress"] = ("Solved" if solved else "Revealed" if assisted else
                                   "In progress" if key in started else "Unsolved")
    return problems


@app.get("/api/challenges/{challenge_id}")
def challenge(challenge_id: str) -> dict[str, Any]:
    item = get_challenge(challenge_id)
    if item is None:
        raise HTTPException(404, "Challenge not found")
    return {key: value for key, value in item.items() if key not in {"hidden_dataset", "explanation"}}


def _mission_progress(session_id: str, challenge_data: dict[str, Any]) -> dict[str, Any]:
    states = db.get_mission_milestones(session_id, challenge_data["id"])
    milestones = challenge_data.get("milestones", [])
    if challenge_data["id"] in EXERCISES:
        milestones = [{"id": "practice"}]
    next_id = next((item["id"] for item in milestones if not states.get(item["id"], {}).get("passed")), None)
    completed = bool(milestones) and all(states.get(item["id"], {}).get("passed") for item in milestones)
    revealed = db.has_revealed_solution(session_id, challenge_data["id"])
    unlocked = []
    previous_passed = True
    for item in milestones:
        unlocked.append({"id": item["id"], "passed": bool(states.get(item["id"], {}).get("passed")),
                         "unlocked": previous_passed,
                         "points": states.get(item["id"], {}).get("points", 0)})
        previous_passed = previous_passed and bool(states.get(item["id"], {}).get("passed"))
    record = {}
    for stage in ("locate", "falsify"):
        if states.get(stage, {}).get("passed"):
            record = states[stage]["grade"].get("record", {})
    measured = states.get("defense", {}).get("grade", {}).get("checks", {}).get("measurement_verified")
    return {"milestones": unlocked, "record": record,
            "revision_required": next_id == "defense" and bool(measured),
            "earned_points": sum(item["points"] for item in unlocked),
            "possible_points": 100,
            "next_milestone_id": next_id,
            "completed_independently": completed and not revealed,
            "solution_revealed": revealed,
            "status": "solution_revealed" if revealed else "completed" if completed else "in_progress"}


@app.get("/api/missions/{challenge_id}/progress")
def mission_progress(challenge_id: str, session_id: Owner) -> dict[str, Any]:
    item = get_challenge(challenge_id)
    if item is None:
        raise HTTPException(404, "Challenge not found")
    progress = _mission_progress(session_id, item)
    if progress["completed_independently"] or progress["solution_revealed"]:
        progress["explanation"] = reference(item)
    return progress


def reference(item):
    if item["id"] in EXERCISES:
        from .foundation_editorials import editorial
        return {"canonical_solution": editorial(item)}
    if item["id"] == "palindrome-machine":
        path = Path(__file__).resolve().parents[2] / "docs/research/PALINDROME_REFERENCE_INVESTIGATION.md"
        code = path.with_name("palindrome_solution.py").read_text()
        return {"canonical_solution": path.read_text() + "\n## Worked submission\n\n```python\n" + code + "\n```\n"}
    return item.get("explanation")


@app.post("/api/missions/palindrome-machine/revisit/{stage}")
def revisit(stage: str, request: RevealRequest):
    item = get_challenge("palindrome-machine")
    steps = [m["id"] for m in item["milestones"]]
    progress = _mission_progress(request.session_id, item)
    if stage not in ("locate", "falsify") or not progress["milestones"][steps.index(stage)]["passed"] or not progress["next_milestone_id"]:
        raise HTTPException(409, "Only an active investigation can be revised.")
    db.revisit(request.session_id, item["id"], steps[steps.index(stage):])
    return _mission_progress(request.session_id, item)


@app.post("/api/missions/{challenge_id}/reveal")
def reveal_mission_solution(challenge_id: str, request: RevealRequest) -> dict[str, Any]:
    item = get_challenge(challenge_id)
    if item is None:
        raise HTTPException(404, "Challenge not found")
    if not _mission_progress(request.session_id, item)["completed_independently"]:
        db.reveal_solution(request.session_id, challenge_id)
    return {"progress": _mission_progress(request.session_id, item),
            "explanation": reference(item)}


@app.post("/api/runs")
def create_run(request: RunRequest) -> dict[str, Any]:
    item = get_challenge(request.challenge_id)
    if item is None:
        raise HTTPException(404, "Challenge not found")
    run_id = uuid.uuid4().hex
    active = None
    if item.get("milestones"):
        active = _mission_progress(request.session_id, item)["next_milestone_id"]
        item["allow_triples"] = active != "discover"
    options = {}
    if request.challenge_id == investigation_api.ID:
        item["model"]["name"] = investigation_api.current_machine(request.session_id, request.machine)
        options["timeout"] = 60  # Sweeps over many strings and sites are normal here.
    # Blank lines make tracebacks use the line numbers shown in the editor.
    source = "\n" * (request.first_line - 1) + request.source
    with limits.turn(request.session_id, "run"):
        number = db.create_run(run_id, request.session_id, request.challenge_id, request.source)
        try:
            if sandbox.mode() == "docker" and (request.notebook or has_notebook(request)):
                result = run_in_container(request, item, source, options)
            elif request.notebook:
                key = notebook_key(request, item)
                if request.reset:
                    kernel.restart(key)
                result = kernel.run_cell(key, item, source, **options)
            else:
                result = run_code(source, request.challenge_id, item, **options)
        except RunnerUnavailable as error:
            result = {"status": "unavailable", "error": str(error), "stdout": "", "stderr": ""}
        except (ValueError, OSError) as error:
            log.exception("Run failed")
            shown = "The run could not start. Try again." if hosted() else str(error)
            result = {"status": "error", "error": shown, "stdout": "", "stderr": ""}
    if request.notebook:
        result.update(cell=True, cell_number=request.cell_number, document=request.document)
    if request.challenge_id in ("palindrome-machine", investigation_api.ID) and result["status"] != "unavailable":
        result["provenance"] = investigation_api.provenance(item["model"]["name"], request.source)
    if request.challenge_id in EXERCISES:
        result["graded_milestone"] = "practice"
    if item.get("milestones"):
        result["graded_milestone"] = active
    db.finish_run(run_id, result["status"], result)
    if hosted():
        db.trim_runs(request.session_id)
    return {"run_id": run_id, "number": number, **result}


@app.get("/api/runs/{run_id}")
def read_run(run_id: str, session_id: Owner) -> dict[str, Any]:
    run = db.get_run(run_id)
    if run is None or run["session_id"] != session_id:
        raise HTTPException(404, "Run not found for this session")
    return {
        "run_id": run["id"],
        "challenge_id": run["challenge_id"],
        "status": run["status"],
        **(run["result"] or {}),
    }


@app.post("/api/submissions")
def submit(request: SubmitRequest) -> dict[str, Any]:
    run = db.get_run(request.run_id)
    if run is None or run["session_id"] != request.session_id:
        raise HTTPException(404, "Completed run not found for this session")
    if run["status"] != "complete" or not run["result"]:
        raise HTTPException(409, "Run code successfully before submitting")
    if run["result"].get("cell"):
        raise HTTPException(409, "Run the complete script in a clean process before submitting.")
    challenge_data = get_challenge(run["challenge_id"])
    if challenge_data is None:
        raise HTTPException(404, "Challenge not found")
    claim = run["result"].get("submission")
    if not isinstance(claim, dict):
        claim = {}
    foundation = run["challenge_id"] in EXERCISES
    milestone_id = "practice" if foundation else request.milestone_id
    if run["challenge_id"] == "palindrome-machine":
        progress_before = _mission_progress(request.session_id, challenge_data)
        milestone_id = milestone_id or progress_before["next_milestone_id"]
        if not milestone_id or milestone_id != progress_before["next_milestone_id"] or run["result"].get("graded_milestone") != milestone_id:
            raise HTTPException(409, "Run your script for the current milestone before submitting.")
        if progress_before["revision_required"]:
            raise HTTPException(409, "This forecast was tested. Reopen step 5 to record a new forecast.")
    try:
        payload = {
            "challenge_id": run["challenge_id"],
            "model_name": challenge_data["model"]["name"],
            "claim": claim,
            "run_result": run["result"],
            "public_dataset": challenge_data["public_dataset"],
            "hidden_dataset": challenge_data["hidden_dataset"],
            "source": run["source"],
            "milestone_id": milestone_id,
        }
        if run["challenge_id"] == "palindrome-machine":
            payload.update(record=progress_before["record"], attempt=db.defense_count(request.session_id))
            payload["run_result"] = {}
            payload["hidden_dataset"] = []
        if foundation:
            payload.update(seed=secrets.randbelow(2**31), run_result={}, claim={})
        with limits.turn(request.session_id, "submission"):
            grade = run_grade(payload)
        if grade.get("passed") and milestone_id in ("locate", "falsify"):
            grade["record"] = {"head": claim["head"], "claim": claim}
    except RunnerUnavailable as error:
        raise HTTPException(503, str(error)) from error
    submission_id = uuid.uuid4().hex
    db.save_submission(submission_id, run["id"], run["challenge_id"], request.session_id, claim, grade["score"], grade)
    if foundation or run["challenge_id"] == "palindrome-machine":
        db.attach_grade_to_run(run["id"], grade, milestone_id)
    response = {"submission_id": submission_id, **grade}
    if foundation or run["challenge_id"] == "palindrome-machine":
        db.save_milestone_result(request.session_id, run["challenge_id"], milestone_id or "", grade)
        progress_after = _mission_progress(request.session_id, challenge_data)
        response["progress"] = progress_after
        if progress_after["completed_independently"] or progress_after["solution_revealed"]:
            response["explanation"] = reference(challenge_data)
    else:
        response["explanation"] = reference(challenge_data)
    return response


@app.get("/api/sessions/{session_id}/submissions")
def session_submissions(session_id: Owner) -> list[dict[str, Any]]:
    return db.list_submissions(session_id)


@app.get("/api/sessions/{session_id}/runs")
def session_runs(session_id: Owner, challenge_id: str | None = None, machine: str | None = None) -> list[dict[str, Any]]:
    return db.list_runs(session_id, challenge_id, machine)


@app.get("/api/sessions/{session_id}/drafts/{challenge_id}")
def read_draft(session_id: Owner, challenge_id: str, machine: str | None = None) -> dict[str, Any]:
    if get_challenge(challenge_id) is None:
        raise HTTPException(404, "Challenge not found")
    if challenge_id == investigation_api.ID:
        challenge_id += ":" + investigation_api.current_machine(session_id, machine)
    return db.get_draft(session_id, challenge_id) or {"source": None}


@app.put("/api/sessions/{session_id}/drafts/{challenge_id}")
def write_draft(session_id: Owner, challenge_id: str, request: DraftRequest, machine: str | None = None) -> dict[str, Any]:
    if request.session_id != session_id:
        raise HTTPException(403, "Draft session does not match the URL")
    if get_challenge(challenge_id) is None:
        raise HTTPException(404, "Challenge not found")
    if challenge_id == investigation_api.ID:
        challenge_id += ":" + investigation_api.current_machine(session_id, machine)
    saved_at = db.save_draft(session_id, challenge_id, request.source)
    return {"saved": True, "updated_at": saved_at}


# One address for the page and the API. Added last, so it never hides an API route.
if FRONTEND.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="page")
