from __future__ import annotations

import json
import os
import selectors
import hashlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from . import sandbox
from .sandbox import BACKEND, ROOT, RunnerUnavailable

TIME_LIMIT_SECONDS = int(os.environ.get("CIRCUIT_RUN_TIMEOUT", "20"))
OUTPUT_LIMIT_BYTES = 1_000_000
ITEM_LIMIT = 2_000_000
TEXT_LIMIT = 100_000
CHECKPOINT_REVISION = 3


# What a learner's process may tell the browser. It can print anything it likes, so nothing else is passed on.
RESULT_FIELDS = {"result_version": int, "submission": dict, "events": list, "traces": dict, "baseline": (dict, float, int),
                 "stdout": str, "error": str, "traceback": str}


def public_result(raw: dict[str, Any]) -> dict[str, Any]:
    result = {key: raw[key] for key, kind in RESULT_FIELDS.items() if isinstance(raw.get(key), kind)}
    for key in ("stdout", "error", "traceback"):
        if key in result:
            result[key] = result[key][-TEXT_LIMIT:]
    if len(json.dumps(result.get("submission", {}))) > TEXT_LIMIT:
        result.pop("submission")
        result["error"] = "Your submission is larger than 100 KB. Keep only the fields the step asks for."
    pictures = raw.get("artifacts") if isinstance(raw.get("artifacts"), list) else []
    result["artifacts"] = [{"name": str(p["name"])[:80], "mime_type": "image/png", "data": p["data"]} for p in pictures[:4]
                           if isinstance(p, dict) and isinstance(p.get("data"), str) and "name" in p]
    return {"status": "error" if result.get("error") or raw.get("status") == "error" else "complete",
            **result, "stderr": str(raw.get("stderr", ""))[-TEXT_LIMIT:]}


def parse_result(text: str | bytes) -> dict[str, Any]:
    """Read a result line. Learner code can write one itself, so it may be any text at all."""
    def refuse(value):
        raise ValueError(f"{value} is not allowed")
    items = b",[{" if isinstance(text, (bytes, bytearray)) else ",[{"
    # Each item costs far more memory once parsed than it does as text.
    if sum(text.count(items[i:i + 1]) for i in range(3)) > ITEM_LIMIT:
        raise ValueError("too many items")
    try:
        value = json.loads(text, parse_constant=refuse)
        # Half of a surrogate pair is valid JSON but cannot be stored or sent as text.
        value = json.loads(json.dumps(value, ensure_ascii=False).encode("utf-8", "replace"))
    except RecursionError as error:
        raise ValueError("nested too deeply") from error
    if not isinstance(value, dict):
        raise ValueError("not an object")
    return value


def learner_files(challenge_data: dict[str, Any], folder: Path) -> tuple[tuple[Path, ...], dict[str, str]]:
    """Write the public half of a challenge and name the models it needs."""
    checkpoint = _ensure_checkpoint(challenge_data.get("model", {}).get("name", "prev-token-toy"))
    public = {key: value for key, value in challenge_data.items() if key not in {"hidden_dataset", "explanation"}}
    (folder / "challenge.json").write_text(json.dumps(public), encoding="utf-8")
    models, settings = [checkpoint], {"CIRCUIT_CHECKPOINT": sandbox.seen(checkpoint), "CIRCUIT_CHALLENGE": challenge_data["id"]}
    if challenge_data["id"] == "center-mismatch":
        models.append(_ensure_checkpoint("palindrome-trained"))
        settings["CIRCUIT_FIRST_MODEL"] = sandbox.seen(models[-1])
    return tuple(models), settings


def job_folder(prefix: str) -> tempfile.TemporaryDirectory:
    # A grader's own jobs go inside its folder, so they are deleted together.
    jobs = Path(os.environ.get("CIRCUIT_JOB_DIR") or ROOT / "var" / "jobs")
    jobs.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=jobs, ignore_cleanup_errors=True)


def run_code(source: str, challenge_id: str, challenge_data: dict[str, Any], timeout: int = TIME_LIMIT_SECONDS) -> dict[str, Any]:
    if Path(challenge_id).name != challenge_id:
        raise ValueError("invalid challenge id")
    with job_folder("run-") as folder:
        root = Path(folder)
        (root / "solution.py").write_text(source, encoding="utf-8")
        models, settings = learner_files({**challenge_data, "id": challenge_id}, root)
        return public_result(run_learner("entrypoint.py", root, timeout, models=models, **settings))


def run_learner(script: str, folder: Path, timeout: float, *, models: tuple[Path, ...] = (),
                limit: int = OUTPUT_LIMIT_BYTES, **settings: str) -> dict[str, Any]:
    """Every graded or ungraded script goes through here. Notebooks use sandbox.start as well."""
    seconds = sandbox.scaled(timeout)
    return _watch(sandbox.start(script, folder, seconds=seconds, models=models, **settings), seconds, limit)


def run_grade(payload: dict[str, Any], timeout: int = TIME_LIMIT_SECONDS) -> dict[str, Any]:
    """The grader is trusted and keeps the expected answers. It starts learner code through run_learner."""
    checkpoint = _ensure_checkpoint(payload.get("model_name", "prev-token-toy"))
    with job_folder("grade-") as folder, sandbox.group() as group:
        job_dir = Path(folder)
        (job_dir / "grading.json").write_text(json.dumps(payload), encoding="utf-8")
        result = _run_bounded(
            [sys.executable, str(ROOT / "worker" / "grader_entrypoint.py")],
            sandbox.scaled(timeout),
            env=sandbox.grader_environment(CIRCUIT_JOB_DIR=str(job_dir), CIRCUIT_CHECKPOINT=str(checkpoint), **group),
            cwd=job_dir,
        )
    if result.get("status") != "complete":
        raise RunnerUnavailable(result.get("error", "The grading process failed."))
    if result.get("error") or not isinstance(result.get("grade"), dict):
        raise RunnerUnavailable(result.get("error", "The grader returned an invalid result."))
    return result["grade"]


def _ensure_checkpoint(model_name: str) -> Path:
    if Path(model_name).name != model_name:
        raise ValueError("invalid checkpoint model name")
    from .palindrome_data import DIGEST, REPLICAS
    packaged = {"palindrome-trained": (BACKEND / "circuit_api/checkpoints/palindrome-machine.pt", DIGEST),
                **{name: (BACKEND / f"circuit_api/checkpoints/replicas/{name}.pt", digest) for name, digest in REPLICAS.items()}}
    if model_name in ("foundation-copy", "foundation-induction"):
        for suffix in ("", "-transfer"):
            path = BACKEND / f"circuit_api/checkpoints/{model_name}{suffix}.pt"
            manifest = path.with_suffix(".provenance.json")
            if not manifest.is_file():
                raise RunnerUnavailable(f"Missing model provenance for {path.name}")
            packaged[path.stem] = (path, json.loads(manifest.read_text())["sha256"])
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != packaged[path.stem][1]:
                raise RunnerUnavailable(f"Restore the original {path.name} checkpoint.")
    if model_name in packaged:
        path, digest = packaged[model_name]
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RunnerUnavailable(f"Restore the original {model_name} checkpoint before running.")
        return path
    checkpoint = ROOT / "var" / "models" / f"{model_name}-v{CHECKPOINT_REVISION}.pt"
    if checkpoint.is_file():
        return checkpoint
    try:
        from .model import build_checkpoint, build_induction_checkpoint, build_ioi_checkpoint
    except ImportError as error:
        raise RunnerUnavailable("PyTorch is required. Install backend dependencies with `uv sync --extra dev`.") from error
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    builders = {"prev-token-toy": build_checkpoint, "decoy-head-toy": build_checkpoint,
                "ov-path-toy": build_checkpoint, "patching-toy": build_checkpoint,
                "induction-toy": build_induction_checkpoint, "ioi-toy": build_ioi_checkpoint}
    builder = builders.get(model_name)
    if builder is None:
        raise RunnerUnavailable(f"No checkpoint builder is registered for {model_name}.")
    builder(str(checkpoint))
    return checkpoint


def _run_bounded(
    command: list[str],
    timeout: float,
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
                               env=env, cwd=cwd, start_new_session=True)
    return _watch(sandbox.Job(process, None), timeout)


def _watch(job: sandbox.Job, timeout: float, limit: int = OUTPUT_LIMIT_BYTES) -> dict[str, Any]:
    process = job.process
    selector = selectors.DefaultSelector()
    assert process.stdout is not None and process.stderr is not None
    selector.register(process.stdout, selectors.EVENT_READ, "stdout")
    selector.register(process.stderr, selectors.EVENT_READ, "stderr")
    output = {"stdout": bytearray(), "stderr": bytearray()}
    started = time.monotonic()
    failure = None
    while selector.get_map():
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            failure = f"Execution exceeded the {timeout:g} second time limit."
            job.stop()
            break
        for key, _ in selector.select(min(remaining, 0.25)):
            chunk = os.read(key.fileobj.fileno(), 65536)
            if not chunk:
                selector.unregister(key.fileobj)
                continue
            target = output[key.data]
            if len(target) + len(chunk) > limit:
                failure = f"Execution output exceeded the {limit // 1_000_000} MB limit."
                job.stop()
                break
            target.extend(chunk)
        if failure:
            break
        if process.poll() is not None and not selector.get_map():
            break
    if failure:
        job.stop()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        job.stop()
        process.wait()
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream:
            stream.close()
    stdout = output["stdout"].decode("utf-8", errors="replace")
    stderr = output["stderr"].decode("utf-8", errors="replace")
    if failure:
        return {"status": "error", "error": failure, "stdout": stdout, "stderr": stderr}
    if process.returncode != 0:
        return {"status": "error", "error": "Python execution failed.", "stdout": stdout, "stderr": stderr}
    marker = "__CIRCUIT_RESULT__="
    result_line = next((line for line in reversed(stdout.splitlines()) if line.startswith(marker)), None)
    if result_line is None:
        return {"status": "error", "error": "Worker completed without returning a result.", "stdout": stdout, "stderr": stderr}
    try:
        result = parse_result(result_line[len(marker):])
    except ValueError:
        return {"status": "error", "error": "Worker returned invalid result data.", "stdout": stdout, "stderr": stderr}
    user_stdout = result.get("stdout", "") or "\n".join(line for line in stdout.splitlines() if not line.startswith(marker))
    status = "error" if result.get("error") else "complete"
    return {"status": status, **result, "stdout": user_stdout, "stderr": stderr}
