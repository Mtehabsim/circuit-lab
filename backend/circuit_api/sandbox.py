"""The only place learner code is started.

Two modes, chosen with CIRCUIT_SANDBOX:

* local (default): an ordinary process with your permissions. Only for code you trust.
* docker: a sealed container for each job. No network, a read-only file system, no access to
  the database, the challenge files or the server's settings. The hosted app requires this.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
LABEL = "circuit=learner"
READY = b"__CIRCUIT_READY__\n"  # worker/warm.py says this when a job begins.
START_SECONDS = 90
REFILL_SECONDS = 8
MEMORY_WAIT = 20
MEMORY_FLOOR = 1000  # Megabytes that must be free before another container starts.
log = logging.getLogger("circuit.sandbox")
# Everything a child process may inherit. Never copy os.environ: it can hold the server's secrets.
INHERIT = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER", "MPLCONFIGDIR")


def mode() -> str:
    value = os.environ.get("CIRCUIT_SANDBOX", "local")
    if value not in ("local", "docker"):
        raise RuntimeError("CIRCUIT_SANDBOX must be local or docker.")
    return value


def image() -> str:
    return os.environ.get("CIRCUIT_SANDBOX_IMAGE", "circuit-learner")


def runtime() -> str:
    return os.environ.get("CIRCUIT_SANDBOX_RUNTIME", "runsc")


def memory() -> str:
    return os.environ.get("CIRCUIT_SANDBOX_MEMORY", "1g")


def scaled(seconds: float) -> float:
    """Containers and small servers are slower than a laptop. One setting stretches every limit."""
    return seconds * float(os.environ.get("CIRCUIT_TIME_SCALE", "1"))


def clean_environment(**extra: str) -> dict[str, str]:
    env = {key: os.environ[key] for key in INHERIT if key in os.environ}
    env.update(OMP_NUM_THREADS="1", PYTHONPATH=str(BACKEND), HF_HUB_OFFLINE="1", **extra)
    return env


def grader_environment(**extra: str) -> dict[str, str]:
    """The grader is our own code, but it starts learner code, so it needs the sandbox settings."""
    settings = {key: value for key, value in os.environ.items()
                if key.startswith("CIRCUIT_SANDBOX") or key in ("CIRCUIT_TIME_SCALE", "DOCKER_HOST")}
    return clean_environment(**settings, **extra)


def seen(path: Path | str) -> str:
    """Where learner code will find a model file."""
    return f"/models/{Path(path).name}" if mode() == "docker" else str(path)


class RunnerUnavailable(RuntimeError):
    pass


class Job:
    """A running learner process, and the container around it if there is one."""

    def __init__(self, process: subprocess.Popen[bytes], container: str | None):
        self.process, self.container = process, container

    def stop(self) -> None:
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        # Killing the docker command leaves its container running, so remove that as well.
        if self.container:
            remove(self.container)


def start(script: str, folder: Path, *, seconds: float, models: tuple[Path, ...] = (), args: tuple[str, ...] = (),
          stdin: bool = False, **settings: str) -> Job:
    """Run worker/<script> on the files in folder. models are the only checkpoints it can open.

    In a container this returns once the libraries are loaded, so loading never counts against a time limit.
    seconds is a last resort inside the container, in case this server stops before it can end the job.
    """
    if mode() == "local":
        env = clean_environment(CIRCUIT_JOB_DIR=str(folder), **settings)
        return Job(subprocess.Popen(
            [sys.executable, str(ROOT / "worker" / script), *args], cwd=folder, env=env,
            stdin=subprocess.PIPE if stdin else subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=0, start_new_session=True), None)

    def pack(paths):
        return {path.name: base64.b64encode(path.read_bytes()).decode() for path in paths}

    job = json.dumps(dict(script=script, args=args, stdin=stdin, seconds=int(seconds) + 15, settings=settings,
                          files=pack(folder.iterdir()), models=pack(map(Path, models)))).encode()
    spare = _take_spare()
    try:
        return _send(spare or _create(), job)
    except RunnerUnavailable:
        if not spare:
            raise
    return _send(_create(), job)  # The spare had died.


def _create(*labels: str) -> str:
    """Start a container that loads its libraries and then waits for one job. It can see none of this server's disk."""
    patience = time.monotonic() + MEMORY_WAIT
    while free_memory() < MEMORY_FLOOR and time.monotonic() < patience:
        time.sleep(0.5)  # Another job is probably about to finish.
    if free_memory() < MEMORY_FLOOR:
        raise RunnerUnavailable("The server is out of memory for now. Your code is saved. Try again in a few minutes.")
    name = f"circuit-{uuid.uuid4().hex}"
    if group := os.environ.get("CIRCUIT_SANDBOX_GROUP"):
        labels = (*labels, f"circuit-group={group}")
    result = _docker(
        "run", "--detach", "--rm", "--interactive", "--name", name, "--label", LABEL,
        *(part for label in labels for part in ("--label", label)),
        "--runtime", runtime(), "--network", "none", "--pull", "never", "--log-driver", "none", "--read-only",
        *(part for path in ("/tmp", "/job", "/models") for part in ("--tmpfs", f"{path}:rw,nosuid,nodev,size=64m,mode=1777")),
        "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--memory", memory(), "--memory-swap", memory(), "--cpus", "1", "--pids-limit", "256",
        "--ulimit", "nofile=512:512", "--ulimit", "core=0:0", image())
    if result.returncode:
        remove(name)
        raise RunnerUnavailable(f"Python could not start. {result.stderr.strip()[-300:]}")
    return name


def _send(name: str, data: bytes) -> Job:
    process = subprocess.Popen(["docker", "attach", "--sig-proxy=false", name], env=_docker_environment(), bufsize=0,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    job = Job(process, name)
    late = threading.Timer(START_SECONDS, job.stop)
    late.start()
    try:
        packet = memoryview(b"%012d" % len(data) + data)
        while packet:
            packet = packet[process.stdin.write(packet):]
        answer = b""
        while len(answer) < len(READY) and (piece := process.stdout.read(len(READY) - len(answer))):
            answer += piece
        if answer != READY:
            raise OSError("no answer")
    except OSError as error:
        job.stop()
        process.communicate()
        raise RunnerUnavailable("Python could not start. Try again in a moment.") from error
    finally:
        late.cancel()
    # Leave stdin open even for jobs that do not use it. Closing it makes docker hang up before the output arrives.
    return job


# ---- Containers kept ready, because loading PyTorch and TransformerLens takes several seconds ----

_spares: deque[str] = deque()
_wanted = 0
_refill = threading.Event()


def free_memory() -> float:
    """Megabytes available. Past a point a server does not slow down, it stops, so new work is refused first."""
    try:
        with open("/proc/meminfo") as info:
            return int(next(line for line in info if line.startswith("MemAvailable")).split()[1]) / 1024
    except (OSError, StopIteration):
        return float("inf")


def _take_spare() -> str | None:
    # A grader is a separate process. Its server hands it one spare by name.
    if given := os.environ.pop("CIRCUIT_SANDBOX_SPARE", None):
        return given
    try:
        name = _spares.popleft()
    except IndexError:
        return None
    _refill.set()
    return name


def keep_spares(count: int) -> None:
    global _wanted
    _wanted = count

    def fill():
        while _wanted:
            if len(_spares) >= _wanted or free_memory() < 2 * MEMORY_FLOOR:
                _refill.wait(30)
                _refill.clear()
                continue
            try:
                _spares.append(_create())
            except (RunnerUnavailable, OSError, subprocess.TimeoutExpired):
                log.exception("Could not prepare a container")
            # One at a time, so that loading does not slow down the people already working.
            time.sleep(REFILL_SECONDS)

    if count:
        threading.Thread(target=fill, daemon=True).start()


def drop_spares() -> None:
    global _wanted
    _wanted = 0
    _refill.set()
    while _spares:
        remove(_spares.popleft())


def _docker_environment() -> dict[str, str]:
    return {key: os.environ[key] for key in ("PATH", "HOME", "DOCKER_HOST") if key in os.environ}


def _docker(*args: str, timeout: float = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout, env=_docker_environment())


def remove(name: str) -> None:
    def attempt() -> bool:
        try:
            result = _docker("rm", "--force", name)
            return result.returncode == 0 and "No such container" not in result.stderr
        except subprocess.TimeoutExpired:
            return False
    # The container may still be on its way up when the command that asked for it dies.
    if not attempt():
        later = threading.Timer(5, attempt)
        later.daemon = True
        later.start()


def sweep(label: str = LABEL) -> None:
    """Remove containers left by a server or grader that stopped suddenly."""
    names = _docker("ps", "--all", "--quiet", "--filter", f"label={label}").stdout.split()
    if names:
        _docker("rm", "--force", *names, timeout=120)


@contextmanager
def group() -> Iterator[dict[str, str]]:
    """Settings for a grader. Anything it started is gone when the block ends, even if the grader was killed."""
    if mode() == "local":
        yield {}
        return
    name, spare = uuid.uuid4().hex, _take_spare()
    try:
        yield {"CIRCUIT_SANDBOX_GROUP": name, **({"CIRCUIT_SANDBOX_SPARE": spare} if spare else {})}
    finally:
        if spare:
            remove(spare)
        sweep(f"circuit-group={name}")
        # One may still have been on its way up.
        later = threading.Timer(5, sweep, (f"circuit-group={name}",))
        later.daemon = True
        later.start()


PROBE = r"""
import os, socket, sys
open_doors = []
try:
    socket.create_connection(("1.1.1.1", 443), 2); open_doors.append("network")
except OSError:
    pass
try:
    open("/app/probe", "w"); open_doors.append("writable image")
except OSError:
    pass
if os.getuid() == 0: open_doors.append("root")
print("kernel:" + os.uname().release)
print("open:" + ",".join(open_doors))
"""


def check() -> None:
    """Refuse to serve strangers unless a real container proves that it is sealed."""
    if mode() != "docker":
        raise RuntimeError("Set CIRCUIT_SANDBOX=docker. Learner code must not run directly on a shared server.")
    from .runner import _watch, job_folder
    with job_folder("check-") as folder:
        root = Path(folder)
        (root / "probe.py").write_text(PROBE)
        answer = _watch(start("probe", root, seconds=60), 60)
    out = answer["stdout"]
    text = (out + answer["stderr"]).strip()[-600:]
    if "open:\n" not in out + "\n":
        raise RuntimeError(f"The sandbox is not sealed or did not start: {text or 'no output'}")
    # gVisor answers with a kernel of its own. The same version means learners share the server's.
    if f"kernel:{os.uname().release}\n" in out:
        raise RuntimeError("Learner containers share this server's kernel. Install gVisor (runsc) before hosting.")
