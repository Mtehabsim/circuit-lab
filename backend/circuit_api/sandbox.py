"""The only place learner code is started.

Two modes, chosen with CIRCUIT_SANDBOX:

* local (default): an ordinary process with your permissions. Only for code you trust.
* docker: a sealed container for each job. No network, a read-only file system, no access to
  the database, the challenge files or the server's settings. The hosted app requires this.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
LABEL = "circuit=learner"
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
    """Run worker/<script> on the files in folder.

    models are the only checkpoints it can open. seconds is a last resort inside the container
    in case this server stops before it can end the job.
    """
    pipes = dict(stdin=subprocess.PIPE if stdin else subprocess.DEVNULL, stdout=subprocess.PIPE,
                 stderr=subprocess.PIPE, bufsize=0, start_new_session=True)
    if mode() == "local":
        env = clean_environment(CIRCUIT_JOB_DIR=str(folder), **settings)
        return Job(subprocess.Popen([sys.executable, str(ROOT / "worker" / script), *args], cwd=folder, env=env, **pipes), None)

    # The container's user is nobody on this server, so its inputs must be readable by anyone.
    folder.chmod(0o755)
    for item in folder.iterdir():
        item.chmod(0o644)
    name = f"circuit-{uuid.uuid4().hex}"
    command = [
        "docker", "run", "--rm", "--interactive", "--name", name, "--label", LABEL,
        "--runtime", runtime(), "--network", "none", "--pull", "never", "--log-driver", "none",
        "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m,mode=1777", "--tmpfs", "/job:rw,nosuid,nodev,size=64m,mode=1777",
        "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--memory", memory(), "--memory-swap", memory(), "--cpus", "1", "--pids-limit", "256",
        "--ulimit", "nofile=512:512", "--ulimit", "core=0:0",
        "--volume", f"{folder}:/input:ro",
    ]
    for path in models:
        command += ["--volume", f"{Path(path).resolve()}:{seen(path)}:ro"]
    for key, value in settings.items():
        command += ["--env", f"{key}={value}"]
    command += [image(), str(int(seconds) + 15), script, *args]
    env = {key: os.environ[key] for key in ("PATH", "HOME", "DOCKER_HOST") if key in os.environ}
    return Job(subprocess.Popen(command, env=env, **pipes), name)


def _docker(*args: str, timeout: float = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)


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


def sweep() -> None:
    """Remove containers left by a server that stopped suddenly."""
    names = _docker("ps", "--all", "--quiet", "--filter", f"label={LABEL}").stdout.split()
    if names:
        _docker("rm", "--force", *names, timeout=120)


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
    from .runner import job_folder
    with job_folder("check-") as folder:
        root = Path(folder)
        (root / "probe.py").write_text(PROBE)
        job = start("probe", root, seconds=60)
        try:
            out, err = job.process.communicate(timeout=60)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("The sandbox did not start within a minute.") from error
        finally:
            job.stop()
    text = (out + err).decode(errors="replace").strip()[-600:]
    if b"open:\n" not in out:
        raise RuntimeError(f"The sandbox is not sealed or did not start: {text or 'no output'}")
    # gVisor answers with a kernel of its own. The same version means learners share the server's.
    if f"kernel:{os.uname().release}\n".encode() in out:
        raise RuntimeError("Learner containers share this server's kernel. Install gVisor (runsc) before hosting.")
