"""Notebook sessions. One disposable learner process per open notebook."""
import json
import os
import selectors
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from . import sandbox
from .identity import hosted
from .runner import OUTPUT_LIMIT_BYTES, RunnerUnavailable, job_folder, learner_files, parse_result, public_result

IDLE_SECONDS = 900
SPARE_SECONDS = 300  # On a shared server, someone who paused for less than this keeps their variables.
LIFETIME_SECONDS = 12 * 3600
_registry = {}
_opening = set()
_guard = threading.Lock()


def limit():
    return int(os.environ.get("CIRCUIT_MAX_NOTEBOOKS", "10" if hosted() else "4"))


class Full(RunnerUnavailable):
    pass


class Kernel:
    def __init__(self, item):
        self.folder = job_folder("kernel-")
        root = Path(self.folder.name)
        models, settings = learner_files(item, root)
        self.job = sandbox.start("entrypoint.py", root, seconds=LIFETIME_SECONDS, models=models,
                                 args=("--kernel",), stdin=True, **settings,
                                 **({"CIRCUIT_COPIES": "1"} if sandbox.mode() == "docker" else {}))
        self.process = self.job.process
        self.lock = threading.Lock()
        self.id = uuid.uuid4().hex
        self.number = 0
        self.notebook = None  # Whose variables a container holds. Unused in local mode.
        self.expires = None
        self.used = time.monotonic()

    def close(self):
        if self.expires:
            self.expires.cancel()
        self.job.stop()
        self.process.wait(timeout=10)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            stream.close()
        self.folder.cleanup()

    def execute(self, source, timeout, **request):
        proc = self.process
        timeout = sandbox.scaled(timeout)
        deadline = time.monotonic() + timeout
        packet = memoryview((json.dumps({"source":source, **request}) + "\n").encode())
        out, err = bytearray(), bytearray()
        with selectors.DefaultSelector() as sel:
            os.set_blocking(proc.stdin.fileno(), False)
            sel.register(proc.stdin, selectors.EVENT_WRITE)
            sel.register(proc.stdout, selectors.EVENT_READ)
            sel.register(proc.stderr, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RunnerUnavailable(f"Cell exceeded {timeout:g} seconds.")
                if sys.platform == "darwin" and not self.job.container:
                    # macOS does not enforce RLIMIT_AS reliably.
                    usage = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(proc.pid)], capture_output=True)
                    if int(usage.stdout.strip() or 0) > 1_500_000:
                        raise RunnerUnavailable("Notebook exceeded its 1.5 GB memory budget.")
                for key,_ in sel.select(min(remaining, 0.3)):
                    if key.fileobj == proc.stdin:
                        try:
                            packet = packet[os.write(proc.stdin.fileno(), packet):]
                        except BlockingIOError:
                            continue
                        if not packet:
                            sel.unregister(proc.stdin)
                        continue
                    data = os.read(key.fd, 65536)
                    if not data:
                        raise RunnerUnavailable("Python stopped. The cell may have used too much memory." if self.job.container
                                                else "Python stopped unexpectedly.")
                    stream = out if key.fileobj == proc.stdout else err
                    stream.extend(data)
                    if len(out) + len(err) > OUTPUT_LIMIT_BYTES:
                        raise RunnerUnavailable("Cell output exceeded 1 MB.")
                    if out.endswith(b"\n") and b"__CIRCUIT_RESULT__=" in out:
                        result = parse_result(out.rsplit(b"__CIRCUIT_RESULT__=", 1)[1])
                        self.number += not request.get("script")
                        return {**public_result({**result, "stderr":err.decode(errors="replace")}),
                                "kernel":self.id, "execution":self.number}


def restart(key, expected=None, notebook=None):
    with _guard:
        kernel = _registry.get(key)
        if not kernel or (expected and expected != kernel.expires):
            return
        if notebook and kernel.notebook not in (None, notebook):
            return  # Another tab is using it now.
        if kernel.lock.locked():
            if expected:
                return
            raise RunnerUnavailable("Wait for the running cell to finish.")
        _registry.pop(key)
    kernel.close()


def shutdown():
    with _guard:
        kernels = list(_registry.values())
        _registry.clear()
    for kernel in kernels:
        kernel.close()


def _open(key, item):
    """Make room and start a notebook. Starting takes seconds, so nobody else waits on the lock meanwhile."""
    closing, notice = [], None
    with _guard:
        if key in _opening:
            raise RunnerUnavailable("A cell is still running.")
        if hosted():
            # One open notebook per person. key[0] is the account.
            for other in [k for k in _registry if k[0] == key[0]]:
                if _registry[other].lock.locked():
                    raise RunnerUnavailable("Your other notebook is still running a cell. Wait for it to finish.")
                closing.append(_registry.pop(other))
                if closing[-1].number:
                    notice = "Opening this notebook closed your other one. Its code is saved, but its variables are gone."
        if len(_registry) + len(_opening) >= limit():
            # A closed tab or crashed browser may never release its slot. Give it to whoever is working.
            spare = time.monotonic() - (SPARE_SECONDS if hosted() else 0)
            idle = [k for k, other in _registry.items() if not other.lock.locked() and other.used <= spare]
            if not idle:
                raise Full("Every notebook on this server is in use. Your code is saved. Try again in a few minutes."
                           if hosted() else f"{len(_registry)} cells are already running. Try again when one finishes.")
            closing.append(_registry.pop(min(idle, key=lambda k: _registry[k].used)))
        _opening.add(key)
    try:
        for old in closing:
            old.close()
        kernel = Kernel(item)
        kernel.lock.acquire()
        with _guard:
            _registry[key] = kernel
    finally:
        with _guard:
            _opening.discard(key)
    return kernel, notice


def run_cell(key, item, source, timeout=20, notebook=None, **request):
    notice = None
    with _guard:
        kernel = _registry.get(key)
        if kernel and not kernel.lock.acquire(blocking=False):
            raise RunnerUnavailable("A cell is still running.")
    if not kernel:
        kernel, notice = _open(key, item)
    if kernel.expires:
        kernel.expires.cancel()
    kernel.used = time.monotonic()
    try:
        if notebook and kernel.notebook != notebook:
            # A reloaded page or another tab. It must not find variables it did not make.
            request["fresh"] = True
        if notebook and request.get("fresh"):
            kernel.notebook, kernel.number, kernel.id = notebook, 0, uuid.uuid4().hex
        result = kernel.execute(source, timeout, **request)
    except (OSError, ValueError, RunnerUnavailable) as error:
        with _guard:
            _registry.pop(key, None)
        kernel.close()
        lost = " Variables were cleared. Use Run all fresh to rebuild them." if kernel.number or not request.get("script") else ""
        raise RunnerUnavailable(f"{error}{lost}") from error
    finally:
        kernel.lock.release()
    with _guard:
        if _registry.get(key) is kernel:
            timer = threading.Timer(IDLE_SECONDS, lambda: restart(key, timer))
            timer.daemon = True
            kernel.expires, kernel.used = timer, time.monotonic()
            timer.start()
    return {**result, "notice": notice} if notice else result
