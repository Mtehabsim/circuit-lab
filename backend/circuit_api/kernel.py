"""Local trusted-user notebook sessions. Disposable subprocess per browser and checkpoint."""
import json
import os
import selectors
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from .runner import ROOT, OUTPUT_LIMIT_BYTES, RunnerUnavailable, _ensure_checkpoint, _kill_process_group, _worker_environment

IDLE_SECONDS = 900
MAX_KERNELS = 4
_registry = {}
_guard = threading.Lock()


class Kernel:
    def __init__(self, item):
        checkpoint = _ensure_checkpoint(item["model"]["name"])
        self.folder = tempfile.TemporaryDirectory(prefix="circuit-kernel-")
        root = Path(self.folder.name)
        public = {k:v for k,v in item.items() if k not in ("hidden_dataset", "explanation")}
        (root/"challenge.json").write_text(json.dumps(public))
        env = _worker_environment(root, checkpoint)
        env["CIRCUIT_CHALLENGE"] = item["id"]
        if item["id"] == "center-mismatch":
            env["CIRCUIT_FIRST_MODEL"] = str(_ensure_checkpoint("palindrome-trained"))
        self.process = subprocess.Popen([sys.executable, str(ROOT/"worker/entrypoint.py"), "--kernel"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        start_new_session=True, bufsize=0, cwd=root, env=env)
        self.lock = threading.Lock()
        self.id = uuid.uuid4().hex
        self.number = 0
        self.expires = None
        self.used = time.monotonic()

    def close(self):
        if self.expires:
            self.expires.cancel()
        _kill_process_group(self.process)
        self.process.wait(timeout=3)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            stream.close()
        self.folder.cleanup()

    def execute(self, source, timeout):
        proc = self.process
        deadline = time.monotonic() + timeout
        packet = memoryview((json.dumps({"source":source}) + "\n").encode())
        out, err = bytearray(), bytearray()
        with selectors.DefaultSelector() as sel:
            os.set_blocking(proc.stdin.fileno(), False)
            sel.register(proc.stdin, selectors.EVENT_WRITE)
            sel.register(proc.stdout, selectors.EVENT_READ)
            sel.register(proc.stderr, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RunnerUnavailable(f"Cell exceeded {timeout} seconds.")
                if sys.platform == "darwin":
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
                        raise RunnerUnavailable("Python stopped unexpectedly.")
                    stream = out if key.fileobj == proc.stdout else err
                    stream.extend(data)
                    if len(out) + len(err) > OUTPUT_LIMIT_BYTES:
                        raise RunnerUnavailable("Cell output exceeded 1 MB.")
                    if out.endswith(b"\n") and b"__CIRCUIT_RESULT__=" in out:
                        result = json.loads(out.rsplit(b"__CIRCUIT_RESULT__=", 1)[1])
                        self.number += 1
                        return {**result, "status":"error" if result.get("error") else "complete",
                                "stderr":err.decode(errors="replace"), "kernel":self.id, "execution":self.number}


def restart(key, expected=None):
    with _guard:
        kernel = _registry.get(key)
        if not kernel or (expected and expected != kernel.expires):
            return
        if kernel.lock.locked():
            if expected:
                return
            raise RunnerUnavailable("Wait for the running cell to finish.")
        _registry.pop(key)
    kernel.close()


def shutdown():
    for key in list(_registry):
        restart(key)


def run_cell(key, item, source, timeout=20):
    evicted = None
    with _guard:
        kernel = _registry.get(key)
        if not kernel:
            if len(_registry) >= MAX_KERNELS:
                # A closed tab or crashed browser may never release its slot. Give it to whoever is working.
                idle = [k for k, other in _registry.items() if not other.lock.locked()]
                if not idle:
                    raise RunnerUnavailable("Four cells are already running. Try again when one finishes.")
                evicted = _registry.pop(min(idle, key=lambda k: _registry[k].used))
            kernel = _registry[key] = Kernel(item)
        if not kernel.lock.acquire(blocking=False):
            raise RunnerUnavailable("A cell is still running.")
        if kernel.expires:
            kernel.expires.cancel()
        kernel.used = time.monotonic()
    if evicted:
        evicted.close()
    try:
        result = kernel.execute(source, timeout)
    except (OSError, ValueError, RunnerUnavailable) as error:
        with _guard:
            _registry.pop(key, None)
        kernel.close()
        raise RunnerUnavailable(f"{error} Variables were cleared. Use Run all fresh to rebuild them.") from error
    finally:
        kernel.lock.release()
    with _guard:
        if _registry.get(key) is kernel:
            timer = threading.Timer(IDLE_SECONDS, lambda: restart(key, timer))
            timer.daemon = True
            kernel.expires = timer
            timer.start()
    return result
