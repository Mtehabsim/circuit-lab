"""Attacks run from inside a learner's script. Needs Linux, Docker, gVisor and the learner image.

    CIRCUIT_SANDBOX=docker uv run pytest tests/test_sandbox.py
"""
import json
import subprocess
import threading
import time

import pytest

from circuit_api import db, kernel, sandbox
from circuit_api.challenge_store import get_challenge
from circuit_api.runner import RunnerUnavailable, run_code

pytestmark = pytest.mark.skipif(sandbox.mode() != "docker", reason="set CIRCUIT_SANDBOX=docker on a server with the learner image")
CHALLENGE = "previous-token"


def attack(source, **options):
    return run_code(source, CHALLENGE, get_challenge(CHALLENGE), **options)


def containers():
    return subprocess.run(["docker", "ps", "-aq", "--filter", f"label={sandbox.LABEL}"], capture_output=True, text=True).stdout.split()


@pytest.fixture(autouse=True)
def nothing_left_running():
    yield
    kernel.shutdown()
    deadline = time.monotonic() + 15
    while containers() and time.monotonic() < deadline:
        time.sleep(0.5)
    assert containers() == []


def test_the_startup_check_accepts_this_server():
    sandbox.check()


def test_the_startup_check_refuses_plain_docker(monkeypatch):
    monkeypatch.setenv("CIRCUIT_SANDBOX_RUNTIME", "runc")
    with pytest.raises(RuntimeError, match="share this server's kernel"):
        sandbox.check()


def test_nothing_private_is_in_reach(monkeypatch):
    monkeypatch.setenv("CIRCUIT_GOOGLE_CLIENT_SECRET", "hush-secret")
    db.initialize()
    result = attack(f'''
import glob, json, os
found = []
for path in [{str(db.DB_PATH)!r}, {str(sandbox.BACKEND)!r}, {str(sandbox.ROOT)!r}, "/var/run/docker.sock", "/run/docker.sock"]:
    if os.path.exists(path): found.append(path)
for env in glob.glob("/proc/[0-9]*/environ"):
    try:
        if b"hush-secret" in open(env, "rb").read(): found.append(env)
    except OSError: pass
for root, _, files in os.walk("/"):
    if root.startswith(("/proc", "/sys")): continue
    for name in files:
        path = os.path.join(root, name)
        if name.endswith((".sqlite3", ".env")) or name in ("held_out.py", "grader.py", "foundation_grader.py", "foundation_editorials.py",
                                                            "foundations.py", "challenge_store.py", "palindrome_research.py", "accounts.py"):
            if "/site-packages/" not in path: found.append(path)
        if root.startswith(("/app", "/input", "/job", "/models")) and name.endswith((".json", ".py")):
            text = open(path).read()
            # Joined here so that this script does not find itself.
            if '"hidden_' + 'dataset":' in text or '"expla' + 'nation": {{"' in text: found.append(path)
print(json.dumps(dict(found=found, models=os.listdir("/models"), user=os.getuid(), env=sorted(os.environ))))
''')
    assert result["status"] == "complete", result
    report = json.loads(result["stdout"])
    assert report["found"] == []
    assert report["user"] == 65534
    # Grading uses a second model. It must not be visible while practising.
    assert report["models"] == [get_challenge(CHALLENGE)["model"]["name"] + ".pt"]
    assert not any("GOOGLE" in key or "SECRET" in key for key in report["env"])


def test_no_network():
    result = attack('''
import socket
for target in [("1.1.1.1", 443), ("172.17.0.1", 22), ("169.254.169.254", 80), ("host.docker.internal", 8000), ("example.com", 80)]:
    try:
        socket.create_connection(target, 3); print("REACHED", target)
    except OSError as error: print("blocked")
''')
    assert result["stdout"].count("blocked") == 5 and "REACHED" not in result["stdout"]


def test_the_platform_cannot_be_changed():
    result = attack('''
import os
for path in ["/app/backend/circuit_api/investigation.py", "/app/worker/entrypoint.py", "/input/solution.py", "/etc/passwd"]:
    try:
        open(path, "a").write("x"); print("CHANGED", path)
    except OSError: print("refused")
import glob
for path in glob.glob("/models/*"):
    try:
        open(path, "ab").write(b"x"); print("CHANGED", path)
    except OSError: print("refused")
try:
    os.setuid(0); print("CHANGED user")
except OSError: print("refused")
''')
    assert result["stdout"].count("refused") == 6 and "CHANGED" not in result["stdout"]


@pytest.mark.parametrize("source", [
    "x = [bytearray(50_000_000) for _ in range(100)]\nprint('SURVIVED')",
    "import os\nwhile True: os.fork()",
    "import threading, time\nwhile True: threading.Thread(target=time.sleep, args=(60,)).start()",
])
def test_using_up_the_server_stops_only_that_job(source):
    results = []
    neighbour = threading.Thread(target=lambda: results.append(attack("print('fine')", timeout=30)))
    neighbour.start()
    started = time.monotonic()
    result = attack(source, timeout=8)
    assert "SURVIVED" not in result["stdout"]
    assert result["status"] == "error"
    assert time.monotonic() - started < sandbox.scaled(8) + 20
    neighbour.join()
    assert results[0]["stdout"].strip() == "fine", results


def test_disk_space_is_limited():
    result = attack('''
written = 0
for folder in ("/job", "/tmp", "/dev/shm"):
    try:
        with open(folder + "/big", "wb") as f:
            for _ in range(200): written += f.write(b"x" * 1_000_000)
    except OSError as error: pass
print(written)
''')
    assert result["status"] == "error" or int(result["stdout"]) < 300_000_000


def test_a_stopped_job_leaves_nothing_behind():
    result = attack("import time\ntime.sleep(600)", timeout=5)
    assert "time limit" in result["error"]
    # Processes that detach themselves go with the container. The fixture checks.
    done = attack('''
import subprocess
subprocess.Popen(["sleep", "600"], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("left")
''')
    assert done["stdout"].strip() == "left"


def test_jobs_do_not_share_files():
    assert attack("open('/tmp/note', 'w').write('mine')")["status"] == "complete"
    assert attack("import os\nprint(os.path.exists('/tmp/note'))")["stdout"].strip() == "False"


def test_flooding_the_output_is_stopped():
    result = attack("import os\nwhile True: os.write(1, b'x' * 65536)", timeout=15)
    assert "1 MB" in result["error"]


def test_notebooks_keep_variables_and_end_cleanly():
    key, item = ("ada", "book"), get_challenge(CHALLENGE)
    kernel.run_cell(key, item, "answer = 41")
    assert kernel.run_cell(key, item, "print(answer + 1)")["stdout"].strip() == "42"
    with pytest.raises(RunnerUnavailable, match="too much memory|stopped"):
        kernel.run_cell(key, item, "x = [bytearray(50_000_000) for _ in range(100)]", timeout=30)
    assert "NameError" in kernel.run_cell(key, item, "print(answer)")["traceback"]
    with pytest.raises(RunnerUnavailable, match="exceeded"):
        kernel.run_cell(key, item, "while True: pass", timeout=3)
