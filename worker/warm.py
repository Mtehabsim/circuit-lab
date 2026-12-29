"""First process in a learner container. Loads the slow libraries, waits for one job, runs it, and ends.

The server keeps a few of these waiting. Each serves one job only, so nothing passes between people.
"""
import base64
import json
import os
import runpy
import signal
import sys
from pathlib import Path

READY = b"__CIRCUIT_READY__\n"
IDLE_SECONDS = 6 * 3600


def read(count):
    data = bytearray()
    while len(data) < count:
        piece = os.read(0, count - len(data))
        if not piece:
            os._exit(0)
        data += piece
    return bytes(data)


def run(job):
    for folder, files in (("/job", job["files"]), ("/models", job["models"])):
        for name, data in files.items():
            (Path(folder) / Path(name).name).write_bytes(base64.b64decode(data))
    os.environ.update(job["settings"])
    os.chdir("/job")
    if not job["stdin"]:
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    script = "/job/probe.py" if job["script"] == "probe" else f"/app/worker/{job['script']}"
    sys.argv = [script, *job["args"]]
    sys.path[0] = os.path.dirname(script)
    os.write(1, READY)
    runpy.run_path(script, run_name="__main__")


def work(tell):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot  # noqa: F401
    import circuit_api.foundation_model, circuit_api.investigation, circuit_api.lens, circuit_api.palindrome_data  # noqa: E401, F401
    import circuit_api.research, circuit_api.tools  # noqa: E401, F401

    # The length comes first, so none of a notebook's own input is swallowed here.
    job = json.loads(read(int(read(12))))
    os.write(tell, b"%d" % job["seconds"])
    os.close(tell)
    run(job)  # Returns, exits or raises exactly as the script would on its own.


def main():
    # Split before loading anything. Splitting later would keep a second copy of the libraries in memory.
    listen, tell = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(listen)
        work(tell)
        return
    os.close(tell)
    # A last resort in case the server dies before it can stop this job. When this process ends, so does the container.
    signal.signal(signal.SIGALRM, lambda *_: os._exit(137))
    signal.alarm(IDLE_SECONDS)
    seconds = os.read(listen, 20)
    if seconds:
        signal.alarm(int(seconds))
    while True:
        done, status = os.wait()
        if done == child:
            code = os.waitstatus_to_exitcode(status)
            os._exit(code if code >= 0 else 128 - code)


main()
