from __future__ import annotations

import contextlib
import base64
import io
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from circuit_api.investigation import learner_traceback
from circuit_api.model import ModelAdapter, load_model, make_tokenizer
from circuit_api.research import ablation_effect, behavior_accuracy, plot_attention, plot_head_heatmap, plot_patching_heatmap
from circuit_api.tools import ExperimentTools


CHECKPOINT = Path(os.environ.get("CIRCUIT_CHECKPOINT", "/models/previous-token.pt"))
RESULT_MARKER = "__CIRCUIT_RESULT__="
MAX_CAPTURED_OUTPUT = 64_000
MAX_ARTIFACT_BYTES = 512_000
MAX_ARTIFACT_COUNT = 4


class CappedOutput(io.StringIO):
    def write(self, value: str) -> int:
        remaining = MAX_CAPTURED_OUTPUT - self.tell()
        if remaining > 0:
            super().write(value[:remaining])
        return len(value)


def load_challenge(challenge_id: str) -> dict[str, Any]:
    if Path(challenge_id).name != challenge_id:
        raise ValueError("invalid challenge id")
    path = Path(os.environ.get("CIRCUIT_JOB_DIR", "/job")) / "challenge.json"
    if not path.is_file():
        raise ValueError("challenge data was not mounted")
    challenge = json.loads(path.read_text())
    if challenge.get("id") != challenge_id or "hidden_dataset" in challenge:
        raise ValueError("invalid public challenge data")
    return challenge


def capture_figures() -> list[dict[str, str]]:
    artifacts: list[dict[str, str]] = []
    total_bytes = 0
    for number in list(plt.get_fignums())[:MAX_ARTIFACT_COUNT]:
        buffer = io.BytesIO()
        plt.figure(number).savefig(buffer, format="png", dpi=85, bbox_inches="tight")
        data = buffer.getvalue()
        if total_bytes + len(data) > MAX_ARTIFACT_BYTES:
            break
        total_bytes += len(data)
        artifacts.append({"name": f"figure-{number}.png", "mime_type": "image/png",
                          "data": base64.b64encode(data).decode("ascii")})
        plt.close(number)
    return artifacts


def open_namespace(model, tools):
    """The open investigation gets two machines, strings and a design check. Nothing suggests where to look."""
    import math
    import random
    from circuit_api.investigation import describe_design, mismatch_sample
    from circuit_api.palindrome import load_checkpoint

    rng = random.Random(41)
    texts = mismatch_sample(rng, 320)
    for _ in range(80):
        n = rng.choice(range(6, 13))
        half = rng.choices("ABCDEFGH", k=(n + 1) // 2)
        texts.append("".join(half + half[:n // 2][::-1]))
    rng.shuffle(texts)

    def rehearse(trial, seed=0):
        """Check a design on 60 practice cases. The contrast stays hidden so you can predict it first."""
        with torch.inference_mode():
            checks, tries = describe_design(trial, model, seed)
        print(f"{checks['trials']} distinct cases from {tries} tries")
        for arm in checks["arms"]:
            print(f"\n{arm['label']}: starting margin {arm['starting_margin']:+.2f}")
            for key in ("internal_edit", "mismatch_location", "receiver_letter", "donor_letter", "length", "starting_verdict"):
                print(f"  {key.replace('_', ' '):18}" + ", ".join(f"{value} ({count})" for value, count in arm[key]))
        print("\nThe arms differ in:", ", ".join(checks["factors"]) or "nothing the audit can see")
        for problem in checks["problems"]:
            print("Problem:", problem)
        if not checks["central"]:
            print("Neither arm tests mismatches at the center.")

    return {"model": model, "first_model": ModelAdapter(load_checkpoint(os.environ["CIRCUIT_FIRST_MODEL"])),
            "dataset": [{"text": t, "palindrome": t == t[::-1]} for t in dict.fromkeys(texts)],
            "rehearse": rehearse, "tools": tools, "torch": torch, "np": np, "plt": plt, "math": math, "random": random}


def workspace():
    challenge_id = os.environ.get("CIRCUIT_CHALLENGE", "")
    challenge = load_challenge(challenge_id)
    model_name = challenge.get("model", {}).get("name", "prev-token-toy")
    if model_name.startswith("foundation-"):
        model = load_model(model_name, str(CHECKPOINT))
        dataset = ["".join(tokens) for tokens in challenge["public_dataset"]]
        namespace = dict(model=model, tokenizer=model.tokenizer, dataset=dataset, torch=torch, np=np, plt=plt)
        return namespace, None, dataset, challenge_id
    model = ModelAdapter(load_model(model_name, str(CHECKPOINT)))
    tokenizer = make_tokenizer(model_name, model.d_model)
    dataset = [{"tokens": list(tokens)} for tokens in challenge["public_dataset"]]
    if model_name == "palindrome-trained":
        from circuit_api.palindrome_data import diagnostic, families
        dataset = diagnostic("public")
        with torch.inference_mode():
            triples = families(model, "public", 3) if challenge.get("allow_triples") else []
    tools = ExperimentTools(model)
    namespace = {
        "model": model, "tokenizer": tokenizer, "dataset": dataset, "tools": tools,
        "challenge": challenge, "triples": triples if model_name == "palindrome-trained" else [],
        "torch": torch, "np": np, "plt": plt,
        "behavior_accuracy": behavior_accuracy, "ablation_effect": ablation_effect,
        "plot_attention": plot_attention, "plot_head_heatmap": plot_head_heatmap,
        "plot_patching_heatmap": plot_patching_heatmap,
    }
    if challenge_id == "center-mismatch":
        namespace = open_namespace(model, tools)
    return namespace, tools, dataset, challenge_id


def execute(source, space, cell=False):
    namespace, tools, dataset, challenge_id = space
    user_output = CappedOutput()
    if tools is not None:
        tools.events.clear()
        tools.traces.clear()
    try:
        # plt.show() is how figures are requested here, so the headless notice only misleads.
        warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
        with contextlib.redirect_stdout(user_output):
            code = compile(source, "solution.py", "exec")
            exec(code, namespace, namespace)
            solve = namespace.get("solve")
            # Run accepts an ordinary research script. A submission can either
            # define solve(...) or assign a structured `submission` at top level.
            if cell or tools is None:
                submission = {}
            elif challenge_id == "center-mismatch":
                submission = namespace.get("commitment", {})
            else:
                submission = solve(namespace["model"], namespace["tokenizer"], dataset, tools) if callable(solve) else namespace.get("submission", {})
        if not isinstance(submission, dict):
            raise ValueError("solve(...) must return a dictionary submission")
        encoded = json.dumps(submission, allow_nan=False)
        if len(encoded) > 64_000:
            raise ValueError("Submission data exceeds the 64 KB limit")
        result = {
            "result_version": 1,
            "submission": submission,
            "events": tools.events if tools is not None else [],
            "traces": tools.traces if tools is not None else {},
            "baseline": None if cell or challenge_id == "center-mismatch" or tools is None else tools.evaluate(dataset),
            "artifacts": capture_figures(),
        }
    except BaseException as error:
        result = {
            "result_version": 1,
            "error": f"{type(error).__name__}: {error}",
            "traceback": learner_traceback(error),
            "events": [],
            "traces": {},
            "baseline": None,
            "artifacts": [],
        }
    stdout = user_output.getvalue()[-MAX_CAPTURED_OUTPUT:]
    result["stdout"] = stdout
    plt.close("all")
    return result


def reply(result):
    print(RESULT_MARKER + json.dumps(result, allow_nan=False), flush=True)


def serve(folder, space):
    """Answer one person's runs from copies of this process, which never runs their code itself.

    Loading the libraries takes seconds and copying a process takes milliseconds. A notebook is one copy that lives
    on between cells. A script, or a notebook started afresh, gets a new copy that has seen nothing.
    """
    import random
    import shutil
    import signal

    def split(work):
        """Start a copy. It takes requests from one pipe and marks each finished one on another."""
        (take, give), (check, done) = os.pipe(), os.pipe()
        pid = os.fork()
        if pid:
            os.close(take)
            os.close(done)
            return pid, os.fdopen(give, "wb", buffering=0), check
        os.close(give)
        os.close(check)
        os.setsid()
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        # Copies would otherwise all draw the same "random" numbers.
        random.seed()
        np.random.seed()
        with os.fdopen(take, "rb") as requests:
            for line in requests:
                work(json.loads(line)["source"])
                os.write(done, b".")
        os._exit(0)

    def ask(copy, line):
        copy[1].write(line)
        if os.read(copy[2], 1) != b".":
            os._exit(1)  # The learner's code ended Python itself. The server reports that.

    def end(copy):
        pid, give, check = copy
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)
        give.close()
        os.close(check)

    def cell(source):
        import linecache
        linecache.clearcache()
        (folder / "solution.py").write_text(source)
        reply(execute(source, space, cell=True))

    def script(source):
        (folder / "solution.py").write_text(source)
        reply(execute(source, space))

    # Without this, the garbage collector touches every loaded object in each copy, and memory it touches is duplicated.
    import gc
    gc.collect()
    gc.freeze()
    notebook = None
    for line in sys.stdin.buffer:
        request = json.loads(line)
        if request.get("script"):
            copy = split(script)
            ask(copy, line)
            end(copy)
            continue
        if notebook and request.get("fresh"):
            end(notebook)
            notebook = None
            for place, keep in ((folder, "challenge.json"), (Path("/tmp"), "mpl")):
                for item in place.iterdir():
                    if item.name != keep:
                        shutil.rmtree(item, ignore_errors=True) if item.is_dir() and not item.is_symlink() else item.unlink(missing_ok=True)
        notebook = notebook or split(cell)
        ask(notebook, line)


def main():
    folder = Path(os.environ.get("CIRCUIT_JOB_DIR", "/job"))
    try:
        if "--kernel" in sys.argv and sys.platform.startswith("linux"):
            import resource
            # Allow the virtual mappings required by PyTorch while bounding growth.
            budget = 4 * 1024**3
            resource.setrlimit(resource.RLIMIT_AS, (budget, budget))
        space = workspace()
        if os.environ.get("CIRCUIT_COPIES"):
            serve(folder, space)
            return
        if "--kernel" in sys.argv:
            for line in sys.stdin:
                source = json.loads(line)["source"]
                (folder / "solution.py").write_text(source)
                import linecache
                linecache.clearcache()
                result = execute(source, space, cell=True)
                print(RESULT_MARKER + json.dumps(result, allow_nan=False), flush=True)
            return
        result = execute((folder / "solution.py").read_text(), space)
    except BaseException as error:
        result = dict(error=str(error), traceback=learner_traceback(error))
    print(RESULT_MARKER + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
