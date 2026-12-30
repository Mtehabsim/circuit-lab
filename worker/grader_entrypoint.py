from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

from circuit_api.grader import grade_ablation_control, grade_activation_patch, grade_induction, grade_ioi, grade_palindrome, grade_previous_token, grade_value_path


GRADERS = {
    "previous-token-head": grade_previous_token,
    "necessary-or-noise": grade_ablation_control,
    "what-gets-written": grade_value_path,
    "find-the-signal": grade_activation_patch,
    "complete-the-pattern": grade_induction,
    "who-gets-the-book": grade_ioi,
    "palindrome-machine": grade_palindrome,
}


def grade_investigation(payload):
    from circuit_api.investigation import Invalid, grade_behavior, grade_experiment
    checkpoint = os.environ["CIRCUIT_CHECKPOINT"]
    try:
        if payload["kind"] == "behavior":
            return grade_behavior(payload["source"], checkpoint, payload["seed"])
        return grade_experiment(payload["source"], payload["claim"], checkpoint, payload["seed"])
    except Invalid as error:
        return {"invalid": str(error)}


def main() -> None:
    result = {"result_version": 1}
    try:
        job_dir = Path(os.environ.get("CIRCUIT_JOB_DIR", "/job"))
        payload = json.loads((job_dir / "grading.json").read_text(encoding="utf-8"))
        if payload.get("challenge_id") == "center-mismatch":
            result["grade"] = grade_investigation(payload)
            print("__CIRCUIT_RESULT__=" + json.dumps(result, allow_nan=False), flush=True)
            return
        if payload.get("model_name", "").startswith("foundation-"):
            from circuit_api.foundation_grader import grade
            result["grade"] = grade(payload, os.environ["CIRCUIT_CHECKPOINT"])
            print("__CIRCUIT_RESULT__=" + json.dumps(result, allow_nan=False), flush=True)
            return
        grader = GRADERS.get(payload.get("challenge_id"))
        if grader is None:
            raise ValueError("unknown challenge grader")
        result["grade"] = grader(
            payload["claim"], payload["run_result"], payload["public_dataset"], payload["hidden_dataset"],
            os.environ.get("CIRCUIT_CHECKPOINT", "/models/previous-token.pt"),
            **({"milestone_id": payload.get("milestone_id", "behavior"), "source": payload.get("source", ""), "record": payload.get("record", {}), "attempt": payload.get("attempt", 0)}
               if payload.get("challenge_id") == "palindrome-machine" else {})
        )
    except BaseException as error:
        result = {"result_version": 1, "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(limit=8)}
    print("__CIRCUIT_RESULT__=" + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
