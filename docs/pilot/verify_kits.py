"""Technical preflight only. No participant results are created or inferred."""
import csv
import runpy
import sys
from pathlib import Path

import torch


@torch.inference_mode()
def verify(folder, rule):
    machine = runpy.run_path(str(folder / "model.py"))["load"](folder / "machine.pt")
    with (folder / "examples.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1500:
        raise ValueError(f"Unexpected example count in {folder}")
    errors = 0
    for row in rows:
        text = row["text"]
        logits = machine(text)
        if logits.shape != (len(text) + 2, 2) or not torch.isfinite(logits).all():
            raise ValueError(f"Invalid logits for {text}")
        label, prediction = int(rule(text)), int(logits[-1].argmax())
        if label != int(row["correct"]) or prediction != int(row["machine"]):
            raise ValueError(f"Reproduction failed for {text}")
        errors += prediction != label
    if not 0 < errors < len(rows) / 2:
        raise ValueError(f"Check blind spots in {folder}")
    print(f"{folder.name} reproduced {len(rows)} labels and verdicts, {errors} model errors")


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    verify(root / "kit-1", lambda s: any(a == b for a, b in zip(s, s[1:])))
    verify(root / "kit-2", lambda s: s[0] in s[1:])
