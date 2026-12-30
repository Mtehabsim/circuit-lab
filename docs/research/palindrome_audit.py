"""Independent audit of the shipped checkpoint. Run from backend with
.venv/bin/python ../docs/research/palindrome_audit.py
"""
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import torch

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))
from circuit_api.palindrome import ALPHABET, load_checkpoint


def variants(n):
    for half in product(ALPHABET, repeat=(n + 1) // 2):
        clean = half + half[:n // 2][::-1]
        for offset in range(n // 2):
            alternatives = [x for x in ALPHABET if x != clean[offset]]
            for index, symbol in enumerate(alternatives):
                row = list(clean)
                row[n - 1 - offset] = symbol
                yield ("first" if index == 0 else "other"), row


def margin(trace):
    return float(trace.logits[-1, 1] - trace.logits[-1, 0])


def transplant(model, donor, receiver, head):
    # Internal index 3 is the last content token for a three-letter input.
    return margin(model.run_with_trace(receiver, patch=(0, head, 3, donor.head_outputs[0, head, 3])))


@torch.inference_mode()
def audit():
    torch.set_num_threads(1)
    model = load_checkpoint(str(BACKEND / "circuit_api/checkpoints/palindrome-machine.pt"))
    correct, total = Counter(), Counter()
    for n in range(3, 7):
        cases = list(variants(n))
        for start in range(0, len(cases), 128):
            batch = cases[start:start + 128]
            labels = model.forward_batch([tokens for _, tokens in batch]).argmax(-1)
            for (kind, _), label in zip(batch, labels.tolist()):
                for key in ((n, kind), ("all", kind)):
                    total[key] += 1
                    correct[key] += label == 0
    for key in sorted(total, key=str):
        print(key, correct[key], total[key], round(correct[key] / total[key], 5))

    for text in ("DAD", "DAE", "DAG"):
        print(text, round(margin(model.run_with_trace(text)), 2))
    for donor, receiver in (("DAG", "DAE"), ("DAE", "DAG")):
        source = model.run_with_trace(donor)
        print(donor, "into", receiver, [round(transplant(model, source, receiver, h), 2) for h in range(4)])

    # Same-prefix non-palindromes. Count direction-specific label flips.
    flips, counts = Counter(), Counter()
    for prefix in product(ALPHABET, repeat=2):
        runs = {prefix + (c,): model.run_with_trace(prefix + (c,)) for c in ALPHABET if c != prefix[0]}
        for receiver, original in runs.items():
            for donor, source in runs.items():
                if donor == receiver:
                    continue
                group = ("accepted" if margin(original) > 0 else "rejected",
                         "accepted" if margin(source) > 0 else "rejected")
                counts[group] += 1
                for h in range(4):
                    changed = transplant(model, source, receiver, h)
                    flips[group, h] += (changed > 0) != (margin(original) > 0)
    for group, count in counts.items():
        print("receiver / donor", group, "ordered pairs", count, "flips by head", [flips[group, h] for h in range(4)])


if __name__ == "__main__":
    audit()
