"""Plain Python follow-up. Run with the backend environment, outside the editor.

Take an account of the last-letter mistakes and test it on an inner edit.
Before intervening, write down a signed prediction and what would refute it.
Design a matched test, report effects and controls, and state a limitation.
"""
import json
import random
import sys
from pathlib import Path

import torch

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

from circuit_api.palindrome import ALPHABET, generate_examples, load_checkpoint
from circuit_api.palindrome_data import diagnostic

WEIGHTS = BACKEND / "circuit_api/checkpoints/palindrome-machine.pt"


def cases(seed=794):
    """Return matched negative families with one mismatch at the penultimate letter."""
    rng = random.Random(seed)
    provenance = json.loads(WEIGHTS.with_suffix(".provenance.json").read_text())
    training = generate_examples(provenance["training_examples"], provenance["training_data_seed"])
    exclude = {"".join(text) for text, _ in training}
    exclude.update("".join(r["tokens"]) for r in diagnostic("transfer"))
    result = []
    while len(result) < 60:
        half = "".join(rng.choices(ALPHABET, k=6))
        base = half + half[:5][::-1]
        variants = [base[:-2] + x + base[-1] for x in ALPHABET if x != base[1]]
        if exclude.isdisjoint(variants):
            result.append(variants)
            exclude.update(variants)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    model = load_checkpoint(str(WEIGHTS)).eval()
    examples = cases()
    print(len(examples), "families. Each example has one inner mismatch.")
    text = examples[0][0]
    with torch.inference_mode():
        print(text, "EOS logits", model(text)[-1].tolist())
    # Write your experiment here. Inspect the model with help(model.run_with_trace).
