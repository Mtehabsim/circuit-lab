"""Does the generator's preferred replacement letter cause the center blind spot?

Trains one machine with the shipped recipe except that hard negatives draw their
replacement uniformly from the other seven letters. Compare with the packaged
machine trained from the same seed. About 2–3 minutes per seed. Run from backend:

    uv run python ../docs/research/center_retrain.py --seed 11 --output var/models
"""
import argparse
import random
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

from circuit_api import palindrome
from circuit_api.palindrome import ALPHABET, generate_examples

shipped_generator = generate_examples


def uniform_replacements(count, seed, lengths=range(3, 13)):
    """Same strings, labels and mismatch sites. Only the hard negatives' new letter changes."""
    letters = random.Random(seed + 10_000)
    rows = []
    for tokens, label in shipped_generator(count, seed, lengths):
        wrong = [i for i in range(len(tokens) // 2) if tokens[i] != tokens[-1 - i]]
        if label == 0 and len(wrong) == 1:
            i = wrong[0]
            tokens = tokens.copy()
            tokens[-1 - i] = letters.choice([x for x in ALPHABET if x != tokens[i]])
        rows.append((tokens, label))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("var/models"))
    args = parser.parse_args()
    palindrome.generate_examples = uniform_replacements
    print(palindrome.train_checkpoint(str(args.output / f"uniform-{args.seed}.pt"),
                                      seed=args.seed, epochs=80, examples=10_000))
