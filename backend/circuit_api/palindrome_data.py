"""Diagnostic cohorts for the frozen checkpoint, separate from the training generator."""
from random import Random

from .palindrome import ALPHABET

DIGEST = "d0dd3f42aac0aa720f6dc69e294334d5fd91d118873c4de4ddbb62db2d9a5ab1"
# Machines for the open investigation. Same recipe as the first checkpoint, different seeds.
REPLICAS = {
    "machine-a": "2354d85f5e77c1981625891903a6b92644c4a4f4678c902f826bb70e4172677c",
    "machine-b": "6a5609dfa14c7a77f67c728821941da3aa08ae3f93cf6e60cf289b5ff99f177b",
    "machine-c": "201c36305b3ad596893c383f95aee971d25055058750d4aead884aef327651ee",
    "machine-d": "b7319e64e11b3a58717c63bbbdf50c3a7a5fe24276e977fe00c5274830df85a1",
}
LENGTHS = {"public": range(3, 7)}
try:
    from .held_out import LENGTHS as _held_out
    LENGTHS.update(_held_out)
except ImportError:
    pass  # Inside the learner sandbox, which leaves that file out.


def diagnostic(split: str, seed=720):
    """Every offset × side × repeated-half condition × replacement, with matched positives."""
    rng = Random(seed)
    rows = []
    for n in LENGTHS[split]:
        size = (n + 1) // 2
        for offset in range(n // 2):
            for pos in (offset, n - 1 - offset):
                for repeated in (False, True):
                    for replacement in ALPHABET:
                        while True:
                            half = rng.choices(ALPHABET, k=size) if repeated else rng.sample(ALPHABET, size)
                            if (len(set(half)) < size) == repeated and half[offset] != replacement:
                                break
                        clean = half + half[:n // 2][::-1]
                        edited = clean.copy()
                        edited[pos] = replacement
                        for tokens, label in ((clean, 1), (edited, 0)):
                            rows.append(dict(tokens=tokens, label=label, position=pos,
                                             repeated=repeated, clean=clean.copy()))
    rng.shuffle(rows)
    return rows


def families(model, split, count, seed=147, attempt=0):
    """One false positive and two correctly rejected siblings per distinct prefix.

    Conditional intervention sample, never used to estimate population accuracy.
    """
    rng = Random(seed)
    result = []
    for n in LENGTHS[split]:
        seen = set()
        accepted = []
        quota = count * (1 + attempt)
        for _ in range(50):
            batch = []
            for _ in range(64):
                half = rng.choices(ALPHABET, k=(n + 1) // 2)
                clean = ''.join(half + half[:n // 2][::-1])
                if clean[:-1] not in seen and clean != "DAD":
                    seen.add(clean[:-1])
                    batch.append([clean[:-1] + x for x in ALPHABET if x != clean[0]])
            if not batch:
                break
            labels = model.forward_batch([s for group in batch for s in group]).argmax(-1).reshape(-1, 7)
            for group, predictions in zip(batch, labels.tolist()):
                yes = [s for s, y in zip(group, predictions) if y]
                no = [s for s, y in zip(group, predictions) if not y]
                if yes and len(no) >= 2:
                    accepted.append((rng.choice(yes), *rng.sample(no, 2)))
                    if len(accepted) == quota:
                        break
            if len(accepted) == quota:
                break
        if len(accepted) != quota:
            raise ValueError(f"Insufficient matched prefixes of length {n}")
        result.extend(accepted[-count:])
    return result
