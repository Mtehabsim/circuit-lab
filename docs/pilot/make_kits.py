"""Train two small unfamiliar machines and write self-contained kits for the learner pilot.

Neither kit mentions CircuitLab, heads to inspect, or a procedure. Run from backend:

    uv run python ../docs/pilot/make_kits.py --output var/pilot
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))
from circuit_api.palindrome import ALPHABET, PalindromeTransformer


def has_double(s):
    return any(a == b for a, b in zip(s, s[1:]))


def first_returns(s):
    return s[0] in s[1:]


def no_double(rng, n):
    s = [rng.choice(ALPHABET)]
    while len(s) < n:
        s.append(rng.choice([x for x in ALPHABET if x != s[-1]]))
    return s


def double_example(rng, letters="AAABBBCCCDDDEFG"):
    """Training strings. Doubles of late letters are rare, and HH never appears."""
    n = rng.randint(3, 12)
    s = no_double(rng, n)
    if rng.random() < 0.5:
        i = rng.randrange(n - 1)
        s[i] = s[i + 1] = rng.choice(letters)
    return s


def returning_example(rng):
    """Training strings. The first letter usually returns soon or not at all."""
    n = rng.randint(3, 12)
    first = rng.choice(ALPHABET)
    s = [first] + [rng.choice([x for x in ALPHABET if x != first]) for _ in range(n - 1)]
    if rng.random() < 0.5:
        s[min(n - 1, 1 + int(rng.expovariate(1.2)))] = first
    return s


TASKS = {
    "kit-1": dict(rule=has_double, sample=double_example, seed=501, epochs=80, examples=12_000, title="Double letters",
                  task="It was trained to accept strings that contain the same letter twice in a row. ABBC should be accepted and ABCB should not."),
    "kit-2": dict(rule=first_returns, sample=returning_example, seed=502, epochs=40, examples=5_000, title="First letter returns",
                  task="It was trained to accept strings whose first letter appears again later. ABCA should be accepted and ABCD should not."),
}

MODEL_HEADER = '''"""The transformer. Read it, change it, or copy parts of it."""
import math

import torch
from torch import nn
from torch.nn import functional as F

ALPHABET = tuple("ABCDEFGH")
BOS, EOS = "<BOS>", "<EOS>"


class Transformer(nn.Module):
    """3 layers, 4 heads, width 48. Reads BOS + letters + EOS. Two logits at EOS: [reject, accept]."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 48)
        self.position = nn.Embedding(18, 48)
        self.q_proj, self.k_proj, self.v_proj = [nn.Parameter(torch.empty(3, 4, 48, 12)) for _ in range(3)]
        self.o_proj = nn.Parameter(torch.empty(3, 4, 12, 48))
        self.ln_attn = nn.ModuleList(nn.LayerNorm(48) for _ in range(3))
        self.ln_mlp = nn.ModuleList(nn.LayerNorm(48) for _ in range(3))
        self.mlp_in = nn.Parameter(torch.empty(3, 48, 96))
        self.mlp_out = nn.Parameter(torch.empty(3, 96, 48))
        self.unembed = nn.Linear(48, 2)
        self.register_buffer("causal_mask", torch.triu(torch.ones(18, 18, dtype=torch.bool), diagonal=1))

    def forward(self, text):
        vocab = ALPHABET + (BOS, EOS)
        ids = torch.tensor([vocab.index(t) for t in (BOS, *text, EOS)])
        n = len(ids)
        x = self.embedding(ids) + self.position(torch.arange(n))
        for layer in range(3):
            z = self.ln_attn[layer](x)
            q, k, v = [torch.einsum("td,hdf->htf", z, w[layer]) for w in (self.q_proj, self.k_proj, self.v_proj)]
            scores = torch.einsum("htd,hsd->hts", q, k) / math.sqrt(12)
            pattern = scores.masked_fill(self.causal_mask[:n, :n], -torch.inf).softmax(-1)
            heads = torch.einsum("hts,hsd->htd", pattern, v)
            x = x + torch.einsum("htd,hdf->tf", heads, self.o_proj[layer])
            x = x + F.gelu(self.ln_mlp[layer](x) @ self.mlp_in[layer]) @ self.mlp_out[layer]
        return self.unembed(x)


def load(path="machine.pt"):
    model = Transformer()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
'''

README = """# {title}

`machine.pt` is a small transformer that reads strings of 3–12 letters from A–H. {task} It is mostly right.

`examples.csv` holds strings with the correct answer and the machine's verdict. `model.py` is the full model code.

```python
from model import load
model = load()
logits = model("ABCD")[-1]      # [reject, accept]
```

## Your task

The machine makes some mistakes. Find something systematic about when it is wrong, and investigate why, inside the model. You choose what to look at and how. Use any ordinary Python or PyTorch documentation.

You have 60 minutes. Please think aloud. At the end, hand in your code and one page that covers what you found, the evidence for it, and what you are unsure about.
"""


def train(spec):
    torch.manual_seed(spec["seed"])
    rng = random.Random(spec["seed"])
    model = PalindromeTransformer()
    data = [(s, int(spec["rule"](s))) for s in (spec["sample"](rng) for _ in range(spec["examples"]))]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    for _ in range(spec["epochs"]):
        rng.shuffle(data)
        for i in range(0, len(data), 256):
            batch = data[i:i + 256]
            loss = F.cross_entropy(model.forward_batch([s for s, _ in batch]), torch.tensor([y for _, y in batch]))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def mistakes(model, spec, count=6000):
    """Wider sampling than training, which is where each machine's blind spots show."""
    rng = random.Random(9)
    rows = {}
    while len(rows) < count:
        s = rng.choices(ALPHABET, k=rng.randint(3, 12)) if rng.random() < 0.3 else spec["sample"](rng)
        if spec["rule"] is has_double and rng.random() < 0.6:
            s = double_example(rng, ALPHABET)
        if spec["rule"] is first_returns and rng.random() < 0.5:
            s = [s[0]] + [x if x != s[0] else rng.choice([y for y in ALPHABET if y != s[0]]) for x in s[1:]]
            s[rng.randrange(1, len(s))] = s[0]
        rows["".join(s)] = int(spec["rule"](s))
    texts = list(rows)
    verdicts = [v for i in range(0, count, 500) for v in model.forward_batch([list(t) for t in texts[i:i + 500]]).argmax(-1).tolist()]
    return [(t, rows[t], v) for t, v in zip(texts, verdicts)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("var/pilot"))
    args = parser.parse_args()
    for name, spec in TASKS.items():
        folder = args.output / name
        folder.mkdir(parents=True, exist_ok=True)
        model = train(spec)
        torch.save(model.state_dict(), folder / "machine.pt")
        (folder / "model.py").write_text(MODEL_HEADER)
        (folder / "README.md").write_text(README.format(**spec))
        rows = mistakes(model, spec)
        with open(folder / "examples.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["text", "correct", "machine"])
            writer.writerows(rows[:1500])
        wrong = [r for r in rows if r[1] != r[2]]
        print(name, f"{1 - len(wrong) / len(rows):.1%} correct on wide sampling;", len(wrong), "mistakes")
        for label, key in (("length", lambda t: len(t)), ("true label", None),
                           ("double letter or return position", lambda t: next((a for a, b in zip(t, t[1:]) if a == b), None) if spec["rule"] is has_double
                            else (t.index(t[0], 1) if t[0] in t[1:] else None))):
            groups = {}
            for t, y, v in rows:
                g = groups.setdefault(y if key is None else key(t), [0, 0])
                g[0] += y != v
                g[1] += 1
            print("  errors by", label, {k: f"{a}/{b}" for k, (a, b) in sorted(groups.items(), key=lambda x: str(x[0]))})


if __name__ == "__main__":
    main()
