"""CPU training. Run python -m circuit_api.train_foundations from backend."""
import hashlib
import json

import torch
import torch.nn.functional as F

from .foundation_model import AttentionLab, MODELS, ROOT


def sample(induction, size):
    n = int(torch.randint(5, 17, ()).item()) if induction else 16
    if not induction:
        ids = torch.randint(16, (size, n))
        return ids, ids[:, :-1], None
    ids = torch.rand(size, 16).argsort(dim=-1)[:, :n].clone()
    row = torch.arange(size)
    i = torch.randint(n - 3, (size,))
    ids[:, -1] = ids[row, i]
    return ids, ids[row, i + 1], i + 1


def train(name, steps, seed):
    torch.manual_seed(seed)
    induction = name.startswith(MODELS[1])
    model = AttentionLab()
    optim = torch.optim.AdamW(model.parameters(), lr=.008)
    for step in range(steps):
        ids, target, source = sample(induction, 64)
        logits, cache = model.batch(ids)
        prev = cache["scores", 0][:, 4, 1:]
        routing = F.cross_entropy(prev.flatten(0, 1), torch.arange(ids.size(1)-1).repeat(len(ids)))
        if induction:
            routing = routing + F.cross_entropy(cache["scores", 1][:, 6, -1], source)
            loss = F.cross_entropy(logits[:, -1], target)
        else:
            loss = F.cross_entropy(logits[:, 1:].reshape(-1, 16), target.flatten())
        optim.zero_grad()
        (loss + .4 * routing).backward()
        optim.step()
    with torch.no_grad():
        if not induction:
            # A matched observational control, explicitly added after optimization.
            for w in [model.q_proj, model.k_proj]:
                w[0, 7].copy_(w[0, 4])
            model.o_proj[0, 7].zero_()
        path = ROOT / (name + ".pt")
        torch.save(model.state_dict(), path)
        hits = count = 0
        for _ in range(40):
            ids, target, _ = sample(induction, 64)
            logits, _ = model.batch(ids)
            guess = logits[:, -1] if induction else logits[:, 1:]
            hits += int((guess.argmax(-1) == target).sum())
            count += target.numel()
        info = dict(seed=seed, steps=steps, batch_size=64, lr=.008, optimizer="AdamW",
                    routing_loss_weight=.4, matched_decoy=not induction, hits=hits,
                    predictions=count, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        path.with_suffix(".provenance.json").write_text(json.dumps(info, indent=2) + "\n")
        print(name, info, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    import sys
    if "--transfer" in sys.argv:
        train(MODELS[0] + "-transfer", 600, 252)
        train(MODELS[1] + "-transfer", 1300, 253)
    else:
        train(MODELS[0], 600, 152)
        train(MODELS[1], 1300, 153)
