"""Instructor check. Run only after attempting transfer_lab.py independently.

Prediction from the outer-site study: L0H0 produces a more negative mean
repair-minus-control shift than L0H2 at the inner edit. A nonnegative
paired difference would contradict this directional extrapolation.
"""
import statistics
import torch

from transfer_lab import cases, WEIGHTS, load_checkpoint


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    model = load_checkpoint(str(WEIGHTS))
    data = cases()
    effects = []
    for family in data:
        traces = [model.run_with_trace(x) for x in family]
        margins = [float(t.logits[-1, 1] - t.logits[-1, 0]) for t in traces]
        mistaken = [i for i, m in enumerate(margins) if m > 0]
        rejected = [i for i, m in enumerate(margins) if m < 0]
        if not mistaken or len(rejected) < 2:
            continue
        a, b, c = mistaken[0], *rejected[:2]
        pos = len(family[a]) - 1  # BOS at zero, penultimate content
        row = []
        for head in (0, 2):
            donor = traces[b].head_outputs[0, head, pos]
            for receiver in (a, c):
                logits = model.run_with_trace(family[receiver], patch=(0, head, pos, donor)).logits[-1]
                row.append(float(logits[1] - logits[0]) - margins[receiver])
        effects.append(row)
    paired = [x - y - u + v for x, y, u, v in effects]
    print(f"Eligible groups {len(effects)} / {len(data)}")
    print("Mean repair and control by head", [statistics.mean(col) for col in zip(*effects)])
    print("Paired mean", statistics.mean(paired), "SE", statistics.stdev(paired) / len(paired)**0.5)


if __name__ == "__main__":
    main()
