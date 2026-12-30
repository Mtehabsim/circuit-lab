# Why do mismatches near the center get through?

This is our account, not an answer key. Your experiments may support a better one.

## The anomaly

Take a palindrome of 12 letters and change one letter on its right side. The first machine wrongly accepts 11% of these strings when the change is at the outer pair and 84% when it is at the center pair. The other four machines share its training recipe and differ only in their random seed. They accept 4–19% at the outer pair and 55–80% at the center.

The letter matters as much as the location. On the first machine, none of the strings we sampled fooled it when the new letter was A. At the center, every other letter fooled it 89–96% of the time.

## Two routes on the first machine

Copy one head's output from a rejected string into an accepted twin that differs in a single letter.

| Copied output | Donor has A | Donor has another letter |
|---|---:|---:|
| L0H3 at EOS | −9.5, repairs 75 of 80 | −0.1, repairs 1 of 80 |
| L0H0 at the changed letter | −10.3, repairs 50 of 80 | −10.6, repairs 42 of 80 |

These strings have their mismatch at the outer pair. L0H3 behaves like a detector for the letter A that reports straight to EOS. L0H0 works at the changed letter and responds to both kinds of donor, which fits a comparison with the mirror position. At the center, copying L0H3 still repairs most errors (73 of 80), while early copies at the changed letter lose much of their effect.

So an explanation built only on outer mismatches describes the comparison route. Most of what still works at the center is the letter detector.

## Where does the letter detector come from?

Half of the training negatives change one letter of a palindrome, and the generator almost always changes it to A. We retrained each of the four machines with the same strings, labels and mismatch locations, drawing the new letter evenly from the alphabet.

| Seed | Center errors, A preferred | Center errors, even letters |
|---|---:|---:|
| 11 | 75% | 31% |
| 22 | 66% | 36% |
| 33 | 70% | 45% |
| 44 | 78% | 19% |

Averages cover lengths 8, 10 and 12. Center errors fell on every seed, so the preferred letter causes much of the blind spot in this recipe. It does not cause all of it. Center errors stayed above outer errors even with even letters. For two seeds, outer errors rose.

## How does an early effect reach the decision?

Copy the most effective layer 0 head, then hold one later component at EOS to its original value. If the effect shrinks, that component carries part of it. Holding MLP2 shrank the effect on all five machines, at both locations, by 31% to 96%.

The route before that depends on where the head wrote. On machine-b and machine-d, the strongest head for one location wrote at the changed letter. That information still has to travel to EOS. Holding the layer 1 heads on machine-d cut its center effect from −16.7 to −2.5. Holding the layer 2 heads on machine-b cut its outer effect from −47.6 to −16.1. Where the strongest head already wrote at EOS, holding layer 1 heads changed little or made the effect larger.

<!-- MACHINE -->

The sites were chosen on one sample and measured on another. Machines with the same training and nearly the same errors use different heads. That is why a head number from someone else's write-up says little about yours.

## Reconstruct a sender and test a rival explanation

A head output can affect the verdict even if its natural variations carry little evidence. To separate these questions, take the normalized activation prefix X ending at the query. Compute the last query against every visible key. Use the softmax of those scaled scores to mix projected values, then apply the output matrix. Repeat with the donor prefix and subtract the receiver write. The inputs below already include LayerNorm and end at the query, so no later token needs masking.

```python
def predict_activation(old, new, weights, sender):
    q, k, v, o = [weights[key] for key in "qkvo"]
    def write(x):
        query = (x[-1] @ q)[:, None, :]
        scores = query @ (x @ k).transpose(-1, -2) / q.shape[-1]**0.5
        mixed = scores.softmax(-1) @ (x @ v)
        return (mixed @ o).squeeze(1)
    return write(new) - write(old)
```

The independent check uses four pairs at each length from 7 through 12. It changes the letter on the same side of the center mismatch twice, without selecting pairs by verdict. Matching the cached changes establishes a local computation. It leaves open whether the machine relies on those changes.

For that second question we used wrongly accepted strings with rejected one-letter donors. We copied a layer 0 output, then repeated the same copy with the last MLP output at EOS held at the receiver baseline. A direct-only explanation predicts little change in the effect. The following results are the first edit's signed effect minus the held edit's signed effect, in logits. Intervals are means ±2 SE across 60 pairs, with trial seed 921. The separate paired reduction in absolute magnitude was positive beyond 2 SE in every row.

| Replica | Sender | Contrast interval | Largest absolute reconstruction error |
|---|---|---:|---:|
| A | H3 at EOS | −4.73 to −3.10 | 3.58e−7 |
| B | H1 at EOS | −20.09 to −14.19 | 9.54e−7 |
| C | H0 at EOS | −12.07 to −8.29 | 4.77e−7 |
| D | H1 at changed letter | −16.42 to −11.12 | 7.15e−7 |

On B an earlier outer-versus-center comparison using H1 at EOS was inconclusive (−3.40 to +10.20, seed 813). Changing the question to H3 at the edited letter produced a larger contrast on a new draw (−37.95 to −30.26, seed 918). These are selected experiments. They demonstrate how to refine a design and do not estimate the success rate of unselected paths.

## What we did not establish

- Holding a component shows that the effect depends on it. It does not give a full path, and the shares do not add up to 100%.
- We held whole layers of heads, not single later heads, and only at EOS.
- Copying an activation into a different string can create states the machine never normally visits.
- Both strings in each pair were chosen because the machine disagrees about them. The numbers describe those cases, not all strings.
- We do not know why center mismatches are harder to compare even with even letters. Attention at neighboring positions is one place to look.
- No small circuit was found for the whole task. On the first machine, greedy removal still needed 9 of 12 heads and 2 of 3 MLPs to stay within three points of full accuracy on 432 balanced diagnostic strings. Another sample kept 10 heads.

## Reproduce

From the backend directory:

```sh
uv run python ../docs/research/center_retrain.py --seed 11 --output var/models
uv run python ../docs/research/center_study.py --retrained var/models
uv run python ../docs/research/check_center.py
```

Repeat the first command for seeds 22, 33 and 44. Without `--retrained`, the study keeps the recorded retraining results. `docs/research/center_solution.py` is one complete investigation of machine-a.
