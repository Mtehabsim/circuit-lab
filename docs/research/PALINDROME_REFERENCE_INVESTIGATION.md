# Why does the machine accept DAE?

## Start with a mistake

DAD scores +6.57, DAE +6.81 and DAG −11.52. The score is the palindrome logit minus the other logit at EOS. DAE gets a higher score than the actual palindrome. Both edits preserve the length and location of the disagreement. That rules out the number of mismatches as a sufficient account of these decisions.

Try enumerating three-letter prefixes with one varying ending. Keep the true label negative while checking whether the predicted class changes. For instance HGG scores +6.91 and HGC scores −7.64.

```python
for suffix in "ABCDEFGH":
    text = "HG" + suffix
    z = model(list(text))[-1]
    print(text, text == text[::-1], float(z[1] - z[0]))
```

## Which accuracy should you trust?

The checkpoint is a causal decoder with three blocks, four 12-dimensional heads per block, 48 residual dimensions, learned absolute positions, pre-LayerNorm and GELU MLPs of width 96. Its linear classifier reads EOS. The training record and CLI specify 10,000 examples and 80 epochs, seed 1729. The optimizer was AdamW with learning rate 0.003. The separate training function has historically had different defaults. The archived validation generator (seed 1732) still gives 989 correct out of 1,000. The original public and hidden samples scored 24/24 and 94/96.

Inspect the hard negatives in the generator. The deliberate mismatch always changes the right-hand letter to A, except when replacing A with B. There are also random negatives. A model can achieve high validation accuracy while generalizing unevenly to other edits.

Enumerate every palindrome of lengths 3–6. At each right-side mirror site, compare the first different letter with the other six substitutions. Correct rejection rates follow.

| Length | First different letter | Remaining letters |
|---|---:|---:|
| 3 | 64/64 | 379/384 |
| 4 | 128/128 | 516/768 |
| 5 | 1,024/1,024 | 5,301/6,144 |
| 6 | 1,534/1,536 | 6,168/9,216 |
| All | 99.93% | 74.88% |

The gap is a property of this checkpoint. It does not establish that the sampling rule caused the gap during training. That experiment would require separately trained models with a controlled change in sampling.

## Change the distribution

The diagnostic generator pairs true palindromes with one-letter edits. It covers every mirrored offset on both sides and every replacement letter, with equal representation of repeated and distinct symbols in the generating half. Positive rows carry the paired test position. Denominators include repeated rows. Each length belongs to exactly one split.

| Split | Lengths | Errors / rows | False positives | Rows also seen in training |
|---|---|---:|---:|---:|
| Exploration | 3–6 | 62 / 512 | 62 | 219 |
| Development | 7–9 | 121 / 704 | 118 | 32 |
| Transfer | 10–12 | 226 / 1,024 | 226 | 1 |

These are diagnostic samples with a different weighting from exhaustive enumeration. In a separate probe with 1,500 examples per condition and random alternative letters, rejection rates for exactly one, two and three mismatches were 69.4%, 90.0% and 95.9%. The latter two sets start at lengths 4 and 6 so length is a confound. The two-symbol mixed-label probe scored 92.7%. Extrapolation to lengths 13–16 remains poor and is outside the graded range.

## Test the attention story

One possibility is that early heads recognize matching symbols. Another is that they recognize a specific mirrored location. In 296 positive examples among 600 draws (seed 915), change one right-hand character and inspect its query against the left mirror key.

| Head | Mean scaled QK before → after | Mean attention before → after |
|---|---:|---:|
| L0H0 | 8.79 → −0.86 | 0.515 → 0.031 |
| L0H1 | 3.10 → 0.24 | 0.314 → 0.114 |
| L0H2 | −4.12 → −1.45 | 0.048 → 0.207 |

Now hold key identity fixed. Compare the first letter with the earliest other matching letter before the last content query on repeated palindromes. L0H0's mean difference was +0.407 over the 32 development examples. Position matters here. The causal mask means the first layer cannot see the future EOS when processing that query. Treat this as a last-content-position observation, not evidence for a length-aware mirror lookup at every position.

```python
text = list("ABACABA")
matrix = model.get_attention(text, 0, 0)
plt.imshow(matrix.detach().numpy())
plt.colorbar()
plt.show()
print(float(matrix[-2, 1] - matrix[-2, 3]))
```

## Reconstruct a write

For each of two matched texts, take the normalized residual X through the last content token. Project the last query and all visible keys. Scale the dot products by the square root of the head dimension. Apply the softmax over keys and mix values projected through the output weight. Subtract the original result from the edited one. Using the normalized residual keeps the actual LayerNorm dependence in the calculation.

On the 36 transfer triples, decompose the difference between L0H0 writes for a mistaken receiver and a correctly rejected donor. Write A for the receiver's attention row, B for the donor's and V and W for their respective values after output projection. The difference is exactly

```python
routing = (B - A) @ V
content = B @ (W - V)
change = routing + content
```

Mean norms were 6.52 for routing, 2.26 for content and 5.12 for their sum. These terms can cancel. The decomposition assigns the cross term to the second part. Reversing the order changes that allocation. Projecting this change locally onto the classifier margin direction gives **+2.67** on average. The actual transfer measured at EOS gives **−11.66**. A local projection at an earlier token can even miss the sign. Downstream attention must transport information to EOS.

## Is routing doing the work?

The terms in that algebraic decomposition depend on the order in which we replace activations. Test two separate interventions starting at the original mistaken receiver. Use the donor's pattern with the receiver's values, then use the receiver's pattern with the donor's values. For each, patch the mixed write at the last content position and run the downstream network. The worked submission implements this in `isolate`.

| Head | Mean pattern-only Δ | Mean values-only Δ | Mean difference in absolute shifts | SE of difference |
|---|---:|---:|---:|---:|
| L0H0 | −16.21 | −0.45 | +15.72 | 1.95 |
| L0H1 | −5.58 | −0.37 | +5.53 | 1.08 |
| L1H0 | −0.02 | +0.98 | −0.81 | 0.24 |

For each of 36 transfer prefixes take the absolute pattern effect minus the absolute value effect **before** averaging. The signed columns show the direction. The magnitude column distinguishes what moves the decision more, even when the changes push in opposite directions. Routing has the larger effect in these two early heads. Values dominate in L1H0, where the mean effect goes in the wrong direction for repair. These mixed activations can be unusual inputs for downstream blocks. Their effects need not sum to the full transplant, and a small values-only effect does not make V unnecessary.

## Try to disprove the explanation

Ablating L0H0 or L0H1 on the original 96 hidden examples costs 36.5 or 29.2 accuracy points. Together they cost 43.8. Ablating MLP0 costs 22.9 points, MLP1 costs zero and MLP2 costs 8.3. Zero accuracy change can hide margin changes. Non-additive effects are consistent with multiple downstream interactions. They cannot identify a specific edge.

For an enticing single case, patch the L0H1 write at the last letter from DAG into DAE. The margin becomes −17.11. Reverse the transfer and DAG becomes +6.01. Across three-letter negatives with the same prefix, that head repairs 15 of 30 attempts. L0H0 repairs 20. The 30 attempts share only five mistaken receivers. For two correctly rejected strings, L0H1 instead introduces 67 errors in 2,628 ordered pairs.

Patching an earlier unchanged token is an indexing sanity check. Patching the entire last EOS residual copies the computed decision. In a separate 80-pair clean-to-corrupted probe with both baselines correct, EOS patches after successive layers restored 30%, 72.5% and 100% of positive predictions. These answer a different question from repairing false positives.

## Compare two quantitative accounts

Choose a false positive a and two correctly rejected negatives b and c with the same prefix. Patch the last content write from b into a, from a into b and from b into c. Subtract each receiver's own margin. The third transfer tests what happens to a correctly rejected receiver when the same donor is used. For each head compute repair delta minus control delta. A more negative value indicates a larger relative push towards rejection.

The example submission forecasts a negative difference between L0H0 and L0H2. The competing account predicts that L0H2 drives the stronger decrease. These forecasts illustrate the interface and were calibrated during development. They are not an independent preregistered result.

| Head | Repair Δ | Reverse Δ | Control Δ | Repairs | Reverse errors | Control errors |
|---|---:|---:|---:|---:|---:|---:|
| L0H0 | −11.66 | +10.36 | +1.01 | 23 | 14 | 0 |
| L0H1 | −6.53 | +6.74 | +0.87 | 18 | 13 | 1 |
| L0H2 | −0.26 | +0.36 | +1.02 | 1 | 0 | 0 |
| L0H3 | −0.10 | +0.05 | +0.09 | 2 | 0 | 0 |

Each row uses the same 36 distinct prefixes, 12 each of lengths 10–12. None of the 108 strings appeared in the reconstructed training set. Sampling explicitly conditions on the model making errors. The paired mean difference for L0H0 against L0H2 is −11.38 logits with a descriptive standard error of 2.28. The grading tolerance is a teaching rule. Repeated attempts, case selection and possible dependence limit inferential claims.

The strongest account so far is that early selection and value routing produce symbol-sensitive writes at the last content site. Some of those writes can transfer the model's mistake or repair it. We still lack an account of the exact downstream paths, MLP transformations and complete palindrome computation. Test the same idea on inner mismatches and on left edits before widening the claim.

## Try the same idea one letter inward

The same ordering could hold on another site for a different reason. Before reading on, run `uv run python ../docs/research/transfer_lab.py` from the backend directory and design your own test. Decide in advance whether a large effect on correctly classified receivers would weaken your account.

I predicted a more negative repair-minus-control shift for L0H0 than L0H2 at the penultimate letter. I sampled 60 length-11 families with a single inner mismatch, excluding training and diagnostic strings. In 54 families there was a false positive and at least two rejected siblings. I used the first eligible examples in alphabetical order for each role. This selection rule can itself produce letter biases.

| Head | Mean repair Δ | Mean control Δ |
|---|---:|---:|
| L0H0 | −6.47 | +8.70 |
| L0H2 | −2.32 | +2.15 |

The paired contrast was −10.69 logits (descriptive SE 1.48). The ordering survived. But the control movement for L0H0 was even larger in magnitude than its repair movement. A strong relative contrast can reflect disruption of previously correct decisions. A convincing follow-up would balance donor symbols and compare correct receivers with similar starting margins. Run `uv run python ../docs/research/transfer_check.py` to reproduce the calculation.

## Reproduce

From the backend directory run the following. The first program enumerates short substitutions and three-letter interventions. The second regenerates the measurement JSON and attention figure in docs/research/generated. The worked submission is in docs/research/palindrome_solution.py.

```sh
uv run python ../docs/research/palindrome_audit.py
uv run python ../docs/research/palindrome_experiments.py
```

The diagnostic seed is 720. Prefix sampling uses seed 147 for public and development groups and 2901 for final transfer. Revisions advance through disjoint prefix groups. The original checkpoint, data and investigation are CircuitLab's. The [ARENA algorithmic problems](https://learn.arena.education/chapter1_transformer_interp/monthly_algorithmic/intro/) inspired the research format.
