"""Public lessons and runnable examples for the second half of Foundations."""

LATER = {
    "the-decoy": dict(
        description="Two heads in layer 0 pay exactly the same attention to each letter. Does removing either one change the prediction by the same amount?",
        purpose="An attention map tells you where a head looks. Removing its output tests how much the model uses it.",
        task_goal="Find the pair whose full attention matrices match on every string. For each head, zero its output at all positions in a separate run. Measure the drop in the correct letter’s final score on each string and average those drops. Return both (head, mean_drop) pairs.",
        parameters=[
            dict(name="model", type="HookedTransformer", description="Predicts the preceding letter at each position after the first."),
            dict(name="dataset", type="list[str]", description="A nonempty list of strings, each with 2–16 letters from A–P."),
        ],
        returns=[
            dict(name="pairs", type="list[tuple[int, float]]", description="Two pairs in either order. Each contains a layer 0 head index and its mean signed drop in logits."),
        ],
        constraints=[
            "Compare every attention entry with absolute tolerance 0.000001 and zero relative tolerance.",
            "Use the raw score (logit) for the second-to-last letter at the final position. Subtract the ablated score from the original. Keep negative differences.",
        ],
        practice_examples=[
            dict(
                code="""pairs = compare_twins(model, ["ABCDE"])
drops = [float(d) for h, d in pairs]
print(sorted(round(d, 3) for d in drops))""",
                output="[0.0, 3.723]",
                explanation="The target is D. One removal lowers its score from 16.910 to 13.187. D still wins. The preview shows only drops, but your return value must include the head indices.",
            ),
            dict(
                code="""texts = ["PONM", "CCDAAB"]
pairs = compare_twins(model, texts)
drops = [float(d) for h, d in pairs]
print(sorted(round(d, 3) for d in drops))""",
                output="[0.0, 1.049]",
                explanation="For the second drop, N loses 2.291 on PONM and A gains 0.193 on CCDAAB. Averaging 2.291 and −0.193 gives 1.049.",
            ),
        ],
        concepts=[
            dict(
                title="Choose the same score twice",
                body="On ABCDE, the model should predict D at E. A logit is a raw score before softmax. Hold the target letter fixed even if removing a head changes which letter wins.",
                code="""text = "ABCDE"
target = model.to_single_token(text[-2])
print("D before", float(model(text)[0, -1, target]))""",
            ),
            dict(
                title="Separate the observations from the test",
                body="First compare attention in unmodified runs. Then test each removal separately. The example below halves every head’s output to show where the hook runs. Adapt it to silence just one head at a time.",
                code="""from transformer_lens import utils

def halve_outputs(x, hook):
    return x * 0.5

_, cache = model.run_with_cache("ABCDE")
print(cache["pattern", 0].shape)
site = utils.get_act_name("result", 0)
after = model.run_with_hooks(
    "ABCDE", fwd_hooks=[(site, halve_outputs)]
)
print(after[0, -1].shape)""",
            ),
        ],
        hints=[
            "Check each pair of different heads in layer 0. A single matching row can be a coincidence.",
            "Use torch.allclose(a, b, atol=1e-6, rtol=0) on each string. Keep a pair only if every comparison passes.",
            "Use model.to_single_token(text[-2]) to choose the column. Run one string at a time, read logits[0, -1, target] from both runs and give every string equal weight.",
        ],
        approaches=[
            "Cache the attention matrices and use a result hook to test each match.",
            "Record patterns with hooks and reuse your zero_head function from Zero Ablation inside an intervention hook on each candidate separately.",
        ],
        probe="""for text in dataset:
    target = model.to_single_token(text[-2])
    score = model(text)[0, -1, target]
    print(text, "target", text[-2], "logit", round(float(score), 3))
""",
        preview='print("Head and mean drop", result)',
    ),
    "follow-the-value": dict(
        description="Rebuild what one attention head adds to each position. How much does that vector contribute directly to the score of each letter?",
        purpose="Two heads can look at the same letters and send different information forward. The values and output weights explain how.",
        task_goal="Use the four input tensors to compute each position’s weighted average of values. Project it into the model’s 40 numbers per position, then score those vectors against the 16 letter weights. Return (writes, contributions).",
        parameters=[
            dict(name="attention", type="Tensor [T, T]", description="Entry [i, j] is the weight position i gives to position j."),
            dict(name="values", type="Tensor [T, 8]", description="Eight numbers available to read at each source position."),
            dict(name="W_O", type="Tensor [8, 40]", description="Maps the head’s eight numbers into the model’s 40 dimensions."),
            dict(name="W_U", type="Tensor [40, 16]", description="The model’s unembedding matrix, with one column of classifier weights per letter in order from A to P."),
        ],
        returns=[
            dict(name="writes", type="Tensor [T, 40]", description="The vector this head adds at each position."),
            dict(name="contributions", type="Tensor [T, 16]", description="This head’s direct contribution to each letter’s logit at each position."),
        ],
        constraints=[
            "T is the number of letters, from 1 to 16. Keep all rows, including when T is 1.",
            "Only the four arguments are available during grading. Leave out the classifier bias and softmax.",
        ],
        practice_examples=[
            dict(
                code="""_, c = model.run_with_cache("ABCDE")
w, scores = value_path(
    c["pattern", 0][0, 0], c["v", 0][0, :, 0],
    model.W_O[0, 0], model.W_U
)
print(tuple(w.shape), tuple(scores.shape))
print(round(float(scores[-1, 3]), 3))""",
                output="(5, 40) (5, 16)\n2.014",
                explanation="Column 3 is D. At the last position this head directly adds 2.014 to D’s score. Later layers can still change that score.",
            ),
            dict(
                code="""_, c = model.run_with_cache("ABC")
w, scores = value_path(
    c["pattern", 1][0, 2], c["v", 1][0, :, 2],
    model.W_O[1, 2], model.W_U
)
print(tuple(w.shape), tuple(scores.shape))
print(round(float(scores[-1, 1]), 3))""",
                output="(3, 40) (3, 16)\n0.131",
                explanation="This head is in the last layer. Removing it lowers B’s final logit by 0.131, matching the direct contribution on this model.",
            ),
        ],
        concepts=[
            dict(
                title="One row is one weighted average",
                body="If a head gives A 75% of its attention and B 25%, its eight numbers are 0.75 times A’s values plus 0.25 times B’s. Matrix multiplication repeats this operation for every row.",
                code="""weights = torch.tensor([0.75, 0.25])
v = torch.tensor([[4., 0.], [0., 8.]])
print(weights @ v)  # tensor([3., 2.])""",
            ),
            dict(
                title="Reading a single head’s contribution",
                body="The residual stream is the running vector at each position. The model adds the head’s write to it. The classifier scores a letter by taking a dot product with its column of weights. Applying this to the write alone measures one direct contribution. Removing a head can also change later computations.",
            ),
        ],
        hints=[
            "Start with one row of attention. Combine the rows of values using those weights. How many numbers do you get?",
            "After applying W_O, each position has 40 numbers. Each column of W_U has 40 numbers too. Which dimensions meet in the matrix product?",
            "For a public check, compare writes to the same head in cache['result', layer][0, :, head]. Keep that check outside your function.",
        ],
        approaches=[
            "Use PyTorch matrix multiplication and check the shape after each step.",
            "Use torch.einsum to label the source position, destination position and feature axes.",
        ],
        probe="""_, cache = model.run_with_cache("ABCDE")
attention = cache["pattern", 0][0, 0]
values = cache["v", 0][0, :, 0]
W_O = model.W_O[0, 0]
W_U = model.W_U
print("Attention and values", attention.shape, values.shape)
print("Output and classifier", W_O.shape, W_U.shape)
""",
        preview="""if (isinstance(result, (tuple, list)) and len(result) == 2
        and all(torch.is_tensor(x) for x in result)):
    writes, scores = result
    print("Writes and contributions", writes.shape, scores.shape)
    if scores.shape == (5, 16):
        print("Final D contribution", float(scores[-1, 3]))
else:
    print("Expected two tensors, writes and contributions")""",
    ),
    "repair-prediction": dict(
        description="Changing ABCDE to ABCPE makes the model predict P instead of D. Can copying one head’s output from the original run bring D’s score back up?",
        purpose="A patch tests what happens when you transfer one piece of information between runs. Even a partial recovery can tell you something.",
        task_goal="Run the clean text and save the requested head’s vector at the requested position. While running the corrupted text, replace just that vector with the saved one. Let the model finish and return its full table of logits.",
        parameters=[
            dict(name="model", type="HookedTransformer", description="The model that predicts the previous letter."),
            dict(name="clean", type="str", description="Original text supplying the vector."),
            dict(name="corrupted", type="str", description="Text that receives the vector."),
            dict(name="layer", type="int", description="Which layer to edit, 0 or 1."),
            dict(name="head", type="int", description="Which head to edit, 0–9."),
            dict(name="position", type="int", description="Which row to replace in that head, 0 through T−1."),
        ],
        returns=[
            dict(name="logits", type="Tensor [T, 16]", description="Patched raw scores for every position and every letter from A to P."),
        ],
        constraints=[
            "Both strings have the same length T, from 1 to 16. They can be identical.",
            "Replace exactly one 40-number head output. The model may change later positions on its own. Full recovery is optional.",
        ],
        practice_examples=[
            dict(
                code="""y = patch_logits(
    model, "ABCDE", "ABCPE", 0, 0, 4
)
print(tuple(y.shape))
print(round(float(y[4, 3]), 3))""",
                output="(5, 16)\n-6.215",
                explanation="At E, D’s logit rises from −8.030 to −6.215. The original clean score was 16.910. A correct patch can leave most of the gap in place.",
            ),
            dict(
                code="""y = patch_logits(
    model, "ABCDE", "APCDE", 0, 0, 2
)
print(round(float(y[2, 1]), 3))
print(round(float(y[4, 1]), 3))""",
                output="-12.197\n-1.688",
                explanation="You edit only the head output at C. B’s score also shifts at E, from −2.358 to −1.688, because the next layer can read earlier positions.",
            ),
        ],
        concepts=[
            dict(
                title="Patch a vector while the model is running",
                body="The hook sees all ten heads in the layer. Each head contains one 40-number vector per position. Changing a saved tensor after the run finishes cannot change logits the model already computed.",
                code="""from transformer_lens import utils

def inspect(x, hook):
    print(hook.name, x.shape)
    print("One vector", x[0, 4, 0].shape)

site = utils.get_act_name("result", 0)
_ = model.run_with_hooks("ABCPE", fwd_hooks=[(site, inspect)])""",
            ),
            dict(
                title="Test the patch with a control",
                body="Use identical strings for both runs. Replacing a vector with itself should leave every score unchanged. On different strings, compare the clean, corrupted and patched scores for the same letter.",
            ),
        ],
        hints=[
            "Keep the clean vector available to the function you register as a hook on the corrupted run.",
            "At the result hook, the tensor is [batch, position, head, 40]. Select the first batch item and the requested position and head. Leave the rest untouched.",
            "Return logits[0] from the patched run to drop the batch axis. On a pair of identical strings, compare the whole table against model(clean)[0] with torch.allclose.",
        ],
        approaches=[
            "Read the clean vector from run_with_cache and use a forward hook on the corrupted text.",
            "Use run_with_hooks on both strings, first to record the vector and then to insert it.",
        ],
        probe="""for text in ["ABCDE", "ABCPE"]:
    print(text, "final D logit", float(model(text)[0, -1, 3]))
""",
        preview="""if torch.is_tensor(result) and result.shape == (5, 16):
    print("Patched D logit", float(result[-1, 3]))
else:
    print("Expected all logits, shape (5, 16) for ABCPE")""",
    ),
    "induction": dict(
        description="On ABCDEA, the model predicts B, the letter that followed the first A. Does one head help another find that earlier B?",
        purpose="Connect an attention pattern to a prediction. Test whether removing an early head changes a later head’s attention, then test the later head’s effect on the answer.",
        task_goal="Pick the strongest previous-letter head in layer 0 and the head in layer 1 that pays most attention to the continuation at the final position. Run two separate ablations. Return (early, late, before, after, drop) in that order.",
        parameters=[
            dict(name="model", type="HookedTransformer", description="A different checkpoint trained to continue repeated patterns."),
            dict(name="text", type="str", description="A string of 5–16 letters. Only its last letter appears twice. The continuation is the letter just after its first occurrence."),
        ],
        returns=[
            dict(name="early", type="int", description="Layer 0 head with the highest mean attention from position i to i−1 over all i greater than 0."),
            dict(name="late", type="int", description="Layer 1 head giving the most attention from the final position to the continuation’s position."),
            dict(name="before", type="float", description="That late head’s attention weight on the continuation in the original run."),
            dict(name="after", type="float", description="The same weight after zeroing only the early head’s output."),
            dict(name="drop", type="float", description="Final logit for the continuation letter in the original run minus that logit after zeroing only the late head."),
        ],
        constraints=[
            "Choose both heads on the original run. Break ties by the lowest head index and keep both indices fixed.",
            "Zero one head at every position per ablation. Start each ablation from the unmodified model.",
        ],
        practice_examples=[
            dict(
                code="""result = trace_induction(model, "ABCDEA")
early, late, a, b, drop = result
print(f"{a:.3f} {b:.3f} {drop:.3f}")""",
                output="0.998 0.041 6.499",
                explanation="The continuation is B at position 1. Removing the early head cuts attention to B from 99.8% to 4.1%. Separately, removing the late head lowers B’s logit by 6.499. The preview omits the two head indices.",
            ),
            dict(
                code="""result = trace_induction(model, "CHMFGJDH")
early, late, a, b, drop = result
print(f"{a:.3f} {b:.3f} {drop:.3f}")""",
                output="1.000 0.931 10.037",
                explanation="The first H is at position 1, so the target is M at position 2. Here attention stays high after the early ablation. A dependency that looks strong on one string can be weak on another.",
            ),
        ],
        concepts=[
            dict(
                title="Position and letter are different indices",
                body="In CHMFGJDH the last H repeats an earlier H. The attention column for M is its position 2. The logit column for M is its alphabet index 12. They answer different questions.",
                code="""text = "CHMFGJDH"
print(text[2])  # M
print(model.to_single_token(text[2]))  # 12""",
            ),
            dict(
                title="Test two links separately",
                body="First ask whether the early head helps the late head find a position. Then ask whether the late head helps predict the letter there. Two large effects would support a connection, but other computations could still mediate it.",
            ),
        ],
        hints=[
            "Find the first occurrence of the final letter. Move one position right to get the continuation.",
            "For layer 0, average the diagonal just below the main diagonal separately for each head. For layer 1, compare one attention entry across heads.",
            "Keep the original late head fixed when reading the attention after early ablation. Use a separate run for the late ablation and read the original target letter’s logit.",
        ],
        approaches=[
            "Use run_with_cache for the baseline. Run it again inside with model.hooks(fwd_hooks=...) to record attention after one ablation.",
            "Use hooks to zero one head output and inspect the resulting attention or logits.",
        ],
        probe="""for text in dataset:
    guess = int(model(text)[0, -1].argmax())
    print(text, "prediction", model.to_single_str_token(guess))
""",
        preview='print("Early, late, before, after, drop", result)',
    ),
}
