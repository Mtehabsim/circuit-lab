"""Learner-facing problems for measuring attention and making a first intervention."""

MIDDLE = {
    "previous-token": dict(
        description="Find every head that consistently looks one letter back. In ABC, check whether B looks at A and C looks at B.",
        purpose="A head can look convincing on one short string and break the pattern on the next. Write a detector you can reuse on any set of strings.",
        task_goal="Check every head in both layers. Return a head only if its attention to the previous letter reaches the threshold at every position after the first in every string.",
        parameters=[
            dict(name="model", type="HookedTransformer", description="The supplied TransformerLens model with 2 layers and 10 heads per layer. Use model.cfg to read both counts."),
            dict(name="dataset", type="list[str]", description="Strings to check. Each letter is one token."),
            dict(name="threshold", type="float", description="Minimum attention required at each position. The default 0.9 means 90%."),
        ],
        returns=[
            dict(name="matches", type="list[tuple[int, int]]", description="One (layer, head) pair per qualifying head, in any order. Return [] if none qualify or there are no positions to test."),
        ],
        constraints=[
            "Skip the first letter of each string. Ignore strings shorter than two letters.",
            "If you batch strings of different lengths, skip the padding on the right. Check only positions i < len(text).",
            "Use the supplied threshold from 0 to 1, inclusive. A score equal to the threshold passes.",
            "Layer and head indices start at 0. The grader changes the order of the heads.",
        ],
        practice_examples=[
            dict(
                code='texts = ["ABCDE", "PONM"]\nprint(detect_previous_token_heads(\n    model, texts, 0.9\n))',
                output="[(0, 2), (0, 4), (0, 7)]",
                explanation="These three heads clear 90% on all seven comparisons. ABCDE contributes four and PONM contributes three.",
            ),
            dict(
                code='texts = ["ABCDE", "PONM", "JMKACEB"]\nprint(detect_previous_token_heads(\n    model, texts, 0.9\n))',
                output="[(0, 4), (0, 7)]",
                explanation="On JMKACEB, layer 0 head 2 gives K only 80.4% of the attention from A. One miss disqualifies it.",
            ),
        ],
        concepts=[
            dict(
                title="Read the plot one row at a time",
                body="Each row is the letter being processed. Each column shows how much attention a letter receives. Future letters get zero. On ABC, entry [2, 1] is the fraction of C’s attention that goes to B.",
                code='''_, cache = model.run_with_cache("ABC")
a = cache["pattern", 0][0, 0]
print("C to B", float(a[2, 1]))''',
            ),
            dict(
                title="Watch every layer with one callback",
                body="A TransformerLens pattern hook receives [batch, head, row, column] and a HookPoint. Ask hook.layer() which layer called you. The first index picks the string, the second picks the head. A colon keeps all the heads.",
                code='''from transformer_lens import utils

def see_pattern(patterns, hook):
    print("Layer", hook.layer(), patterns.shape)
    print("C to B for all heads", patterns[0, :, 2, 1])

hooks = [
    (utils.get_act_name("pattern", layer), see_pattern)
    for layer in range(model.cfg.n_layers)
]
model.run_with_hooks(["ABC", "DEF"], fwd_hooks=hooks)''',
            ),
            dict(
                title="Which rows are real?",
                body="With a list of strings, every matrix has the size of the longest string. The second string here has only two letters. Its last real row is 1. Compare the cropped matrix with a separate run on AB.",
                code='''texts = ["ABCDE", "AB"]
_, cache = model.run_with_cache(texts)
for b, text in enumerate(texts):
    n = len(text)
    weights = cache["pattern", 0][b, :, :n, :n]
    print(text, weights.shape)''',
            ),
            dict(
                title="What counts as consistent?",
                body="If three scores are 0.99, 0.99 and 0.80, their mean exceeds 0.90. The third score still fails the test. Even a perfect result on this dataset says nothing yet about whether the model needs the head.",
            ),
        ],
        hints=[
            "Write down the row and column for B looking at A, then C looking at B. How do the two indices differ?",
            "For row i, inspect column i − 1. These entries form the diagonal just below the main one.",
            "Track the smallest score for each head across all eligible positions. Handle the case where you never see a position.",
        ],
        approaches=[
            "Use run_with_cache on each string separately and check the attention matrices head by head.",
            "Register a pattern hook for each layer and check batches of strings, keeping track of each string’s length.",
        ],
        probe='''text = dataset[0]
_, cache = model.run_with_cache(text)
a = cache["pattern", 0][0, 0]
print("Test strings", dataset)
print("B to A in ABCDE", float(a[1, 0]))
plt.imshow(a.cpu().numpy(), vmin=0, vmax=1)
plt.xticks(range(len(text)), list(text))
plt.yticks(range(len(text)), list(text))
plt.xlabel("Letter attended to")
plt.ylabel("Letter being processed")
plt.title("Layer 0, head 0")
plt.colorbar()
plt.show()
''',
        preview='print("Matching (layer, head) pairs", result)',
    ),
    "attention-detective": dict(
        description="Does a head tend to look at the current letter, the previous letter or the first letter? Give each pattern a score.",
        purpose="Skip row 0 for all three scores. The first letter can only look at itself, so its 100% attention tells you nothing about the head’s preference. Keep column 0 to measure how much later letters look at the first letter.",
        task_goal="For each row i starting at 1, read columns i (current), i − 1 (previous) and 0 (first). In row 1, the previous and first letters are the same. Count that weight in both scores. Average each score over the same T − 1 rows.",
        parameters=[
            dict(name="attention", type="Tensor [T, T]", description="One head’s attention weights for T letters. Entry [i, j] tells you how much letter i attends to letter j."),
        ],
        returns=[
            dict(name="(current, previous, first)", type="tuple[float, float, float]", description="Three numbers between 0 and 1. Return (0.0, 0.0, 0.0) when T is 1."),
        ],
        constraints=[
            "If there’s only one letter, there are no rows to score. Return (0.0, 0.0, 0.0).",
            "Use the input matrix directly. The grader calls your function without a model.",
            "Return full precision. The examples round only for display.",
        ],
        practice_examples=[
            dict(
                code='''# Columns are A, B
a = torch.tensor([
    [1.0, 0.0],  # From A (skip)
    [0.8, 0.2],  # From B
])
scores = pattern_scores(a)
print(tuple(round(float(x), 2) for x in scores))''',
                output="(0.2, 0.8, 0.8)",
                explanation="Only B’s row counts. B gives 0.2 to itself and 0.8 to A. Since A is both previous and first, use the full 0.8 twice. The three scores can add up to more than 1.",
            ),
            dict(
                code='a = torch.tensor([\n    [1.0, 0.0, 0.0],\n    [0.8, 0.2, 0.0],\n    [0.1, 0.6, 0.3],\n])\nscores = pattern_scores(a)\nprint(tuple(round(float(x), 2) for x in scores))',
                output="(0.25, 0.7, 0.45)",
                explanation="The current letters receive 0.2 and 0.3. The previous letters receive 0.8 and 0.6. The first letter receives 0.8 and 0.1. Average each pair separately.",
            ),
            dict(
                code='''_, cache = model.run_with_cache("ABCDE")
a = cache["pattern", 0][0, 0]
scores = pattern_scores(a)
print(tuple(round(float(x), 4) for x in scores))''',
                output="(0.1127, 0.7912, 0.2387)",
                explanation="On this input, the head gives the previous letter about 79% of its attention on average. That average allows individual rows to fall below 79%.",
            ),
        ],
        concepts=[
            dict(
                title="Compare the same rows",
                body="The first letter can only look at itself. Including it would give the current and first scores an automatic 1 while the previous score gets no observation. Skip row 0 everywhere.",
                code='''_, cache = model.run_with_cache("ABC")
a = cache["pattern", 0][0, 0]
print("From B", a[1])
print("From C", a[2])''',
            ),
            dict(
                title="Why the scores can add up to more than one",
                body="From B in ABC, the first letter and the previous letter are both A. Count B’s attention to A in both scores. Each score answers a separate question.",
            ),
            dict(
                title="Changing the question changes the statistic",
                body="In Previous Token, one low score ruled a head out. Here one low score just lowers the average. Try comparing two heads with similar averages and different minimum scores.",
            ),
        ],
        hints=[
            "Work through the three-letter example by hand. Which two cells contribute to each score?",
            "Start at row 1. The current and previous entries move right on each new row, while the first stays in column 0.",
            "For a tensor solution, compare diagonal() with diagonal(-1). Check the length of each slice and handle T = 1 before taking means.",
        ],
        approaches=[
            "Accumulate three totals in a loop over rows, then divide each by the number of rows used.",
            "Select each group with PyTorch diagonals or slices and take its mean.",
        ],
        probe='''_, cache = model.run_with_cache("ABCDE")
matrix = cache["pattern", 0][0, 0]
print("Rows and columns follow A B C D E")
print(matrix)
print("Attention from C to B", float(matrix[2, 1]))
''',
        preview='print("Current, previous, first", result)',
    ),
    "zero-ablation": dict(
        description="Silence one attention head for every letter. Keep the other nine heads’ outputs exactly as they were at this layer.",
        purpose="You have seen where heads look. To test whether a head affects a prediction, remove its contribution during a run and compare the model’s scores.",
        task_goal="Write a function that returns a new tensor with every number belonging to the selected head set to zero. Leave the input unchanged. The grader plugs your function into a running model.",
        parameters=[
            dict(name="outputs", type="Tensor [B, T, 10, 40]", description="TransformerLens result tensor. The axes are batch, position, head and feature. Each head contributes 40 numbers per letter."),
            dict(name="head", type="int", description="Index of the head to silence, from 0 through 9."),
        ],
        returns=[
            dict(name="edited", type="Tensor [B, T, 10, 40]", description="The full set of outputs, including the silenced head. Keep the same shape and data type."),
        ],
        constraints=[
            "Zero all T positions for exactly one head in every batch item. All other entries must match the original.",
            "The grader checks for input mutation and compares the model’s final scores after your edit in either layer.",
        ],
        practice_examples=[
            dict(
                code='''_, cache = model.run_with_cache(["ABCDE", "PONML"])
x = cache["result", 0]
y = zero_head(x, 2)
print(tuple(y.shape))
print(y[:, :, 2].abs().sum().item())
print(torch.equal(y[:, :, 3], x[:, :, 3]))''',
                output="(2, 5, 10, 40)\n0.0\nTrue",
                explanation="Head 2 has five vectors of zeros for each string. Head 3 is unchanged. Check the other heads too before submitting.",
            ),
            dict(
                code='''from transformer_lens import utils

def silence(x, hook):
    return zero_head(x, 0)

site = utils.get_act_name("result", 1)
before = model("ABC")
after = model.run_with_hooks("ABC", fwd_hooks=[(site, silence)])
b = model.to_single_token("B")
for scores in (before, after):
    print(round(float(scores[0, -1, b]), 3))''',
                output="19.962\n17.798",
                explanation="The hook uses your returned tensor in layer 1. When you silence head 0, the final score for B drops on ABC. A lower score can still be enough for B to win.",
            ),
        ],
        concepts=[
            dict(
                title="What zero ablation removes",
                body="The model adds ten heads’ outputs to its running representation of each letter. Replacing one head’s output with zeros removes that term from the sum. The model can still use the other nine.",
                code='''_, cache = model.run_with_cache("ABC")
x = cache["result", 0]
print("All heads", x.shape)
print("Head 2", x[0, :, 2].shape)
print("Head 2 at C", x[0, 2, 2].shape)''',
            ),
            dict(
                title="A cache records. A hook can intervene.",
                body="Editing saved numbers after a run cannot change a prediction already made. A hook runs while the model is computing. It receives all ten heads and can return a replacement before the model adds them together.",
                code='''from transformer_lens import utils

def inspect(outputs, hook):
    print(hook.name, outputs.shape)

site = utils.get_act_name("result", 0)
_ = model.run_with_hooks("ABC", fwd_hooks=[(site, inspect)])''',
            ),
            dict(
                title="Keep the comparison fair",
                body="Use the same text for the original and edited runs. Check that only the selected head changed at the hook. A later layer can respond to the intervention, and that response is part of the effect.",
            ),
        ],
        hints=[
            "Which axis has size 10? What shape do you get after selecting just that axis?",
            "Assigning a tensor to a new name still shares the same data. Use clone() to make an independent copy.",
            "Test the selected slice for zeros and compare the other slices to the original. Return the entire edited tensor.",
        ],
        approaches=[
            "Clone the input and edit a single slice of the copy.",
            "Multiply by a mask of shape [1, 1, 10, 1] that keeps all heads except the selected one.",
        ],
        probe='''_, cache = model.run_with_cache("ABCDE")
writes = cache["result", 0]
print("Batch, letters, heads, features", tuple(writes.shape))
print("Head 2 before", writes[0, -1, 2, :3])
''',
        preview='''if isinstance(result, torch.Tensor) and result.shape == writes.shape:
    print("Head 2 after", result[0, -1, 2, :3])
    print("Head 3 unchanged", torch.equal(result[:, :, 3], writes[:, :, 3]))
else:
    print("Expected a tensor of shape", tuple(writes.shape))''',
    ),
}
