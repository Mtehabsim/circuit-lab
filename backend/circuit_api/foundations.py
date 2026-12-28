"""Public Python exercises. Only the gated editorial contains reference implementations."""
from textwrap import indent

from .challenge_store import ChallengeDefinition
from .foundation_middle import MIDDLE
from .foundation_later import LATER


INSPECT = dict(
    description="Run the model on a string and return two tables from one attention head.",
    purpose="One table shows where the head looks. The other shows what it adds. Two heads can look at the same letters and still add different information.",
    task_goal="Return (attention, output) for the given layer and head. Use a cache or hooks. Printing is optional.",
    parameters=[
        dict(name="model", type="HookedTransformer", description="The trained TransformerLens model in the editor. It has 2 layers with 10 heads each."),
        dict(name="text", type="str", description="The input string. Each letter is one token. T is the number of letters."),
        dict(name="layer", type="int", description="Which layer to inspect, 0 or 1."),
        dict(name="head", type="int", description="Which head to inspect within that layer, 0 through 9."),
    ],
    returns=[
        dict(name="attention", type="Tensor [T, T]", description="T is the number of letters. Entry [i, j] is the fraction of attention letter i gives letter j."),
        dict(name="output", type="Tensor [T, 40]", description="Row i contains the 40 numbers this head adds to the model’s representation of letter i."),
    ],
    constraints=[
        "Use 1–16 letters from A through P. T = len(text). Indices start at 0.",
        "Return both full tensors in order, at their original precision. The examples print a small part so you can check your work.",
        "Use the model, text, layer and head passed to the function. Try to collect both tensors in one run.",
    ],
    practice_examples=[
        dict(code='''a, out = read_head(model, "ABC", 0, 0)
print(tuple(a.shape), tuple(out.shape))
print(round(a[2, 1].item(), 4))
print(out[2, :4])''',
             output='''(3, 3) (3, 40)
0.9034
tensor([-0.0078, -0.3650, -0.2445,  0.1323])''',
             attention_labels=list("ABC"),
             attention_weights=[[1.0, 0.0, 0.0], [0.8148, 0.1852, 0.0], [0.0003, 0.9034, 0.0963]],
             explanation="Indices start at 0. Row 2 is C and column 1 is B. C gives B 90.34% of its attention. The last printed line shows 4 of the 40 numbers the head adds at C. Return both full tables."),
        dict(code='''a, out = read_head(model, "ABCDE", 1, 4)
print(tuple(a.shape), tuple(out.shape))
print(round(a[4, 3].item(), 3))''',
             output="(5, 5) (5, 40)\n0.902",
             explanation="This time the input has five letters and we inspect a different head. E gives D about 90% of its attention. The output still has 40 numbers per letter."),
    ],
    concepts=[
        dict(title="Two tables, one head",
             body="A Transformer keeps a list of numbers for each token. Here a token is one letter and its list has 40 numbers. Each layer has ten attention heads. A head mixes information from the letters it attends to and adds its own 40 numbers at each position. The running list is called the residual stream."),
        dict(title="Read a row from left to right",
             body="In ABC, row 2 is C. The columns are A, B and C. Each row sums to one because the head divides its attention between the letters it can see. This model cannot look ahead, so future letters get zero.",
             code='''_, cache = model.run_with_cache("ABC")
a = cache["pattern", 0][0, 0]  # first string, first head
print("From C to A, B, C", a[2])
print("From C to B", a[2, 1].item())'''),
        dict(title="Why collect the output too?",
             body="Try A and B separately. With one letter, the only possible attention weight is 1. The head still adds different numbers for A and B. Attention tells you the weights. The content also depends on what the head reads and how it transforms it.",
             code='''for text in ["A", "B"]:
    _, c = model.run_with_cache(text)
    print(text, c["pattern", 0][0, 0])
    print(c["result", 0][0, 0, 0, :3])'''),
        dict(title="Option 1 · Read a cache",
             body="TransformerLens saves tensors in an ActivationCache. The first axis picks the string, so use 0 for a single input. The ten heads come next in pattern. In result, the letter position comes before the head. Try changing layer to 1.",
             code='''layer = 0
_, cache = model.run_with_cache("ABC")
print("pattern", cache["pattern", layer].shape)
print("result", cache["result", layer].shape)'''),
        dict(title="Option 2 · Watch a hook",
             body="A hook is a function the model calls when a tensor is ready. It receives the tensor and a HookPoint describing where it came from. Store a copy and return nothing to observe without changing the run. Add a second hook at result to collect the outputs.",
             code='''from transformer_lens import utils

seen = {}
def observe(x, hook):
    seen[hook.name] = x.clone()

site = utils.get_act_name("pattern", 0)
logits = model.run_with_hooks(
    "ABC", fwd_hooks=[(site, observe)]
)
print(site, seen[site].shape)'''),
    ],
    approaches=[
        "Cache both tensors and select the requested head after the run.",
        "Attach two hooks and store what they receive during the run.",
    ],
    hints=[
        "For ABC, each head has a 3 × 3 attention table and a 3 × 40 output table. Check the shapes before choosing a head.",
        "Check where the size 10 appears. The pattern axes are [batch, head, row, column]. The result axes are [batch, position, head, feature].",
        "Select batch item 0 and the requested head in both tensors. Keep the position axis even for a single letter. Return the two tables from read_head.",
    ],
    probe='''# Run this example before and after editing read_head.
_, cache = model.run_with_cache("ABC")
print("Layers and heads", model.cfg.n_layers, model.cfg.n_heads)
print("Attention weights", cache["pattern", 0].shape)
print("Head outputs", cache["result", 0].shape)
print("Expected shapes", (3, 3), (3, 40))''',
    preview='''if isinstance(result, (tuple, list)) and len(result) == 2:
    attention, output = result
    print("Your shapes", attention.shape, output.shape)
    if output.shape == (3, 40):
        print("Output at C (first 4)", output[2, :4])
else:
    print("Return both tables together as a tuple.")''',
)

# These examples inspect complete layers. Learners still select and return the
# requested head in their function. Both APIs access the same trained model.
API = [
    dict(name="model.cfg", type="HookedTransformerConfig",
         description="The supplied model is a TransformerLens HookedTransformer. Read its dimensions from the configuration. Layers and heads start at 0.",
         example='''print(model.cfg.n_layers, model.cfg.n_heads)
print(model.cfg.d_model, model.cfg.d_head)
print(model.cfg.use_attn_result)'''),
    dict(name="dataset and model.to_tokens(text)", type="list[str] and Tensor [B, T]",
         description="B counts strings in a batch. T is the longest string length. Each letter A–P is one token. There is no start token. Shorter strings get padding on the right. Use len(text) to skip padded rows or run one string at a time. The padding ID 16 is only used for input.",
         example='''print(dataset)
print(tokenizer.encode("ABC"))
print(model.to_tokens("ABC"))
print(model.to_tokens(["ABC", "DE"]).shape)
print(model.to_single_token("D"))'''),
    dict(name="model(text)", type="logits [B, T, 16]",
         description="For each letter position, the model gives one raw score per possible next letter. Even one string keeps a batch axis of size 1.",
         example='''logits = model("ABCDE")
print(logits.shape)
d = model.to_single_token("D")
print("Final score for D", logits[0, -1, d])'''),
    dict(name="model.run_with_cache(text)", type="logits, ActivationCache",
         description="Save intermediate tensors during a run. The pattern axes are [batch, head, destination, source]. Result contains each head’s output after projection, with axes [batch, position, head, feature].",
         example='''logits, cache = model.run_with_cache("ABC")
print(cache["pattern", 0].shape)  # [1,10,3,3]
print(cache["result", 0].shape)   # [1,3,10,40]
print(list(cache.keys()))'''),
    dict(name="model.run_with_hooks(text, fwd_hooks=...)", type="logits [B, T, 16]",
         description="Register (site, function) pairs for one run. The callback receives the activation and a HookPoint named hook. Save what you need in the callback. Return nothing to observe, or return a tensor of the same shape to intervene.",
         example='''from transformer_lens import utils

def watch(pattern, hook):
    print(hook.layer(), hook.name, pattern.shape)

hooks = [
    (utils.get_act_name("pattern", layer), watch)
    for layer in range(model.cfg.n_layers)
]
logits = model.run_with_hooks(dataset, fwd_hooks=hooks)'''),
    dict(name="utils.get_act_name(site, layer)", type="str",
         description="Build a full hook name for a site. The cache accepts both full names and (site, layer) keys. q, k and v have shape [B,T,10,8]. attn_scores and pattern are [B,10,T,T] before and after softmax. resid_pre and resid_post are [B,T,40].",
         example='''from transformer_lens import utils

name = utils.get_act_name("pattern", 0)
print(name)  # blocks.0.attn.hook_pattern
_, cache = model.run_with_cache("ABC")
print(torch.equal(cache[name], cache["pattern", 0]))'''),
    dict(name="Plot an attention pattern", type="Tensor [T, T]",
         description="Select one string and one head. Row i shows how letter i distributes its attention across source letters.",
         example='''_, cache = model.run_with_cache("ABC")
a = cache["pattern", 0][0, 0]
plt.imshow(a.cpu().numpy(), vmin=0, vmax=1)
plt.colorbar()
plt.show()'''),
    dict(name="model.W_Q, W_K, W_V, W_O, W_U", type="projection matrices",
         description="Q, K and V use [layer, head, 40, 8]. W_O uses [layer, head, 8, 40]. W_U has one column per output letter.",
         example='''print(model.W_V[0, 0].shape)
print(model.W_O[0, 0].shape)
print(model.W_U.shape)  # [40,16]'''),
    dict(name="model.hooks(fwd_hooks=...)", type="context manager",
         description="Combine an intervention with a cache to check its downstream effect. Hooks in this block are removed on exit. This example halves every head’s output in layer 0.",
         example='''from transformer_lens import utils

def scale(outputs, hook):
    return outputs * 0.5

site = utils.get_act_name("result", 0)
with model.hooks(fwd_hooks=[(site, scale)]):
    logits, cache = model.run_with_cache("ABC")
print(cache["resid_post", 0].shape)'''),
]

EXERCISES = {}


def exercise(slug, title, difficulty, topic, signature, call, content, *, induction=False):
    samples = ["ABCDEA", "CHMFGJDH", "PDFKLMND", "AECDA"] if induction else [
        "ABCDE", "PONM", "FBAFH", "JMKACEB", "GBCAPLMO", "CCDAAB"]
    name = "foundation-induction" if induction else "foundation-copy"
    fn = signature.split("(")[0]
    lesson = content.copy()
    description, task, hints = (lesson.pop(k) for k in ("description", "task_goal", "hints"))
    probe, preview = lesson.pop("probe").rstrip(), lesson.pop("preview")
    names = ", ".join(r["name"] for r in lesson["returns"])
    starter = (f"# {title}\nimport torch\n\n"
               f"def {signature}:\n    # Return {names}\n    pass\n\n"
               f"# %% Public experiment\n{probe}\nresult = {fn}({call})\n"
               "if result is None:\n    print('Replace pass with your code and return the result.')\n"
               f"else:\n{indent(preview, '    ')}\n")
    first = lesson["practice_examples"][0]
    EXERCISES[slug] = dict(
        schema_version=1, id=slug, order=len(EXERCISES)+1, title=title, difficulty=difficulty,
        category="Foundations", model=dict(name=name, layers=2, heads=10, d_model=40),
        description=description, behavior=(
            "The last letter repeats an earlier one. The model predicts the letter that followed its first occurrence. ABCDEA → B."
            if induction else "At each position after the first, the model predicts the preceding letter. On ABCDE the final prediction is D."),
        task_goal=task, metric=topic, example_note=first["code"]+"\n"+first["output"],
        examples=[], learning_objectives=[lesson["purpose"]], lesson=lesson,
        tools=["torch", "model", "tokenizer", "dataset", "plt"], hints=hints, starter_code=starter,
        submission_schema={"function": fn, "signature": signature}, grading_contract=[],
        public_dataset=[list(x) for x in samples], hidden_dataset=[], explanation={}, tool_reference=API)


exercise("inside-transformer", "Inspect an Attention Head", "Easy", "Caches and hooks",
         "read_head(model, text, layer, head)", 'model, "ABC", 0, 0', INSPECT)
exercise("previous-token", "Previous Token", "Easy", "Attention patterns",
         "detect_previous_token_heads(model, dataset, threshold=0.9)", "model, dataset, 0.9", MIDDLE["previous-token"])
exercise("attention-detective", "Attention Detective", "Easy", "Pattern scoring",
         "pattern_scores(attention)", "matrix", MIDDLE["attention-detective"])
exercise("zero-ablation", "Zero Ablation", "Medium", "Forward hooks",
         "zero_head(outputs, head)", "writes, 2", MIDDLE["zero-ablation"])
exercise("the-decoy", "The Decoy", "Medium", "Causal controls",
         "compare_twins(model, dataset)", "model, dataset", LATER["the-decoy"])
exercise("follow-the-value", "Follow the Value", "Medium", "OV circuits",
         "value_path(attention, values, W_O, W_U)", "attention, values, W_O, W_U", LATER["follow-the-value"])
exercise("repair-prediction", "Repair the Prediction", "Hard", "Activation patching",
         "patch_logits(model, clean, corrupted, layer, head, position)", 'model, "ABCDE", "ABCPE", 0, 0, 4',
         LATER["repair-prediction"])
exercise("induction", "Induction Circuit", "Hard", "Circuit discovery",
         "trace_induction(model, text)", 'model, "ABCDEA"', LATER["induction"], induction=True)


def definitions():
    return [ChallengeDefinition.model_validate(spec).model_dump(mode="json") for spec in EXERCISES.values()]
