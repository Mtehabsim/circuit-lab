# One complete investigation of machine-a. Contains spoilers.
# Edit EXPERIMENT and the sites to reproduce each step. Other machines use other heads.
EXPERIMENT = 1
ROUTE = (0, 1)      # strongest early head at EOS for outer mismatches
OTHER = (0, 3)      # strongest early head at EOS for center mismatches
CONTROL = (2, 3)    # a head with little effect
SITE = "EOS"        # or "letter", to patch at the changed letter


def verdict_margin(model, text):
    logits, _ = model.run_with_hooks(text)
    return float(logits[-1, 1] - logits[-1, 0])


def twins(model, rng, n, offset, bad, good):
    """Two strings that differ in one letter. The first fools the machine, the second does not."""
    half = [rng.choice("ABCDEFGH") for _ in range((n + 1) // 2)]
    text = half + half[:n // 2][::-1]
    i = n - 1 - offset
    if text[i] in (bad, good):
        return None
    a, b = ["".join(text[:i] + [x] + text[i + 1:]) for x in (bad, good)]
    if verdict_margin(model, a) > 0 > verdict_margin(model, b):
        return a, b, i


def copy_head(model, pair, head):
    text, donor, i = pair
    layer, h = head
    position = len(text) + 1 if SITE == "EOS" else i + 1
    _, cache = model.run_with_hooks(donor)

    def edit(output):
        output[h, position] = cache["head_out", layer][h, position]
    return {"text": text, "donor": donor, "hooks": {("head_out", layer): edit}}


def trial(model, rng):
    n = rng.choice((10, 11, 12))
    bad = rng.choice("BCDEFGH")
    center = twins(model, rng, n, n // 2 - 1, bad, "A")
    if center is None:
        return None
    if EXPERIMENT == 1:      # Same edit, letters, length and starting verdict. Only location differs.
        for _ in range(60):
            outer = twins(model, rng, n, 0, bad, "A")
            if outer:
                return copy_head(model, outer, ROUTE), copy_head(model, center, ROUTE)
        return None
    if EXPERIMENT == 4:      # Same strings and same copy. One arm also holds a later component still.
        plain, held = copy_head(model, center, OTHER), copy_head(model, center, OTHER)
        _, own = model.run_with_hooks(center[0])

        def hold(output):
            output[-1] = own["mlp_out", 2][-1]
        held["hooks"]["mlp_out", 2] = hold
        return plain, held
    if EXPERIMENT == 2:      # Same strings. Only the edited head differs.
        return copy_head(model, center, OTHER), copy_head(model, center, ROUTE)
    return copy_head(model, center, OTHER), copy_head(model, center, CONTROL)


def predict_activation(old, new, weights, sender):
    # A row per selected head. Inputs are normalized and end at the query site.
    def write(x):
        q, k, v, o = [weights[key] for key in "qkvo"]
        scores = ((x[-1] @ q)[:, None, :] @ (x @ k).transpose(-2, -1)) / q.shape[-1]**0.5
        return (scores.softmax(-1) @ (x @ v) @ o).squeeze(1)
    return write(new) - write(old)


def predict(text):
    """Accept when the mismatch is near the middle, unless the odd letter is A."""
    half = len(text) // 2
    i = next(i for i in range(half) if text[i] != text[-1 - i])
    depth = half - 1 - i
    if "A" in (text[i], text[-1 - i]):
        return False
    return depth <= 1


commitment = {
    "question": "Does the head that catches outer mismatches also catch center ones?",
    "arms": ["outer pair", "center pair"],
    "hypothesis": "The same head carries both, so the effect is the same at both locations.",
    "predicts": [-3, 3],
    "rival": "Center mismatches are caught by something else, so this head matters less there.",
    "rival_predicts": [-40, -3.01],
}
if EXPERIMENT == 2:
    # Sized from effects measured while exploring, not from this test's cases.
    commitment.update(
        question="Does another head carry what remains of the evidence at the center?",
        arms=["other head", "outer head"],
        hypothesis="The other head reads the odd letter directly, so copying it moves the verdict further toward rejection.", predicts=[-11, -4],
        rival="The two heads matter about equally there.", rival_predicts=[-2, 2])
if EXPERIMENT == 3:
    commitment.update(
        question="Is that effect special to this head, or would any head at EOS do it?",
        arms=["other head", "control head"],
        hypothesis="It is special to the other head. A late head leaves the verdict alone.", predicts=[-13, -5],
        rival="Any copied EOS output pushes toward rejection.", rival_predicts=[-3, 3])
if EXPERIMENT == 4:
    commitment.update(
        question="Does the last MLP carry the other head's effect to the decision?",
        arms=["copy", "copy with MLP2 held"],
        hypothesis="MLP2 carries a large part, so holding it shrinks the effect.", predicts=[-7, -1.5],
        rival="The head writes to the decision directly and MLP2 is not involved.", rival_predicts=[-1, 1])
