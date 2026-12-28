"""Worked investigations served only on completion or explicit reveal."""
import ast
from dataclasses import dataclass
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[2] / "docs" / "research"


@dataclass(frozen=True)
class Editorial:
    primary: tuple[str, str]
    alternative: tuple[str, str]
    experiment: str
    bonus: tuple[str, str, str] | None = None


EDITORIALS = {
    "read_head": Editorial(
        primary=(
            "Read the activation cache",
            "TransformerLens keeps a batch axis even for one string. Select batch item 0. "
            "In `pattern`, the head comes before the two position axes, so `[0, head]` gives **[T, T]**. "
            "In `result`, position comes before head, so `[0, :, head]` gives **[T, 40]**. "
            "The colon keeps every letter.\n\n"
            "For `ABC`, row 2 describes C. In layer 0, head 0, `attention[2, 1]` is about 0.903. "
            "C gives B about 90% of its attention. The 40 numbers in `output[2]` are what this head "
            "adds to C’s representation.",
        ),
        alternative=(
            "Record both tensors with hooks",
            "A hook runs when the model reaches the requested calculation. The first callback sees "
            "the attention weights. The second sees the outputs. Each saves one head and leaves the "
            "input untouched.\n\n"
            "The callbacks return nothing. Returning a slice there would ask the model to replace "
            "all 10 heads with one. Return the two slices from `read_head` after the run finishes.",
        ),
        bonus=(
            "Rebuild the head from weights",
            "read_head_from_weights",
            "For an extra check, start with the layer’s input and apply the block’s `ln1`. "
            "Queries and keys give a score for each pair of positions. Divide by the square root of "
            "the key width (8), hide future positions, then apply softmax across each row. "
            "Mix the eight values per letter and project the result into 40 dimensions.",
        ),
        experiment=(
            "Run `read_head(model, 'A', 0, 0)` and repeat with `'B'`. "
            "Both attention tables contain just `1`. The first output number changes from "
            "about 0.156 to −0.546. A head can look in exactly the same place and still send different information."
        ),
    ),
    "detect_previous_token_heads": Editorial(
        primary=(
            "Measure every head in one pass per string",
            "Retrieve each layer’s `pattern` and select batch item 0. The weights we want "
            "are at `[1, 0]`, `[2, 1]` and so on. "
            "`diagonal(-1, -2, -1)` picks them from the last two axes, keeping all heads. "
            "Stack the layers to get **[2, 10, T−1]**. Join the strings along the last axis. "
            "A head passes only if its smallest weight meets the threshold.",
        ),
        alternative=(
            "Test a batch with a forward hook",
            "Register the same function at each layer’s attention pattern. TransformerLens passes "
            "a **[batch, head, query, key]** tensor and a hook point. `hook.layer()` identifies the layer. "
            "A single run processes the whole list. Shorter strings have padding on the right, "
            "so slice both position axes to the real length before testing.\n\n"
            "A single weight below threshold rules out the head. The loop’s `else` runs only if "
            "no string triggered `break`. With no eligible strings, there is no evidence for any head.",
        ),
        experiment=(
            "Use threshold 0.9 on `dataset[:2]`, then on `dataset`. On the public model, layer 0 "
            "head 2 passes the short test. Run `_, cache = model.run_with_cache('JMKACEB')` "
            "and inspect `cache['pattern', 0][0, 2, 3, 2]` to see why it drops out. "
            "The weight is about 0.804. Even a passing head may fail on a new input."
        ),
    ),
    "pattern_scores": Editorial(
        primary=(
            "Read three slices",
            "Each row corresponds to a letter and each column to a possible source. "
            "The main diagonal tracks the same letter position. The diagonal just below tracks the previous position. "
            "Column zero tracks the first letter. Skip row zero in all three averages. The lower diagonal "
            "already starts at row 1.",
        ),
        alternative=(
            "Count row by row",
            "Writing the indices explicitly makes the denominator clear. Every score gets one observation "
            "from each of the same T−1 rows. For a one-letter input we return three zeros by convention.",
        ),
        experiment=(
            "Run `_, cache = model.run_with_cache('AB')` and try `pattern_scores(cache['pattern', 0][0, 0])`. "
            "The previous and first scores both come from cell [1, 0]. They agree even for a head "
            "that would behave differently on a longer string. These scores can overlap and need not sum to one."
        ),
    ),
    "zero_head": Editorial(
        primary=(
            "Edit a copy",
            "Each head contributes a **[T, 40]** table per string. The `result` hook receives "
            "**[batch, T, 10, 40]**. Clone this tensor so the baseline stays available. "
            "Select the head on axis 2 and keep all strings, positions and features.",
        ),
        alternative=(
            "Build a mask",
            "The mask has shape **[1, 1, 10, 1]**. PyTorch repeats the decision for each head over every "
            "string, position and feature. This form extends easily to groups of heads. "
            "`masked_fill` returns a new tensor.",
        ),
        experiment=(
            "Set `hooks = [('blocks.0.attn.hook_result', lambda x, hook: zero_head(x, 2))]`. "
            "Compare `model.run_with_hooks('ABCDE', fwd_hooks=hooks)` with `model('ABCDE')`. "
            "Only head 2 is silenced in layer 0. "
            "Layer 1 can respond to the edit. A small logit change might mean other heads compensate."
        ),
    ),
    "compare_twins": Editorial(
        primary=(
            "Match the pair, then ablate each head",
            "Compare each pair of layer 0 heads across every string. Set `rtol=0` so the tolerance "
            "is purely absolute. For each match, keep the target letter fixed and subtract its ablated "
            "logit from its clean logit. Positive means the head helped that letter. Average the signed drops.",
        ),
        alternative=(
            "Compare all pairs together",
            "Subtracting **[10, 1, T, T]** and **[1, 10, T, T]** compares every pair. "
            "Combine the matches across strings and ignore the diagonal, where each head matches itself. "
            "Run all strings together and use each string’s own length to exclude padding. "
            "The final real position is `len(text) - 1`, which can come before the last padded row. "
            "Each head removal takes one batched forward pass.",
        ),
        experiment=(
            "Compare `model.W_O[0, h].norm()` for the two matches. The public copy model has a "
            "deliberate control with matching queries and keys but a zero output projection. "
            "Its mean drop is zero while its twin’s is about 3.50 logits on the public dataset. "
            "Attention alone cannot establish causal influence."
        ),
    ),
    "value_path": Editorial(
        primary=(
            "Mix first, then project",
            "Each row of **[T, T]** weights combines T source vectors into one eight-number vector. "
            "The output projection maps those 8 numbers to 40. Each of the 16 columns in `W_U` "
            "then gives a letter score by a dot product. Exclude the classifier bias because it is shared "
            "by the whole model.",
        ),
        alternative=(
            "Project each source first",
            "The projections are linear. Applying them separately to each source before mixing gives "
            "the same result up to rounding. This makes it easier to ask which source supports a particular "
            "letter. Multiply each source score by its attention weight to see its contribution.",
        ),
        experiment=(
            "On `ABCDE`, compare the final D contribution `contributions[-1, 3]` with the D logit drop "
            "after ablating the same head. For head 0 in layer 0 these are about 2.014 and 0.666. "
            "Layer 1 reacts to the edit. For head 0 in layer 1 both are about 0.379 because only "
            "the linear classifier follows."
        ),
    ),
    "patch_logits": Editorial(
        primary=(
            "Copy one vector with a hook",
            "The clean run supplies a donor. During the corrupted run the hook replaces one "
            "40-number vector at the specified head and position. Clone the layer’s outputs before editing. "
            "Every later calculation uses the replacement. Select batch item 0 to return **[T, 16]** logits.",
        ),
        alternative=(
            "Transfer between two items in the same batch",
            "Process both strings together. The model computes each independently until the hook "
            "copies the clean vector from batch item 0 into item 1. Read the logits for item 1. "
            "This approach needs one forward pass and no saved cache.",
        ),
        experiment=(
            "Patch layer 0, head 0, position 4 from `ABCDE` into `ABCPE`. The final D logit "
            "rises from −8.030 to −6.215, still far from the clean 16.910. As a control, patch position 2. "
            "Both inputs share the prefix through that position, so a causal mask makes its donor identical."
        ),
    ),
    "trace_induction": Editorial(
        primary=(
            "Separate the two interventions",
            "In `ABCDEA` the first A is at 0, so the continuation B is at 1. "
            "Choose the early head with the largest mean previous-position weight and the late head "
            "with the largest final weight on B. Keep both choices fixed.\n\n"
            "Zero the early head and remeasure the late weight. Then start fresh and zero only "
            "the late head to measure its effect on B’s logit. Changing both together would obscure "
            "which intervention caused each effect.",
        ),
        alternative=(
            "Intervene before the output projection",
            "Use paired indices to read one previous-position weight per row. Then zero the early "
            "head’s `z` vector and record the late pattern with a second hook in the same run. "
            "Here each head writes `z @ W_O`, so zeroing its eight inputs also zeros its 40 outputs. "
            "A fresh run with only the late head’s `z` removed tests the logit effect.",
        ),
        experiment=(
            "On `ABCDEA`, late attention falls from 0.998 to 0.041 after the early ablation. "
            "On `CHMFGJDH` it stays near 0.931. The first result alone would overstate the dependency. "
            "Training encouraged both attention patterns. These tests leave open whether the information "
            "travels directly or other heads help."
        ),
    ),
}


def _solution(filename, fn, public_name):
    source = (RESEARCH / filename).read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == fn)
    code = ast.get_source_segment(source, node)
    if fn != public_name:
        # The bonus implementation shares a file with another solution to this problem.
        code = code.replace(f"def {fn}(", f"def {public_name}(", 1)
    return f"```python\nimport torch\n\n{code}\n```"


def editorial(item):
    """Each fenced block contains just one standalone implementation."""
    name = item["submission_schema"]["function"]
    lesson = EDITORIALS[name]
    sections = [f"## {item['title']}"]
    for i, ((title, text), file) in enumerate((
        (lesson.primary, "foundation_solutions.py"),
        (lesson.alternative, "foundation_alternatives.py"),
    ), 1):
        sections.extend([f"### Approach {i} · {title}", text, _solution(file, name, name)])
    if lesson.bonus:
        title, fn, text = lesson.bonus
        sections.extend([f"### Bonus · {title}", text, _solution("foundation_alternatives.py", fn, name)])
    sections.extend(["### Try it", lesson.experiment])
    return "\n\n".join(sections)
