"""Independent replay of the trained Palindrome Machine. No learner exec in this process."""
import json
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import torch

from .palindrome import ALPHABET, load_checkpoint
from .palindrome_data import diagnostic, families
from .runner import ROOT, TIME_LIMIT_SECONDS, _run_bounded, _worker_environment

POINTS = {"discover": 10, "characterize": 15, "locate": 15, "explain": 20, "falsify": 20, "defense": 20}


def replay(source, checkpoint, calls, expected):
    """Only function arguments cross the process boundary. Expected values stay here."""
    with tempfile.TemporaryDirectory() as folder:
        job = Path(folder)
        (job / "calls.json").write_text(json.dumps(dict(source=source, calls=calls)))
        (job / "solution.py").write_text(source)
        response = _run_bounded([sys.executable, str(ROOT / "worker/research_entrypoint.py")],
                                max(2, TIME_LIMIT_SECONDS - 3),
                                env=_worker_environment(job, Path(checkpoint)), cwd=job)
    if response.get("failure") or response.get("error"):
        raise ValueError(response.get("failure") or response["error"])
    values = response.get("values")
    if not isinstance(values, list) or len(values) != len(calls):
        raise ValueError("Return a result for every case.")
    for (name, _), actual, target in zip(calls, values, expected, strict=True):
        if name == "error_counts":
            if actual != target:
                raise ValueError("Check errors and totals for each length and observed symbol, including positives and empty input.")
            continue
        if name == "local_change":
            if not isinstance(actual, list) or len(actual) != 2:
                raise ValueError("Return a pair of tensors for the score row and residual write.")
            pairs = zip(actual, target)
        else:
            pairs = [(actual, target)]
        for result, truth in pairs:
            try:
                a, b = torch.as_tensor(result, dtype=torch.float64), torch.as_tensor(truth, dtype=torch.float64)
                if a.shape == b.shape and torch.allclose(a, b, atol=1e-4, rtol=1e-5):
                    continue
            except (RuntimeError, TypeError, ValueError, OverflowError):
                pass
            raise ValueError(f"{name} disagrees with replay. Check output shape, sign and BOS indexing. Expected shape {list(torch.as_tensor(truth).shape)}.")


def margin(trace):
    return float(trace.logits[-1, 1] - trace.logits[-1, 0])


def head(item):
    if not (isinstance(item, list) and len(item) == 2 and all(type(i) is int for i in item)
            and 0 <= item[0] < 3 and 0 <= item[1] < 4):
        raise ValueError("Choose a head as [layer, head] using zero-based indices.")
    return tuple(item)


def discover(model, claim, checks):
    bad, good = claim.get("mistake"), claim.get("control")
    if not all(isinstance(x, str) and 3 <= len(x) <= 6 and set(x) <= set(ALPHABET) for x in (bad, good)):
        raise ValueError("Set submission['mistake'] and submission['control'] to strings of 3–6 letters A–H.")
    if bad[:-1] != good[:-1] or bad == good or bad[:-1] == "DA":
        raise ValueError("Use a new shared prefix and change only the final symbol.")
    if any(x == x[::-1] or x[1:-1] != x[-2:0:-1] for x in (bad, good)):
        raise ValueError("Both strings must have exactly one mismatch, at the outer pair.")
    checks.update(mistake_margin=margin(model.run_with_trace(bad)), control_margin=margin(model.run_with_trace(good)))
    if checks["mistake_margin"] <= 0 or checks["control_margin"] >= 0:
        raise ValueError("Find a false positive with positive margin and a correctly rejected sibling with negative margin.")
    return "Both strings break the same pair. Now measure whether errors cluster by symbol and length."


def characterize(model, verify, checks):
    rows = diagnostic("development")
    counts = defaultdict(lambda: [0, 0])
    predictions = model.forward_batch([row["tokens"] for row in rows]).argmax(-1).tolist()
    for row, y in zip(rows, predictions):
        tokens = row["tokens"]
        bucket = counts[f"{len(tokens)}/{tokens[row['position']]}"]
        bucket[0] += int(y != row["label"])
        bucket[1] += 1
    verify([("error_counts", [rows]), ("error_counts", [[]])], [dict(counts), {}])
    checks.update(groups=len(counts), examples=len(rows), errors=sum(x[0] for x in counts.values()))
    return "Counts match across held-out symbols and lengths. Look for a head whose attention distinguishes two occurrences of the same symbol."


def locate(model, verify, candidate, claim, checks):
    calls, values = [], []
    # Repeated first token at a second, earlier visible position. Avoid self and EOS.
    seen = set()
    for row in diagnostic("development"):
        text = "".join(row["tokens"])
        if row["label"] != 1 or text in seen or text[0] not in text[1:-1]:
            continue
        seen.add(text)
        other = text.index(text[0], 1)
        trace = model.run_with_trace(text)
        pattern = trace.attention[candidate][-2]
        calls.append(("contrast", [text, other, list(candidate)]))
        values.append(float(pattern[1] - pattern[other + 1]))
        if len(calls) == 32:
            break
    shifts = []
    for error, rejected, _ in families(model, "development", 4, seed=889):
        delta = []
        for text in (error, rejected):
            before = margin(model.run_with_trace(text))
            after = margin(model.run_with_trace(text, ablate=candidate))
            delta.append(after - before)
        shifts.append(delta)
        calls.append(("ablate_pair", [error, rejected, list(candidate)]))
        values.append(delta)
    verify(calls, values)
    checks.update(ablation_pairs=len(shifts), mistake_delta=statistics.mean(row[0] for row in shifts),
                  correct_delta=statistics.mean(row[1] for row in shifts))
    values = values[:-len(shifts)]
    gap = statistics.mean(values)
    checks.update(examples=len(values), mean_attention_gap=gap)
    if claim.get("attention_sign") != ("positive" if gap > 0 else "negative"):
        raise ValueError("The measured mean contradicts your forecast. Revisit your distractor positions or revise the direction.")
    return "The attention forecast and ablations reproduce. Compare both signed deltas before attributing a role. Now reconstruct the write."


def explain(model, verify, candidate, checks):
    calls, expected = [], []
    layer, h = candidate
    weights = [w[layer, h] for w in (model.q_proj, model.k_proj, model.v_proj, model.o_proj)]
    pairs = families(model, "development", 4, seed=341)
    for a, b, _ in pairs:
        old, new = [model.run_with_trace(text) for text in (a, b)]
        normalized = [model.ln_attn[layer](t.residual_by_layer[layer, :-1]) for t in (old, new)]
        calls.append(("local_change", [x.tolist() for x in normalized + weights]))
        expected.append([new.attention_logits[candidate][-2, :-1] - old.attention_logits[candidate][-2, :-1],
                         new.head_outputs[candidate][-2] - old.head_outputs[candidate][-2]])
    norm = statistics.mean(float(v.norm()) for _, v in expected)
    hybrids = hybrid_effects(model, candidate, pairs)
    calls.extend(("isolate", [a,b,list(candidate)]) for a,b,_ in pairs)
    verify(calls, expected + hybrids)
    checks.update(substitutions=len(pairs), mean_write_norm=norm, **hybrid_summary(hybrids))
    return "The score and write changes match. Compare routing-only and values-only shifts with the full write next. Their effects need not add."


def hybrid_effects(model, candidate, triples):
    """Change just the attention pattern or just V. Keep the receiver's other writes."""
    result = []
    for a, b, _ in triples:
        target, source = model.run_with_trace(a), model.run_with_trace(b)
        site = len(a)
        def shift(pattern, values):
            mixture = pattern.attention[candidate][site] @ values.head_values[candidate]
            write = mixture @ model.o_proj[candidate]
            return margin(model.run_with_trace(a, patch=(*candidate, site, write))) - margin(target)
        result.append([shift(source, target), shift(target, source)])
    return result


def hybrid_summary(rows):
    pattern, values = zip(*rows)
    diff = [abs(p) - abs(v) for p, v in rows]
    return dict(pattern_delta=statistics.mean(pattern), values_delta=statistics.mean(values),
                magnitude_gap=statistics.mean(diff),
                hybrid_se=statistics.stdev(diff)/len(diff)**0.5)


def effects(model, triples, candidate):
    """Repair, reverse and same-label control transfers at the edited content site."""
    rows = []
    for group in triples:
        traces = [model.run_with_trace(text) for text in group]
        def delta(receiver, donor):
            site = len(group[receiver])
            write = traces[donor].head_outputs[candidate][site]
            patched = model.run_with_trace(group[receiver], patch=(*candidate, site, write))
            return margin(patched) - margin(traces[receiver])
        rows.append((delta(0, 1), delta(1, 0), delta(2, 1), *map(margin, traces)))
    return rows


def summarize(rows):
    repair, reverse, control, errors, correct, other = zip(*rows)
    return dict(prefixes=len(rows), repair_delta=statistics.mean(repair), reverse_delta=statistics.mean(reverse),
                control_delta=statistics.mean(control), repaired=sum(x+d <= 0 for x, d in zip(errors, repair)),
                reverse_errors=sum(x+d > 0 for x, d in zip(correct, reverse)),
                control_errors=sum(x+d > 0 for x, d in zip(other, control)))


FORECAST_KEYS = ("head", "alternative", "hypothesis", "alternative_hypothesis", "falsifier", "forecast", "rival_forecast", "hybrid_sign")


def forecast(claim, candidate):
    if claim.get("hybrid_sign") not in ("positive", "negative"):
        raise ValueError("Predict positive or negative for the mean absolute pattern-only change minus mean absolute values-only change.")
    other = head(claim.get("alternative"))
    if other == candidate:
        raise ValueError("Choose a different head for the competing route.")
    for key in ("hypothesis", "alternative_hypothesis", "falsifier"):
        if not isinstance(claim.get(key), str) or not claim[key].strip():
            raise ValueError(f"Record {key} in your submission. Prose is retained for reflection.")
    if claim["hypothesis"].strip().casefold() == claim["alternative_hypothesis"].strip().casefold():
        raise ValueError("Record two distinct accounts of the result.")
    guesses = (claim.get("forecast"), claim.get("rival_forecast"))
    if not all(type(x) in (float, int) and abs(x) < 1000 for x in guesses) or guesses[0] * guesses[1] >= 0:
        raise ValueError("Predict the same signed contrast under both accounts. Use finite, opposite signs.")
    return other, guesses


def compare(model, verify, candidate, other, triples, checks):
    # Replay both sets of measurements in one worker. Publish outcomes only after
    # both implementations match, including the alternative and every control.
    rows = [effects(model, triples, h) for h in (candidate, other)]
    calls = [("transfer", [*g, list(h)]) for h in (candidate, other) for g in triples]
    hybrids = hybrid_effects(model, candidate, triples)
    calls.extend(("isolate", [a,b,list(candidate)]) for a,b,_ in triples)
    verify(calls, [r[:3] for group in rows for r in group] + hybrids)
    checks.update(hybrid_summary(hybrids))
    checks.update(summarize(rows[0]), alternative={"head": list(other), **summarize(rows[1])})
    for label, row in (("primary", checks), ("comparison", checks["alternative"])):
        if abs(row["control_delta"]) >= max(1.0, abs(row["repair_delta"])) or row["control_errors"]:
            checks.setdefault("control_warnings", []).append(label)
    if max(abs(x) for r in rows[0] for x in r[:3]) < 1e-5:
        checks["null_route"] = True
        raise ValueError("The measured primary transfers are all zero. Can information at that site still reach EOS? Keep this null result as a control and investigate another primary head.")
    return [[r[0] - r[2] for r in group] for group in rows]


def defense(model, verify, candidate, claim, checks, attempt):
    other, guesses = forecast(claim, candidate)
    triples = families(model, "transfer", 12, seed=2901, attempt=attempt)
    first, second = compare(model, verify, candidate, other, triples, checks)
    gaps = [a-b for a, b in zip(first, second)]
    gap = statistics.mean(gaps)
    se = statistics.stdev(gaps) / len(gaps)**0.5
    checks.update(contrast=gap, standard_error=se, forecast=guesses[0],
                  rival_forecast=guesses[1], cohort=attempt+1, measurement_verified=True)
    checks["hybrid_prediction"] = claim["hybrid_sign"]
    hybrid = checks["magnitude_gap"]
    if abs(hybrid) <= max(1e-5, 2*checks["hybrid_se"]):
        raise ValueError("The pattern and value swaps are too close to distinguish here. Keep this result and investigate another head.")
    if claim["hybrid_sign"] != ("positive" if hybrid > 0 else "negative"):
        raise ValueError("The difference in effect magnitudes has the opposite sign. Revisit what your head selects versus what it writes.")
    if abs(gap) <= max(1, 2*se):
        raise ValueError("These routes are unresolved on this sample. Keep the measurements and test a more discriminating comparison.")
    if gap * guesses[0] <= 0 or abs(gap-guesses[0]) > max(abs(gap)*0.6, 2*se):
        raise ValueError("Your transfers reproduce, but the signed forecast missed. Use the effect and uncertainty to revise on fresh prefixes.")
    return "The forecast held up on longer inputs. Compare the control errors and the uncertainty before generalizing beyond this head contrast."


@torch.inference_mode()
def grade_palindrome(claim, run_result, public_dataset, hidden_dataset, checkpoint_path, *,
                     milestone_id="discover", source="", record=None, attempt=0):
    # Legacy public/hidden sets remain a benchmark only. No event or claimed score is trusted.
    model = load_checkpoint(checkpoint_path)
    checks = {}
    passed = False
    def verify(calls, expected):
        replay(source, checkpoint_path, calls, expected)
    try:
        if milestone_id == "discover":
            message = discover(model, claim, checks)
        elif milestone_id == "characterize":
            message = characterize(model, verify, checks)
        else:
            candidate = head(claim.get("head"))
            checks["head"] = list(candidate)
            if milestone_id != "locate" and (record or {}).get("head") != list(candidate):
                raise ValueError("Carry forward your tested head or reopen Locate to investigate another one.")
            if milestone_id == "locate":
                message = locate(model, verify, candidate, claim, checks)
            elif milestone_id == "explain":
                message = explain(model, verify, candidate, checks)
            elif milestone_id == "falsify":
                other, _ = forecast(claim, candidate)
                triples = families(model, "development", 8)
                primary, secondary = compare(model, verify, candidate, other, triples, checks)
                checks["development_contrast"] = statistics.mean(primary) - statistics.mean(secondary)
                checks["measurement_verified"] = True
                message = "Signed transfers match. Your predictions are saved. Submit the same claim on new prefixes or revise it first."
            elif milestone_id == "defense":
                if any(claim.get(k) != record.get("claim", {}).get(k) for k in FORECAST_KEYS):
                    raise ValueError("Your claim changed. Reopen Falsify to record your revised forecast before transfer.")
                message = defense(model, verify, candidate, claim, checks, attempt)
            else:
                raise ValueError("Unknown milestone.")
        passed = True
    except ValueError as exc:
        message = str(exc)
    points = POINTS.get(milestone_id, 0)
    earned = points if passed else (5 if checks.get("measurement_verified") or checks.get("null_route") else 0)
    feedback = [message]
    warnings = checks.pop("control_warnings", [])
    for label in warnings:
        feedback.append(f"Check the {label} head. Its control transfer introduced errors or moved the mean margin by at least as much as the repair (minimum 1 logit). A relative contrast alone cannot establish selective repair.")
    return dict(score=earned, earned_points=earned, possible_points=points, milestone_id=milestone_id,
                passed=passed, checks=checks, feedback=feedback)
