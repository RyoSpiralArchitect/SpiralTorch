"""Can two paired cue aliases repair the orientation of a frozen search map?"""

import argparse
import json
import math
from pathlib import Path
import runpy

near = runpy.run_path(str(Path(__file__).with_name("metric_product_nearby.py")))
fixture = near["fixture"]
SQUARE = near["expected_square"]
SCALES = [0.9375, -0.8125, -0.9375, 0.8125]
SHIFTS = {"same": 0.5, "absent": 0, "opposite": -0.5}
AMPLITUDES = [-1., 1.] + SCALES * len(SHIFTS)
DISTRACTORS = [-0.5, 0.5] + [v * r for r in SHIFTS.values() for v in SCALES]


def plan(archive, projective=False):
    p = near["plan"](archive, projective)
    size = 8 + len(AMPLITUDES)
    p["config"]["vocab_size"] = size
    p["masked_tokens"] = list(range(6, size))
    pairs = [row[:2] for row in p["prompts"][::len(near["VARIANTS"])]]
    p["prompts"] = [pair + [cue] for pair in pairs for cue in range(10, size)]
    p["answers"] = [next(x for x in (a, b) if x % 2 == (AMPLITUDES[cue-8] > 0))
                    for a, b, cue in p["prompts"]]
    # Original attention charts and gate training are unchanged. Only the
    # search chart sees correspondence labels, never next-token answers.
    p["search"] = {
        "clean": ["poincare", 0, False, 0.25],
        "inverted": ["poincare", 1, False, 0.25],
        "swapped": ["poincare", 1, False, 0.25],
        "misled": ["poincare", 0, False, 0.25],
        **{k: [k, 1, False, 0.25] for k in p["metrics"]},
    }
    p["alignments"] = {
        name: [[8, 9], [7, 6] if name in ("swapped", "misled") else [6, 7], 1/64]
        for name in ("swapped", "misled", *p["metrics"])
    }
    return p


def check_fit(p, arm, row):
    metric, map_id, _, _ = p["search"][arm]
    raw = p["maps"][map_id]
    if arm not in p["alignments"]:
        return raw[17]
    # Each distractor is a signed pair (+1/2, -1/2), not one scalar.
    # Its squared norm after removing the protected cue direction is 1/2.
    _, keys, ridge = p["alignments"][arm]
    target = 1 if keys == [6, 7] else -1
    original = 1 + raw[17]
    change = (target - original) * 0.25 / (0.5 + ridge)
    expected = raw.copy()
    for offset, delta in [(0, change), (len(expected)//2, -change)]:
        expected[offset + 17] += delta
        expected[offset + 18] -= delta
    before = SQUARE(metric, original, target)
    proposal = SQUARE(metric, original + 2*change, target)
    if row["fit"][:4] != [int(proposal < before), 2, 1, 0]:
        raise ValueError("unexpected acceptance, pair count, protected span or drift")
    if fixture["error"](row["fit"][4:], [before, proposal]) > 1e-5:
        raise ValueError(f"{arm}: observed {row['fit'][4:]}, expected {[before, proposal]}")
    if fixture["error"](row["chart"], expected) > 1e-6:
        raise ValueError("wrong projected ridge solution")
    return expected[17] - expected[18]


def check_read(p, results, root, arm, *, fit=check_fit, amplitudes=AMPLITUDES, distractors=DISTRACTORS):
    row = results[root+arm]
    slope = fit(p, arm, row)
    metric, _, _, limit = p["search"][arm]
    for j, (prompt, source, d, rival) in enumerate(zip(
        p["prompts"], row["source"], row["nearest"], row["rival"], strict=True
    )):
        cue = prompt[-1]-8
        effective = amplitudes[cue] + 2*slope*distractors[cue]
        distances = [SQUARE(metric, effective, key) for key in (-1, 1)]
        expected = sorted(distances)
        if p.get("paired_views") and results[root+"cue6"]["metric"][j] == results[root+"cue7"]["metric"][j]:
            expected[1] = -1
        if fixture["error"]([d, rival], expected) > 1e-5:
            raise ValueError("search distances disagree with signed chart")
        reason = "neighbor"
        if min(distances) > limit:
            reason = "distant"
        elif expected[1] != -1 and abs(distances[0]-distances[1]) <= p["min_gap"]:
            reason = "ambiguous"
        if source != p["sources"].index(reason):
            raise ValueError("incorrect recall reason")
        forced = "cue6" if distances[0] < distances[1] else "cue7"
        ref = results[root+(forced if reason == "neighbor" else "default")]
        for field in ("metric", "params", "logits"):
            width = len(row[field]) // len(p["prompts"])
            section = slice(j*width, (j+1)*width)
            if row[field][section] != ref[field][section]:
                raise ValueError("wrong metric, policy or prediction")


def evaluate(p, results, *, first_probe=10, **search):
    expected = set()
    for name in p["streams"]:
        expected.add(name + "/fixed")
        for mode in ("shared", "split"):
            root = f"{name}/{mode}/"
            expected.update(root + k for k in ("cue6", "cue7", "default", *p["search"]))
            for arm in p["search"]:
                check_read(p, results, root, arm, **search)
    if expected != results.keys():
        raise ValueError("unexpected set of alignment arms")
    scores = {}
    n = len(p["prompts"])
    vocab = p["config"]["vocab_size"]
    for name, row in results.items():
        if not all(math.isfinite(x) for values in row.values() for x in values):
            raise ValueError("nonfinite observation")
        if (len(row["metric"]) != n or len(row["logits"]) != vocab*n
                or len(row["params"]) != (p["config"]["n_embd"]+1)*n):
            raise ValueError("incomplete observations")
        strata = {k: dict(correct=0, ce=0., count=0, transferred=0) for k in SHIFTS}
        for j, (prompt, y) in enumerate(zip(p["prompts"], p["answers"], strict=True)):
            z = row["logits"][j*vocab:(j+1)*vocab]
            bucket = strata[list(SHIFTS)[(prompt[-1]-first_probe)//len(SCALES)]]
            bucket["count"] += 1
            bucket["correct"] += z[y] > max(z[:y] + z[y+1:])
            bucket["ce"] += math.log(sum(math.exp(x-z[y]) for x in z))
            if "source" in row:
                bucket["transferred"] += row["source"][j] == p["sources"].index("neighbor")
        for bucket in strata.values():
            if bucket["count"] != 24:
                raise ValueError("unbalanced probe set")
            bucket["ce"] /= bucket["count"]
        scores[name] = dict(strata=strata, cache_error=fixture["error"](row["logits"], row["cached"]))
    return dict(observations=results, scores=scores,
                passed=all(s["cache_error"] <= fixture["TOL"] for s in scores.values()))


def calibration_contract(paths, compare=fixture["compare"]):
    """Ten-token numerical check, no evaluation prompts or positive-rate updates."""
    archive = fixture["weights"](cue_variants=[-1., 1.])
    p = plan(archive)
    p.update(masked_tokens=[6, 7, 8, 9], prompts=[], answers=[], calibration_only=True,
             batches=[[0, 1, cue, 0] for cue in [6, 7]], streams={"keys": [0, 1]}, slope=0)
    p["config"]["vocab_size"] = 10

    def verify(plan, results):
        if results.keys() != plan["alignments"].keys():
            raise ValueError("incomplete calibration contract")
        for arm, row in results.items():
            check_fit(plan, arm, row)
        return dict(passed=True, observations=results)

    compare(p, archive, paths, near["native"], verify, "metric_product_nearby.cjs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    action.add_argument("--check", action="store_true")
    parser.add_argument("--projective", action="store_true")
    args = fixture["comparison_args"](parser, __file__)
    if args.check:
        if args.projective:
            parser.error("--check uses one fixed fixture with all three search metrics")
        calibration_contract(args.wasm, args.compare)
        return
    archive = fixture["weights"](cue_variants=AMPLITUDES, distractors=DISTRACTORS)
    p = plan(archive, args.projective)
    if args.plan:
        print(json.dumps(p))
        return
    args.compare(p, archive, args.wasm, near["native"], evaluate, "metric_product_nearby.cjs")


if __name__ == "__main__":
    main()
