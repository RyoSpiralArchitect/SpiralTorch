"""Refine the attention chart, not the retrieval map, on a reused synthetic regression."""

import argparse
import json
import math
from pathlib import Path
import runpy
import struct

views = runpy.run_path(str(Path(__file__).with_name("metric_product_views.py")))
near = views["near"]
fixture = views["fixture"]
ARMS = ("frozen", "even", "odd", "both")
READS = ("cue6", "cue7", "default", "poincare")
# Source of each distance's weights, indexed by cue 6 / cue 7.
BRANCHES = {
    "frozen": (None, None),
    "even": ("even", None),
    "odd": (None, "odd"),
    "both": ("even", "odd"),
}


def plan(archive):
    p = views["plan"](archive)
    p["refine_radius"] = 1 / 16
    p["streams"] = {}  # One shared registration, not a policy training stream.
    for field in ("search", "alignments"):
        p[field] = {"poincare": p[field]["poincare"]}
    return p


def check_update(p, results, arm):
    row = results[arm + "/update"]
    metric, norm, applied, before, proposal, direct, end, count = row["stats"]
    expected = results["frozen/" + ("cue6" if arm == "even" else "cue7")]["metric"][0]
    if metric != expected or count != (2 if arm == "both" else 1):
        raise ValueError("unexpected refinement branch")
    if applied != int(before - proposal > 8 * 2**-23 * max(1, abs(before))):
        raise ValueError("incorrect refinement decision")
    if before != direct or end != (proposal if applied else before):
        raise ValueError("refinement CE disagrees with final-token labels")
    width = 1 + p["config"]["n_embd"]

    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    start = [f32(x) for x in p["shared"]]
    if row["initial"] != start:
        raise ValueError("another expert changed this chart")
    slopes = [x if j % width else 0 for j, x in enumerate(row["gradients"])]
    length = math.sqrt(sum(x * x for x in slopes))
    if not math.isclose(length, norm, rel_tol=1e-10) or (not length and applied):
        raise ValueError("wrong chart slope norm")
    target = [
        f32(x - p["refine_radius"] * (g / length)) if applied else x
        for x, g in zip(start, slopes, strict=True)
    ]
    if target != row["final"]:
        raise ValueError("incorrect normalized slope update")


def evaluate(p, results, branches=BRANCHES, check=check_update):
    expected = {a + "/" + r for a in branches for r in READS}
    expected.update(a + "/update" for a in branches if a != "frozen")
    if results.keys() != expected:
        raise ValueError("incomplete refinement controls")
    if not all(
        math.isfinite(x) for row in results.values() for v in row.values() for x in v
    ):
        raise ValueError("nonfinite refinement observation")
    for arm in branches:
        if arm != "frozen":
            check(p, results, arm)
    n = len(p["answers"])
    vocab = p["config"]["vocab_size"]
    width = p["config"]["n_embd"] + 1
    scores = {}
    baseline = []
    error = 0.0
    for arm, (even, odd) in branches.items():
        root = arm + "/"
        for key in READS:
            row = results[root + key]
            if len(row["logits"]) != n * vocab or len(row["metric"]) != n:
                raise ValueError("missing readouts")
            if row["params"] != [0.0] * (n * width):
                raise ValueError("gate changed during chart refinement")
            error = max(error, fixture["error"](row["logits"], row["cached"]))
        for key, trained in [("cue6", even), ("cue7", odd), ("default", None)]:
            control = trained or "frozen"
            if results[root + key] != results[control + "/" + key]:
                raise ValueError("chart update escaped its metric")
        row = results[root + "poincare"]
        for field in ("source", "metric", "chart", "nearest", "rival", "fit"):
            if row[field] != results["frozen/poincare"][field]:
                raise ValueError("search or route changed")
        views["alignment"]["check_read"](
            p,
            results,
            root,
            "poincare",
            fit=views["check_fit"],
            amplitudes=views["AMPLITUDES"],
            distractors=views["DISTRACTORS"],
        )
        wins = []
        ce = 0.0
        for j, y in enumerate(p["answers"]):
            if row["source"][j] != p["sources"].index("neighbor"):
                raise ValueError("expected transfer to a registered key")
            # A new value vocabulary need not preserve training ID parity.
            cue = p["prompts"][j][-1]
            key = "cue7" if views["AMPLITUDES"][cue - 8] > 0 else "cue6"
            if (
                row["metric"][j] != results[root + key]["metric"][j]
                or results[root + "cue6"]["metric"][j]
                == results[root + "cue7"]["metric"][j]
            ):
                raise ValueError("expected two distinct registered routes")
            logits = row["logits"][j * vocab : (j + 1) * vocab]
            wins.append(logits[y] > max(logits[:y] + logits[y + 1 :]))
            ce += math.log(sum(math.exp(x - logits[y]) for x in logits))
        if arm == "frozen":
            baseline = wins
        scores[arm] = dict(
            correct=sum(wins),
            ce=ce / n,
            recovered=sum(b and not a for a, b in zip(baseline, wins)),
            lost=sum(a and not b for a, b in zip(baseline, wins)),
        )
    return dict(
        observations=results,
        scores=scores,
        cache_error=error,
        passed=error <= fixture["TOL"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    args = fixture["comparison_args"](parser, __file__)
    archive = fixture["weights"](
        cue_variants=views["AMPLITUDES"], distractors=views["DISTRACTORS"]
    )
    p = plan(archive)
    if args.plan:
        print(json.dumps(p))
        return
    args.compare(
        p, archive, args.wasm, near["native"], evaluate, "metric_product_nearby.cjs"
    )


if __name__ == "__main__":
    main()
