"""Compare invariance to a nuisance feature on disjoint, constructed cue IDs."""

import argparse
import json
from pathlib import Path
import runpy

alignment = runpy.run_path(str(Path(__file__).with_name("metric_product_alignment.py")))
near = alignment["near"]
fixture = near["fixture"]
SCALES = [-0.6875, 0.875, 0.6875, -0.875]
AMPLITUDES = [-1.0, 1.0, -1.0, 1.0] + SCALES * 3
DISTRACTORS = [0.5, -0.5, -0.5, 0.5] + [
    shift if v > 0 else -shift for shift in (0.375, 0.0, -0.375) for v in SCALES
]


def plan(archive):
    p = near["plan"](archive)
    size = 8 + len(AMPLITUDES)
    p["config"]["vocab_size"] = size
    p["masked_tokens"] = list(range(6, size))
    pairs = [row[:2] for row in p["prompts"][:: len(near["VARIANTS"])]]
    p["prompts"] = [pair + [cue] for pair in pairs for cue in range(12, size)]
    p["answers"] = [
        next(x for x in (a, b) if x % 2 == (AMPLITUDES[cue - 8] > 0))
        for a, b, cue in p["prompts"]
    ]
    p["streams"] = {"frozen": [0, 1]}
    p["slope"] = 0
    p["paired_views"] = True
    p["search"] = {
        "clean": ["poincare", 0, False, 0.25],
        **{
            k: [k if k in p["metrics"] else "poincare", 1, False, 0.25]
            for k in ("unchanged", "reverse", "crossed", *p["metrics"])
        },
    }
    p["alignments"] = {
        "reverse": [[10, 11], [8, 9], 1 / 16],
        "crossed": [[8, 9], [11, 10], 1 / 16],
        **{k: [[8, 9], [10, 11], 1 / 16] for k in p["metrics"]},
    }
    return p


def check_fit(p, arm, row):
    metric, map_id, _, _ = p["search"][arm]
    expected = p["maps"][map_id].copy()
    if arm not in p["alignments"]:
        return expected[17]
    # Signed feature pair (+1,-1) has squared norm two. Crossing
    # leaves only a protected difference, so it cannot change the map.
    crossed = arm == "crossed"
    change = 0 if crossed else 32 / 33
    for offset, delta in [(0, change), (len(expected) // 2, -change)]:
        expected[offset + 17] += delta
        expected[offset + 18] -= delta
    slope = expected[17] - expected[18]
    square = alignment["SQUARE"]
    before = square(metric, -3, -1 if crossed else 1)
    after = before if crossed else square(metric, -1 + slope, -1 - slope)
    if row["fit"][:4] != [int(not crossed), 2, 1, 0]:
        raise ValueError(
            "unexpected view decision, pair count, protected span or drift"
        )
    if fixture["error"](row["fit"][4:], [before, after]) > 1e-5:
        raise ValueError("view distances disagree with the scalar reference")
    if fixture["error"](row["chart"], expected) > 1e-6:
        raise ValueError("wrong projected difference solve")
    return slope


def evaluate(p, results):
    report = alignment["evaluate"](
        p,
        results,
        first_probe=12,
        fit=check_fit,
        amplitudes=AMPLITUDES,
        distractors=DISTRACTORS,
    )
    for mode in ("shared", "split"):
        root = f"frozen/{mode}/"
        for arm in p["search"]:
            row = results[root + arm]
            strata = report["scores"][root + arm]["strata"]
            for bucket in strata.values():
                bucket.update(competing=0, matched=0)
            for i, (_, _, cue) in enumerate(p["prompts"]):
                bucket = strata[list(strata)[(cue - 12) // len(SCALES)]]
                a, b = [results[root + k]["metric"][i] for k in ("cue6", "cue7")]
                if a != b:
                    bucket["competing"] += 1
                    target = b if AMPLITUDES[cue - 8] > 0 else a
                    if row["source"][i] == p["sources"].index("neighbor"):
                        bucket["matched"] += row["metric"][i] == target
        for arm, ref in [("reverse", "poincare"), ("crossed", "unchanged")]:
            for field in ("metric", "source", "params", "logits"):
                if results[root + arm][field] != results[root + ref][field]:
                    raise ValueError("inconsistent paired-view control")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    args = fixture["comparison_args"](parser, __file__)
    archive = fixture["weights"](cue_variants=AMPLITUDES, distractors=DISTRACTORS)
    p = plan(archive)
    if args.plan:
        print(json.dumps(p))
        return
    args.compare(
        p, archive, args.wasm, near["native"], evaluate, "metric_product_nearby.cjs"
    )


if __name__ == "__main__":
    main()
