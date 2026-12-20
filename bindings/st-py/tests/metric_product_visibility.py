"""Does limiting unseen chart motion help beyond an ordinary half step?"""

import argparse
import json
import math
from pathlib import Path
import runpy

boundary = runpy.run_path(str(Path(__file__).with_name("metric_product_boundary.py")))
shield = boundary["shield"]
fixture = boundary["fixture"]
views = boundary["views"]
dot = shield["dot"]
KEYS = ("plus", "minus")
FAMILIES = ("aligned", "opposed", "reversed", "screened", "orthogonal")
ROLES = (2, 5, 1, 4, 3, 0)
BLOCKS = [
    (-0.8, (1, 4, 2, 5, 3, 0)),  # Coordinates
    (0.6, (3, 1, 4, 2, 5, 0)),   # Two unlabeled decision sets
    (0.6, (0, 3, 5, 1, 2, 4)),
    (0.6, ROLES),
    (-0.6, ROLES),
    (0.6, ROLES),
    (-0.64, ROLES),
    (0.0, ROLES),
]
# Share the anchor's auxiliary axis, not the reference IDs or their private axes.
LINKS = {1: (0, 0.7), 2: (0, -0.7), 3: (0, 0.7), 4: (0, -0.7), 5: (0, -0.7), 6: (0, 0.48)}
REFERENCE = (0.12, 0.93, 0.14, 0.98, 0.16, 1.03)
PROBE = (0.226, 0.579, 0.247, 0.617, 0.264, 0.648)


def archive_bytes():
    return fixture["weights"](
        cue_variants=views["AMPLITUDES"],
        distractors=views["DISTRACTORS"],
        value_views=BLOCKS,
        value_links=LINKS,
    )


def plan(archive):
    scales = [None, REFERENCE, REFERENCE] + [PROBE] * len(FAMILIES)
    p = shield["linked_plan"](archive, BLOCKS, LINKS, scales, 3, (16, 17))
    boundary["ranked_plan"](p, BLOCKS, KEYS, FAMILIES, 0.5)
    p["unseen_limits"] = {}
    for mode in p["grids"]:
        for key in KEYS:
            name = f"{mode}_limited_{key}"
            radius, anchors = p["guarded_steps"][f"{mode}_{key}"]
            p["guarded_steps"][name] = [radius, anchors.copy()]
            p["rank_requests"][name] = key
            p["unseen_limits"][name] = radius / 2
    return p


def motion_witness(p, rows):
    """Solve against actual archive rows, not Rust's basis or requested radius."""
    features = {}
    for key, ids in p["rank_sets"].items():
        if ids[2::3] != [7] * 6 or 7 not in p["masked_tokens"]:
            raise ValueError("expected six masked rank cues")
        tokens = sorted(set(ids) - set(p["masked_tokens"]))
        if len(tokens) != 6:
            raise ValueError("expected six unmasked reference directions")
        features[key] = [rows[k] for k in tokens]

    def measure(key, trial):
        stride = 1 + p["config"]["n_embd"]
        delta = [y - x for x, y in zip(trial["initial"], trial["final"], strict=True)]
        if len(delta) != 2 * stride or any(delta[::stride]):
            raise ValueError("unexpected slope shape or intercept motion")
        rest = []
        for offset in (0, stride):
            slopes = delta[offset + 1 : offset + stride]
            rest.extend([0.0, *shield["project"](slopes, features[key])])
        visible = [x - y for x, y in zip(delta, rest, strict=True)]
        total = dot(delta, delta)
        if not total > 0 or not math.isfinite(total):
            raise ValueError("direct witness needs a finite nonzero slope change")
        return [len(features[key]), math.sqrt(dot(visible, visible) / total), math.sqrt(dot(rest, rest))]

    return measure


def compare_reads(p, results, control, candidate):
    """Pair strict full-vocabulary wins by input; a flat count can hide swaps."""
    vocab = p["config"]["vocab_size"]

    def wins(name):
        z = results[name + "/poincare"]["logits"]
        if len(z) != len(p["answers"]) * vocab:
            raise ValueError("incomplete paired comparison")
        return {
            j for j, y in enumerate(p["answers"])
            if boundary["gap"](z[j * vocab : (j + 1) * vocab], y) > 0
        }

    before, after = wins(control), wins(candidate)
    return dict(gained=sorted(after - before), lost=sorted(before - after))


def check_tied_logits(p, results, rows):
    """Audit even unvisited grid points and rivals outside the requested pair.

    Only the two orthogonal value vectors survive the fixture's final norm.
    In this tied decoder the logits on those vectors determine every other
    logit, including overlapping symbols. This is not a general LM identity.
    """
    coefficients = {}
    vocab = len(rows)

    def column(token):
        if token not in coefficients:
            row = rows[token]
            scale = dot(row, row)
            coefficients[token] = [dot(row, r) / scale for r in rows]
        return coefficients[token]

    def verify(prompts, logits):
        if len(logits) != len(prompts) * vocab:
            raise ValueError("incomplete tied vocabulary")
        worst = 0.0
        for i, (a, b, _) in enumerate(prompts):
            z = logits[i * vocab : (i + 1) * vocab]
            x, y = column(a), column(b)
            if x[b] or y[a]:
                raise ValueError("expected orthogonal candidate values")
            predicted = [u * z[a] + v * z[b] for u, v in zip(x, y, strict=True)]
            worst = max(worst, fixture["error"](z, predicted))
        return worst

    worst = 0.0
    for arm in ("frozen", *p["guarded_steps"]):
        for read in boundary["refine"]["READS"]:
            worst = max(worst, verify(p["prompts"], results[f"{arm}/{read}"]["logits"]))
        for key, ids in p["rank_sets"].items():
            prompts = list(zip(ids[::3], ids[1::3], ids[2::3], strict=True))
            worst = max(worst, verify(prompts, results[arm + "/cue7"]["rank_" + key]))
    if worst > fixture["TOL"]:
        raise ValueError("inconsistent tied output, including other vocabulary rivals")
    return worst


def effects(p, report):
    interactions = {}
    comparisons = {}
    for mode, grid in p["grids"].items():
        by_key = {}
        for key in KEYS:
            arm, control = f"{mode}_limited_{key}", f"{mode}_{key}"
            by_key[key] = {
                family: stats[arm]["odd_contrast_delta"] - stats[control]["odd_contrast_delta"]
                for family, stats in report["groups"].items()
            }
            comparisons[arm] = {
                other: compare_reads(p, report["observations"], other, arm)
                for other in ("frozen", control, grid[1])
            }
        interactions[mode] = {
            k: by_key["plus"][k] - by_key["minus"][k] for k in FAMILIES
        }
    report["paired"] = comparisons
    report["limit_by_span"] = interactions
    report["interaction"] = {
        k: interactions["projected"][k] - interactions["plain"][k] for k in FAMILIES
    }


def evaluate(p, results):
    raw = archive_bytes()
    rows = shield["features"](p, raw)
    measure = motion_witness(p, rows)
    report, decisions = boundary["evaluate_ranked"](p, results, raw, FAMILIES, measure)
    report["tied_error"] = check_tied_logits(p, results, rows)
    effects(p, report)
    report["decisions"] = decisions
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    args = fixture["comparison_args"](parser, __file__)
    archive = archive_bytes()
    p = plan(archive)
    if args.plan:
        print(json.dumps(p))
        return
    args.compare(p, archive, args.wasm, shield["native"], evaluate, "metric_product_nearby.cjs")


if __name__ == "__main__":
    main()
