"""Do ranked steps transfer beyond the prompts that chose their radius?"""

import argparse
import json
import math
from pathlib import Path
import runpy

shield = runpy.run_path(str(Path(__file__).with_name("metric_product_shield.py")))
fixture = shield["fixture"]
views = shield["views"]
refine = shield["refine"]
overlap = shield["overlap"]
FAMILIES = ("aligned", "orthogonal", "near", "far")
KEYS = ("linked", "decoy")
ROLES = (4, 1, 3, 0, 5, 2)
BLOCKS = [
    (-0.6, (3, 5, 0, 2, 4, 1)),  # Unlabeled coordinate anchors
    (-0.6, (2, 4, 1, 3, 0, 5)),  # Decision references with shared features
    (0.0, (5, 0, 4, 2, 1, 3)),  # References orthogonal to the training gradient
    (0.6, ROLES),
    (0.0, ROLES),
    (-0.6, ROLES),
    (-0.6, ROLES),
]
LINKS = {1: (0, 0.6), 5: (0, 0.5)}
REFERENCE = (0.23, 0.6, 0.245, 0.59, 0.26, 0.635)
PROBE = (0.23, 0.585, 0.245, 0.606, 0.26, 0.655)


def archive_bytes():
    return fixture["weights"](
        cue_variants=views["AMPLITUDES"],
        distractors=views["DISTRACTORS"],
        value_views=BLOCKS,
        value_links=LINKS,
    )


def plan(archive):
    scales = [None] + [REFERENCE] * 2 + [PROBE] * 4
    p = shield["linked_plan"](archive, BLOCKS, LINKS, scales, 3, (14, 15))
    return ranked_plan(p, BLOCKS, KEYS, FAMILIES, 0.6)


def ranked_plan(p, blocks, keys, families, retain):
    """Reserve block zero for anchors and the following blocks for rank decisions."""
    first = overlap["FIRST"]
    anchors = list(range(first, first + 6))
    sets = {}
    for group, key in enumerate(keys, 1):
        ids = []
        roles = blocks[group][1]
        for role in range(6):
            ids.extend(first + 6 * group + roles.index(i) for i in (role, role ^ 1))
            ids.append(7)
        sets[key] = ids
    p.update(
        reference_ids=anchors,
        rank_sets=sets,
        retain=retain,
        families=list(families),
        guarded_steps={},
        rank_requests={},
        grids={},
    )
    for mode, protected in (("plain", []), ("projected", anchors)):
        grid = p["grids"][mode] = []
        for j in range(5):
            arm = mode if j == 0 else f"{mode}_{j}"
            grid.append(arm)
            p["guarded_steps"][arm] = [p["refine_radius"] / 2**j, protected]
        for key in sets:
            arm = f"{mode}_{key}"
            p["guarded_steps"][arm] = [p["refine_radius"], protected]
            p["rank_requests"][arm] = key
    return p


def gap(z, winner):
    return z[winner] - max(z[:winner] + z[winner + 1 :])


def rank_ratio(start, end, rows, vocab):
    """Use the original winning ID but the strongest *current* rival in every row."""
    if len(start) != len(end) or len(end) != rows * vocab or not rows or vocab < 2:
        raise ValueError("incomplete rank observations")
    if not all(map(math.isfinite, start + end)):
        raise ValueError("nonfinite reference logit")
    ratios = []
    for i in range(0, len(start), vocab):
        before, after = start[i : i + vocab], end[i : i + vocab]
        winner = before.index(max(before))
        initial = gap(before, winner)
        if initial <= 0:
            raise ValueError("ambiguous initial decision")
        ratios.append(gap(after, winner) / initial)
    return min(ratios)


def check_decision(p, results, arm, measure=None):
    """Audit the search against independent direct steps, including rejected radii."""
    key = p["rank_requests"][arm]
    limit = p.get("unseen_limits", {}).get(arm)
    mode = arm.removesuffix(("_limited_" if limit is not None else "_") + key)
    if limit is not None and (measure is None or not math.isfinite(limit) or limit < 0):
        raise ValueError("unverifiable slope limit")
    if len(p["grids"][mode]) != 5:
        raise ValueError("incomplete dyadic grid")
    field = "rank_" + key
    original = results["frozen/cue7"][field]
    ratios = []
    motion = []
    rank_rejections = visibility_rejections = 0
    selected = "frozen"
    for level, witness in enumerate(p["grids"][mode]):
        initial_radius, anchors = p["guarded_steps"][arm]
        if p["guarded_steps"][witness] != [initial_radius / 2**level, anchors]:
            raise ValueError("unmatched direction or radius")
        direct = results[witness + "/update"]
        if direct["stats"][2] != 1:
            # A CE rejection would return the original bank, not the trial.
            raise ValueError("missing direct endpoint for the rank search")
        ratio = rank_ratio(
            original,
            results[witness + "/cue7"][field],
            len(p["rank_sets"][key]) // 3,
            p["config"]["vocab_size"],
        )
        ratios.append(ratio)
        rank_ok = ratio > 0 and ratio >= p["retain"]
        rank_rejections += int(not rank_ok)
        within_limit = True
        if limit is not None:
            motion.append(measure(key, direct))
            within_limit = motion[-1][2] <= limit
            visibility_rejections += int(not within_limit)
        if rank_ok and within_limit:
            selected = witness
            break
    applied = int(selected != "frozen")
    trials = len(ratios)
    radius = p["guarded_steps"][selected][0] if applied else 0
    step = results[arm + "/update"]
    if step["decision"] != [trials, rank_rejections, radius, ratios[-1]]:
        raise ValueError("rank decision does not match the first eligible direct step")
    if limit is not None:
        expected = [*motion[-1], visibility_rejections]
        if fixture["error"](step.get("visibility", []), expected) > 1e-10:
            raise ValueError("wrong reference span, residual norm or rejection count")
    elif "visibility" in step:
        raise ValueError("unexpected visibility measurement")
    trial = results[witness + "/update"]
    stats = trial["stats"].copy()
    stats[2] = applied
    if not applied:
        stats[6] = stats[3]
    if step["stats"] != stats or step["protection"] != [*trial["protection"][:2], 2 + 2 * trials]:
        raise ValueError("ranked trial loss, drift or work differs")
    for field in ("initial", "gradients", "reference_before"):
        if step[field] != trial[field]:
            raise ValueError("ranked step used another starting point")
    if (
        step["final"] != trial["final" if applied else "initial"]
        or step["reference_after"] != trial["reference_after" if applied else "reference_before"]
    ):
        raise ValueError("ranked parameters differ from the selected endpoint")
    for read in refine["READS"]:
        if results[f"{arm}/{read}"] != results[f"{selected}/{read}"]:
            raise ValueError("ranked readout differs at matched radius")
    decision = dict(selected=selected, radius=radius, ratios=ratios)
    if motion:
        decision.update(motion=motion, visibility_rejections=visibility_rejections)
    return decision


def check_references(p, results, branches, encode):
    """Verify which prompt was read, independently of the guard's decision."""
    initial = list(map(shield["f32"], p["shared"]))
    vocab = p["config"]["vocab_size"]
    worst = 0.0
    for name in branches:
        end = initial if name == "frozen" else results[name + "/update"]["final"]
        for key, ids in p["rank_sets"].items():
            logits = results[name + "/cue7"]["rank_" + key]
            if len(logits) != vocab * (len(ids) // 3):
                raise ValueError("missing reference outputs")
            for j in range(len(ids) // 3):
                a, b, cue = ids[3 * j : 3 * j + 3]
                z = logits[j * vocab : (j + 1) * vocab]
                if cue != 7 or min(z[a], z[b]) <= 0:
                    raise ValueError("invalid reference decision")
                predicted = overlap["contrast"](initial, end, a, b, "fisher_rao", encode)
                worst = max(worst, abs(predicted - math.log(z[a] / z[b])))
    if worst > fixture["TOL"]:
        raise ValueError("reference logits disagree with the selected chart")
    return worst


def evaluate(p, results):
    report, decisions = evaluate_ranked(p, results, archive_bytes(), FAMILIES)
    groups = report["groups"]
    effects = {}
    for mode in p["grids"]:
        effects[mode] = {
            family: (
                groups[family][mode + "_linked"]["odd_contrast_delta"]
                - groups[family][mode + "_decoy"]["odd_contrast_delta"]
            )
            for family in FAMILIES
        }
    report["linked_minus_decoy"] = effects
    report["interaction"] = {k: effects["projected"][k] - effects["plain"][k] for k in FAMILIES}
    report["decisions"] = decisions
    return report


def evaluate_ranked(p, results, archive, families, measure=None):
    rows = shield["features"](p, archive)
    branches = {"frozen": (None, None)}
    branches.update({name: (None, name) for name in p["guarded_steps"]})
    decisions = {}

    def encode(chart, token):
        stride = len(chart) // 2
        return tuple(
            chart[i] + shield["dot"](chart[i + 1 : i + stride], rows[token]) for i in (0, stride)
        )

    def check(p, results, arm):
        if arm in p["rank_requests"]:
            decisions[arm] = check_decision(p, results, arm, measure)
        else:
            shield["update_check"](p, results, arm, rows, encode)

    report = refine["evaluate"](p, results, branches, check)
    report["reference_error"] = check_references(p, results, branches, encode)
    overlap["score_groups"](p, report, families, branches, encode)
    return report, decisions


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
