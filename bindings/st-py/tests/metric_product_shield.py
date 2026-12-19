"""Cross two unlabeled anchor sets with disjoint probe symbols and matched steps."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
import struct

overlap = runpy.run_path(str(Path(__file__).with_name("metric_product_overlap.py")))
refine = overlap["refine"]
views = overlap["views"]
fixture = overlap["fixture"]
f32 = overlap["f32"]
ROLES = overlap["ROLES"]
TOL = fixture["TOL"]
FAMILIES = ("aligned", "orthogonal", "family_a", "family_b")
# Two calibration blocks, then four disjoint probe blocks.
VIEWS = [
    (-0.6, (5, 3, 0, 4, 1, 2)),
    (-0.6, (2, 4, 3, 1, 5, 0)),
    (0.6, ROLES),
    (0.0, ROLES),
    (-0.6, ROLES),
    (-0.6, ROLES),
]
LINKS = {4: (0, 0.6), 5: (1, 0.6)}
CUES = (12, 13, 22, 23)


def archive_bytes():
    return fixture["weights"](
        cue_variants=views["AMPLITUDES"],
        distractors=views["DISTRACTORS"],
        value_views=VIEWS,
        value_links=LINKS,
    )


def linked_plan(archive, blocks, links, scales, first_probe, cues):
    """Match the initial affine chart inputs independently of feature sharing."""
    p = refine["plan"](archive)
    d = fixture["D"]
    width = d + 12 * len(blocks)
    first = overlap["FIRST"]
    p["config"].update(n_embd=width, vocab_size=first + 6 * len(blocks))

    def widen(w):
        return [r + [0.0] * (width - d) for r in (w[: d + 1], w[d + 1 :])]

    p["maps"] = [a + b for a, b in map(widen, p["maps"])]
    x, y = widen(p["shared"])
    old = p["prompts"]
    p.update(prompts=[], answers=[])
    for group, ((rho, roles), targets) in enumerate(zip(blocks, scales, strict=True)):
        if targets is None:
            continue
        share = links.get(group, (None, 0))[1]
        scale = math.sqrt(1 - rho**2 - share**2)
        for offset, role in enumerate(roles):
            # Anchor-private axes start with zero slope. Only the probe's
            # own residual needs to compensate the initial shared feature.
            i = d + 1 + 2 * (6 * group + offset)
            for row, sign in ((x, 1), (y, 1 if role % 2 else -1)):
                target = sign * targets[role]
                row[i] = (target - rho * row[1 + 2 * role]) / scale
        if group < first_probe:
            continue
        start = first + 6 * group
        for u, v, cue in old:
            if cue not in cues:
                continue
            lhs, rhs = start + roles.index(u), start + roles.index(v)
            odd = views["AMPLITUDES"][cue - 8] > 0
            p["prompts"].append([lhs, rhs, cue])
            p["answers"].append(lhs if u % 2 == odd else rhs)
    p["shared"] = x + y
    return p


def plan(archive):
    p = linked_plan(archive, VIEWS, LINKS, [None] * 2 + [overlap["AMPLITUDES"]] * 4, 2, CUES)
    first = overlap["FIRST"]
    a = list(range(first, first + 6))
    b = list(range(first + 6, first + 12))
    step = p["refine_radius"]
    p.update(reference_ids=a + b, families=list(FAMILIES))
    # The protected steps have full parameter length. The unprotected
    # controls match their component in the training feature subspace.
    p["guarded_steps"] = {
        "plain": [step, []],
        "short": [step * 0.8, []],
        "protect_a": [step, a],
        "protect_b": [step, b],
        "joint_short": [step * 0.8 / math.sqrt(1 + 0.6**2), []],
        "joint": [step, a + b],
    }
    return p


def features(p, raw=None):
    if raw is None:
        raw = archive_bytes()
    if hashlib.sha256(raw).hexdigest() != p["sha256"]:
        raise ValueError("unexpected embedding archive")
    n = struct.unpack_from("<Q", raw)[0]
    table = json.loads(raw[8 : 8 + n])["wte.weight"]
    a, b = table["data_offsets"]
    width = p["config"]["n_embd"]
    rows = list(struct.iter_unpack(f"<{width}f", raw[8 + n + a : 8 + n + b]))
    if table["shape"] != [len(rows), width] or len(rows) != p["config"]["vocab_size"]:
        raise ValueError("invalid feature table")
    return rows


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def project(row, anchors):
    """Solve (X X^T) c = X g directly, independently of Rust's Gram-Schmidt."""
    if not anchors:
        return row
    gram = [[dot(x, y) for y in anchors] + [dot(x, row)] for x in anchors]
    # The twelve constructed reference rows are independent and well conditioned.
    for j in range(len(gram)):
        pivot = gram[j][j]
        if pivot <= 1e-8:
            raise ValueError("singular anchor set")
        gram[j] = [x / pivot for x in gram[j]]
        for k, r in enumerate(gram):
            if k != j:
                gram[k] = [x - r[j] * y for x, y in zip(r, gram[j], strict=True)]
    coeffs = [r[-1] for r in gram]
    return [
        g - dot(coeffs, col)
        for g, col in zip(row, zip(*anchors, strict=True), strict=True)
    ]


def update_check(p, results, arm, rows, encode):
    radius, refs = p["guarded_steps"][arm]
    step = results[arm + "/update"]
    metric, norm, applied, before, trial, direct, end, count = step["stats"]
    rank, drift, work = step["protection"]
    if metric != p["metrics"].index("fisher_rao") or count != 1 or rank != len(refs):
        raise ValueError("wrong expert, update count or protection rank")
    if results["frozen/cue7"]["metric"] != [metric] * len(p["answers"]):
        raise ValueError("expected a registered Fisher-Rao distance")
    if applied != int(before - trial > 8 * 2**-23 * max(1, abs(before))):
        raise ValueError("unexpected CE decision")
    if (before, trial if applied else before) != (direct, end):
        raise ValueError("training loss mismatch")
    plain = results["plain/update"]
    initial = list(map(f32, p["shared"]))
    grad = step["gradients"]
    if (
        step["initial"] != initial
        or len(grad) != len(initial)
        or grad != plain["gradients"]
        or before != plain["stats"][3]
    ):
        raise ValueError("branches do not share the starting state")
    stride = len(initial) // 2
    if any(g for i, g in enumerate(grad) if i % stride > 12):
        raise ValueError("raw gradient reached unseen features")
    direction = []
    for i in (0, stride):
        direction.extend(
            [0.0, *project(grad[i + 1 : i + stride], [rows[k] for k in refs])]
        )
    length = math.sqrt(dot(direction, direction))
    if not math.isclose(length, norm, rel_tol=1e-9) or work != 1 + int(length > 0):
        raise ValueError("wrong projected norm or work")
    proposal = [
        f32(x - radius * g / length) if length else x
        for x, g in zip(initial, direction, strict=True)
    ]
    error = fixture["error"]
    if error(step["final"], proposal if applied else initial) > 2e-7:
        raise ValueError("incorrect projected slope step")
    ids = p["reference_ids"]
    for field, w in [("reference_before", initial), ("reference_after", step["final"])]:
        expected = []
        for token in ids:
            x, y = encode(w, token)
            scale = f32(p["radius"]) / math.sqrt(1 + x * x + y * y)
            expected.extend([scale * x, scale * y])
        if error(step[field], expected) > TOL:
            raise ValueError("inconsistent anchor coordinates")
    if not 0 <= drift <= 8 * 2**-23 or (not refs and drift != 0):
        raise ValueError("invalid proposal drift")
    observed = max(
        (
            abs(a - b)
            for i, (a, b) in enumerate(
                zip(step["reference_before"], step["reference_after"], strict=True)
            )
            if ids[i // 2] in refs
        ),
        default=0,
    )
    if observed != (drift if applied else 0):
        raise ValueError("anchor moved outside reported drift")


def evaluate(p, results):
    rows = features(p)

    def encode(chart, token):
        width = len(chart) // 2
        return tuple(
            chart[i] + dot(chart[i + 1 : i + width], rows[token]) for i in (0, width)
        )

    branches = {"frozen": (None, None)}
    branches.update({name: (None, name) for name in p["guarded_steps"]})

    def check(p, results, arm):
        update_check(p, results, arm, rows, encode)

    report = refine["evaluate"](p, results, branches, check)
    overlap["score_groups"](p, report, FAMILIES, branches, encode)
    groups = report["groups"]

    def delta(family, arm):
        return groups[family][arm]["odd_contrast_delta"]

    report["matched_shield_effect"] = (
        delta("family_a", "protect_a")
        - delta("family_a", "protect_b")
        + delta("family_b", "protect_b")
        - delta("family_b", "protect_a")
    ) / 2
    report["joint_minus_short"] = {
        family: delta(family, "joint") - delta(family, "joint_short")
        for family in FAMILIES
    }
    return report


def native(p, archive):
    return views["near"]["native"](
        {k: v for k, v in p.items() if k != "answers"}, archive
    )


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
    args.compare(p, archive, args.wasm, native, evaluate, "metric_product_nearby.cjs")


if __name__ == "__main__":
    main()
