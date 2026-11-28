"""Rebuild the direction/reach decision from saved training logits, without an ML runtime."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import struct

ROOT = Path(__file__).resolve().parent
ARMS = ("shared", "learned", "mirror", "local")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stored_f32(x):
    return (
        type(x) in (int, float)
        and math.isfinite(x)
        and abs(x) <= float.fromhex("0x1.fffffep+127")
        and struct.unpack("<f", struct.pack("<f", x))[0] == x
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def direction(start, stop):
    if start > 0:
        return "initially_positive"
    if stop > 0:
        return "crossed"
    if stop > start:
        return "right_short"
    return "wrong_way" if stop < start else "flat"


def checked(trial, frame, radius, target):
    require(trial["frame_id"] == digest(canonical(frame)), "frame mismatch")
    rows = trial["scores"]
    require(
        set(rows) == set(ARMS)
        and all(
            len(pair) == 2
            and all(len(z) == 2 and all(stored_f32(x) for x in z) for z in pair)
            for pair in rows.values()
        ),
        "invalid scored pair",
    )
    margins = {a: [Fraction(x) - Fraction(y) for x, y in rows[a]] for a in ARMS}
    weak = int(margins["shared"][1] < margins["shared"][0])
    require(trial["weak"] == weak, "not the initially weaker lane")
    p = trial["proposal"]
    ids = frame[2:] if weak == 0 else frame[2:][::-1]
    require(
        p["schema"] == "spiraltorch.role_cue_margin_proposal.v1"
        and p["tokens"] == ids
        and p["before_logits"] == rows["shared"][weak]
        and p["after_logits"] == rows["local"][weak],
        "proposal/inference mismatch",
    )
    require(
        p["target_margin"] == target and p["max_distance"] == radius,
        "wrong margin or radius",
    )
    g, c = p["role_gradient"], p["candidate_role"]
    require(
        len(g) == len(c) == 3
        and all(math.isfinite(x) for x in g)
        and all(stored_f32(x) for x in c),
        "bad candidate/derivative",
    )
    n = math.hypot(*g)
    length = math.hypot(*c)
    require(
        sum(Fraction(x) ** 2 for x in c) <= Fraction(radius) ** 2,
        "stored f32 candidate exceeds budget",
    )
    start = margins["shared"][weak]
    stop = margins["local"][weak]
    expected = dict(
        gradient_l2=n,
        distance=length,
        linear_budget_gain=radius * n,
        linear_gain=math.fsum(x * y for x, y in zip(g, c)),
        before_margin=float(start),
        after_margin=float(stop),
        measured_gain=float(stop - start),
    )
    require(
        all(
            math.isclose(p[k], v, rel_tol=4e-15, abs_tol=0.0)
            for k, v in expected.items()
        ),
        "wrong proposal arithmetic",
    )
    require(p["meets_target"] is (stop >= target), "wrong proposal target status")
    return dict(
        start=start,
        weak=weak,
        margins=margins,
        budget=Fraction(p["linear_budget_gain"]),
    )


def summarize(items):
    failing = [r for r in items if r["start"] <= 0]
    budgets = [float(r["budget"] / -r["start"]) for r in failing if r["start"] < 0]
    arms = {}
    for a in ARMS:
        changes = Counter(
            dict.fromkeys(
                ("wrong_way", "flat", "right_short", "crossed", "initially_positive"), 0
            )
        )
        gains = []
        for r in items:
            stop = r["margins"][a][r["weak"]]
            changes[direction(r["start"], stop)] += 1
            gains.append(float(stop - r["start"]))
        arms[a] = dict(
            direction=dict(changes),
            both_correct=sum(min(r["margins"][a]) > 0 for r in items),
            mean_change_initial_weak=math.fsum(gains) / len(gains),
        )
    return dict(
        frames=len(items),
        initially_failing=len(failing),
        arms=arms,
        linear_budget_cannot_cross=sum(r["start"] + r["budget"] <= 0 for r in failing),
        median_linear_budget_fraction_of_deficit=median(budgets) if budgets else None,
    )


def audit():
    plan_raw = (ROOT / "role-margin-plan.json").read_bytes()
    inputs_raw = (ROOT / "role-margin-train.json").read_bytes()
    raw = (ROOT / "role-margin-results.json").read_bytes()
    plan, data, run = map(json.loads, (plan_raw, inputs_raw, raw))
    require(
        digest(inputs_raw) == plan["training_extract_sha256"]
        and digest(plan_raw) == run["plan_sha256"]
        and digest(canonical(data)) == run["training_id"]
        and len(data["folds"]) == len(run["folds"]) == 3,
        "source mismatch",
    )
    summaries, all_items = [], []
    for src, fold in zip(data["folds"], run["folds"]):
        radius = math.hypot(*src["learned"])
        require(
            fold["radius"] == radius and len(src["train"]) == len(fold["trials"]) == 36,
            "incorrect matched distance or frame count",
        )
        items = [
            checked(t, f, radius, plan["target_margin"])
            for t, f in zip(fold["trials"], src["train"])
        ]
        summaries.append(summarize(items))
        all_items.extend(items)
    n = len(all_items)
    work = dict(
        folds=len(summaries),
        pairs=n,
        prepared_prefixes=2 * n,
        inference_logits=2 * n * len(ARMS),
        one_lane_proposals=n,
        training_updates=0,
        test_prefixes=0,
    )
    require(work == plan["budget"] == run["counts"], "work mismatch")

    def balance(s):
        d = s["arms"]["learned"]["direction"]
        return d["right_short"] + d["crossed"] - d["wrong_way"]

    orientation = (
        "aligned"
        if all(balance(s) > 0 for s in summaries)
        else "opposed"
        if all(balance(s) < 0 for s in summaries)
        else "mixed"
    )
    return dict(
        schema="spiraltorch.role_margin_training_probe_summary.v1",
        result_sha256=digest(raw),
        counts=work,
        folds=summaries,
        pooled=summarize(all_items),
        predominant_learned_direction=orientation,
        linear_budget_insufficient_majority_every_fold=all(
            2 * s["linear_budget_cannot_cross"] > s["initially_failing"]
            for s in summaries
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False)
    if args.output is None:
        print(result)
    else:
        with args.output.open("x") as f:
            print(result, file=f)
