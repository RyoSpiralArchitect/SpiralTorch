"""Does the product choose a useful plane when the same map changes axes?"""

import argparse
from array import array
import json
import math
from pathlib import Path
import runpy

oracle = runpy.run_path(str(Path(__file__).with_name("metric_product_plane_reference.py")))
study = oracle["study"]
fixture = study["fixture"]
error = study["error"]


def plan(archive):
    p = study["plan"](archive)
    stride = 1 + p["config"]["n_embd"]
    real, odd, even = (p["shared"][i*stride:(i+1)*stride] for i in range(3))
    p["shared"] += [0.0] * (2 * stride)
    del p["regrouped"]
    planes, search = {}, {}
    for key, slot, tilt in [
        ("row2", 2, 0), ("row3", 3, 0), ("row4", 4, 0), ("row5", 5, 0),
        ("tilt", 5, math.pi / 6), ("aligned", 5, math.pi / 2),
    ]:
        rows = [[0.0] * stride for _ in range(6)]
        rows[0] = real
        rows[4 if slot == 2 else 2] = even
        rows[1] = [-math.sin(tilt) * x for x in odd]
        if key != "aligned":
            rows[slot] = [math.cos(tilt) * x for x in odd]
        p[key] = [v for row in rows for v in row]
        for suffix, budget in (("_fixed", 0), ("_select", 6)):
            planes[key + suffix] = dict(map=key, angle=0, rate=2)
            search[key + suffix] = budget
    p.update(
        planes=planes, dimension=6, search=search, trial_radius=0.25,
        rates={k: p["rates"]["joint"] for k in planes},
        distances={k: p["distances"]["joint"] for k in planes},
    )
    return p


def table(p, mode, axes, theta):
    # Unit input rows; the masked request occupies only real axis zero.
    # Its imaginary overlap reads axis one of the rotated key.
    rows = study["rotated"](dict(p, axes=axes), p[p["planes"][mode]["map"]], theta)
    r2 = p["radius"]**2 / 2
    (_, g), (_, h) = p["distances"][mode]
    result = []
    for token in range(6):
        i = 1 + 2 * token
        real = 1 + rows[i]
        imag = rows[i + 1 + p["config"]["n_embd"]]
        ball = math.acosh(1 + 4*r2*(1-real) / (1-r2)**2)**2
        chord = 1 - ((1 + r2*real)**2 + (r2*imag)**2) / (1+r2)**2
        result.append((ball * math.log1p(math.exp(g)), chord * math.log1p(math.exp(h))))
    return result


def predict_choice(p, mode):
    # Predict from the analytic decoder, never from client observations.
    def loss(axes, theta):
        values = table(p, mode, axes, theta)
        total = 0.0
        for i in range(0, len(p["windows"]), 4):
            row = p["windows"][i:i+4]
            z = oracle["read"](row, values, 0)
            total += math.log(math.fsum(map(math.exp, z))) - z[row[3]]
        return total / (len(p["windows"]) // 4)

    search = p["search"][mode]
    axes = [(1, 2), (1, 3), (1, 4), (1, 5), (3, 4), (3, 5)] if search else [tuple(p["axes"])]
    radius = p["trial_radius"]
    h = 1e-4
    center = loss(axes[0], 0)
    guard = 8 * 2**-23 * max(1, abs(center))
    slopes = {a: (loss(a, h) - loss(a, -h)) / (2*h) for a in axes}
    best = max(axes, key=lambda a: abs(slopes[a]))
    turn = 0
    details = [0] * 5
    if radius * abs(slopes[best]) <= guard:
        endpoints = {a: (loss(a, -radius), loss(a, radius)) for a in axes}
        eligible = [a for a in axes if center - max(endpoints[a]) > guard]
        if eligible:
            best = min(eligible, key=lambda a: min(endpoints[a]))
            turn = radius if endpoints[best][1] <= endpoints[best][0] else -radius
        minus, plus = endpoints[best]
        details = [len(p["windows"]) // 4, minus, center, plus, turn]
    return [*best, len(axes), slopes[best] if search else 0, *details]


def score(p, mode, r):
    expected = predict_choice(p, mode)
    axes = expected[:2]
    trial = dict(axes=axes, radius=p["trial_radius"])
    predictions, _ = oracle["reference"](
        dict(p, axes=axes, probes={mode: trial}), mode,
        expected_turn=expected[-1], trial_step=1 if expected[4] else None,
        table_at=lambda theta: table(p, mode, axes, theta),
    )
    if expected[4]:
        if error(predictions.pop("probe_losses"), expected[5:8]) > p["tolerance"]:
            raise ValueError("the two scalar calculations disagree on the initial trial")
    trajectory_error = max(error(v, r[k]) for k, v in predictions.items())
    choice_error = error(expected, r["selected"])
    _, _, candidates, _, count, minus, center, plus, angle = r["selected"]
    if count and r["trace"][0] != (center if angle == 0 else (minus if angle < 0 else plus)):
        raise ValueError("the first gradient was not refreshed at the selected orientation")
    plane = p["planes"][mode]
    theta = angle - plane["rate"] * math.fsum(r["angular"])
    start = array("f", p[plane["map"]]).tolist()
    rotation_error = error(r["right"], study["rotated"](dict(p, axes=axes), start, theta))
    gram_error = error(study["gram"](r["coords"], 6), study["gram"](r["left_coords"], 6))
    cache_error = max(
        error(r["cached"], r["logits"]),
        error(r["branches"], [x for i, x in enumerate(r["mix"]) if i % 6 >= 4]),
    )
    stats = study["predictions"](p, r["logits"])
    reset = study["predictions"](p, r["reset"])
    passed = (
        max(choice_error, trajectory_error, rotation_error, gram_error, cache_error) <= p["tolerance"]
        and r["initial"] == start and r["left"] == array("f", p["shared"]).tolist()
        and reset["pairs"] == 0
    )
    if p["search"][mode] or plane["map"] in ("aligned", "row3"):
        passed &= stats["min_margin"] >= p["min_margin"]
    elif plane["map"].startswith("row"):
        passed &= stats["correct"] <= 6 and stats["pairs"] == 0
    return dict(
        **stats, passed=passed, predicted=expected, choice_error=choice_error,
        trajectory_error=trajectory_error, rotation_error=rotation_error,
        cache_error=cache_error, gram_error=gram_error, gate_reset=reset,
        forwards=p["steps"] + (2*candidates if count else 0) + int(bool(angle)),
        backwards=p["steps"] + int(bool(angle)),
    )


def evaluate(p, results):
    scores = {k: score(p, k, results[k]) for k in p["planes"]}
    invariant_error = max(
        error(results["row3_select"][field], results[other][field])
        for other in ("row3_fixed", "row2_select", "row4_select", "row5_select")
        for field in ("trace", "angular", "logits", "mix", "params")
    )
    return dict(
        scores=scores, observations=results, invariant_error=invariant_error,
        passed=invariant_error <= p["tolerance"] and all(s["passed"] for s in scores.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument("--wasm", type=Path, action="append", default=[])
    args = parser.parse_args()
    archive = fixture["weights"]()
    p = plan(archive)
    if args.plan:
        if args.wasm:
            parser.error("--wasm requires --run")
        print(json.dumps(p))
    else:
        fixture["compare"](
            p, archive, args.wasm, study["routing"]["native"], evaluate, "metric_product_routing.cjs"
        )
