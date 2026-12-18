"""Can a product loss learn the complex pairing while preserving real distances?"""

import argparse
from array import array
import json
import math
from pathlib import Path
import runpy

distances = runpy.run_path(str(Path(__file__).with_name("metric_product_distances.py")))
routing = distances["routing"]
fixture = routing["fixture"]
error = fixture["error"]
predictions = fixture["predictions"]


def plan(archive):
    p = distances["projective_plan"](archive)
    tilt = math.pi / 3
    planes = dict(
        gate=dict(map="shared", angle=tilt, rate=0),
        plane=dict(map="shared", angle=tilt, rate=2),
        joint=dict(map="shared", angle=tilt, rate=2),
        mirror=dict(map="shared", angle=-tilt, rate=2),
        stationary=dict(map="regrouped", angle=0, rate=2),
    )
    p.update(
        planes=planes,
        axes=[1, 3],
        distances={k: p["distances"]["signed"] for k in planes},
        rates={k: [0, 0, 0 if k == "plane" else 4] for k in planes},
        steps=24,
    )
    return p


def rotated(p, params, angle):
    # Independent reference, not used to produce any training update.
    width = 1 + p["config"]["n_embd"]
    a, b = (axis * width for axis in p["axes"])
    c, s = math.cos(angle), math.sin(angle)
    expected = params.copy()
    for j in range(width):
        x, y = params[a + j], params[b + j]
        expected[a + j] = c * x - s * y
        expected[b + j] = s * x + c * y
    return expected


def gram(values, dimension):
    rows = [values[i : i + dimension] for i in range(0, len(values), dimension)]
    return [
        math.fsum(x * y for x, y in zip(a, b, strict=True))
        for a in rows for b in rows
    ]


def score(p, mode, r):
    plane = p["planes"][mode]
    n = len(p["answers"])
    if (
        len(r["mix"]) != 6 * n
        or len(r["coords"]) != 3 * n * p["dimension"]
        or len(r["trace"]) != p["steps"]
        or len(r["angular"]) != p["steps"]
        or not all(math.isfinite(v) for v in r["angular"] + r["trace"])
    ):
        raise ValueError("invalid observations")
    tol = p["tolerance"]
    stats = predictions(p, r["logits"])
    reset_gate = predictions(p, r["reset"])
    reset_plane = predictions(p, r["unrotated"])
    shared = array("f", p["shared"]).tolist()
    start = array("f", p[plane["map"]]).tolist()
    angle = plane["angle"] - plane["rate"] * math.fsum(r["angular"])
    rotation_error = max(
        error(r["initial"], rotated(p, start, plane["angle"])),
        error(r["right"], rotated(p, start, angle)),
    )
    gram_error = error(gram(r["coords"], p["dimension"]), gram(r["left_coords"], p["dimension"]))
    cache_error = max(
        error(r["cached"], r["logits"]),
        error(r["branches"], [v for i, v in enumerate(r["mix"]) if i % 6 >= 4]),
    )
    passed = (
        r["left"] == shared
        and rotation_error <= tol and gram_error <= tol and cache_error <= tol
        and reset_gate["pairs"] == reset_plane["pairs"] == 0
        and reset_gate["cue_delta"] <= tol
    )
    if mode in ("joint", "mirror"):
        passed &= (
            stats["min_margin"] >= p["min_margin"]
            and r["trace"][-1] < r["trace"][0]
            and abs(angle) < abs(plane["angle"])
        )
    else:
        passed &= stats["correct"] <= n // 2 and stats["pairs"] == 0
    if mode == "plane":
        passed &= not any(r["params"]) and r["initial"] != r["right"]
    if mode == "gate":
        passed &= r["initial"] == r["right"]
    if mode == "stationary":
        passed &= not any(r["angular"]) and r["initial"] == r["right"]
    return dict(
        **stats, angle=angle, rotation_error=rotation_error, gram_error=gram_error,
        cache_error=cache_error, reset_gate=reset_gate, reset_plane=reset_plane,
        passed=passed,
    )


def evaluate(p, results):
    scores = {k: score(p, k, results[k]) for k in p["planes"]}
    positive, negative = results["joint"], results["mirror"]
    symmetry_error = max(
        error(positive["angular"], [-g for g in negative["angular"]]),
        *(error(positive[k], negative[k]) for k in ("trace", "logits", "params", "mix")),
    )
    return dict(
        scores=scores, symmetry_error=symmetry_error,
        passed=symmetry_error <= p["tolerance"] and all(s["passed"] for s in scores.values()),
        observations=results,
    )


def main():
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
        return
    fixture["compare"](
        p, archive, args.wasm, routing["native"], evaluate, "metric_product_routing.cjs"
    )


if __name__ == "__main__":
    main()
