"""Can a signed Q gate select a distance when both charts are identical?"""

import argparse
from array import array
import itertools
import json
import math
from pathlib import Path
import runpy

routing = runpy.run_path(str(Path(__file__).with_name("metric_product_routing.py")))
fixture = routing["fixture"]
error = fixture["error"]
predictions = fixture["predictions"]


def plan(archive):
    base = fixture["plan"](archive)
    train, test = [], []
    for a, b in itertools.permutations(range(6), 2):
        if a % 2 == b % 2:
            continue
        split = test if a // 2 == b // 2 else train
        even, odd = (b, a) if a % 2 else (a, b)
        split.extend([[a, b, 6, even], [a, b, 7, odd]])

    # Tokens occupy disjoint signed pairs in the tied decoder. Even IDs
    # are nearer the origin, odd IDs are constant logits (uniform softmax).
    stride = 1 + base["config"]["n_embd"]
    shared = [0.0] * (2 * stride)
    for i, amplitude in enumerate([0.225, 0.575, 0.25, 0.625, 0.275, 0.675]):
        shared[1 + 2 * i] = amplitude
        shared[stride + 1 + 2 * i] = amplitude if i % 2 else -amplitude
    # Keep the same gain contrast in both homogeneous controls. Swapping
    # factors moves the whole (distance, gain) pair.
    ball = ["poincare", 0.0]
    fisher = ["fisher_rao", 24.0]
    distances = dict(
        poincare=[ball, ["poincare", 24.0]],
        fisher=[["fisher_rao", 0.0], fisher],
        offset=[ball, fisher],
        energy=[ball, fisher],
        signed=[ball, fisher],
        swapped=[fisher, ball],
    )
    rates = {k: [0, 0, 1] for k in distances}
    rates["offset"] = [0, 1, 0]
    rates["energy"] = [0, 1, 1]
    return dict(
        config=base["config"],
        sha256=base["sha256"],
        shared=shared,
        distances=distances,
        rates=rates,
        masked_tokens=[6, 7],
        radius=0.9,
        raw_gain=0.0,
        decay=0.5,
        steps=16,
        min_margin=0.1,
        tolerance=fixture["TOL"],
        windows=[x for row in train for x in row],
        labels=[x for row in train for x in [-100, -100, -100, row[-1]]],
        prompts=[row[:3] for row in test],
        answers=[row[-1] for row in test],
    )


def projective_plan(archive):
    p = plan(archive)
    stride = 1 + p["config"]["n_embd"]
    # Unit inputs before the ball map. The masked cue sees the intercept
    # alone. Even and odd keys differ in the real and imaginary overlap.
    rows = [[0.0] * stride for _ in range(4)]
    rows[0][0] = 1.0
    for token, real in enumerate((0.46, 0.385, 0.47, 0.395, 0.48, 0.405)):
        i = 1 + 2 * token
        rows[0][i] = real - 1.0
        rows[1 if token % 2 else 2][i] = math.sqrt(1 - real**2)
    # Exchange the imaginary axes: identical real Gram matrix, but no
    # key has imaginary overlap with the cue. No extra training.
    ball = ["poincare", -0.5]
    rays = ["complex_projective", 5.5]
    distances = dict(
        poincare=[ball, [ball[0], rays[1]]],
        projective=[[rays[0], ball[1]], rays],
        offset=[ball, rays],
        energy=[ball, rays],
        signed=[ball, rays],
        swapped=[rays, ball],
    )
    rates = {k: [0, 0, 4] for k in distances}
    rates["offset"] = [0, 4, 0]
    rates["energy"] = [0, 4, 4]
    p.update(
        dimension=4,
        shared=list(itertools.chain.from_iterable(rows)),
        regrouped=[v for j in (0, 3, 2, 1) for v in rows[j]],
        distances=distances,
        rates=rates,
    )
    return p


def score(p, mode, r):
    n = len(p["answers"])
    dim = p.get("dimension", 2)
    if (
        len(r["mix"]) != 6 * n
        or len(r["coords"]) != 3 * dim * n
        or len(r["trace"]) != p["steps"]
    ):
        raise ValueError("unexpected observations")
    expected = array("f", p["shared"]).tolist()
    if (
        r["left"] != expected
        or r["right"] != expected
        or r["left_coords"] != r["coords"]
    ):
        raise ValueError("expected identical frozen charts")
    coords = r["coords"]
    if "regrouped" in p:
        radius = p["radius"] / math.sqrt(2)
        cue = [radius, 0.0, 0.0, 0.0]
        for i in range(0, len(coords), dim):
            point = coords[i : i + dim]
            if abs(math.hypot(*point) - radius) > p["tolerance"]:
                raise ValueError("expected equal chart norms")
            if (i // dim) % 3 == 2 and error(point, cue) > p["tolerance"]:
                raise ValueError("expected the common intercept for both cues")
    elif any(v != 0 for i, v in enumerate(coords) if i % 6 >= 4):
        raise ValueError("instruction coordinates must be zero")
    read = [v for i, v in enumerate(r["mix"]) if i % 6 >= 4]
    delta = max(error(r["cached"], r["logits"]), error(read, r["branches"]))
    stats = predictions(p, r["logits"])
    reset = predictions(p, r["reset"])
    tol = p["tolerance"]
    passed = delta <= tol and reset["cue_delta"] <= tol and reset["pairs"] == 0
    if mode in ("signed", "swapped"):
        passed &= (
            stats["min_margin"] >= p["min_margin"] and r["trace"][-1] < r["trace"][0]
        )
        passed &= all(
            (v > 0.5) == ((i % 2 == 0) == (mode == "signed"))
            for i, v in enumerate(read[::2])
        )
    else:
        passed &= stats["correct"] <= n // 2 and stats["pairs"] == 0
        if mode in ("offset", "energy"):
            passed &= stats["cue_delta"] <= tol
    if mode == "signed" and "regrouped" in p:
        control = predictions(p, r["regrouped"])
        passed &= error(r["mix"], r["regrouped_mix"]) <= tol
        passed &= control["correct"] == n // 2 and control["pairs"] == 0
        # Both distances should now rank the even key first, for both cues.
        even = {**p, "answers": [p["answers"][i & ~1] for i in range(n)]}
        passed &= predictions(even, r["regrouped"])["correct"] == n
        stats["regrouped"] = control
    return dict(
        **stats,
        reset=reset,
        left_weights=[read[0], read[2]],
        cache_error=delta,
        passed=passed,
    )


def evaluate(p, results):
    scores = {mode: score(p, mode, results[mode]) for mode in p["distances"]}
    x, y = results["signed"], results["swapped"]
    swap_error = max(
        error(x["logits"], y["logits"]),
        error(x["trace"], y["trace"]),
        error(x["mix"], [y["mix"][i ^ 1] for i in range(len(y["mix"]))]),
        error(x["params"], [-v for v in y["params"]]),
    )
    return dict(
        scores=scores,
        swap_error=swap_error,
        passed=swap_error <= p["tolerance"]
        and all(s["passed"] for s in scores.values()),
        observations=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument("--projective", action="store_true",
                        help="use equal-norm complex charts and an axis-pairing control")
    parser.add_argument("--wasm", type=Path, action="append", default=[])
    args = parser.parse_args()
    archive = fixture["weights"]()
    p = projective_plan(archive) if args.projective else plan(archive)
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
