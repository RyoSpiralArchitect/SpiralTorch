"""Can one training-only, two-sided probe leave a stationary pairing?"""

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
predictions = study["predictions"]


def plan(archive):
    p = study["plan"](archive)
    modes = ("shadow", "kick", "plane", "joint", "reverse", "late")
    probes = {
        k: dict(
            step=p["steps"] if k == "late" else 1,
            axes=[3, 1] if k == "reverse" else [1, 3],
            radius=0.25,
            apply=k != "shadow",
        )
        for k in modes
    }
    p.update(
        probes=probes,
        distances={k: p["distances"]["stationary"] for k in modes},
        rates={k: [0, 0, 0 if k == "plane" else 4] for k in modes},
        planes={
            k: dict(map="regrouped", angle=0, rate=0 if k == "kick" else 2)
            for k in modes
        },
    )
    return p


def score(p, mode, r):
    trial = p["probes"][mode]
    tol = p["tolerance"]
    minus, center, plus, angle, curvature, count = r["probe"]
    if not all(map(math.isfinite, r["probe"])):
        raise ValueError("nonfinite probe")
    radius = trial["radius"]
    if curvature != ((minus - center) + (plus - center)) / radius**2:
        raise ValueError("second difference does not match the recorded losses")
    # These are predictions for this synthetic geometry, not an optimizer.
    # In particular the delayed probe is expected to reject both endpoints.
    expected = 0.0 if mode == "late" else (-radius if mode == "reverse" else radius)
    turn = radius if mode not in ("shadow", "late") else 0.0
    reference, _ = oracle["reference"](
        p, mode, trial_step=trial["step"], expected_turn=turn
    )
    trial_error = error(reference.pop("probe_losses"), [minus, center, plus])
    trajectory_error = max(error(v, r[k]) for k, v in reference.items())
    used_loss = center if not turn else (plus if expected > 0 else minus)
    passed = (
        trial_error <= tol and trajectory_error <= tol
        and count == len(p["windows"]) // 4
        and angle == expected
        and used_loss == r["trace"][trial["step"] - 1]
        and (curvature > 0 if mode == "late" else curvature < 0)
    )

    # Compare against a rotation of the original map, not an unrestricted fit.
    initial = array("f", p["regrouped"]).tolist()
    theta = turn - p["planes"][mode]["rate"] * math.fsum(r["angular"])
    rotation_error = error(study["rotated"](p, initial, theta), r["right"])
    gram_error = error(
        study["gram"](r["coords"], p["dimension"]),
        study["gram"](r["left_coords"], p["dimension"]),
    )
    cache_error = max(
        error(r["cached"], r["logits"]),
        error(r["branches"], [v for i, v in enumerate(r["mix"]) if i % 6 >= 4]),
    )
    passed &= (
        r["initial"] == initial and r["left"] == array("f", p["shared"]).tolist()
        and max(rotation_error, gram_error, cache_error) <= tol
    )
    stats = predictions(p, r["logits"])
    gate_reset = predictions(p, r["reset"])
    plane_reset = predictions(p, r["unrotated"])
    passed &= gate_reset["pairs"] == plane_reset["pairs"] == 0
    if mode in ("joint", "reverse"):
        passed &= stats["min_margin"] >= p["min_margin"] and r["trace"][-1] < center
    else:
        passed &= stats["pairs"] == 0 and stats["correct"] <= len(p["answers"]) // 2
    return dict(
        **stats, passed=passed, theta=theta, angular_curvature=curvature,
        trial_error=trial_error, trajectory_error=trajectory_error,
        gram_error=gram_error, rotation_error=rotation_error, cache_error=cache_error,
        gate_reset=gate_reset, plane_reset=plane_reset,
    )


def evaluate(p, results):
    scores = {k: score(p, k, results[k]) for k in p["probes"]}
    differences = [
        f"{a}/{b}:{field}"
        for a, b in (("shadow", "late"), ("joint", "reverse"))
        for field in results[a]
        if field != "probe" and results[a][field] != results[b][field]
    ]
    return dict(
        scores=scores, passed=not differences and all(s["passed"] for s in scores.values()),
        differences=differences,
        observations=results,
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
