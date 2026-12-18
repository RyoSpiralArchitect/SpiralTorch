"""Compare angular SGD with and without training-triggered projective probes."""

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


def plan(archive, once=False):
    p = study["plan"](archive)
    starts = {
        "stalled": ("regrouped", 0.0),
        "near": ("regrouped", 1e-6),
        "tilted": ("shared", math.pi / 3),
        "aligned": ("shared", 0.0),
    }
    planes = {
        name + suffix: dict(map=chart, angle=angle, rate=2)
        for name, (chart, angle) in starts.items()
        for suffix in (("_auto",) if once else ("", "_auto"))
    }
    if once:
        p["once"] = True
    p.update(
        planes=planes,
        rates={k: p["rates"]["joint"] for k in planes},
        distances={k: p["distances"]["joint"] for k in planes},
        adaptive={name + "_auto": 0.25 for name in starts},
    )
    return p


def score(p, mode, r):
    plane = p["planes"][mode]
    radius = p["adaptive"].get(mode)
    step_count = p["steps"]
    reference, _ = oracle["reference"](p, mode)
    trajectory_error = max(error(v, r[k]) for k, v in reference.items())
    base = mode.removesuffix("_auto")
    stalled = base in ("stalled", "near")
    attempts, turns = [], []
    if radius:
        for i in range(step_count):
            count, minus, center, plus, angle = r["attempts"][5*i:5*i+5]
            if not count:
                if any((minus, center, plus, angle)):
                    raise ValueError("skipped trial must be empty")
                continue
            if count != len(p["windows"]) // 4 or angle not in (-radius, 0, radius):
                raise ValueError("trial does not match training batch or radius")
            attempts.append(i + 1)
            if angle:
                turns.append(i + 1)
            used = center if not angle else (minus if angle < 0 else plus)
            if used != r["trace"][i]:
                raise ValueError("partial computed at a different orientation")
    theta = plane["angle"] - plane["rate"] * math.fsum(r["angular"])
    theta += math.fsum(r.get("attempts", [])[4::5])
    start = array("f", p[plane["map"]]).tolist()
    rotation_error = max(
        error(r["initial"], study["rotated"](p, start, plane["angle"])),
        error(r["right"], study["rotated"](p, start, theta)),
    )
    gram_error = error(
        study["gram"](r["coords"], p["dimension"]),
        study["gram"](r["left_coords"], p["dimension"]),
    )
    cache_error = max(
        error(r["cached"], r["logits"]),
        error(r["branches"], [x for i, x in enumerate(r["mix"]) if i % 6 >= 4]),
    )
    stats = study["predictions"](p, r["logits"])
    gate_reset = study["predictions"](p, r["reset"])
    plane_reset = study["predictions"](p, r["unrotated"])
    passed = (
        max(trajectory_error, rotation_error, gram_error, cache_error) <= p["tolerance"]
        and r["left"] == array("f", p["shared"]).tolist()
        and turns == ([1] if stalled and radius else [])
        and (not p.get("once") or len(attempts) == 1)
        and gate_reset["pairs"] == 0
    )
    if stalled and not radius:
        passed &= stats["pairs"] == 0 and stats["correct"] <= len(p["answers"]) // 2
    else:
        passed &= stats["min_margin"] >= p["min_margin"] and r["trace"][-1] < r["trace"][0]
    if base != "aligned":
        passed &= plane_reset["pairs"] == 0
    else:
        passed &= plane_reset["min_margin"] >= p["min_margin"]
    return dict(
        **stats, passed=passed, theta=theta, attempts=attempts, turns=turns,
        forwards=step_count + 2 * len(attempts) + len(turns),
        backwards=step_count + len(turns),
        trajectory_error=trajectory_error, gram_error=gram_error,
        rotation_error=rotation_error, cache_error=cache_error,
        gate_reset=gate_reset, plane_reset=plane_reset,
    )


def evaluate(p, results):
    scores = {k: score(p, k, results[k]) for k in p["planes"]}
    differences = [
        f"{mode}:{field}" for mode in ("tilted", "aligned") if mode in results
        for field, values in results[mode].items()
        if values != results[mode + "_auto"][field]
    ]
    return dict(
        scores=scores, differences=differences, observations=results,
        passed=not differences and all(s["passed"] for s in scores.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument("--once", action="store_true",
                        help="adaptive arms only; switch to ordinary SGD after the first actual probe")
    parser.add_argument("--wasm", type=Path, action="append", default=[])
    args = parser.parse_args()
    archive = fixture["weights"]()
    p = plan(archive, args.once)
    if args.plan:
        if args.wasm:
            parser.error("--wasm requires --run")
        print(json.dumps(p))
    else:
        fixture["compare"](
            p, archive, args.wasm, study["routing"]["native"], evaluate, "metric_product_routing.cjs"
        )
