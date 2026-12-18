"""Eight chart-first updates: fixed tangent rates vs a measured descent ray."""

import argparse
from array import array
import json
import math
from pathlib import Path
import runpy

tangent = runpy.run_path(str(Path(__file__).with_name("metric_product_tangent.py")))
study = tangent["study"]
fixture = study["fixture"]
error = study["error"]


def plan(archive):
    p = tangent["plan"](archive)
    del p["search"], p["tangent"]
    planes, rays = {}, {}
    for key in p["support"]:
        for name, rate in (("fixed", 2), ("fast", 8), ("search", None)):
            mode = key + "_" + name
            # Explicit, common nonstationary seed; no plane selection in this study.
            planes[mode] = dict(map=key, angle=p["trial_radius"], rate=rate)
            rays[mode] = dict(radius=0.25, search=rate is None)
    p.update(
        planes=planes, rays=rays, steps=8,
        rates={k: p["rates"]["one_single"] for k in planes},
        distances={k: p["distances"]["one_single"] for k in planes},
    )
    return p


def reference(p, mode):
    initial, loss, outputs = tangent["decoder"](p, mode)
    plane, ray = p["planes"][mode], p["rays"][mode]
    radius = ray["radius"]
    start = tangent["turn"](initial, p["axes"], plane["angle"])
    frame = start
    slope, eps = 0.0, 1e-4
    trace, rays, slopes, angular = [], [], [], []
    passes = []

    def grad(state):
        def at(axes, h):
            return loss(tangent["turn"](state, axes, h), slope)

        return [(at(ab, eps) - at(ab, -eps)) / (2 * eps) for ab in tangent["AXES"]]

    for _ in range(p["steps"]):
        g = grad(frame)
        norm = math.hypot(*g)
        center = loss(frame, slope)
        lengths, losses, frames = [0.0], [center], [frame]

        def sample(t):
            trial = tangent["transport"](frame, [-t * x / norm for x in g]) if norm else frame
            lengths.append(t)
            frames.append(trial)
            losses.append(loss(trial, slope))

        selected = 0
        if not ray["search"]:
            sample(min(radius, plane["rate"] * norm))
            selected = 1
        else:
            guard = 8 * 2**-23 * max(1, abs(center))
            if norm * radius > guard:
                sample(radius)
                # Independent scalar quadratic fit; compare the actual CE at candidates.
                curvature = 2 * ((losses[1] - center) / radius + norm) / radius
                if curvature > norm / radius:
                    t = norm / curvature
                    if min(losses) - (center - norm * t / 2) > guard:
                        sample(t)
                best = min(range(len(losses)), key=losses.__getitem__)
                if center - losses[best] > guard:
                    selected = best
        frame = frames[selected]
        if ray["search"]:
            replay = len(lengths) == 3 and selected == 1
            passes.extend([len(lengths) + replay, 1 + (selected > 0)])
        pad = [0] * (3 - len(lengths))
        rays.extend([len(lengths), selected, norm, *lengths, *pad, *losses, *pad])
        trace.append(losses[selected])
        fresh = grad(frame)
        slopes.extend(fresh)
        angular.append(fresh[tangent["AXES"].index(tuple(p["axes"]))])
        dw = (loss(frame, slope + eps) - loss(frame, slope - eps)) / (2 * eps)
        slope -= p["rates"][mode][2] * dw
    return dict(
        trace=trace, rays=rays, slopes=slopes, angular=angular,
        **({"passes": passes} if ray["search"] else {}),
        **outputs(frame, slope, start),
    )


def work(p, mode, r):
    # All rows include the original loss, even if a trial was skipped.
    lengths = []
    forward = backward = 0
    uphill = interior = 0
    for i, current in enumerate(r["trace"]):
        row = r["rays"][9*i:9*i+9]
        count, index, norm = row[:3]
        if count not in (1, 2, 3) or index not in range(count) or norm < 0:
            raise ValueError("invalid ray decision")
        distances, losses = row[3:3+count], row[6:6+count]
        if distances[0] != 0 or losses[index] != current:
            raise ValueError("refreshed loss differs from selected proposal")
        if p["rays"][mode]["search"]:
            guard = 8 * 2**-23 * max(1, abs(losses[0]))
            best = min(range(count), key=losses.__getitem__)
            if index != (best if losses[0] - losses[best] > guard else 0):
                raise ValueError("search did not honor the measured decrease")
            f, b = r["passes"][2*i:2*i+2]
            replay = 0 < index < count - 1
            if f != count + replay or b != 1 + (index > 0):
                raise ValueError("unexpected tangent search work")
            interior += index == 2
        else:
            # The fixed-rate control explicitly requests two complete gradients.
            f, b = 2, 2
        forward += f
        backward += b
        uphill += current > losses[0]
        lengths.append(distances[index])
    return dict(
        forwards=forward, backwards=backward, uphill=uphill, interior=interior,
        path=math.fsum(lengths), moved=sum(d > 0 for d in lengths),
    )


def evaluate(p, results):
    scores = {}
    for mode, plane in p["planes"].items():
        r = results[mode]
        expected = reference(p, mode)
        trajectory_error = max(error(v, r[k]) for k, v in expected.items())
        checks = work(p, mode, r)
        key = plane["map"]
        if r["rays"][6] != results[key + "_fixed"]["rays"][6]:
            raise ValueError("different initial training objectives")
        start = study["rotated"](p, array("f", p[key]).tolist(), plane["angle"])
        if len(r["coords"]) != 18 * len(p["prompts"]) or len(r["left_coords"]) != len(r["coords"]):
            raise ValueError("invalid chart shape")
        gram_error = error(study["gram"](r["coords"], 6), study["gram"](r["left_coords"], 6))
        cache_error = max(
            error(r["cached"], r["logits"]),
            error(r["branches"], [v for i, v in enumerate(r["mix"]) if i % 6 >= 4]),
        )
        stats = study["predictions"](p, r["logits"])
        gate_reset = study["predictions"](p, r["reset"])
        chart_reset = study["predictions"](p, r["unrotated"])
        passed = (
            max(trajectory_error, gram_error, cache_error, error(start, r["initial"])) <= p["tolerance"]
            and r["left"] == array("f", p["shared"]).tolist()
            and gate_reset["pairs"] == chart_reset["pairs"] == 0
            and gate_reset["cue_delta"] <= p["tolerance"]
        )
        scores[mode] = dict(
            **stats, **checks, passed=passed, trajectory_error=trajectory_error,
            gram_error=gram_error, cache_error=cache_error, gate_reset=gate_reset,
            chart_reset=chart_reset, clears_margin=stats["min_margin"] >= p["min_margin"],
        )
    return dict(
        scores=scores, observations=results, passed=all(s["passed"] for s in scores.values()),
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
