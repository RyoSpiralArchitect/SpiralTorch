"""Compare single-plane and horizontal SGD with distributed key features."""

import argparse
from array import array
import json
import math
from pathlib import Path
import runpy

selection = runpy.run_path(str(Path(__file__).with_name("metric_product_selection.py")))
oracle = selection["oracle"]
study = selection["study"]
fixture = study["fixture"]
error = study["error"]
AXES = ((1, 2), (1, 3), (1, 4), (1, 5), (3, 4), (3, 5))


def plan(archive):
    p = selection["plan"](archive)
    stride = p["config"]["n_embd"] + 1
    base = p.pop("row3")
    for key in ("row2", "row4", "row5", "tilt", "aligned"):
        del p[key]
    planes, rotations, support = {}, {}, {}
    for n, key in enumerate(("one", "two", "three"), 1):
        # Keep the real Gram matrix fixed; spread the odd-key feature over rows 3:6.
        weights = [1 / math.sqrt(n)] * n + [0.0] * (3 - n)
        support[key] = weights
        p[key] = base[:3 * stride] + [
            w * x for w in weights for x in base[3 * stride:4 * stride]
        ]
        for method in ("single", "joint", "capped"):
            name = f"{key}_{method}"
            planes[name] = dict(map=key, angle=0, rate=2)
            rotations[name] = dict(
                joint=method != "single", limit=0.25,
                cap_from=f"{key}_single" if method == "capped" else None,
            )
    p.update(
        planes=planes, tangent=rotations, support=support,
        search={k: len(AXES) for k in planes},
        rates={k: p["rates"]["row3_select"] for k in planes},
        distances={k: p["distances"]["row3_select"] for k in planes},
    )
    return p


def turn(frame, axes, angle):
    a, b = axes
    c, s = math.cos(angle), math.sin(angle)
    out = [x.copy() for x in frame]
    for x in out:
        x[a], x[b] = c * x[a] - s * x[b], s * x[a] + c * x[b]
    return out


def transport(frame, step):
    # Act on each of three basis vectors, without constructing a matrix.
    def apply(x):
        y = [0.0] * 6
        for (a, b), d in zip(AXES, step, strict=True):
            for i, j, t in ((a, b, d / 2), (a - 1, b ^ 1, (-1)**b * d / 2)):
                y[i] -= t * x[j]
                y[j] += t * x[i]
        return y

    out = [x.copy() for x in frame]
    for x, total in zip(frame, out, strict=True):
        term = x
        for k in range(1, 16):
            term = [t / k for t in apply(term)]
            for j, t in enumerate(term):
                total[j] += t
    return out


def decoder(p, mode):
    key = p["planes"][mode]["map"]
    (_, g), (_, h) = p["distances"][mode]
    r2 = p["radius"]**2 / 2
    initial = [[1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, *p["support"][key]]]
    rows = [p["windows"][i:i+4] for i in range(0, len(p["windows"]), 4)]

    def table(frame):
        # Real overlaps are invariant. Only imaginary overlaps need the moving frame.
        q, even, odd = frame
        penalties = []
        for token in range(6):
            v = odd if token % 2 else even
            imag = sum(q[i]*v[i+1] - q[i+1]*v[i] for i in (0, 2, 4))
            real = 1 + p["shared"][1 + 2 * token]
            ball = math.acosh(1 + 4*r2*(1-real) / (1-r2)**2)**2
            chord = 1 - ((1 + r2*real)**2 + (r2*imag)**2 * (1-real**2)) / (1+r2)**2
            penalties.append((ball * math.log1p(math.exp(g)), chord * math.log1p(math.exp(h))))
        return penalties

    def loss(frame, slope):
        values = table(frame)
        total = 0.0
        for row in rows:
            z = oracle["read"](row, values, slope)
            total += math.log(math.fsum(map(math.exp, z))) - z[row[3]]
        return total / len(rows)

    def outputs(frame, slope, start):
        def predict(state, w):
            values = table(state)
            return [v for row in p["prompts"] for v in oracle["read"](row, values, w)]

        mix = []
        for _, _, cue in p["prompts"]:
            a = oracle["FEATURE"] if cue == 7 else -oracle["FEATURE"]
            weight = 1 / (1 + math.exp(-slope * a))
            mix.extend([0.5, 0.5, 0.5, 0.5, weight, 1 - weight])
        stride = p["config"]["n_embd"] + 1
        q, even, odd = frame
        right = [
            q[i] * p["shared"][j] + even[i] * p["shared"][2*stride+j] + odd[i] * p["shared"][stride+j]
            for i in range(6) for j in range(stride)
        ]
        return dict(
            right=right, params=[0, slope] + [0] * (stride - 2), mix=mix,
            logits=predict(frame, slope), reset=predict(frame, 0), unrotated=predict(start, slope),
        )

    return initial, loss, outputs


def reference(p, mode, controls):
    initial, loss, outputs = decoder(p, mode)
    plane = p["planes"][mode]
    rotation = p["tangent"][mode]
    choice = selection["predict_choice"](p, mode)
    axes = tuple(choice[:2])
    frame = turn(initial, axes, choice[-1])
    slope, eps = 0.0, 1e-4
    trace, angular, slopes, limits = [], [], [], []
    for i in range(p["steps"]):
        trace.append(loss(frame, slope))
        dw = (loss(frame, slope + eps) - loss(frame, slope - eps)) / (2 * eps)
        # Ordinary rotations and their horizontal lifts have equal loss derivatives.
        grad = [
            (loss(turn(frame, ab, eps), slope) - loss(turn(frame, ab, -eps), slope))
            / (2 * eps) for ab in AXES
        ]
        slopes.extend(grad)
        angular.append(grad[AXES.index(axes)])
        slope -= p["rates"][mode][2] * dw
        rate = plane["rate"]
        if not rotation["joint"]:
            frame = turn(frame, axes, -rate * angular[-1])
            continue
        limit = rotation["limit"]
        if rotation["cap_from"]:
            single = controls[rotation["cap_from"]]["angular"][i]
            limit = min(limit, rate * abs(single))
        limits.append(limit)
        step = [-rate * x for x in grad]
        norm = math.hypot(*step)
        scale = min(1, limit / norm) if norm else 1
        frame = transport(frame, [x * scale for x in step])

    expected = dict(
        selected=choice, trace=trace, angular=angular, slopes=slopes,
        **outputs(frame, slope, initial),
    )
    if limits:
        expected["limits"] = limits
    return expected


def evaluate(p, results):
    controls, scores = {}, {}
    tol = p["tolerance"]
    for mode, plane in p["planes"].items():
        r = results[mode]
        expected = reference(p, mode, controls)
        controls[mode] = expected
        trajectory_error = max(error(v, r[k]) for k, v in expected.items())
        key = plane["map"]
        single = results[key + "_single"]
        if r["selected"] != single["selected"] or r["trace"][0] != single["trace"][0]:
            raise ValueError("the arms did not share the same initial trial")
        if len(r["coords"]) != len(r["left_coords"]) or len(r["coords"]) != 18 * len(p["prompts"]):
            raise ValueError("wrong chart shape")
        gram_error = error(study["gram"](r["coords"], 6), study["gram"](r["left_coords"], 6))
        cache_error = max(
            error(r["cached"], r["logits"]),
            error(r["branches"], [v for i, v in enumerate(r["mix"]) if i % 6 >= 4]),
        )
        rotation = p["tangent"][mode]
        rate = plane["rate"]
        # Requested horizontal lengths after clipping, excluding the common initial trial.
        lengths = [rate * abs(v) for v in single["angular"]]
        if rotation["joint"]:
            limits = [rotation["limit"]] * p["steps"]
            if rotation["cap_from"]:
                limits = [min(limit, d) for limit, d in zip(limits, lengths, strict=True)]
            if limits != r["limits"]:
                raise ValueError("unexpected step budget")
            lengths = [
                min(limit, rate * math.hypot(*r["slopes"][6*i:6*i+6]))
                for i, limit in enumerate(limits)
            ]
        stats = study["predictions"](p, r["logits"])
        gate_reset = study["predictions"](p, r["reset"])
        plane_reset = study["predictions"](p, r["unrotated"])
        passed = (
            max(trajectory_error, gram_error, cache_error) <= tol
            and r["initial"] == array("f", p[key]).tolist()
            and r["left"] == array("f", p["shared"]).tolist()
            and gate_reset["pairs"] == plane_reset["pairs"] == 0
            and gate_reset["cue_delta"] <= tol
        )
        scores[mode] = dict(
            **stats, passed=passed, trajectory_error=trajectory_error, gram_error=gram_error,
            cache_error=cache_error, path=math.fsum(lengths), gate_reset=gate_reset,
            plane_reset=plane_reset, clears_margin=stats["min_margin"] >= p["min_margin"],
        )
    # In one direction the lifts have equivalent predictions, not identical affine rows.
    one_error = max(
        error(results["one_single"][k], results[other][k])
        for k in ("trace", "logits", "mix") for other in ("one_joint", "one_capped")
    )
    return dict(
        scores=scores, observations=results, one_error=one_error,
        passed=one_error <= tol and all(s["passed"] for s in scores.values()),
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
