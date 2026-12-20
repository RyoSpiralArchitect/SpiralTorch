"""Compare fixed, initial and per-update product distances on the same tiny LM."""

import argparse
from array import array
import json
import math
from pathlib import Path
import runpy

study = runpy.run_path(str(Path(__file__).with_name("metric_product_distances.py")))
fixture = study["fixture"]
METRICS = ["poincare", "fisher_rao", "complex_projective"]


def plan(archive, projective=False):
    p = study["projective_plan" if projective else "plan"](archive)
    left, (_, gain) = p["distances"]["signed"]
    rates = p["rates"]["signed"]
    p.pop("regrouped", None)
    p["metrics"] = METRICS
    p["metric_search"] = {"initial": 1, "every": p["steps"]}
    p["distances"] = {
        mode: [left, [mode if mode in METRICS else METRICS[0], gain]]
        for mode in [*METRICS, *p["metric_search"]]
    }
    p["rates"] = {mode: rates for mode in p["distances"]}
    return p


def decisions(p, mode, r, fixed):
    n = p["metric_search"].get(mode, 0)
    rows = r.get("decisions", [])
    if len(rows) != 5 * n or len(r["trace"]) != p["steps"]:
        raise ValueError("incomplete metric search")
    incumbent = METRICS.index(p["distances"][mode][1][0])
    path = []
    forwards = p["steps"] - n
    for i in range(n):
        actual, work, *losses = rows[5*i:5*i+5]
        if not all(map(math.isfinite, losses)) or min(losses) < 0:
            raise ValueError("invalid candidate loss")
        if not i and losses != [fixed[k]["trace"][0] for k in METRICS]:
            raise ValueError("initial scores disagree with three separate products")
        order = [incumbent, *(k for k in range(3) if k != incumbent)]
        best = min(order, key=losses.__getitem__)
        guard = 8 * 2**-23 * max(1, losses[incumbent])
        if losses[incumbent] - losses[best] <= guard:
            best = incumbent
        if actual != best or r["trace"][i] != losses[best] or work != 3 + (best != order[-1]):
            raise ValueError("choice, training loss or work disagrees with measured scores")
        forwards += work
        path.append(METRICS[best])
        incumbent = best
    # Until the first switch the policy must equal the corresponding fixed run.
    if path:
        for i, key in enumerate(path):
            if key != path[0]:
                break
            if r["trace"][i] != fixed[key]["trace"][i]:
                raise ValueError("selected trajectory departed from the fixed control")
        if len(set(path)) == 1 and any(r[k] != v for k, v in fixed[path[0]].items()):
            raise ValueError("constant choice did not reproduce the fixed run")
    return path, forwards


def evaluate(p, results):
    if set(results) != set(p["distances"]):
        raise ValueError("missing or unexpected arm")
    scores = {}
    expected = array("f", p["shared"]).tolist()
    for mode, r in results.items():
        path, forwards = decisions(p, mode, r, results)
        if r["left"] != expected or r["right"] != expected or r["left_coords"] != r["coords"]:
            raise ValueError("selection must not change the frozen coordinates")
        if not all(math.isfinite(v) and v >= 0 for v in r["trace"]):
            raise ValueError("invalid training loss")
        read = [v for i, v in enumerate(r["mix"]) if i % 6 >= 4]
        delta = max(fixture["error"](r["cached"], r["logits"]), fixture["error"](read, r["branches"]))
        scores[mode] = dict(
            **fixture["predictions"](p, r["logits"]), cache_error=delta,
            choices=path, forwards=forwards, backwards=p["steps"],
            final_pre_update_loss=r["trace"][-1],
        )
    # This gate measures contract parity, not a required accuracy improvement.
    return dict(
        passed=all(s["cache_error"] <= p["tolerance"] for s in scores.values()),
        scores=scores, observations=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument("--projective", action="store_true")
    args = fixture["comparison_args"](parser, __file__)
    archive = fixture["weights"]()
    p = plan(archive, args.projective)
    if args.plan:
        print(json.dumps(p))
        return
    args.compare(
        p, archive, args.wasm, study["routing"]["native"], evaluate, "metric_product_routing.cjs"
    )


if __name__ == "__main__":
    main()
