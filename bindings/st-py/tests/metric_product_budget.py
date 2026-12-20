"""Compare total policy budgets against fixed horizons on synthetic batches."""

import argparse
import json
from pathlib import Path
import runpy

race = runpy.run_path(str(Path(__file__).with_name("metric_product_race.py")))
fixture = race["fixture"]
METRICS = race["METRICS"]


def plan(archive, projective=False, scale=1.0):
    p = race["plan"](archive, projective, scale)
    for field in ("distances", "rates", "update_limits"):
        p[field]["dynamic"] = p[field]["race_5"]
    p["policy_budgets"] = {"dynamic": p["steps"]}
    return p


def schedule(curves, budget):
    """Independent replay from fixed training CE traces, not probe answers."""
    updates = [0] * len(curves)
    live = list(range(len(curves)))
    leader = 0
    horizons = []
    for t in range(9):
        h = min(8, t + (budget - sum(updates)) // len(live))
        horizons.append(h)
        losses = {i: curves[i][t] for i in live}
        if 0 < t < h:
            ref = losses[leader]
            guard = 8 * 2**-23 * max(1, abs(ref))
            live = [
                i for i in live
                if losses[i] - ref <= (h - t) * max(0, curves[i][t - 1] - losses[i]) + guard
            ]
        first = live[0]
        leader = min(live, key=losses.__getitem__)
        if losses[first] - losses[leader] <= 8 * 2**-23 * max(1, abs(losses[first])):
            leader = first
        if t == h or len(live) == 1:
            return leader, updates, horizons
        for i in live:
            updates[i] += 1
    raise ValueError("did not stop at the comparison cap")


def evaluate(p, results):
    controls = {k: v for k, v in results.items() if k != "dynamic"}
    limits = {k: v for k, v in p["update_limits"].items() if k != "dynamic"}
    report = race["evaluate"](dict(p, update_limits=limits), controls)
    budget = p["steps"]
    curves = [controls[f"{m}_{budget}"]["trace"] for m in METRICS]
    i, updates, horizons = schedule(curves, budget)
    n = updates[i] + budget - sum(updates)
    reused = updates[i] < horizons[-1]
    forwards = budget + len(curves) - int(reused)
    trace = [ce for c, u in zip(curves, updates, strict=True) for ce in c[:u + 1]]
    expected = [
        i, forwards, budget, int(reused), *updates, *horizons, *trace, *curves[i][updates[i]:n],
    ]
    control = f"{METRICS[i]}_{n}"
    if results.get("dynamic") != dict(controls[control], allocation=expected):
        raise ValueError("budget schedule, work, trace or continued model differs from control")
    scores = report["scores"]
    scores["dynamic"] = dict(
        scores[control], forwards=forwards, backwards=budget, updates=updates,
        horizons=horizons, retained=n, reused_endpoint=reused,
    )
    return dict(passed=report["passed"], scores=scores, observations=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument("--projective", action="store_true")
    parser.add_argument("--scale", type=float, choices=(0.5, 1, 2), default=1.0)
    args = fixture["comparison_args"](parser, __file__)
    archive = fixture["weights"]()
    p = plan(archive, args.projective, args.scale)
    if args.plan:
        print(json.dumps(p))
        return
    args.compare(
        p, archive, args.wasm, race["fit"]["choice"]["study"]["routing"]["native"], evaluate,
        "metric_product_routing.cjs",
    )


if __name__ == "__main__":
    main()
