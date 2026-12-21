"""Backward-matched policy races with independent per-distance controls."""

import argparse
import json
from pathlib import Path
import runpy

fit = runpy.run_path(str(Path(__file__).with_name("metric_product_fit.py")))
fixture = fit["fixture"]
METRICS = fit["METRICS"]


def plan(archive, projective=False, scale=1.0):
    p = fit["plan"](archive, projective)
    h_max = 5
    k = len(METRICS)
    full = p["steps"]
    if scale not in (0.5, 1, 2) or full < k * h_max:
        raise ValueError("invalid race schedule")
    limits, arms, races, exhaustive = {}, {}, {}, {}
    for h in range(1, h_max + 1):
        a, b = f"budget_{h}", f"race_{h}"
        exhaustive[a] = races[b] = h
        limits[a] = full - (k - 1) * h
        # For a race the runner subtracts actual discarded updates.
        limits[b] = full
        arms[a] = arms[b] = p["distances"][a]
    for n in range(full - (k - 1) * h_max, full + 1):
        for metric in METRICS:
            limits[f"{metric}_{n}"] = n
            arms[f"{metric}_{n}"] = p["distances"][f"{metric}_{full}"]
    slope = p["rates"]["budget_1"][2] * scale
    p.update(
        metric_fits=exhaustive, metric_races=races, update_limits=limits, distances=arms,
        rates={key: [0, 0, slope] for key in arms}, slope_scale=scale,
    )
    return p


def replay(curves, h):
    """Predict visits from independently trained trajectories, never evaluation answers."""
    alive = list(range(len(curves)))
    updates = [h] * len(curves)
    leader = 0
    for t in range(h + 1):
        losses = [c[t] for c in curves]
        if 0 < t < h:
            ref = losses[leader]
            guard = 8 * 2**-23 * max(1, abs(ref))
            for i in list(alive):
                gain = max(0, curves[i][t - 1] - losses[i])
                if losses[i] - ref > (h - t) * gain + guard:
                    updates[i] = t
                    alive.remove(i)
        first = alive[0]
        leader = min(alive, key=losses.__getitem__)
        if losses[first] - losses[leader] <= 8 * 2**-23 * max(1, abs(losses[first])):
            leader = first
    return leader, updates


def evaluate(p, results):
    races = p["metric_races"]
    if results.keys() != p["update_limits"].keys():
        raise ValueError("unexpected race arms")
    fixed = {k: v for k, v in results.items() if k not in races}
    limits = {k: p["update_limits"][k] for k in fixed}
    report = fit["evaluate"](dict(p, update_limits=limits), fixed)
    scores = report["scores"]
    curves = [fixed[f"{m}_{p['steps']}"]["trace"] for m in METRICS]
    for mode, h in races.items():
        i, updates = replay(curves, h)
        backward = sum(updates)
        trace = [v for c, n in zip(curves, updates, strict=True) for v in c[:n + 1]]
        row = results[mode]
        if row["race"] != [i, len(trace), backward, *updates, *trace]:
            raise ValueError("race decision, work or branch trajectory differs from replay")
        extra = p["steps"] - backward
        n = h + extra
        control = f"{METRICS[i]}_{n}"
        if {k: v for k, v in row.items() if k != "race"} != fixed[control]:
            raise ValueError("continued race differs from the independent winner")
        full = scores[f"budget_{h}"]
        work = (len(trace) + extra, backward + extra)
        if work != (full["forwards"], full["backwards"]):
            raise ValueError("unmatched update budget")
        # A late reversal is possible: report misses rather than gating on wins.
        scores[mode] = dict(
            scores[control], forwards=work[0], backwards=work[1], updates=updates,
            matches_full=METRICS[i] == full["metric"], saved=n - full["retained"],
            search_regret=curves[i][h] - min(c[h] for c in curves),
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
        p, archive, args.wasm, fit["choice"]["study"]["routing"]["native"], evaluate,
        "metric_product_routing.cjs",
    )


if __name__ == "__main__":
    main()
