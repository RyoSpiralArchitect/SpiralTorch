"""Compare policy fits against full and backward-matched fixed-distance runs."""

import argparse
from array import array
import json
import math
from pathlib import Path
import runpy

choice = runpy.run_path(str(Path(__file__).with_name("metric_product_choice.py")))
fixture = choice["fixture"]
METRICS = choice["METRICS"]


def plan(archive, projective=False):
    p = choice["plan"](archive, projective)
    p.pop("metric_search")
    distances, rates = p.pop("distances"), p.pop("rates")
    full = p["steps"]
    limits, fits, arms = {}, {}, {}
    for h in range(1, 6):
        # The winner keeps h steps. Charge the other two branches as well.
        for kind, retained in [("retained", full), ("budget", full - (len(METRICS) - 1) * h)]:
            if retained <= h:
                raise ValueError("need a continuation after selection")
            mode = f"{kind}_{h}"
            limits[mode], fits[mode] = retained, h
            arms[mode] = distances["initial"]
    for n in sorted(set(limits.values())):
        for metric in METRICS:
            limits[f"{metric}_{n}"] = n
            arms[f"{metric}_{n}"] = distances[metric]
    p.update(
        metric_fits=fits, update_limits=limits, distances=arms,
        rates={key: rates["initial"] for key in arms},
    )
    return p


def check_fit(p, results, mode):
    """Use only the independent training traces, not answers, to predict the choice."""
    h = p["metric_fits"][mode]
    branches = [results[f"{key}_{p['steps']}"]["trace"][:h + 1] for key in METRICS]
    last = [trace[-1] for trace in branches]
    winner = min(range(len(last)), key=last.__getitem__)
    if last[0] - last[winner] <= 8 * 2**-23 * max(1, last[0]):
        winner = 0
    forwards, backwards = len(last) * (h + 1), len(last) * h
    expected = [winner, forwards, backwards, *last, *(v for row in branches for v in row)]
    row = results[mode]
    if row["fit"] != expected:
        raise ValueError("independent branches disagree with fit trace, work or decision")
    retained = p["update_limits"][mode]
    control = results[f"{METRICS[winner]}_{retained}"]
    if {k: v for k, v in row.items() if k != "fit"} != control:
        raise ValueError("continued fit differs from a fresh fixed-distance run")
    extra = retained - h
    return METRICS[winner], forwards + extra, backwards + extra


def evaluate(p, results):
    if set(results) != set(p["update_limits"]):
        raise ValueError("incomplete or unexpected fit comparison")
    scores = {}
    frozen = array("f", p["shared"]).tolist()
    for mode, r in results.items():
        n = p["update_limits"][mode]
        if len(r["trace"]) != n or not all(math.isfinite(v) and v >= 0 for v in r["trace"]):
            raise ValueError("invalid training trajectory")
        if r["left"] != frozen or r["right"] != frozen or r["left_coords"] != r["coords"]:
            raise ValueError("fit changed frozen charts")
        if mode in p["metric_fits"]:
            metric, forwards, backwards = check_fit(p, results, mode)
        else:
            metric = p["distances"][mode][1][0]
            forwards = backwards = n
            if r["trace"] != results[f"{metric}_{p['steps']}"]["trace"][:n]:
                raise ValueError("fixed-distance control drift")
        read = [v for i, v in enumerate(r["mix"]) if i % 6 >= 4]
        delta = max(fixture["error"](r["cached"], r["logits"]), fixture["error"](read, r["branches"]))
        scores[mode] = dict(
            **fixture["predictions"](p, r["logits"]), cache_error=delta,
            metric=metric, retained=n, forwards=forwards, backwards=backwards,
        )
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
        p, archive, args.wasm, choice["study"]["routing"]["native"], evaluate, "metric_product_routing.cjs"
    )


if __name__ == "__main__":
    main()
