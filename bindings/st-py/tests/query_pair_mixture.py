# SPDX-License-Identifier: AGPL-3.0-or-later
"""Calibrate a mixture of two frozen query readouts on stored synthetic prompts."""

import json
import math

from query_mass_distill import compact
from query_pair_binding import PAIRS, measure
from query_pair_commitment import other
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs

CONDITIONS = (0, 1, 2, 3, 4, -2)


def counts(j, n):
    assert n % 2 == 0 and j in CONDITIONS
    return [4-j]*(n//2) + [4+j]*(n//2)


def summary(rows, scores, j):
    metrics, _ = measure(rows, scores)
    extra = math.fsum(k * (s[row[-1]] - s[other(row)])
                      for k, row, s in zip(counts(j, len(rows)), rows, scores, strict=True))
    return dict(metrics, risk=metrics["nll"] + extra/(32*len(rows)))


def predictions(policy, batch, w, curves, fitted):
    rows, z, f, info = batch
    n = len(rows)
    t = info["affinity"]
    args = (n, z, PAIRS, f, w)
    weights = dict(first=0., second=1., half=.5, **fitted)
    # One application per distinct weight, including when a fit lands at an endpoint.
    cache = {}
    outputs = {}
    for key, weight in weights.items():
        if weight not in cache:
            logits = policy.mixed_binding_logits(*args, *curves, weight, second_coordinates=t)
            cache[weight] = compact(logits)
        outputs[key] = cache[weight]
    assert outputs["first"] == compact(policy.curved_binding_logits(*args, curves[0]))
    assert outputs["second"] == compact(policy.curved_binding_logits(*args, curves[1], coordinates=t))
    return outputs


def calibrate(policy, batch, w, curves):
    rows, z, f, info = batch
    fixed = predictions(policy, batch, w, curves, {})
    fits = {}
    for j in CONDITIONS:
        k = counts(j, len(rows))
        y = [other(row) if copy < count else row[-1]
             for copy in range(32) for row, count in zip(rows, k, strict=True)]
        assert len(y) == 16384 and sum(k) == len(y)//8
        u = policy.fit_pair_binding_mix(
            len(y), z*32, y, PAIRS, f*32, w, *curves,
            second_coordinates=info["affinity"]*32,
        )
        assert 0. <= u <= 1.
        risk = {name: summary(rows, scores, j)["risk"] for name, scores in fixed.items()}
        hard = "second" if risk["second"] < risk["first"] else "first"
        fits[str(j)] = dict(weight=u, hard=hard, calibration=risk)
    return dict(info, fixed={k: pack(v) for k, v in fixed.items()}, fits=fits)


def check(policy, batch, w, curves, fits):
    rows, _, _, info = batch
    weights = {key: obj["weight"] for key, obj in fits.items()}
    predictions_by_key = predictions(policy, batch, w, curves, weights)
    table = {}
    for key, obj in fits.items():
        arms = dict(first="first", second="second", half="half", fitted=key, hard=obj["hard"])
        table[key] = {k: summary(rows, predictions_by_key[arm], int(key)) for k, arm in arms.items()}
    return dict(info, logits={k: pack(v) for k, v in predictions_by_key.items()}, table=table)


def main():
    pins, inputs = read_inputs(__doc__, ("crossed",))
    previous = inputs.pop()
    assert previous["schema"] == "st.query_pair_crossed.v1"
    assert previous["source"] == {k: v for k, v in pins.items() if k != "crossed"}
    report = dict(schema="st.query_pair_mixture.v1", source=pins, orders=[])
    for record, prior in zip(frozen_parents(pins, *inputs), previous["orders"], strict=True):
        seed, parent, policy, rows, base, f, w, r = record
        assert prior["seed"] == seed and prior["parent"] == parent
        curves = [prior["fits"]["uniform"]["opposition"], prior["fits"]["source"]["affinity"]]
        assert curves[0][0] == curves[1][0] == r

        def panel(symbol, levels):
            ids = [i for i, row in enumerate(rows) if row[2] % 4 == symbol]
            assert len(ids) == 256
            return intervene(policy, rows, base, f, w, ids, levels)

        calibration = calibrate(policy, panel(1, (.25, .75)), w, curves)
        matched = check(policy, panel(3, (.25, .75)), w, curves, calibration["fits"])
        shifted = check(policy, panel(3, (.35, .65)), w, curves, calibration["fits"])
        report["orders"].append(dict(seed=seed, parent=parent, curves=curves,
                                     calibration=calibration, matched=matched, shifted=shifted))
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
