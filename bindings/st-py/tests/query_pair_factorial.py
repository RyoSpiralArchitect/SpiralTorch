# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross each frozen synthetic query read with an external context bit."""

import json
import math
import time

from query_mass_distill import compact
from query_pair_binding import PAIRS, measure
from query_pair_commitment import other
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs
from query_pair_router import controls, prototypes

REGIMES = ("strong", "mild", "balanced")


def probabilities(axes, regime, context):
    def strength(bit):
        if regime == "pooled":
            return .5
        if regime == "mild":
            return (1 + context) / 3
        if regime == "balanced":
            return context ^ int(bit)
        assert regime == "strong"
        return context

    return [(1 + (-1 if i < 256 else 1)*strength(bit))/8
            for i, bit in enumerate(axes["nuisance"])]


def calibrate(policy, batch, w, curves, centers, hard_first):
    rows, z, f, info = batch
    n = len(rows)
    axes = controls(batch, centers)
    cue = axes["cue"]
    constant = [0.]*n
    t = info["affinity"]
    y = [row[-1] for row in rows]
    alt = [other(row) for row in rows]
    pooled = probabilities(axes, "pooled", 0)

    def soft(probs, axis):
        return policy.fit_soft_pair_binding_router(
            n, z, y, alt, probs, PAIRS, f, w, *curves, axis, second_coordinates=t,
        )

    # Compare one soft fit to the equivalent hard-label distribution. Prepare
    # both inputs before timing, without forwarding the model again.
    expanded = [j if k < p*16 else i for k in range(16)
                for i, j, p in zip(y, alt, pooled, strict=True)]
    hard_args = (16*n, z*16, expanded, PAIRS, f*16, w, *curves, cue*16)
    repeated_t = t*16
    timing = {}
    endpoints = {}
    for mode in (("hard", "soft") if hard_first else ("soft", "hard")):
        start = time.perf_counter_ns()
        if mode == "hard":
            result = policy.fit_pair_binding_router(*hard_args, second_coordinates=repeated_t)
        else:
            result = soft(pooled, cue)
        timing[mode] = time.perf_counter_ns() - start
        endpoints[mode] = result
    assert math.dist(endpoints["soft"], endpoints["hard"]) <= 1e-8
    global_fit = soft(pooled, constant)
    assert global_fit[0] == global_fit[1]
    fits = {}
    for regime in REGIMES:
        fits[regime] = []
        for context in (0, 1):
            p = probabilities(axes, regime, context)
            by_context = soft(p, constant)
            assert by_context[0] == by_context[1]
            fits[regime].append(dict(context=by_context[0], joint=soft(p, cue)))
    return dict(info, axes=axes, fits=fits, scalar=global_fit[0], cue=endpoints["soft"],
                replicated=endpoints["hard"], timing_ns=timing, hard_first=hard_first)


def check(policy, batch, w, curves, centers, calibration):
    rows, z, f, info = batch
    axes = controls(batch, centers)
    args = (len(rows), z, PAIRS, f, w, *curves)
    kwargs = dict(second_coordinates=info["affinity"])

    def apply(arm):
        if isinstance(arm, float):
            return compact(policy.mixed_binding_logits(*args, arm, **kwargs))
        return compact(policy.routed_binding_mix_logits(*args, axes["cue"], arm, **kwargs))

    def metrics(values, p):
        scores, _ = measure(rows, values)
        correction = math.fsum(x*(v[r[-1]]-v[other(r)])
                               for x, v, r in zip(p, values, rows, strict=True))
        return dict(scores, risk=scores["nll"] + correction/len(rows))

    table = {}
    outputs = {key: apply(calibration[key]) for key in ("scalar", "cue")}
    for regime, fits in calibration["fits"].items():
        table[regime] = []
        for i, fit in enumerate(fits):
            for name in ("context", "joint"):
                outputs[f"{regime}_{i}_{name}"] = apply(fit[name])
        for i in (0, 1):
            p = probabilities(axes, regime, i)
            names = dict(scalar="scalar", cue="cue", context=f"{regime}_{i}_context",
                         joint=f"{regime}_{i}_joint", swapped=f"{regime}_{1-i}_joint")
            table[regime].append({k: metrics(outputs[v], p) for k, v in names.items()})
    return dict(info, axes=axes, table=table, logits={k: pack(v) for k, v in outputs.items()})


def main():
    pins, inputs = read_inputs(__doc__, ("crossed",))
    previous = inputs.pop()
    assert previous["schema"] == "st.query_pair_crossed.v1"
    assert previous["source"] == {k: v for k, v in pins.items() if k != "crossed"}
    report = dict(schema="st.query_pair_factorial.v1", source=pins, orders=[])
    for record, prior in zip(frozen_parents(pins, *inputs), previous["orders"], strict=True):
        seed, parent, policy, rows, base, f, w, r = record
        assert prior["seed"] == seed and prior["parent"] == parent
        curves = [prior["fits"]["uniform"]["opposition"], prior["fits"]["source"]["affinity"]]
        assert curves[0][0] == curves[1][0] == r

        def panel(symbol, levels):
            ids = [i for i, row in enumerate(rows) if row[2] % 4 == symbol]
            assert len(ids) == 256
            return intervene(policy, rows, base, f, w, ids, levels)

        centers = prototypes(rows, f)
        calibration = calibrate(policy, panel(1, (.25, .75)), w, curves, centers, len(report['orders']) % 2 == 0)
        matched = check(policy, panel(3, (.25, .75)), w, curves, centers, calibration)
        shifted = check(policy, panel(3, (.35, .65)), w, curves, centers, calibration)
        report["orders"].append(dict(seed=seed, parent=parent, curves=curves, centers=centers,
                                     calibration=calibration, matched=matched, shifted=shifted))
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
