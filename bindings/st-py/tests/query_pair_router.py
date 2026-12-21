# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline cue-router check on frozen synthetic binding features and scores."""

import json
import math
from collections import Counter

from query_mass_distill import compact
from query_pair_binding import PAIRS, measure
from query_pair_commitment import other
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs

LAWS = ("linked", "reversed", "null")


def prototypes(rows, features):
    def one(cue):
        bank = {tuple(f[:24]) for row, f in zip(rows, features, strict=True)
                if row[2] % 2 == 0 and row[1] == cue}
        assert len(bank) == 1
        return bank.pop()

    pair = one(136), one(137)
    assert pair[0] != pair[1]
    return pair


def coordinate(q, centers):
    left, right = (math.dist(q, center)**2 for center in centers)
    return left / (left + right)


def controls(batch, centers):
    rows, _, f, _ = batch
    assert len(rows) == 512 and len(f) == 52 * len(rows)
    route = [coordinate(f[i:i+24], centers) for i in range(0, len(f), 52)]
    nuisance = [float((row[2]-8)//4 % 2) for row in rows]
    assert route == [row[1]-136 for row in rows]
    for i in (0, 256):
        counts = Counter(zip(route[i:i+256], nuisance[i:i+256], strict=True))
        assert counts == {(a, b): 64 for a in range(2) for b in range(2)}
    return dict(cue=route, nuisance=nuisance)


def flips(rows, law):
    def j(cue):
        return {"linked": 2*(cue-136), "reversed": 2*(137-cue), "null": 1}[law]

    k = [2 + (-1 if i < 256 else 1)*j(row[1]) for i, row in enumerate(rows)]
    assert sum(k[:256]) == 256 and sum(k[256:]) == 768
    return k


def calibrate(policy, batch, w, curves, centers):
    rows, z, f, info = batch
    axes = controls(batch, centers)
    kwargs = dict(second_coordinates=info["affinity"]*16)
    fits = {}
    for law in LAWS:
        counts = flips(rows, law)
        y = [other(row) if copy < count else row[-1]
             for copy in range(16) for row, count in zip(rows, counts, strict=True)]
        args = (len(y), z*16, y, PAIRS, f*16, w, *curves)
        scalar = policy.fit_pair_binding_mix(*args, **kwargs)
        routed = {k: policy.fit_pair_binding_router(*args, v*16, **kwargs)
                  for k, v in axes.items()}
        fits[law] = dict(scalar=scalar, **routed)
    return dict(info, axes=axes, fits=fits)


def check(policy, batch, w, curves, centers, fits):
    rows, z, f, info = batch
    axes = controls(batch, centers)
    args = (len(rows), z, PAIRS, f, w, *curves)
    kwargs = dict(second_coordinates=info["affinity"])
    table = {}
    for law, fit in fits.items():
        counts = flips(rows, law)
        arms = {}

        def record(key, logits):
            scores = compact(logits)
            metrics, _ = measure(rows, scores)
            extra = math.fsum(k * (s[row[-1]] - s[other(row)])
                              for k, row, s in zip(counts, rows, scores, strict=True))
            risk = metrics["nll"] + extra/(16*len(rows))
            arms[key] = dict(logits=pack(scores), risk=risk, **metrics)

        record("scalar", policy.mixed_binding_logits(*args, fit["scalar"], **kwargs))
        for key, route in axes.items():
            record(key, policy.routed_binding_mix_logits(*args, route, fit[key], **kwargs))
        swap = [1-v for v in axes["cue"]]
        record("swapped", policy.routed_binding_mix_logits(*args, swap, fit["cue"], **kwargs))
        table[law] = arms
    return dict(info, axes=axes, table=table)


def main():
    pins, inputs = read_inputs(__doc__, ("crossed",))
    previous = inputs.pop()
    assert previous["schema"] == "st.query_pair_crossed.v1"
    assert previous["source"] == {k: v for k, v in pins.items() if k != "crossed"}
    report = dict(schema="st.query_pair_router.v1", source=pins, orders=[])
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
        calibration = calibrate(policy, panel(1, (.25, .75)), w, curves, centers)
        matched = check(policy, panel(3, (.25, .75)), w, curves, centers, calibration["fits"])
        shifted = check(policy, panel(3, (.35, .65)), w, curves, centers, calibration["fits"])
        report["orders"].append(dict(seed=seed, parent=parent, curves=curves, centers=centers,
                                     calibration=calibration, matched=matched, shifted=shifted))
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
