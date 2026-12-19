# SPDX-License-Identifier: AGPL-3.0-or-later
"""Calibrate conditional retention separately from the cue router."""

import json
from pathlib import Path

from query_mass_distill import compact
from query_pair_binding import PAIRS
from query_pair_commitment import other
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs
from query_pair_factorial import REGIMES, probabilities
from query_pair_router import controls, prototypes
from query_pair_support import score

LEVELS = dict(matched=(.25, .75), shifted=(.35, .65), near=(.325, .675),
              narrow=(.425, .575), high_in=(.25, .575), low_in=(.425, .75))


def fit(policy, batch, w, curves, centers, pooled, frozen):
    rows, z, f, info = batch
    assert len(rows) == 512 and all(row[2] % 4 == 1 for row in rows)
    axes = controls(batch, centers)
    t = info["affinity"]
    levels = [float(v >= .5) for v in t]
    targets = [row[-1] for row in rows]
    alternatives = [other(row) for row in rows]
    fits = {}
    for law in REGIMES:
        fits[law] = []
        for r, joint in enumerate(frozen[law]):
            prob = probabilities(axes, law, r)
            args = (len(rows), z, targets, alternatives, prob, PAIRS, f, w, *curves,
                    axes["cue"], pooled, joint)
            common = policy.fit_soft_pair_binding_retention(
                *args, [0.]*len(rows), second_coordinates=t,
            )
            split = policy.fit_soft_pair_binding_retention(
                *args, levels, second_coordinates=t,
            )
            assert common[0] == common[1]
            fits[law].append(dict(common=common, split=split))
    return dict(info, axes=axes, fits=fits)


def check(policy, batch, w, curves, centers, pooled, frozen, fits):
    rows, z, f, info = batch
    assert len(rows) == 512 and all(row[2] % 4 == 3 for row in rows)
    axes = controls(batch, centers)
    n = len(rows)
    t = info["affinity"]
    levels = [float(v >= .5) for v in t]
    cue = axes["cue"]

    def apply(route, endpoints):
        return compact(policy.routed_binding_mix_logits(
            n, z, PAIRS, f, w, *curves, route, endpoints, second_coordinates=t,
        ))

    base = apply(cue, pooled)
    table = {}
    for law in REGIMES:
        table[law] = []
        for r, joint in enumerate(frozen[law]):
            cell = fits[law][r]
            fractions = dict(common=cell["common"], split=cell["split"],
                             reversed=cell["split"][::-1])
            controls_by_arm = {
                name: policy.retained_binding_mix_weights(n, cue, pooled, joint, levels, ends)
                for name, ends in fractions.items()
            }
            controls_by_arm["triangle"] = policy.supported_binding_mix_weights(
                n, cue, pooled, joint, t, [.25, .75],
            )
            arms = {k: apply(v, [0., 1.]) for k, v in controls_by_arm.items()}
            arms["full"] = apply(cue, joint)
            p = probabilities(axes, law, r)
            metrics = {k: score(rows, v, p) for k, v in dict(arms, cue=base).items()}
            table[law].append(dict(metrics=metrics, weights=controls_by_arm,
                                   logits={k: pack(v) for k, v in arms.items()}))
    return dict(info, axes=axes, cue=pack(base), table=table)


def subset(rows, base, f, symbol):
    ids = [i for i, row in enumerate(rows) if row[2] % 4 == symbol]
    assert len(ids) == 256
    return tuple([data[i] for i in ids] for data in (rows, base, f))


def main():
    pins, inputs = read_inputs(__doc__, ("crossed", "factorial"))
    prior = inputs.pop()
    crossed = inputs.pop()
    assert prior["schema"] == "st.query_pair_factorial.v1"
    assert prior["source"] == {k: v for k, v in pins.items() if k != "factorial"}
    assert crossed["source"] == {k: v for k, v in prior["source"].items() if k != "crossed"}
    report = dict(schema="st.query_pair_retention.v1", source=pins, orders=[])
    jobs = []
    for record, old, expert in zip(frozen_parents(pins, *inputs), prior["orders"],
                                   crossed["orders"], strict=True):
        seed, parent, policy, rows, base, f, w, ref = record
        assert seed == old["seed"] == expert["seed"]
        assert parent == old["parent"] == expert["parent"]
        curves = [expert["fits"]["uniform"]["opposition"], expert["fits"]["source"]["affinity"]]
        assert old["curves"] == curves and curves[0][0] == curves[1][0] == ref
        centers = prototypes(rows, f)
        assert old["centers"] == [list(v) for v in centers]
        cal = old["calibration"]
        frozen = {law: [cell["joint"] for cell in cal["fits"][law]] for law in REGIMES}
        shared = (w, curves, centers, cal["cue"], frozen)
        train = subset(rows, base, f, 1)
        batch = intervene(policy, *train, w, list(range(256)), (.375, .625))
        result = fit(policy, batch, *shared)
        report["orders"].append(dict(seed=seed, parent=parent, calibration=result))
        jobs.append((policy, policy.checkpoint_with_id(), rows, base, f, shared))

    # Seal all fits before forming any check batch.
    with Path("retention-fits.json").open("x", encoding="ascii") as out:
        json.dump(report, out, allow_nan=False, separators=(",", ":"))
    for job, order in zip(jobs, report["orders"], strict=True):
        policy, pin, rows, base, f, shared = job
        ids = [i for i, row in enumerate(rows) if row[2] % 4 == 3]
        assert len(ids) == 256
        panels = {}
        for phase, levels in LEVELS.items():
            batch = intervene(policy, rows, base, f, shared[0], ids, levels)
            panels[phase] = check(policy, batch, *shared, order["calibration"]["fits"])
        order["panels"] = panels
        assert policy.checkpoint_with_id() == pin
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
