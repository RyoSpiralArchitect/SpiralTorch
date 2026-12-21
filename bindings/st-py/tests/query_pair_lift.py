# SPDX-License-Identifier: AGPL-3.0-or-later
"""Calibrate residual gain beyond two frozen experts, with and without a spread gate."""

import json
from pathlib import Path

from query_mass_distill import compact
from query_pair_binding import PAIRS
from query_pair_commitment import other
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, read_inputs
from query_pair_focus import CAP, UNIT
from query_pair_radial import SPAN
from query_pair_router import prototypes
from query_pair_spread import LAWS, PANELS, batches, starts
from query_pair_support import score
from query_pair_width import CONFUSION, TUNE, labels

TRAIN = (.5625, .90625)
CHECK = (.625, .78125, .96875, .609375)


def routes(policy, cue, t, spread, prior, fits, old, baseline):
    n = len(t)
    for law, r, j, start in starts(policy, cue, t, prior, fits, old):
        choice = baseline["table"][law][r][j]["fitted"]
        route = policy.signed_binding_path_mix_weights(
            n, start, [1.] * n, spread, baseline["bounds"], choice[:2],
        )
        yield law, r, j, route


def exposure(policy, spread, span):
    n = len(spread)
    return policy.signed_binding_path_mix_weights(
        n, [0.] * n, [1.] * n, spread, span, [1., 0.],
    )


def calibrate(parts, policy, weights, prior, fits, old, baseline):
    rows, z, features, t, cue = [], [], [], [], []
    for part, logits, f, affinity, axes in parts:
        rows.extend(part)
        z.extend(logits)
        features.extend(f)
        t.extend(affinity)
        cue.extend(axes["cue"])
    n = len(rows)
    assert n == len(TRAIN) * len(TUNE) * 512
    y, alt = [row[-1] for row in rows], [other(row) for row in rows]
    spread = policy.binding_item_spreads(n, PAIRS, features)
    bounds = min(spread), max(spread)
    assert len(set(spread)) == 2
    gate = exposure(policy, spread, bounds)
    table = {law: [[], []] for law in LAWS}
    for law, r, j, route in routes(policy, cue, t, spread, prior, fits, old, baseline):
        p = [v for part in parts for v in labels(part[-1], law, r)[j]]
        args = (n, z, y, alt, p, PAIRS, features, weights, *prior["curves"], route)
        common = policy.fit_soft_pair_binding_lift(*args, [1.] * n, second_coordinates=t)
        fitted = policy.fit_soft_pair_binding_lift(*args, gate, second_coordinates=t)
        table[law][r].append(dict(common=common, fitted=fitted))
    return dict(bounds=bounds, table=table)


def check(batch, calibrated, policy, weights, prior, fits, old, baseline):
    rows, z, f, t, axes = batch
    n = len(rows)
    spread = policy.binding_item_spreads(n, PAIRS, f)
    gate = exposure(policy, spread, calibrated["bounds"])
    reads, seen = [], {}
    table = {law: [[], []] for law in LAWS}
    for law, r, j, route in routes(policy, axes["cue"], t, spread, prior, fits, old, baseline):
        choice = calibrated["table"][law][r][j]
        u = choice["fitted"][0]
        arms = dict(base=None, lift=(gate, u), reverse=([1.-e for e in gate], u),
                    common=([1.] * n, choice["common"][0]))
        args = (n, z, PAIRS, f, weights, *prior["curves"], route)
        probs = labels(axes, law, r)[j]
        scores = {}
        for arm, params in arms.items():
            key = tuple(route), (tuple(params[0]), params[1]) if params else None
            if key not in seen:
                if params is None:
                    values = policy.routed_binding_mix_logits(*args, UNIT, second_coordinates=t)
                else:
                    values = policy.lifted_binding_mix_logits(*args, *params, second_coordinates=t)
                values = compact(values)
                seen[key] = len(reads), values
                reads.append(pack(values))
            i, values = seen[key]
            if params and (not params[1] or not any(params[0])):
                assert reads[i] == reads[scores["base"]["read"]]
            scores[arm] = dict(read=i, **score(rows, values, probs))
        table[law][r].append(scores)
    return dict(base=pack(compact(z)), affinity=t, spread=spread, reads=reads, table=table)


def main():
    pins, inputs = read_inputs(__doc__, ("crossed", "factorial", "retention", "strength", "spread"))
    *inputs, crossed, factorial, retention, strength, spread = inputs
    source = dict(pins)
    del source["spread"]
    assert spread["schema"] == "st.query_pair_spread.v1" and spread["source"] == source
    assert spread["cap"] == CAP and spread["span"] == list(SPAN)
    assert spread["confusion"] == list(CONFUSION)
    del source["strength"]
    assert strength["schema"] == "st.query_pair_strength.v1"
    assert strength["cap"] == CAP and strength["span"] == list(SPAN)
    assert strength["confusion"] == list(CONFUSION)
    assert all(strength["source"][k] == v for k, v in source.items())
    for name, record in (("retention", retention), ("factorial", factorial), ("crossed", crossed)):
        del source[name]
        assert record["schema"] == f"st.query_pair_{name}.v1" and record["source"] == source
    meta = dict(schema="st.query_pair_lift.v1", source=pins, span=SPAN, cap=CAP,
                confusion=CONFUSION, train=TRAIN, check=CHECK, tune=TUNE, panels=PANELS)
    jobs, fitted = [], []
    for record, expert, prior, saved, old, baseline in zip(
        frozen_parents(pins, *inputs), crossed["orders"], factorial["orders"],
        retention["orders"], strength["orders"], spread["orders"], strict=True,
    ):
        seed, parent, policy, rows, base, features, weights, ref = record
        for item in (expert, prior, saved, old, baseline):
            assert (item["seed"], item["parent"]) == (seed, parent)
        curves = [expert["fits"]["uniform"]["opposition"], expert["fits"]["source"]["affinity"]]
        assert prior["curves"] == curves and curves[0][0] == curves[1][0] == ref
        assert prior["centers"] == [list(v) for v in prototypes(rows, features)]
        shared = policy, weights, prior, saved["calibration"]["fits"], old["table"], baseline
        data = policy, rows, base, features, weights, prior["centers"]
        parts = [v for _, _, v in batches(data, 1, TUNE, TRAIN)]
        fitted.append(dict(seed=seed, parent=parent, **calibrate(parts, *shared)))
        jobs.append((policy.checkpoint_with_id(), data, shared))
    with Path("lift-fits.json").open("x") as out:
        json.dump(dict(meta, orders=fitted), out, allow_nan=False, separators=(",", ":"))

    report = dict(meta, orders=[])
    for (pin, data, shared), saved in zip(jobs, fitted, strict=True):
        records = []
        for phase, h, batch in batches(data, 0, PANELS, CHECK):
            records.append(dict(phase=phase, strength=h, **check(batch, saved, *shared)))
        assert data[0].checkpoint_with_id() == pin
        report["orders"].append(dict(seed=saved["seed"], parent=saved["parent"], records=records))
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
