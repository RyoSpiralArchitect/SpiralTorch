# SPDX-License-Identifier: AGPL-3.0-or-later
"""Calibrate access to the affinity expert from observed item support, not treatment IDs."""

import json
from pathlib import Path

from query_mass_distill import compact
from query_pair_binding import PAIRS
from query_pair_commitment import other
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs
from query_pair_focus import CAP, UNIT
from query_pair_radial import SPAN
from query_pair_router import controls, prototypes
from query_pair_strength import attenuate, route_path
from query_pair_support import score
from query_pair_width import CONFUSION, TUNE, labels, settings

TRAIN = (.6875, .984375)
CHECK = (.796875, .953125, .609375)
PANELS = dict(wide=(.40234375, .59765625), close=(.48046875, .51953125),
              low=(.39453125, .505859375), high=(.494140625, .60546875))
LAWS = ("strong", "mild")


def batches(data, symbol, positions, strengths):
    policy, rows, base, features, weights, centers = data
    ids = [i for i, row in enumerate(rows) if row[2] % 4 == symbol]
    assert len(ids) == 256
    for name, levels in positions.items():
        part, z, f, info = intervene(policy, rows, base, features, weights, ids, levels)
        axes = controls((part, z, f, info), centers)
        for h in strengths:
            # The multiplier is recorded, never passed to fitting or inference.
            yield name, h, (part, z, attenuate(f, h), info["affinity"], axes)


def starts(policy, cue, t, prior, fits, old):
    n = len(t)
    q = policy.binding_focus_coordinates(n, t, SPAN, CAP)
    for law in LAWS:
        for r, *params in settings(prior, fits, law):
            ramp, step, _ = route_path(policy, cue, t, q, params)
            for j, choice in enumerate(old[law][r]):
                start = policy.signed_binding_path_mix_weights(
                    n, ramp, step, q, UNIT, choice["signed"][:2],
                )
                yield law, r, j, start


def calibrate(parts, policy, weights, prior, fits, old):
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
    table = {law: [[], []] for law in LAWS}
    for law, r, j, start in starts(policy, cue, t, prior, fits, old):
        p = [v for part in parts for v in labels(part[-1], law, r)[j]]
        args = (n, z, y, alt, p, PAIRS, features, weights, *prior["curves"], start, [1.] * n)
        common = policy.fit_soft_pair_binding_path(*args, second_coordinates=t)
        fitted = policy.fit_soft_pair_binding_signed_path(*args, spread, bounds, second_coordinates=t)
        assert fitted[-1] + 1e-12 >= common[-1]
        table[law][r].append(dict(common=common, fitted=fitted))
    return dict(bounds=bounds, table=table)


def check(batch, calibrated, policy, weights, prior, fits, old):
    rows, z, f, t, axes = batch
    n = len(rows)
    spread = policy.binding_item_spreads(n, PAIRS, f)
    end = [1.] * n
    reads, seen = [], {}
    table = {law: [[], []] for law in LAWS}
    for law, r, j, start in starts(policy, axes["cue"], t, prior, fits, old):
        choice = calibrated["table"][law][r][j]
        lo, hi, _ = choice["fitted"]

        def apply(pair):
            return policy.signed_binding_path_mix_weights(
                n, start, end, spread, calibrated["bounds"], pair,
            )

        routes = dict(start=start, source=end, spread=apply([lo, hi]), reverse=apply([hi, lo]),
                      common=policy.binding_path_mix_weights(n, start, end, choice["common"][0]))
        probs = labels(axes, law, r)[j]
        scores = {}
        for arm, route in routes.items():
            key = tuple(route)
            if key not in seen:
                values = compact(policy.routed_binding_mix_logits(
                    n, z, PAIRS, f, weights, *prior["curves"], route, UNIT, second_coordinates=t,
                ))
                seen[key] = len(reads), values
                reads.append(pack(values))
            i, values = seen[key]
            scores[arm] = dict(read=i, **score(rows, values, probs))
        table[law][r].append(scores)
    return dict(base=pack(compact(z)), affinity=t, spread=spread, reads=reads, table=table)


def main():
    pins, inputs = read_inputs(__doc__, ("crossed", "factorial", "retention", "strength"))
    *inputs, crossed, factorial, retention, strength = inputs
    source = dict(pins)
    del source["strength"]
    assert strength["schema"] == "st.query_pair_strength.v1"
    assert strength["cap"] == CAP and strength["span"] == list(SPAN)
    assert strength["confusion"] == list(CONFUSION)
    assert all(strength["source"][k] == v for k, v in source.items())
    for name, record in (("retention", retention), ("factorial", factorial), ("crossed", crossed)):
        del source[name]
        assert record["schema"] == f"st.query_pair_{name}.v1" and record["source"] == source
    meta = dict(schema="st.query_pair_spread.v1", source=pins, span=SPAN, cap=CAP,
                confusion=CONFUSION, train=TRAIN, check=CHECK, tune=TUNE, panels=PANELS)
    jobs, fitted = [], []
    for record, expert, prior, saved, old in zip(
        frozen_parents(pins, *inputs), crossed["orders"], factorial["orders"],
        retention["orders"], strength["orders"], strict=True,
    ):
        seed, parent, policy, rows, base, features, weights, ref = record
        for item in (expert, prior, saved, old):
            assert (item["seed"], item["parent"]) == (seed, parent)
        curves = [expert["fits"]["uniform"]["opposition"], expert["fits"]["source"]["affinity"]]
        assert prior["curves"] == curves and curves[0][0] == curves[1][0] == ref
        assert prior["centers"] == [list(v) for v in prototypes(rows, features)]
        shared = policy, weights, prior, saved["calibration"]["fits"], old["table"]
        data = policy, rows, base, features, weights, prior["centers"]
        parts = [v for _, _, v in batches(data, 1, TUNE, TRAIN)]
        fitted.append(dict(seed=seed, parent=parent, **calibrate(parts, *shared)))
        jobs.append((policy.checkpoint_with_id(), data, shared))
    with Path("spread-fits.json").open("x") as out:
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
