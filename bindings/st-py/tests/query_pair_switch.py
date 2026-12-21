# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test calibrated winner changes under matched and inverted item support."""

import json
from pathlib import Path

from query_mass_distill import compact
from query_pair_binding import PAIRS, STRIDE
from query_pair_commitment import other
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, read_inputs
from query_pair_focus import CAP, UNIT
from query_pair_lift import exposure, routes
from query_pair_radial import SPAN
from query_pair_router import prototypes
from query_pair_spread import LAWS, batches
from query_pair_support import score
from query_pair_width import CONFUSION, labels

TRAIN = (.5, .65625)
CHECK = (.53125, .640625, .8125, .9375)
TUNE = dict(wide=(.41015625, .58984375), close=(.47265625, .52734375))
PANELS = dict(wide=(.419921875, .580078125), close=(.486328125, .513671875))


def panels(data, symbol, positions, strengths):
    for phase, h, (rows, z, f, t, axes) in batches(data, symbol, positions, strengths):
        yield phase, h, (rows, z, f, t, axes)
        inverted = f.copy()
        for i in range(STRIDE, len(f) + 1, STRIDE):
            inverted[i-4:i] = [-v for v in f[i-4:i]]
        yield phase, -h, (rows, z, inverted, t, axes)


def reads(parts, policy, weights, prior, fits, old, baseline, lift):
    rows, z, f, t, cue = [], [], [], [], []
    for part, logits, features, affinity, axes in parts:
        rows.extend(part)
        z.extend(logits)
        f.extend(features)
        t.extend(affinity)
        cue.extend(axes["cue"])
    n = len(rows)
    spread = policy.binding_item_spreads(n, PAIRS, f)
    gate = exposure(policy, spread, lift["bounds"])
    for law, r, j, route in routes(policy, cue, t, spread, prior, fits, old, baseline):
        u = lift["table"][law][r][j]["fitted"][0]
        args = n, z, PAIRS, f, weights, *prior["curves"], route
        a = policy.routed_binding_mix_logits(*args, UNIT, second_coordinates=t)
        b = policy.lifted_binding_mix_logits(*args, gate, u, second_coordinates=t)
        p = [v for part in parts for v in labels(part[-1], law, r)[j]]
        yield law, r, j, rows, a, b, p


def calibrate(parts, policy, *fixed):
    table = {law: [[], []] for law in LAWS}
    archive = []
    for law, r, j, rows, a, b, p in reads(parts, policy, *fixed):
        assert len(rows) == 4096 and j == len(table[law][r])
        y = [row[-1] for row in rows]
        alt = [other(row) for row in rows]
        fitted = policy.fit_soft_switch_gate(len(rows), a, b, y, alt, p)
        table[law][r].append(fitted)
        archive.append(dict(law=law, context=r, index=j, base=pack(compact(a)), lift=pack(compact(b))))
    return table, archive


def check(batch, table, policy, *fixed):
    records, indices = [], {}
    for law, r, j, rows, a, b, p in reads([batch], policy, *fixed):
        n = len(rows)
        thresholds = dict(changed=0., larger=.5, calibrated=table[law][r][j][0])
        arms = dict(base=a, lift=b)
        for arm, threshold in thresholds.items():
            arms[arm] = policy.switch_gate_logits(n, a, b, threshold)
        metrics = {}
        for arm, logits in arms.items():
            result = compact(logits)
            idx = indices.setdefault(pack(result), len(indices))
            metrics[arm] = dict(read=idx, **score(rows, result, p))
        records.append(dict(law=law, context=r, index=j, arms=metrics))
    return dict(base=pack(compact(batch[1])), affinity=batch[3], records=records, reads=list(indices))


def main():
    names = ("crossed", "factorial", "retention", "strength", "spread", "lift")
    pins, inputs = read_inputs(__doc__, names)
    *parents, crossed, factorial, retention, strength, spread, lift = inputs
    source = dict(pins)
    for name, doc in reversed(list(zip(names, inputs[3:], strict=True))):
        del source[name]
        assert doc["schema"] == f"st.query_pair_{name}.v1"
        assert all(doc["source"][k] == v for k, v in source.items())
    for doc in (lift, spread, strength):
        assert doc["span"] == list(SPAN) and doc["cap"] == CAP
        assert doc["confusion"] == list(CONFUSION)
    meta = dict(schema="st.query_pair_switch.v1", source=pins, span=SPAN, cap=CAP,
                confusion=CONFUSION, train=TRAIN, check=CHECK, tune=TUNE, panels=PANELS)
    jobs, fitted, archive = [], [], []
    for record, expert, prior, saved, old, baseline, lifted in zip(
        frozen_parents(pins, *parents), crossed["orders"], factorial["orders"],
        retention["orders"], strength["orders"], spread["orders"], lift["orders"], strict=True,
    ):
        seed, parent, policy, rows, base, features, weights, ref = record
        for item in (expert, prior, saved, old, baseline, lifted):
            assert (item["seed"], item["parent"]) == (seed, parent)
        curves = [expert["fits"]["uniform"]["opposition"], expert["fits"]["source"]["affinity"]]
        assert prior["curves"] == curves and curves[0][0] == curves[1][0] == ref
        assert prior["centers"] == [list(v) for v in prototypes(rows, features)]
        fixed = policy, weights, prior, saved["calibration"]["fits"], old["table"], baseline, lifted
        data = policy, rows, base, features, weights, prior["centers"]
        parts = [v for _, _, v in panels(data, 2, TUNE, TRAIN)]
        table, saved_reads = calibrate(parts, *fixed)
        archive.append(saved_reads)
        fitted.append(dict(seed=seed, parent=parent, table=table))
        jobs.append((policy.checkpoint_with_id(), data, fixed))
    with Path("switch-fits.json").open("x") as out:
        json.dump(dict(meta, orders=fitted), out, allow_nan=False, separators=(",", ":"))

    report = dict(meta, orders=[])
    for (pin, data, fixed), saved, cal in zip(jobs, fitted, archive, strict=True):
        records = []
        for phase, h, batch in panels(data, 3, PANELS, CHECK):
            records.append(dict(phase=phase, strength=h, **check(batch, saved["table"], *fixed)))
        assert data[0].checkpoint_with_id() == pin
        report["orders"].append(dict(seed=saved["seed"], parent=saved["parent"],
                                     calibration=cal, records=records))
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
