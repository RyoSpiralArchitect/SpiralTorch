# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare radial, constant and misplaced distances on frozen synthetic pair reads."""

import json
from pathlib import Path

from query_mass_distill import compact
from query_pair_anchored import KNOTS
from query_pair_binding import PAIRS
from query_pair_commitment import other
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs
from query_pair_factorial import REGIMES
from query_pair_path import NEW, check_panels, routes
from query_pair_router import controls, prototypes
from query_pair_support import score
from query_pair_width import CONFUSION, PANELS, TUNE, labels, settings

SPAN = KNOTS[1:3]
SWAPS = (("narrow", "tight"), ("shoulder", "center"), ("outer", "inner"),
         ("far", "tip"), ("mid", "near"), ("skew_low", "skew_high"))
PARTNER = {k: v for a, b in SWAPS for k, v in ((a, b), (b, a))}


def calibration_inputs(batches, prior, expected):
    rows, z, features, t, cue = [], [], [], [], []
    panels = {}
    for key, batch in batches.items():
        part, logits, f, info = batch
        assert part[:256] == part[256:] and all(row[2] % 4 == 2 for row in part)
        axes = controls(batch, prior["centers"])
        panels[key] = dict(info, axes=axes)
        rows.extend(part)
        z.extend(logits)
        features.extend(f)
        t.extend(info["affinity"])
        cue.extend(axes["cue"])
    check_panels(panels, expected)
    targets = [row[-1] for row in rows]
    alternatives = [other(row) for row in rows]
    return rows, z, targets, alternatives, features, t, cue, panels


def fit(batch, policy, w, prior, fits):
    rows, z, targets, alternatives, features, t, cue, panels = batch
    n = len(rows)
    assert n == 2048
    constant = [.5] * n
    table = {}
    for law in REGIMES:
        table[law] = []
        for r, base, joint, split in settings(prior, fits, law):
            ends = routes(policy, cue, t, base, joint, split, {0, 32})
            probs = [labels(v["axes"], law, r) for v in panels.values()]
            by_noise = []
            for group in zip(*probs, strict=True):
                args = (n, z, targets, alternatives, [x for part in group for x in part],
                        PAIRS, features, w, *prior["curves"], ends[32], ends[0])
                # Keep the second curve on the true affinity in both arms.
                fixed = policy.fit_soft_pair_binding_radial_path(
                    *args, constant, SPAN, second_coordinates=t,
                )
                radial = policy.fit_soft_pair_binding_radial_path(
                    *args, t, SPAN, second_coordinates=t,
                )
                assert fixed[0] == fixed[1] and radial[2] >= fixed[2]
                by_noise.append(dict(fixed=fixed, radial=radial))
            table[law].append(by_noise)
    return table


def compare(batch, swapped, policy, w, prior, fits, widths, paths):
    rows, z, features, info = batch
    n = len(rows)
    assert n == 512 and rows[:256] == rows[256:] and all(row[2] % 4 == 3 for row in rows)
    axes = controls(batch, prior["centers"])
    cue, t = axes["cue"], info["affinity"]
    table = {}
    for law in REGIMES:
        table[law] = []
        for r, base, joint, split in settings(prior, fits, law):
            keys = {0, 16, 32}.union(round(width*32) for width, _ in widths[law][r])
            fixed = routes(policy, cue, t, base, joint, split, keys)
            arms = {str(k): v for k, v in fixed.items()}
            for j, params in enumerate(paths[law][r]):
                for name, pos in (("fixed", t), ("radial", t), ("misplaced", swapped)):
                    coeffs = params["fixed" if name == "fixed" else "radial"][:2]
                    arms[f"{name}{j}"] = policy.radial_binding_path_mix_weights(
                        n, fixed[32], fixed[0], pos, SPAN, coeffs,
                    )
            # Store a shared read once when several controls agree.
            outputs, reads, index = {}, [], {}
            for key, route in arms.items():
                if tuple(route) not in outputs:
                    outputs[tuple(route)] = len(reads)
                    v = compact(policy.routed_binding_mix_logits(
                        n, z, PAIRS, features, w, *prior["curves"], route, [0., 1.],
                        second_coordinates=t,
                    ))
                    reads.append(dict(logits=pack(v), metrics=[
                        score(rows, v, p) for p in labels(axes, law, r)
                    ]))
                index[key] = outputs[tuple(route)]
            table[law].append(dict(reads=reads, index=index))
    return dict(info, axes=axes, table=table)


def main():
    pins, inputs = read_inputs(__doc__, ("crossed", "factorial", "retention", "width"))
    widths = inputs.pop()
    assert widths["schema"] == "st.query_pair_width.v1"
    assert widths["knots"] == list(KNOTS) and widths["confusion"] == list(CONFUSION)
    assert widths["source"] == {k: v for k, v in pins.items() if k != "width"}
    fixed, prior, crossed = inputs.pop(), inputs.pop(), inputs.pop()
    assert fixed["schema"] == "st.query_pair_retention.v1"
    assert prior["schema"] == "st.query_pair_factorial.v1"
    assert fixed["source"] == {k: v for k, v in widths["source"].items() if k != "retention"}
    assert prior["source"] == {k: v for k, v in fixed["source"].items() if k != "factorial"}
    assert crossed["source"] == {k: v for k, v in prior["source"].items() if k != "crossed"}
    meta = dict(schema="st.query_pair_radial.v1", source=pins, knots=KNOTS, confusion=CONFUSION, span=SPAN, partner=PARTNER)
    jobs, fitted = [], []
    for record, old, expert, saved, selected in zip(
        frozen_parents(pins, *inputs), prior["orders"], crossed["orders"],
        fixed["orders"], widths["orders"], strict=True,
    ):
        seed, parent, policy, rows, base, f, w, ref = record
        assert seed == old["seed"] == expert["seed"] == saved["seed"]
        assert parent == old["parent"] == expert["parent"] == saved["parent"]
        assert set(saved) == {"seed", "parent", "calibration"}
        assert old["calibration"]["levels"] == [KNOTS[0], KNOTS[-1]]
        assert saved["calibration"]["levels"] == list(KNOTS[1:3])
        curves = [expert["fits"]["uniform"]["opposition"], expert["fits"]["source"]["affinity"]]
        assert old["curves"] == curves and curves[0][0] == curves[1][0] == ref
        assert old["centers"] == [list(v) for v in prototypes(rows, f)]
        shared = policy, w, old, saved["calibration"]["fits"]
        ids = [i for i, row in enumerate(rows) if row[2] % 4 == 2]
        assert len(ids) == 256
        batches = {key: intervene(policy, rows, base, f, w, ids, levels)
                   for key, levels in TUNE.items()}
        assert selected["seed"] == seed and selected["parent"] == parent
        batch = calibration_inputs(batches, old, selected["panels"])
        jobs.append((policy.checkpoint_with_id(), rows, base, f, shared, selected, batch))

    for _, _, _, _, shared, selected, batch in jobs:
        table = fit(batch, *shared)
        fitted.append(dict(seed=selected["seed"], parent=selected["parent"], table=table))
    with Path("radial-fits.json").open("x") as out:
        json.dump(dict(meta, orders=fitted), out, allow_nan=False, separators=(",", ":"))

    report = dict(meta, orders=[])
    for (pin, rows, base, f, shared, selected, _), params in zip(jobs, fitted, strict=True):
        policy, w, _, _ = shared
        ids = [i for i, row in enumerate(rows) if row[2] % 4 == 3]
        assert len(ids) == 256
        batches = {key: intervene(policy, rows, base, f, w, ids, levels)
                   for key, levels in {**PANELS, **NEW}.items()}
        assert batches.keys() == PARTNER.keys()
        panels = {}
        for phase, batch in batches.items():
            partner = batches[PARTNER[phase]]
            assert batch[0] == partner[0] and batch[2] == partner[2]
            panels[phase] = compare(batch, partner[3]["affinity"], *shared,
                                    selected["table"], params["table"])
        report["orders"].append(dict(seed=params["seed"], parent=params["parent"], panels=panels))
        assert policy.checkpoint_with_id() == pin
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
