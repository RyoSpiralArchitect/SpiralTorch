# SPDX-License-Identifier: AGPL-3.0-or-later
"""Calibrate a segment between two frozen synthetic routes, not between their logits."""

import json
from pathlib import Path

from query_mass_distill import compact
from query_pair_anchored import KNOTS
from query_pair_binding import PAIRS
from query_pair_commitment import other
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs
from query_pair_factorial import REGIMES
from query_pair_router import controls, prototypes
from query_pair_support import score
from query_pair_width import CONFUSION, PANELS, TUNE, labels, settings

NEW = dict(far=(.414, .586), mid=(.459, .541), near=(.481, .519), tip=(.490, .510),
           skew_low=(.413, .513), skew_high=(.487, .587))


def routes(policy, cue, t, base, joint, split, widths):
    return {k: policy.anchored_binding_mix_weights(
        len(t), cue, base, joint, t, KNOTS, split, center_width=k / 32,
    ) for k in sorted(widths)}


def check_panels(panels, expected):
    # TUNE uses tuples; the pinned JSON has arrays. Compare each field in
    # its wire representation without rounding floats or reordering rows.
    if panels.keys() != expected.keys():
        raise ValueError("calibration panel names changed")
    for key, actual in panels.items():
        saved = expected[key]
        if actual.keys() != saved.keys():
            raise ValueError(f"calibration panel {key} fields changed")
        for field, value in actual.items():
            if json.dumps(value, allow_nan=False, sort_keys=True) != json.dumps(
                saved[field], allow_nan=False, sort_keys=True,
            ):
                raise ValueError(f"calibration panel {key}.{field} changed")


def calibrate(batches, policy, w, prior, fits, expected):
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
    table = {}
    for law in REGIMES:
        table[law] = []
        for r, base, joint, split in settings(prior, fits, law):
            endpoints = routes(policy, cue, t, base, joint, split, {0, 32})
            # Keep paired sides together inside each panel, not across panels.
            per_panel = [labels(v["axes"], law, r) for v in panels.values()]
            table[law].append([
                policy.fit_soft_pair_binding_path(
                    len(rows), z, targets, alternatives, [x for part in group for x in part],
                    PAIRS, features, w, *prior["curves"], endpoints[32], endpoints[0],
                    second_coordinates=t,
                )
                for group in zip(*per_panel, strict=True)
            ])
    return table


def compare(batch, policy, w, prior, fits, widths, paths):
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
            for j, (fraction, _) in enumerate(paths[law][r]):
                arms[f"path{j}"] = policy.binding_path_mix_weights(n, fixed[32], fixed[0], fraction)
            # Multiple calibrated populations can select exactly the same route.
            outputs = {}
            for v in arms.values():
                if tuple(v) not in outputs:
                    outputs[tuple(v)] = compact(policy.routed_binding_mix_logits(
                        n, z, PAIRS, features, w, *prior["curves"], v, [0., 1.],
                        second_coordinates=t,
                    ))
            probs = labels(axes, law, r)
            table[law].append({
                key: dict(logits=pack(outputs[tuple(v)]),
                          metrics=[score(rows, outputs[tuple(v)], p) for p in probs])
                for key, v in arms.items()
            })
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
    meta = dict(schema="st.query_pair_path.v1", source=pins, knots=KNOTS, confusion=CONFUSION)
    jobs, fitted = [], []
    for record, old, expert, saved, selected in zip(frozen_parents(pins, *inputs), prior["orders"],
                                          crossed["orders"], fixed["orders"], widths["orders"], strict=True):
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
        table = calibrate(batches, *shared, selected["panels"])
        fitted.append(dict(seed=seed, parent=parent, table=table))
        jobs.append((policy.checkpoint_with_id(), rows, base, f, shared, selected["table"]))

    with Path("path-fits.json").open("x") as out:
        json.dump(dict(meta, orders=fitted), out, allow_nan=False, separators=(",", ":"))
    report = dict(meta, orders=[])
    for (pin, rows, base, f, shared, frozen), fit in zip(jobs, fitted, strict=True):
        policy, w, _, _ = shared
        ids = [i for i, row in enumerate(rows) if row[2] % 4 == 3]
        assert len(ids) == 256
        panels = {}
        for phase, levels in {**PANELS, **NEW}.items():
            batch = intervene(policy, rows, base, f, w, ids, levels)
            panels[phase] = compare(batch, *shared, frozen, fit["table"])
        report["orders"].append(dict(seed=fit["seed"], parent=fit["parent"], panels=panels))
        assert policy.checkpoint_with_id() == pin
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
