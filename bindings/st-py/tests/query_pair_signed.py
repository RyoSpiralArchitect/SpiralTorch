# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare signed and radial coordinates at equal capacity on frozen synthetic pair reads."""

import json
from pathlib import Path

from query_mass_distill import compact
from query_pair_anchored import KNOTS
from query_pair_binding import PAIRS
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs
from query_pair_factorial import REGIMES
from query_pair_path import NEW, routes
from query_pair_radial import SPAN, calibration_inputs
from query_pair_router import controls, prototypes
from query_pair_support import score
from query_pair_width import CONFUSION, PANELS, TUNE, labels, settings

NEW_SIDES = dict(wide=(.419, .581), close=(.482, .518),
                 lean_low=(.408, .509), lean_high=(.491, .592),
                 off_low=(.451, .523), off_high=(.477, .549))


def fit(batch, policy, w, prior, fits):
    rows, z, targets, alternatives, features, t, cue, panels = batch
    n = len(rows)
    assert n == 2048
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
                by_noise.append(policy.fit_soft_pair_binding_signed_path(
                    *args, t, SPAN, second_coordinates=t,
                ))
            table[law].append(by_noise)
    return table


def controls_for_dose(policy, fixed, t, old, own, other):
    # Reflect the profile or exchange its context, never the underlying
    # curve coordinates, base routes, intervention, or the labels.
    for name in ("fixed", "radial"):
        yield name, policy.radial_binding_path_mix_weights(
            len(t), fixed[32], fixed[0], t, SPAN, old[name][:2],
        )
    for name, coeffs in (("signed", own[:2]), ("reversed", own[:2][::-1]),
                         ("context", other[:2])):
        yield name, policy.signed_binding_path_mix_weights(
            len(t), fixed[32], fixed[0], t, SPAN, coeffs,
        )


def compare(batch, policy, w, prior, fits, radial, paths):
    rows, z, features, info = batch
    n = len(rows)
    assert n == 512 and rows[:256] == rows[256:] and all(row[2] % 4 == 3 for row in rows)
    axes = controls(batch, prior["centers"])
    cue, t = axes["cue"], info["affinity"]
    table = {}
    for law in REGIMES:
        table[law] = []
        for r, base, joint, split in settings(prior, fits, law):
            fixed = routes(policy, cue, t, base, joint, split, {0, 16, 32})
            arms = {str(k): v for k, v in fixed.items()}
            for j, params in enumerate(paths[law][r]):
                others = paths[law][1-r][j]
                old = radial[law][r][j]
                for name, route in controls_for_dose(policy, fixed, t, old, params, others):
                    arms[f"{name}{j}"] = route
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
    pins, inputs = read_inputs(__doc__, ("crossed", "factorial", "retention", "width", "radial"))
    radial = inputs.pop()
    assert radial["schema"] == "st.query_pair_radial.v1"
    assert radial["span"] == list(SPAN) and radial["confusion"] == list(CONFUSION)
    assert radial["source"] == {k: v for k, v in pins.items() if k != "radial"}
    widths = inputs.pop()
    assert widths["schema"] == "st.query_pair_width.v1"
    assert widths["knots"] == list(KNOTS) and widths["confusion"] == list(CONFUSION)
    assert widths["source"] == {k: v for k, v in radial["source"].items() if k != "width"}
    fixed, prior, crossed = inputs.pop(), inputs.pop(), inputs.pop()
    assert fixed["schema"] == "st.query_pair_retention.v1"
    assert prior["schema"] == "st.query_pair_factorial.v1"
    assert fixed["source"] == {k: v for k, v in widths["source"].items() if k != "retention"}
    assert prior["source"] == {k: v for k, v in fixed["source"].items() if k != "factorial"}
    assert crossed["source"] == {k: v for k, v in prior["source"].items() if k != "crossed"}
    meta = dict(schema="st.query_pair_signed.v1", source=pins, knots=KNOTS,
                confusion=CONFUSION, span=SPAN)
    jobs, fitted = [], []
    for record, old, expert, saved, selected, control in zip(
        frozen_parents(pins, *inputs), prior["orders"], crossed["orders"],
        fixed["orders"], widths["orders"], radial["orders"], strict=True,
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
        assert control["seed"] == seed and control["parent"] == parent
        batch = calibration_inputs(batches, old, selected["panels"])
        jobs.append((policy.checkpoint_with_id(), rows, base, f, shared, control, batch))

    for _, _, _, _, shared, selected, batch in jobs:
        table = fit(batch, *shared)
        fitted.append(dict(seed=selected["seed"], parent=selected["parent"], table=table))
    with Path("signed-fits.json").open("x") as out:
        json.dump(dict(meta, orders=fitted), out, allow_nan=False, separators=(",", ":"))

    report = dict(meta, orders=[])
    for (pin, rows, base, f, shared, selected, _), params in zip(jobs, fitted, strict=True):
        policy, w, _, _ = shared
        ids = [i for i, row in enumerate(rows) if row[2] % 4 == 3]
        assert len(ids) == 256
        batches = {key: intervene(policy, rows, base, f, w, ids, levels)
                   for key, levels in {**PANELS, **NEW, **NEW_SIDES}.items()}
        panels = {phase: compare(batch, *shared, selected["table"], params["table"])
                  for phase, batch in batches.items()}
        report["orders"].append(dict(seed=params["seed"], parent=params["parent"], panels=panels))
        assert policy.checkpoint_with_id() == pin
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
