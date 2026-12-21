# SPDX-License-Identifier: AGPL-3.0-or-later
"""Calibrate a focus amount, or use --refit to learn endpoints on the focused axis."""

import argparse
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
from query_pair_signed import NEW_SIDES
from query_pair_support import score_many
from query_pair_width import CONFUSION, PANELS, TUNE, labels, settings

CAP = 32.
UNIT = (0., 1.)
STRESS = dict(broad=(.421875, .578125), core=(.497, .503),
              tilt_low=(.40625, .503), tilt_high=(.497, .59375),
              diag_low=(.4375, .51171875), diag_high=(.48828125, .5625))
TRANSFER = dict(inset=(.4609375, .5390625), central=(.4921875, .5078125),
                edge_low=(.390625, .501953125), edge_high=(.498046875, .609375),
                slant_low=(.4453125, .515625), slant_high=(.484375, .5546875))


def paths(policy, fixed, t, focused, params):
    # Only the position changes. The curve coordinates and route endpoints
    # keep their actual inputs, including at the most extreme focus.
    for position, span in ((t, SPAN), (focused, UNIT)):
        yield policy.signed_binding_path_mix_weights(
            len(t), fixed[32], fixed[0], position, span, params[:2],
        )


def fit(batch, policy, w, prior, fits, signed, *, refit=False):
    rows, z, targets, alternatives, features, t, cue, panels = batch
    n = len(rows)
    assert n == 2048
    focused = policy.binding_focus_coordinates(n, t, SPAN, CAP)
    table = {}
    for law in REGIMES:
        table[law] = []
        for r, base, joint, split in settings(prior, fits, law):
            ends = routes(policy, cue, t, base, joint, split, {0, 32})
            probs = [labels(v["axes"], law, r) for v in panels.values()]
            by_noise = []
            for group, params in zip(zip(*probs, strict=True), signed[law][r], strict=True):
                args = (n, z, targets, alternatives, [x for part in group for x in part],
                        PAIRS, features, w, *prior["curves"])
                if refit:
                    # Refit on the original endpoints, not the two frozen
                    # signed routes: those coincide when low == high.
                    result = policy.fit_soft_pair_binding_signed_path(
                        *args, ends[32], ends[0], focused, UNIT, second_coordinates=t,
                    )
                else:
                    a, b = paths(policy, ends, t, focused, params)
                    result = policy.fit_soft_pair_binding_path(*args, a, b, second_coordinates=t)
                by_noise.append(result)
            table[law].append(by_noise)
    return table


def compare(batch, policy, w, prior, fits, signed, calibrated, *, refit=False):
    rows, z, features, info = batch
    n = len(rows)
    assert n == 512 and rows[:256] == rows[256:] and all(row[2] % 4 == 3 for row in rows)
    axes = controls(batch, prior["centers"])
    cue, t = axes["cue"], info["affinity"]
    focused = policy.binding_focus_coordinates(n, t, SPAN, CAP)
    # Within this panel only the route varies. Reuse logits, never targets.
    cache = {}
    table = {}
    for law in REGIMES:
        table[law] = []
        for r, base, joint, split in settings(prior, fits, law):
            fixed = routes(policy, cue, t, base, joint, split, {0, 16, 32})
            arms = {str(k): v for k, v in fixed.items()}
            distributions = labels(axes, law, r)
            for j, (params, fit_params) in enumerate(zip(
                signed[law][r], calibrated[law][r], strict=True,
            )):
                a, b = paths(policy, fixed, t, focused, params)
                arms[f"signed{j}"], arms[f"sharp{j}"] = a, b
                if refit:
                    arms[f"transplant{j}"], arms[f"refit{j}"] = paths(
                        policy, fixed, t, focused, fit_params,
                    )
                else:
                    arms[f"half{j}"] = policy.binding_path_mix_weights(n, a, b, .5)
                    arms[f"learned{j}"] = policy.binding_path_mix_weights(n, a, b, fit_params[0])
            # Store a shared read once when several controls agree.
            outputs, reads, index = {}, [], {}
            for key, route in arms.items():
                route_id = tuple(route)
                if route_id not in cache:
                    cache[route_id] = compact(policy.routed_binding_mix_logits(
                        n, z, PAIRS, features, w, *prior["curves"], route, [0., 1.],
                        second_coordinates=t,
                    ))
                if route_id not in outputs:
                    outputs[route_id] = len(reads)
                    v = cache[route_id]
                    reads.append(dict(logits=pack(v), metrics=score_many(rows, v, distributions)))
                index[key] = outputs[route_id]
            table[law].append(dict(reads=reads, index=index))
    return dict(info, axes=axes, focused=focused, table=table)


def main():
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--refit", action="store_true")
    args, argv = options.parse_known_args()
    mode = "refit" if args.refit else "focus"
    names = ("crossed", "factorial", "retention", "width", "radial", "signed")
    pins, inputs = read_inputs(__doc__, names, argv=argv)
    signed = inputs.pop()
    assert signed["schema"] == "st.query_pair_signed.v1"
    assert signed["span"] == list(SPAN) and signed["confusion"] == list(CONFUSION)
    assert signed["source"] == {k: v for k, v in pins.items() if k != "signed"}
    radial = inputs.pop()
    assert radial["schema"] == "st.query_pair_radial.v1"
    assert radial["span"] == list(SPAN) and radial["confusion"] == list(CONFUSION)
    assert radial["source"] == {k: v for k, v in signed["source"].items() if k != "radial"}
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
    meta = dict(schema=f"st.query_pair_{mode}.v1", source=pins, knots=KNOTS, cap=CAP,
                confusion=CONFUSION, span=SPAN)
    jobs, fitted = [], []
    for record, old, expert, saved, selected, control in zip(
        frozen_parents(pins, *inputs), prior["orders"], crossed["orders"],
        fixed["orders"], widths["orders"], signed["orders"], strict=True,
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
        table = fit(batch, *shared, selected["table"], refit=args.refit)
        fitted.append(dict(seed=selected["seed"], parent=selected["parent"], table=table))
    with Path(f"{mode}-fits.json").open("x") as out:
        json.dump(dict(meta, orders=fitted), out, allow_nan=False, separators=(",", ":"))

    report = dict(meta, orders=[])
    levels_by_panel = {**PANELS, **NEW, **NEW_SIDES, **STRESS}
    if args.refit:
        levels_by_panel.update(TRANSFER)
    for (pin, rows, base, f, shared, selected, _), params in zip(jobs, fitted, strict=True):
        policy, w, _, _ = shared
        ids = [i for i, row in enumerate(rows) if row[2] % 4 == 3]
        assert len(ids) == 256
        panels = {}
        for phase, levels in levels_by_panel.items():
            batch = intervene(policy, rows, base, f, w, ids, levels)
            panels[phase] = compare(batch, *shared, selected["table"], params["table"],
                                    refit=args.refit)
        report["orders"].append(dict(seed=params["seed"], parent=params["parent"], panels=panels))
        assert policy.checkpoint_with_id() == pin
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
