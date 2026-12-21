# SPDX-License-Identifier: AGPL-3.0-or-later
"""Calibrate transition width on one synthetic symbol, check on another."""

import json
from pathlib import Path

from query_mass_distill import compact
from query_pair_anchored import KNOTS
from query_pair_binding import PAIRS
from query_pair_commitment import other
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs
from query_pair_factorial import REGIMES, probabilities
from query_pair_router import controls, prototypes
from query_pair_support import score
from query_pair_transition import CHECKS

TUNE = dict(a=(.407, .593), b=(.448, .552), c=(.478, .522), d=(.496, .504))
PANELS = {key: CHECKS[key] for key in ("narrow", "shoulder", "center", "tight")}
PANELS.update(outer=(.432, .568), inner=(.486, .514))
CONFUSION = (0., .25, .375, .5)


def labels(axes, law, r):
    p = probabilities(axes, law, r)
    opposite = p[256:] + p[:256]
    return [[(1-d)*a + d*b for a, b in zip(p, opposite, strict=True)] for d in CONFUSION]


def settings(prior, fits, law):
    cal = prior["calibration"]
    for r, (router, fit) in enumerate(zip(cal["fits"][law], fits[law], strict=True)):
        yield r, cal["cue"], router["joint"], fit["split"]


def calibrate(batches, policy, w, prior, fits):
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
    targets = [row[-1] for row in rows]
    alternatives = [other(row) for row in rows]
    table = {}
    for law in REGIMES:
        table[law] = []
        for r, base, joint, split in settings(prior, fits, law):
            # Keep paired sides together inside each panel, not across panels.
            per_panel = [labels(v["axes"], law, r) for v in panels.values()]
            table[law].append([
                policy.fit_soft_pair_binding_width(
                    len(rows), z, targets, alternatives, [x for part in group for x in part],
                    PAIRS, features, w, *prior["curves"], cue, base, joint, t, KNOTS, split,
                    second_coordinates=t,
                )
                for group in zip(*per_panel, strict=True)
            ])
    return dict(panels=panels, table=table)


def compare(batch, policy, w, prior, fits, frozen):
    rows, z, features, info = batch
    n = len(rows)
    assert n == 512 and rows[:256] == rows[256:] and all(row[2] % 4 == 3 for row in rows)
    axes = controls(batch, prior["centers"])
    cue, t = axes["cue"], info["affinity"]
    table = {}
    for law in REGIMES:
        table[law] = []
        for r, base, joint, split in settings(prior, fits, law):
            widths = {0., .5, 1.}.union(width for width, _ in frozen[law][r])
            outputs = {}
            for width in sorted(widths):
                route = policy.anchored_binding_mix_weights(
                    n, cue, base, joint, t, KNOTS, split, center_width=width,
                )
                outputs[width] = compact(policy.routed_binding_mix_logits(
                    n, z, PAIRS, features, w, *prior["curves"], route, [0., 1.],
                    second_coordinates=t,
                ))
            probs = labels(axes, law, r)
            table[law].append({
                str(round(width * 32)): dict(logits=pack(v), metrics=[score(rows, v, p) for p in probs])
                for width, v in outputs.items()
            })
    return dict(info, axes=axes, table=table)


def main():
    pins, inputs = read_inputs(__doc__, ("crossed", "factorial", "retention"))
    fixed, prior, crossed = inputs.pop(), inputs.pop(), inputs.pop()
    assert fixed["schema"] == "st.query_pair_retention.v1"
    assert prior["schema"] == "st.query_pair_factorial.v1"
    assert fixed["source"] == {k: v for k, v in pins.items() if k != "retention"}
    assert prior["source"] == {k: v for k, v in fixed["source"].items() if k != "factorial"}
    assert crossed["source"] == {k: v for k, v in prior["source"].items() if k != "crossed"}
    meta = dict(schema="st.query_pair_width.v1", source=pins, knots=KNOTS, confusion=CONFUSION)
    jobs, fitted = [], []
    for record, old, expert, saved in zip(frozen_parents(pins, *inputs), prior["orders"],
                                          crossed["orders"], fixed["orders"], strict=True):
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
        fitted.append(dict(seed=seed, parent=parent, **calibrate(batches, *shared)))
        jobs.append((policy.checkpoint_with_id(), rows, base, f, shared))

    # Persist every selected width before constructing the first check panel.
    with Path("width-fits.json").open("x") as out:
        json.dump(dict(meta, orders=fitted), out, allow_nan=False, separators=(",", ":"))
    report = dict(meta, orders=[])
    for (pin, rows, base, f, shared), frozen in zip(jobs, fitted, strict=True):
        policy, w, _, _ = shared
        ids = [i for i, row in enumerate(rows) if row[2] % 4 == 3]
        assert len(ids) == 256
        panels = {}
        for phase, levels in PANELS.items():
            batch = intervene(policy, rows, base, f, w, ids, levels)
            panels[phase] = compare(batch, *shared, frozen["table"])
        report["orders"].append(dict(seed=frozen["seed"], parent=frozen["parent"], panels=panels))
        assert policy.checkpoint_with_id() == pin
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
