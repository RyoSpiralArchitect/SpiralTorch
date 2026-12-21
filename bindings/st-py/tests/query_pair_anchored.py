# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test inward interpolation without changing either router or fitting on the check."""

import json

from query_mass_distill import compact
from query_pair_binding import PAIRS
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs
from query_pair_factorial import REGIMES, probabilities
from query_pair_retention import LEVELS
from query_pair_router import controls, prototypes
from query_pair_support import score

KNOTS = (.25, .375, .625, .75)
PANELS = dict(LEVELS, knots=KNOTS[1:3], outside=(.2, .8), half=(.3125, .6875),
              center=(.46875, .53125), left=(.35, .75), right=(.25, .65))


def check(policy, batch, w, curves, centers, routers, fits):
    rows, z, features, info = batch
    n = len(rows)
    assert n == 512 and all(row[2] % 4 == 3 for row in rows)
    axes = controls(batch, centers)
    cue = axes["cue"]
    pooled = routers["cue"]
    t = info["affinity"]
    levels = [float(v >= .5) for v in t]

    def apply(route, endpoints):
        return compact(policy.routed_binding_mix_logits(
            n, z, PAIRS, features, w, *curves, route, endpoints, second_coordinates=t,
        ))

    base = apply(cue, pooled)
    table = {}
    for law in REGIMES:
        table[law] = []
        for r, (router, fit) in enumerate(zip(routers["fits"][law], fits[law], strict=True)):
            joint = router["joint"]
            split = fit["split"]
            choices = dict(anchored=split, common=fit["common"], reversed=split[::-1])
            weights = {
                name: policy.anchored_binding_mix_weights(n, cue, pooled, joint, t, KNOTS, keep)
                for name, keep in choices.items()
            }
            weights["split"] = policy.retained_binding_mix_weights(
                n, cue, pooled, joint, levels, split,
            )
            outputs = {name: apply(u, [0., 1.]) for name, u in weights.items()}
            outputs["full"] = apply(cue, joint)
            p = probabilities(axes, law, r)
            metrics = {k: score(rows, v, p) for k, v in dict(outputs, cue=base).items()}
            table[law].append(dict(metrics=metrics, weights=weights,
                                   logits={k: pack(v) for k, v in outputs.items()}))
    return dict(info, axes=axes, cue=pack(base), table=table)


def main():
    pins, inputs = read_inputs(__doc__, ("crossed", "factorial", "retention"))
    fixed, prior, crossed = inputs.pop(), inputs.pop(), inputs.pop()
    assert fixed["schema"] == "st.query_pair_retention.v1"
    assert fixed["source"] == {k: v for k, v in pins.items() if k != "retention"}
    assert prior["schema"] == "st.query_pair_factorial.v1"
    assert prior["source"] == {k: v for k, v in fixed["source"].items() if k != "factorial"}
    assert crossed["source"] == {k: v for k, v in prior["source"].items() if k != "crossed"}
    report = dict(schema="st.query_pair_anchored.v1", source=pins, knots=KNOTS, orders=[])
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
        centers = prototypes(rows, f)
        assert old["centers"] == [list(v) for v in centers]
        ids = [i for i, row in enumerate(rows) if row[2] % 4 == 3]
        assert len(ids) == 256
        panels = {}
        for phase, levels in PANELS.items():
            batch = intervene(policy, rows, base, f, w, ids, levels)
            panels[phase] = check(policy, batch, w, curves, centers, old["calibration"],
                                  saved["calibration"]["fits"])
        report["orders"].append(dict(seed=seed, parent=parent, panels=panels))
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
