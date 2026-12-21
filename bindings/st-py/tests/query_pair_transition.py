# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare frozen binding transitions under controlled side uncertainty."""

import json

from query_mass_distill import compact
from query_pair_anchored import KNOTS, PANELS
from query_pair_binding import PAIRS
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs
from query_pair_factorial import REGIMES, probabilities
from query_pair_router import controls, prototypes
from query_pair_support import score

CHECKS = dict(PANELS, shoulder=(.453125, .546875), tight=(.49375, .50625),
              left_deep=(.46875, .75), right_deep=(.25, .53125))
CONFUSION = (0., .25, .5)


def risks(rows, outputs, p):
    # The rows are two aligned copies with different pre-binding source odds.
    # Change only the label law, never the predictions or the supplied R.
    n = len(rows) // 2
    assert len(p) == 2*n and rows[:n] == rows[n:]
    opposite = p[n:] + p[:n]
    return [
        score(rows, outputs, [(1-d)*a + d*b for a, b in zip(p, opposite, strict=True)])
        for d in CONFUSION
    ]


def compare(policy, batch, w, prior, fits):
    rows, z, features, info = batch
    n = len(rows)
    assert n == 512 and all(row[2] % 4 == 3 for row in rows)
    axes = controls(batch, prior["centers"])
    cue, t = axes["cue"], info["affinity"]
    cal = prior["calibration"]
    pooled = cal["cue"]

    def apply(route, endpoints):
        return compact(policy.routed_binding_mix_logits(
            n, z, PAIRS, features, w, *prior["curves"], route, endpoints, second_coordinates=t,
        ))

    base = apply(cue, pooled)
    table = {}
    for law in REGIMES:
        table[law] = []
        for r, (router, fit) in enumerate(zip(cal["fits"][law], fits[law], strict=True)):
            joint, split = router["joint"], fit["split"]
            args = n, cue, pooled, joint, t, KNOTS
            mix = policy.anchored_binding_mix_weights
            weights = dict(
                anchored=mix(*args, split),
                half=mix(*args, split, center_width=.5),
                step=mix(*args, split, center_width=0.),
                common=mix(*args, fit["common"], center_width=.5),
            )
            outputs = {k: apply(v, [0., 1.]) for k, v in weights.items()}
            outputs["full"] = apply(cue, joint)
            p = probabilities(axes, law, r)
            metrics = {k: risks(rows, v, p) for k, v in dict(outputs, cue=base).items()}
            table[law].append(dict(metrics=metrics, weights=weights,
                                   logits={k: pack(v) for k, v in outputs.items()}))
    return dict(info, axes=axes, cue=pack(base), table=table)


def main():
    pins, inputs = read_inputs(__doc__, ("crossed", "factorial", "retention"))
    fixed, prior, crossed = inputs.pop(), inputs.pop(), inputs.pop()
    assert fixed["schema"] == "st.query_pair_retention.v1"
    assert prior["schema"] == "st.query_pair_factorial.v1"
    assert fixed["source"] == {k: v for k, v in pins.items() if k != "retention"}
    assert prior["source"] == {k: v for k, v in fixed["source"].items() if k != "factorial"}
    assert crossed["source"] == {k: v for k, v in prior["source"].items() if k != "crossed"}
    report = dict(schema="st.query_pair_transition.v1", source=pins, knots=KNOTS,
                  confusion=CONFUSION, orders=[])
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
        ids = [i for i, row in enumerate(rows) if row[2] % 4 == 3]
        assert len(ids) == 256
        panels = {}
        for phase, levels in CHECKS.items():
            batch = intervene(policy, rows, base, f, w, ids, levels)
            panels[phase] = compare(policy, batch, w, old, saved["calibration"]["fits"])
        report["orders"].append(dict(seed=seed, parent=parent, panels=panels))
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
