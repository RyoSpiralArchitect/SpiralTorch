# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test label-free retention of a frozen conditional binding correction."""

import json
import math

from query_mass_distill import compact
from query_pair_binding import PAIRS, measure
from query_pair_commitment import other
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs
from query_pair_factorial import REGIMES, probabilities
from query_pair_router import controls, prototypes

LEVELS = dict(matched=(.25, .75), shifted=(.35, .65), near=(.30, .70),
              narrow=(.40, .60), central=(.45, .55), high_in=(.25, .60),
              low_in=(.40, .75), wide=(.10, .90))


def score(rows, scores, p):
    return score_many(rows, scores, (p,))[0]


def score_many(rows, scores, distributions):
    """Share the clean readout and logit gaps across soft target laws."""
    metrics, _ = measure(rows, scores)
    gaps = [s[r[-1]]-s[other(r)] for r, s in zip(rows, scores, strict=True)]
    result = []
    for p in distributions:
        extra = math.fsum(x*gap for x, gap in zip(p, gaps, strict=True))
        result.append(dict(metrics, risk=metrics["nll"] + extra/len(rows)))
    return result


def check(policy, batch, w, prior, phase):
    rows, z, f, info = batch
    n = len(rows)
    cal = prior["calibration"]
    axes = controls(batch, prior["centers"])
    cue = axes["cue"]
    pooled = cal["cue"]
    t = info["affinity"]
    anchors = cal["levels"]
    identity = [0., 1.]
    args = (n, z, PAIRS, f, w, *prior["curves"])

    def apply(route, endpoints):
        return compact(policy.routed_binding_mix_logits(
            *args, route, endpoints, second_coordinates=t,
        ))

    # Only the mean and misplaced comparison arms can see the other rows.
    support = policy.supported_binding_mix_weights
    retention = support(n, cue, [0., 0.], [1., 1.], t, anchors)
    avg = math.fsum(retention)/n
    wrong = t[n//2:] + t[:n//2]
    base = apply(cue, pooled)
    recorded = pack(base)
    if phase in ("matched", "shifted"):
        assert info["base"] == prior[phase]["base"]
        assert recorded == prior[phase]["logits"]["cue"]
    table = {}
    for law in REGIMES:
        table[law] = []
        for r, cell in enumerate(cal["fits"][law]):
            joint = cell["joint"]
            local = support(n, cue, pooled, joint, t, anchors)
            displaced = support(n, cue, pooled, joint, wrong, anchors)

            def uniform(rate):
                return [(1-rate)*a + rate*b for a, b in zip(pooled, joint, strict=True)]

            arms = dict(full=apply(cue, joint), half=apply(cue, uniform(.5)),
                        mean=apply(cue, uniform(avg)), local=apply(local, identity),
                        misplaced=apply(displaced, identity))
            packed = {k: pack(v) for k, v in arms.items()}
            if phase in ("matched", "shifted"):
                assert packed["full"] == prior[phase]["logits"][f"{law}_{r}_joint"]
            p = probabilities(axes, law, r)
            metrics = {k: score(rows, v, p) for k, v in dict(arms, cue=base).items()}
            table[law].append(dict(metrics=metrics, logits=packed, weights=local))
    return dict(info, axes=axes, retention=retention, cue=recorded, table=table)


def main():
    pins, inputs = read_inputs(__doc__, ("crossed", "factorial"))
    prior = inputs.pop()
    crossed = inputs.pop()
    assert prior["schema"] == "st.query_pair_factorial.v1"
    assert prior["source"] == {k: v for k, v in pins.items() if k != "factorial"}
    assert crossed["source"] == {k: v for k, v in prior["source"].items() if k != "crossed"}
    report = dict(schema="st.query_pair_support.v1", source=pins, orders=[])
    for record, old, expert in zip(frozen_parents(pins, *inputs), prior["orders"],
                                   crossed["orders"], strict=True):
        seed, parent, policy, rows, base, f, w, ref = record
        assert seed == old["seed"] == expert["seed"]
        assert parent == old["parent"] == expert["parent"]
        assert old["curves"] == [expert["fits"]["uniform"]["opposition"],
                                expert["fits"]["source"]["affinity"]]
        assert old["curves"][0][0] == old["curves"][1][0] == ref
        assert old["centers"] == [list(v) for v in prototypes(rows, f)]
        assert old["calibration"]["levels"] == list(LEVELS["matched"])
        ids = [i for i, row in enumerate(rows) if row[2] % 4 == 3]
        assert len(ids) == 256
        panels = {}
        for phase, levels in LEVELS.items():
            batch = intervene(policy, rows, base, f, w, ids, levels)
            panels[phase] = check(policy, batch, w, old, phase)
        report["orders"].append(dict(seed=seed, parent=parent, panels=panels))
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
