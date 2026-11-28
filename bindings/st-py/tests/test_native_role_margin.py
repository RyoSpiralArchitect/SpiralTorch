"""A rounded native cue proposal is an externally owned, independently scoreable candidate."""

from fractions import Fraction
import json
import math
from pathlib import Path
import runpy
import struct
import sys
import unittest

EX = Path(__file__).resolve().parents[3] / "examples/learn_keyed_next_token_cue.py"


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def check(t):
    api = runpy.run_path(str(EX))
    m = api["public_model"]().with_forward_readout_storage("original_packed")
    p = m.prepare_token_routed_readout(
        api["SITE"], [0, 9, 7, 1, 4], position=0, positive_id=2, negative_id=5
    )
    b = [0.25, -0.375, 0.125]
    d = [-0.125, 0.625, 0.375]

    def run(target, radius):
        return p.propose_role_cue_margin(
            b, d, 7, 4, 16, target_margin=target, max_distance=radius
        )

    def logits(v):
        z = p.role_cue_logits(b, v, 16)
        return [z[7], z[4]]

    out = run(4.0, 1.0 / 16)
    t.assertEqual(out["schema"], "spiraltorch.role_cue_margin_proposal.v1")
    t.assertEqual(out["tokens"], [7, 4])
    candidate = list(map(f32, out["candidate_role"]))
    t.assertEqual(list(map(f32, out["before_logits"])), logits(d))
    t.assertEqual(list(map(f32, out["after_logits"])), logits(candidate))
    t.assertTrue(
        0
        < sum((Fraction(c) - Fraction(x)) ** 2 for c, x in zip(candidate, d))
        <= Fraction(1, 16) ** 2
    )
    t.assertAlmostEqual(
        out["measured_gain"],
        math.fsum(
            [
                *out["after_logits"][:1],
                -out["after_logits"][1],
                -out["before_logits"][0],
                out["before_logits"][1],
            ]
        ),
        places=7,
    )
    t.assertGreater(out["measured_gain"], 0)
    t.assertLessEqual(out["linear_gain"], out["linear_budget_gain"] * (1 + 1e-12))
    for j, g in enumerate(out["role_gradient"]):
        h = 1.0 / 256
        plus, minus = list(d), list(d)
        plus[j] += h
        minus[j] -= h
        a, c = logits(plus), logits(minus)
        actual = math.fsum([a[0], -a[1], -c[0], c[1]]) / (2 * h)
        t.assertTrue(
            math.isclose(g, actual, rel_tol=0.006, abs_tol=6e-6), (j, g, actual)
        )
    quiet = run(-4.0, 1.0)
    t.assertEqual(quiet["candidate_role"], d)
    t.assertTrue(quiet["meets_target"])
    t.assertEqual(run(4.0, 0.0)["measured_gain"], 0.0)
    for target, radius in [
        (4.0, -1.0),
        (math.inf, 1.0),
        (False, 1.0),
        (0.0, True),
        (0.0, math.nan),
        (0.0, 1e39),
    ]:
        with t.assertRaises((ValueError, TypeError)):
            run(target, radius)
    return dict(move=out, satisfied=quiet)


class TestRoleMargin(unittest.TestCase):
    def test_public_step(self):
        check(self)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--emit-bridge":
        report = check(unittest.TestCase())
        with Path(sys.argv[2]).open("x") as f:
            json.dump(report, f, sort_keys=True, allow_nan=False)
    else:
        unittest.main()
