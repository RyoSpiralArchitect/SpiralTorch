"""Public installed API: conditional inference, native losses, and external gradients."""

import json
import math
from pathlib import Path
import runpy
import sys
import unittest


api = runpy.run_path(
    str(Path(__file__).resolve().parents[3] / "examples/learn_keyed_next_token_cue.py")
)


def check(t):
    m = api["public_model"]().with_forward_readout_storage("original_packed")

    def read(marker):
        return m.prepare_token_routed_readout(
            api["SITE"], [marker, 9, 7, 1, 4], position=0, positive_id=2, negative_id=5
        )

    a, c = read(2), read(5)
    b, d = [0.25, -0.375, 0.125], [-0.125, 0.625, 0.375]
    zs = [p.role_cue_logits(b, d, 16) for p in (a, c)]
    zero = [0.0] * 3
    t.assertEqual(c.role_cue_logits(zero, d, 16), c.logits(d, 16))
    t.assertEqual(
        c.role_cue_logits(b, zero, 16),
        m.prepare_keyed_readout(api["SITE"], [5, 9, 7, 1, 4]).logits(b, 16),
    )
    x, y = [z[7] - z[4] for z in zs]

    def sp(z):
        return math.log1p(math.exp(z))

    reports = {}
    for arm, expected in dict(
        binary=(sp(-x) + sp(y)) / 2,
        rank=sp((y - x) / 2),
        weakest_lane=sp(max(-x, y)),
        anchored_rank=sp((y - x) / 2) + 0.25 * ((x + y) / 2 + 0.375) ** 2,
    ).items():
        opts = (
            dict(reference_center=-0.375, stiffness=0.5)
            if arm == "anchored_rank"
            else {}
        )
        r = a.paired_role_cue_gradient(c, b, d, 7, 4, 16, arm, **opts)
        t.assertAlmostEqual(r["score"]["loss"], expected, places=12)
        for key in ("shared_gradient", "role_gradient"):
            t.assertEqual(len(r[key]), a.width)
            t.assertGreater(math.hypot(*r[key]), 0)
        reports[arm] = r
    ce = c.role_cue_nll_gradient(b, d, 4, 16)
    t.assertAlmostEqual(
        ce["score"]["nll"],
        math.log(sum(math.exp(x) for x in zs[1])) - zs[1][4],
        places=12,
    )
    for i in range(3):
        t.assertEqual(ce["role_gradient"][i], -ce["shared_gradient"][i])
    for call in (
        lambda: a.role_cue_logits(b[:2], d, 16),
        lambda: a.role_cue_logits([True, 0, 0], d, 16),
        lambda: a.role_cue_logits(b, [math.nan] * 3, 0),
        lambda: a.paired_role_cue_gradient(c, b, d, 4, 4, 16, "binary"),
        lambda: a.paired_role_cue_gradient(
            c, b, d, 7, 4, 16, "anchored_rank", reference_center=True, stiffness=1
        ),
        lambda: a.paired_role_cue_gradient(c, b, d, 7, 4, 16, "rank", stiffness=1),
    ):
        with t.assertRaises((ValueError, TypeError)):
            call()
    return dict(logits=zs, ce=ce, pairs=reports)


def check_paired_sites(t):
    m = api["public_model"]().with_forward_readout_storage("original_packed")
    a, c = (
        m.prepare_token_routed_readout(
            api["SITE"], [marker, 9, 7, 1, 4], position=0, positive_id=2, negative_id=5
        )
        for marker in (2, 5)
    )
    b, d = [0.25, -0.375, 0.125], [-0.125, 0.625, 0.375]
    report = a.paired_role_cue_gradient(c, b, d, 7, 4, 16, "weakest_lane")
    placements = {}

    def weakest(scores):
        x, y = scores
        return min(x[7] - x[4], y[4] - y[7])

    for site in ("history", "residual", "normalized"):
        step = a.paired_role_cue_gradient(c, b, d, 7, 4, 16, "weakest_lane", site=site)
        before = [p.role_cue_logits_at(b, d, 16, site=site) for p in (a, c)]
        t.assertEqual(step["score"]["logits"], [[z[7], z[4]] for z in before])
        if site == "history":
            t.assertEqual(report, step)
        moved = [x - g / 32 for x, g in zip(d, step["role_gradient"])]
        after = [p.role_cue_logits_at(b, moved, 16, site=site) for p in (a, c)]
        t.assertGreater(weakest(after), weakest(before), site)
        placements[site] = dict(step=step, before=before, after=after)
    with t.assertRaisesRegex(ValueError, "role site"):
        a.paired_role_cue_gradient(c, b, d, 7, 4, 16, "rank", site="output")
    return placements


class TestRoleCue(unittest.TestCase):
    def test_public_model(self):
        check(self)

    def test_paired_sites_train_on_the_same_readout_used_by_inference(self):
        check_paired_sites(self)

    def test_interior_coordinate_and_snapshot_admission(self):
        m = api["public_model"]().with_forward_readout_storage("original_packed")
        route = dict(position=0, positive_id=2, negative_id=5)
        ids = [0, 3, 4, 1]
        r = m.prepare_token_routed_readout(api["SITE"], ids, **route)
        scale = r.cue_route["scale"]
        self.assertTrue(0 < abs(scale) < 1)
        b, d = [0.25, 0.125, -0.375], [-0.75, 0.5, 0.125]
        g = r.role_cue_nll_gradient(b, d, 7, 16)
        for x, y in zip(g["shared_gradient"], g["role_gradient"]):
            self.assertTrue(math.isclose(scale * x, y, rel_tol=2e-7, abs_tol=1e-13))
        other = m.with_forward_readout_storage("auto").prepare_token_routed_readout(
            api["SITE"], ids, **route
        )
        with self.assertRaisesRegex(ValueError, "same model"):
            r.paired_role_cue_gradient(other, b, d, 7, 4, 16, "rank")


if __name__ == "__main__":
    emit = {"--emit-bridge": check, "--emit-site-bridge": check_paired_sites}
    if len(sys.argv) == 3 and sys.argv[1] in emit:
        with Path(sys.argv[2]).open("x") as f:
            json.dump(emit[sys.argv[1]](unittest.TestCase()), f, allow_nan=False)
    else:
        unittest.main()
