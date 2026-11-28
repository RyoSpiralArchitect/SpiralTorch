"""The label-free forward and labeled derivative must use the same frozen prefix."""

import math
from pathlib import Path
import runpy
import unittest


class TestRoleSites(unittest.TestCase):
    def test_public_paths_and_pullbacks(self):
        api = runpy.run_path(
            str(
                Path(__file__).resolve().parents[3]
                / "examples/learn_keyed_next_token_cue.py"
            )
        )
        m = api["public_model"]().with_forward_readout_storage("original_packed")
        p = m.prepare_token_routed_readout(
            api["SITE"], [5, 9, 7, 1, 4], position=0, positive_id=2, negative_id=5
        )
        b, d = [0.25, -0.375, 0.125], [-0.125, 0.0625, 0.375]
        origin = p.role_cue_logits(b, [0.0] * 3, 16)
        for site in ("history", "residual", "normalized"):
            with self.subTest(site=site):
                self.assertEqual(
                    origin, p.role_cue_logits_at(b, [0.0] * 3, 16, site=site)
                )

                def gap(v):
                    z = p.role_cue_logits_at(b, v, 16, site=site)
                    return z[7] - z[4]

                g = p.role_cue_margin_gradient_at(b, d, 7, 4, 16, site=site)
                z = p.role_cue_logits_at(b, d, 16, site=site)
                self.assertEqual(
                    (g["site"], g["tokens"], g["logits"]), (site, [7, 4], [z[7], z[4]])
                )
                self.assertEqual(g["margin"], gap(d))
                h = 1.0 / 512
                for j, gradient in enumerate(g["role_gradient"]):
                    plus, minus = d.copy(), d.copy()
                    plus[j] += h
                    minus[j] -= h
                    fd = (gap(plus) - gap(minus)) / (2 * h)
                    self.assertTrue(
                        math.isclose(fd, gradient, abs_tol=3e-5, rel_tol=0.004),
                        (site, j, fd, gradient),
                    )
                if site == "history":
                    old = p.propose_role_cue_margin(
                        b, d, 7, 4, 16, target_margin=0.0, max_distance=0.0
                    )
                    self.assertEqual(g["role_gradient"], old["role_gradient"])
                with self.assertRaises((ValueError, TypeError)):
                    p.role_cue_logits_at(b, d + [0.0], 16, site=site)
        with self.assertRaises((ValueError, TypeError)):
            p.role_cue_logits_at(b, d, 16, site="output")
        self.assertEqual(origin, p.role_cue_logits(b, [0.0] * 3, 16))


if __name__ == "__main__":
    unittest.main()
