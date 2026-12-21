"""Offline checks for the protected transfer fixture. No model or runtime required."""

import math
from pathlib import Path
import runpy
import unittest

study = runpy.run_path(str(Path(__file__).with_name("metric_product_shield.py")))
dot = study["dot"]


class ShieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = study["plan"](study["archive_bytes"]())
        cls.rows = study["features"](cls.p)

    def test_partitions_and_prompt_balance(self):
        p = self.p
        self.assertEqual(len(self.rows), 60)
        self.assertEqual({x for ids in p["batches"] for x in ids}, set(range(8)))
        self.assertEqual(p["reference_ids"], list(range(24, 36)))
        self.assertEqual(set(p["answers"]), set(range(36, 60)))
        self.assertEqual(len(set(map(tuple, p["prompts"]))), 96)
        for group in range(4):
            span = slice(24 * group, 24 * group + 24)
            ids = set(range(36 + 6 * group, 42 + 6 * group))
            keys = []
            for (u, v, cue), y in zip(
                p["prompts"][span], p["answers"][span], strict=True
            ):
                self.assertEqual({u, v} & ids, {u, v})
                self.assertEqual(dot(self.rows[u], self.rows[v]), 0)
                self.assertIn(y, (u, v))
                self.assertIn(cue, (12, 13, 22, 23))
                odd = self.rows[cue][12] > 0
                self.assertEqual(study["ROLES"][(y - 36) % 6] % 2, odd)
                keys.append(odd)
            self.assertEqual(sum(keys), 12)
            self.assertEqual(set(p["answers"][span]), ids)

    def test_calibration_and_probe_features_are_not_copies(self):
        # Each anchor block has exactly one large correlation per matching
        # family role. The other block shares only the training component.
        rho, residual = map(study["f32"], (0.6, 0.8))
        shared = rho * rho
        linked = shared + rho * residual
        linked_norm = 2 * shared + study["f32"](math.sqrt(0.28)) ** 2
        expected_norm = (shared + residual**2, 1, linked_norm, linked_norm)
        for group in range(4):
            for i, role in enumerate(study["ROLES"]):
                x = self.rows[36 + 6 * group + i]
                self.assertEqual(dot(x, x) / 2, expected_norm[group])
                self.assertAlmostEqual(
                    dot(self.rows[role], x) / 2, (0.6, 0, -0.6, -0.6)[group]
                )
                for j, block in enumerate((self.rows[24:30], self.rows[30:36])):
                    matches = [dot(x, row) / 2 for row in block]
                    expected = [
                        -shared,
                        0,
                        linked if j == 0 else shared,
                        linked if j == 1 else shared,
                    ]
                    self.assertEqual(sum(matches), expected[group])
                    self.assertLess(max(map(abs, matches)), 0.85)
                self.assertGreater(sum(z * z for z in x[42:]), 0.5)

    def test_precompensation_matches_before_any_step(self):
        params = self.p["shared"]
        for group in range(4):
            for i, role in enumerate(study["ROLES"]):
                x = self.rows[36 + 6 * group + i]
                a, b = dot(x, params[1:91]), dot(x, params[92:])
                self.assertAlmostEqual(a, study["overlap"]["AMPLITUDES"][role])
                self.assertAlmostEqual(b, a if role % 2 else -a)

    def test_analytic_projection_and_step_controls(self):
        p = self.p["guarded_steps"]
        for k in range(6):
            t = self.rows[k]
            for arm, short in [
                ("protect_a", "short"),
                ("protect_b", "short"),
                ("joint", "joint_short"),
            ]:
                radius, ids = p[arm]
                anchors = [self.rows[i] for i in ids]
                free = study["project"](t, anchors)
                for anchor in anchors:
                    self.assertLess(abs(dot(free, anchor)), 1e-10)
                # Compare the effective length in the training subspace
                # with that of the corresponding shorter, unguarded step.
                length = radius * dot(t, free) / math.sqrt(dot(t, t) * dot(free, free))
                self.assertAlmostEqual(length, p[short][0], places=8)
                for j in range(6):
                    if j != k:
                        self.assertEqual(dot(self.rows[j], free), 0)

    def test_invalid_links_and_singular_solve(self):
        for links in ({0: (0, 0.1)}, {1: (0, 0.8)}, {2: (0, 0.1)}, {1: (0, math.nan)}):
            with self.subTest(links=links), self.assertRaises(ValueError):
                study["fixture"]["weights"](
                    value_views=study["VIEWS"][:2], value_links=links
                )
        with self.assertRaises(ValueError):
            study["project"](self.rows[0], [self.rows[24]] * 2)

    def test_peer_input_has_no_answers(self):
        near = study["views"]["near"]

        def inspect(p, archive):
            self.assertNotIn("answers", p)
            self.assertEqual(p["reference_ids"], self.p["reference_ids"])

        original = near["native"]
        try:
            near["native"] = inspect
            study["native"](self.p, b"")
        finally:
            near["native"] = original


if __name__ == "__main__":
    unittest.main()
