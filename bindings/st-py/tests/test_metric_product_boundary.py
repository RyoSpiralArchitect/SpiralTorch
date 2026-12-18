"""Offline contracts for the dyadic rank search. No decoder or held-out files."""

import copy
import math
from pathlib import Path
import runpy
import unittest

study = runpy.run_path(str(Path(__file__).with_name("metric_product_boundary.py")))
shield = study["shield"]


class BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = study["archive_bytes"]()
        cls.p = study["plan"](raw)
        cls.rows = shield["features"](cls.p, raw)

    def test_partitions_and_reference_pairs(self):
        p = self.p
        self.assertEqual(len(self.rows), 66)
        self.assertEqual({i for b in p["batches"] for i in b}, set(range(8)))
        self.assertEqual(p["reference_ids"], list(range(24, 30)))
        for g, key in enumerate(study["KEYS"], 1):
            ids = p["rank_sets"][key]
            self.assertEqual(ids[2::3], [7] * 6)
            roles = study["BLOCKS"][g][1]
            for i, block in enumerate((ids[::3], ids[1::3])):
                base = 24 + 6 * g
                self.assertEqual(set(block), set(range(base, base + 6)))
                self.assertEqual([roles[t - base] for t in block], [j ^ i for j in range(6)])
        self.assertEqual(len(set(map(tuple, p["prompts"]))), 48)
        self.assertEqual(set(p["answers"]), set(range(42, 66)))
        for j, ((a, b, cue), y) in enumerate(zip(p["prompts"], p["answers"], strict=True)):
            lo = 42 + (j // 12) * 6
            self.assertTrue(lo <= a < lo + 6 and lo <= b < lo + 6)
            self.assertIn(cue, (14, 15))
            self.assertIn(y, (a, b))
            self.assertEqual(study["ROLES"][y - lo] % 2, self.rows[cue][12] > 0)

    def test_anchors_and_probes_borrow_different_features(self):
        rows = self.rows
        dot = shield["dot"]
        # The visible component is the projected update per unit training motion.
        expected = [-0.15, 0, 0.6, 0, -0.225, -0.6]
        w = self.p["shared"]
        for role in range(6):
            direction = shield["project"](rows[role], rows[24:30])
            dt = dot(rows[role], direction)
            for i, value in enumerate(expected, 1):
                _, roles = study["BLOCKS"][i]
                x = rows[24 + 6 * i + roles.index(role)]
                self.assertAlmostEqual(dot(x, direction) / dt, value, places=6)
                target = study["REFERENCE" if i <= 2 else "PROBE"][role]
                self.assertAlmostEqual(dot(w[1:103], x), target, places=6)
                self.assertAlmostEqual(dot(w[104:], x), target if role % 2 else -target, places=6)

    def test_five_fresh_radii_in_both_directions(self):
        p = self.p
        self.assertEqual(len(p["guarded_steps"]), 14)
        self.assertEqual(len(p["rank_requests"]), 4)
        for mode, grid in p["grids"].items():
            anchors = p["reference_ids"] if mode == "projected" else []
            self.assertEqual(len(grid), 5)
            for j, name in enumerate(grid):
                self.assertEqual(p["guarded_steps"][name], [1 / (16 << j), anchors])
            for key in study["KEYS"]:
                name = mode + "_" + key
                self.assertEqual(p["rank_requests"][name], key)
                self.assertEqual(p["guarded_steps"][name], [1 / 16, anchors])

    def test_worst_row_uses_new_challenger_even_if_it_was_last(self):
        ratio = study["rank_ratio"]
        before = [4, 3, 0, 0, 1, 3]
        self.assertEqual(ratio(before, [4, 2, 0, 1, 0, 3], 2, 3), 1)
        self.assertEqual(ratio(before, [4, 2, 0, 4, 0, 3], 2, 3), -0.5)
        for bad in ([0, 0], [1, math.nan], [1], [1, math.inf]):
            with self.assertRaises(ValueError):
                ratio(bad, [1, 2], 1, 2)

    def decisions(self, ratios):
        # One unlabeled row. The strongest rival switches from index 1 to 2.
        p = copy.deepcopy(self.p)
        p["config"]["vocab_size"] = 3
        p["rank_sets"]["linked"] = [30, 31, 7]
        z = {"frozen/cue7": {"rank_linked": [2, 1, 0]}}
        for j, (name, ratio) in enumerate(zip(p["grids"]["plain"], ratios, strict=True)):
            z[name + "/update"] = dict(
                gradients=[1],
                initial=[0],
                final=[j + 1],
                stats=[1, 1, 1, 1, 0.5, 1, 0.5, 1],
                protection=[0, 0, 2],
                reference_before=[0],
                reference_after=[j + 1],
            )
            z[name + "/cue7"] = {"rank_linked": [2, 0, 2 - ratio]}
        for name in ("frozen", *p["grids"]["plain"]):
            for read in study["refine"]["READS"]:
                z.setdefault(name + "/" + read, {"logits": [0]})
        return p, z

    def test_ranked_branch_cannot_skip_a_passing_witness(self):
        p, z = self.decisions([-0.5, 0.75, 0.875, 1, 1])
        for read in study["refine"]["READS"]:
            z["plain_linked/" + read] = copy.deepcopy(z["plain_1/" + read])
        step = z["plain_linked/update"] = copy.deepcopy(z["plain_1/update"])
        step.update(decision=[2, 1, 1 / 32, 0.75], protection=[0, 0, 6])
        check = study["check_decision"]
        self.assertEqual(check(p, z, "plain_linked")["selected"], "plain_1")
        for arm, field in [
            ("plain_linked/update", "decision"),
            ("plain_linked/update", "final"),
            ("plain_linked/update", "protection"),
            ("plain_linked/default", "logits"),
            ("plain_1/cue7", "rank_linked"),
        ]:
            wrong = copy.deepcopy(z)
            wrong[arm][field][-1] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(p, wrong, "plain_linked")
        z["plain/cue7"]["rank_linked"] = [2, 1, 0]
        with self.assertRaises(ValueError):
            check(p, z, "plain_linked")

    def test_refusal_reports_last_trial_but_keeps_frozen_predictions(self):
        p, z = self.decisions([0, 0, 0, 0.25, 0.5])
        for read in study["refine"]["READS"]:
            z["plain_linked/" + read] = copy.deepcopy(z["frozen/" + read])
        step = z["plain_linked/update"] = copy.deepcopy(z["plain_4/update"])
        step.update(decision=[5, 5, 0, 0.5], protection=[0, 0, 12], final=[0], reference_after=[0])
        step["stats"][2], step["stats"][6] = 0, 1
        check = study["check_decision"]
        self.assertEqual(check(p, z, "plain_linked")["selected"], "frozen")
        step["final"] = [5]
        with self.assertRaises(ValueError):
            check(p, z, "plain_linked")


if __name__ == "__main__":
    unittest.main()
