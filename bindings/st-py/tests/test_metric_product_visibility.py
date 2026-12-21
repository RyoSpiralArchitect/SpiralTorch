"""Offline checks for the reference-span comparison; no decoder imports."""

import copy
import math
from pathlib import Path
import runpy
import unittest

study = runpy.run_path(str(Path(__file__).with_name("metric_product_visibility.py")))
boundary = study["boundary"]


class VisibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = study["archive_bytes"]()
        cls.p = study["plan"](raw)
        cls.rows = study["shield"]["features"](cls.p, raw)
        cls.measure = staticmethod(study["motion_witness"](cls.p, cls.rows))

    def test_partitions_and_matched_initial_charts(self):
        p = self.p
        self.assertEqual(p["config"]["n_embd"], 114)
        self.assertEqual(len(self.rows), 72)
        self.assertEqual({i for b in p["batches"] for i in b}, set(range(8)))
        self.assertEqual(p["reference_ids"], list(range(24, 30)))
        self.assertEqual(len(set(map(tuple, p["prompts"]))), 60)
        self.assertEqual(set(p["answers"]), set(range(42, 72)))
        self.assertEqual(p["alignments"]["poincare"][:2], [[8, 9], [10, 11]])
        for i, key in enumerate(study["KEYS"], 1):
            ids = p["rank_sets"][key]
            self.assertEqual(ids[2::3], [7] * 6)
            roles = study["BLOCKS"][i][1]
            for j in range(2):
                start = 24 + 6 * i
                self.assertEqual(set(ids[j::3]), set(range(start, start + 6)))
                self.assertEqual([roles[t - start] for t in ids[j::3]], [k ^ j for k in range(6)])
        for j, ((a, b, cue), y) in enumerate(zip(p["prompts"], p["answers"], strict=True)):
            start = 42 + (j // 12) * 6
            self.assertTrue(start <= a < start + 6 and start <= b < start + 6)
            self.assertIn(cue, (16, 17))
            self.assertIn(y, (a, b))
            self.assertEqual(study["ROLES"][y - start] % 2, self.rows[cue][12] > 0)

        for group, (_, roles) in enumerate(study["BLOCKS"][1:], 1):
            for offset, role in enumerate(roles):
                row = self.rows[24 + group * 6 + offset]
                scale = study["REFERENCE" if group <= 2 else "PROBE"][role]
                self.assertAlmostEqual(study["dot"](row, p["shared"][1:115]), scale, places=6)
                target = scale if role % 2 else -scale
                self.assertAlmostEqual(study["dot"](row, p["shared"][116:]), target, places=6)

    def test_shared_training_axes_but_different_visibility_after_projection(self):
        dot = study["dot"]
        for role in range(6):
            axis = self.rows[role]
            projected = study["shield"]["project"](axis, self.rows[24:30])
            for direction, expected in (
                (axis, [0.6, 0.6, 0.6, -0.6, 0.6, -0.64, 0]),
                (projected, [0.92, -0.20, 0.92, -0.92, -0.20, 0, 0]),
            ):
                norm = math.sqrt(dot(direction, direction))
                for i, value in enumerate(expected, 1):
                    _, roles = study["BLOCKS"][i]
                    x = self.rows[24 + 6 * i + roles.index(role)]
                    cosine = dot(x, direction) / (norm * math.sqrt(dot(x, x)))
                    self.assertAlmostEqual(cosine, value, places=6)
                delta = [0, *(x / norm for x in direction)] + [0] * 115
                trial = dict(initial=[0] * 230, final=delta)
                for key, value in zip(study["KEYS"], expected[:2], strict=True):
                    rank, fraction, residual = self.measure(key, trial)
                    self.assertEqual(rank, 6)
                    self.assertAlmostEqual(fraction, abs(value), places=6)
                    self.assertAlmostEqual(residual, math.sqrt(1 - value**2), places=6)

    def test_measure_needs_slope_motion_and_the_correct_mask(self):
        p = copy.deepcopy(self.p)
        p["masked_tokens"].remove(7)
        with self.assertRaises(ValueError):
            study["motion_witness"](p, self.rows)
        for delta in ([0] * 230, [1] * 230, [0, math.nan] + [0] * 228):
            with self.assertRaises(ValueError):
                self.measure("plus", dict(initial=[0] * 230, final=delta))

    def test_every_limited_step_has_two_controls_and_five_witnesses(self):
        p = self.p
        self.assertEqual(len(p["guarded_steps"]), 18)
        self.assertEqual(len(p["unseen_limits"]), 4)
        self.assertEqual(len(p["rank_requests"]), 8)
        self.assertEqual(p["retain"], 0.5)
        for mode, grid in p["grids"].items():
            anchors = p["reference_ids"] if mode == "projected" else []
            self.assertEqual(len(grid), 5)
            for i, arm in enumerate(grid):
                self.assertEqual(p["guarded_steps"][arm], [1 / (16 << i), anchors])
            for key in study["KEYS"]:
                limited = f"{mode}_limited_{key}"
                self.assertEqual(p["unseen_limits"][limited], 1 / 32)
                for arm in (limited, f"{mode}_{key}"):
                    self.assertEqual(p["rank_requests"][arm], key)
                    self.assertEqual(p["guarded_steps"][arm], [1 / 16, anchors])

    def test_check_decision_separates_failures_and_rejects_tampering(self):
        p = copy.deepcopy(self.p)
        p["config"]["vocab_size"] = 3
        p["rank_sets"]["plus"] = [30, 31, 7]
        arm = "plain_limited_plus"
        p["unseen_limits"][arm] = 1 / 64
        z = {"frozen/cue7": {"rank_plus": [2, 1, 0]}}
        # The first endpoint fails both tests. The second fails only the
        # slope test, and the third is exactly on its inclusive boundary.
        for i, name in enumerate(p["grids"]["plain"]):
            step = 1 / (16 << i)
            for read in boundary["refine"]["READS"]:
                z[name + "/" + read] = {"logits": [step]}
            z[name + "/cue7"]["rank_plus"] = [2, 0, 2 - [0, 0.75, 0.875, 1, 1][i]]
            z[name + "/update"] = dict(
                gradients=[-1], initial=[0], final=[step],
                stats=[1, 1, 1, 1, 0.5, 1, 0.5, 1], protection=[0, 0, 2],
                reference_before=[0], reference_after=[step],
            )

        def measure(key, direct):
            self.assertEqual(key, "plus")
            return [1, 0, direct["final"][0]]

        for read in boundary["refine"]["READS"]:
            z[f"{arm}/{read}"] = copy.deepcopy(z[f"plain_2/{read}"])
        step = z[arm + "/update"] = copy.deepcopy(z["plain_2/update"])
        step.update(
            decision=[3, 1, 1 / 64, 0.875],
            protection=[0, 0, 8],
            visibility=[1, 0, 1 / 64, 2],
        )
        check = boundary["check_decision"]
        result = check(p, z, arm, measure)
        self.assertEqual(result["selected"], "plain_2")
        self.assertEqual(result["visibility_rejections"], 2)
        for field in ("visibility", "decision"):
            for i in range(4):
                bad = copy.deepcopy(z)
                bad[arm + "/update"][field][i] += 1
                with self.assertRaises(ValueError):
                    check(p, bad, arm, measure)
        with self.assertRaises(ValueError):
            check(p, z, arm)
        p["unseen_limits"][arm] = 0
        with self.assertRaises(ValueError):
            check(p, z, arm, measure)

    def test_limit_by_span_subtracts_the_rank_only_control_for_each_key(self):
        groups = {}
        for family in study["FAMILIES"]:
            groups[family] = {
                arm: {"odd_contrast_delta": 0.0} for arm in self.p["rank_requests"]
            }
        cases = {
            "plain_plus": 2, "plain_limited_minus": 3,
            "projected_limited_plus": 5, "projected_minus": 7,
        }
        for name, value in cases.items():
            groups["aligned"][name]["odd_contrast_delta"] = value
        report = dict(groups=groups, observations={
            name + "/poincare": dict(logits=[0] * (72 * 60))
            for name in ("frozen", *self.p["guarded_steps"])
        })
        study["effects"](self.p, report)
        self.assertEqual(report["limit_by_span"]["plain"]["aligned"], -5)
        self.assertEqual(report["limit_by_span"]["projected"]["aligned"], 12)
        self.assertEqual(report["interaction"]["aligned"], 17)
        self.assertEqual(report["interaction"]["screened"], 0)

    def test_tied_logits_include_other_rivals_even_on_an_unvisited_step(self):
        # Two orthogonal values, one overlapping rival, one masked cue.
        rows = [[1, 0], [0, 1], [0.6, -0.8], [0, 0]]
        p = dict(prompts=[[0, 1, 3]], guarded_steps={"tail": []}, rank_sets={"plus": [0, 1, 3]})
        z = [2, 1, 0.4, 0]
        results = {}
        for arm in ("frozen", "tail"):
            for key in boundary["refine"]["READS"]:
                results[arm + "/" + key] = {"logits": z.copy()}
            results[arm + "/cue7"]["rank_plus"] = z.copy()
        check = study["check_tied_logits"]
        self.assertLess(check(p, results, rows), 1e-12)
        for field in ("rank_plus", "logits"):
            bad = copy.deepcopy(results)
            bad["tail/cue7"][field][2] = 0
            with self.assertRaisesRegex(ValueError, "tied output"):
                check(p, bad, rows)

    def test_paired_wins_can_cancel_and_ties_do_not_win(self):
        p = dict(config=dict(vocab_size=3), answers=[0, 1, 2])
        observations = {
            "a/poincare": dict(logits=[2, 1, 0, 3, 2, 0, 1, 3, 3]),
            "b/poincare": dict(logits=[2, 2, 1, 0, 2, 0, 1, 3, 2]),
        }
        self.assertEqual(
            study["compare_reads"](p, observations, "a", "b"), dict(gained=[1], lost=[0])
        )


if __name__ == "__main__":
    unittest.main()
