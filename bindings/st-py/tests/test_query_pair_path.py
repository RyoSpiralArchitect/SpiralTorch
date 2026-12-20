# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic calibration input guards; no model, checkpoint or fitting required."""

import json
import math
import unittest

from query_pair_path import TUNE, check_panels
from query_pair_strength import CORNERS, attenuate, choose_corner
from query_pair_support import score_many


class PanelContract(unittest.TestCase):
    def setUp(self):
        self.live = {
            k: dict(levels=levels, indices=[0, 1], affinity=[.4, .6],
                    base="AQID", axes=dict(nuisance=[0., 1.], cue=[1., 0.]))
            for k, levels in TUNE.items()
        }
        self.saved = json.loads(json.dumps(self.live, sort_keys=True))

    def test_wire_round_trip_preserves_tuple_levels(self):
        self.assertNotEqual(self.live, self.saved)
        check_panels(self.live, self.saved)
        self.assertIsInstance(self.live["a"]["levels"], tuple)
        self.assertIsInstance(self.saved["a"]["levels"], list)

    def test_real_differences_still_rejected(self):
        for field, value in (("levels", [math.nextafter(.407, 1.), .593]),
                             ("affinity", [.4, math.nextafter(.6, 0.)]),
                             ("indices", [1, 0]), ("base", "AQIE"),
                             ("axes", dict(nuisance=[0., 1.], cue=[1., -0.]))):
            with self.subTest(field=field):
                bad = dict(self.saved, a=dict(self.saved["a"], **{field: value}))
                with self.assertRaisesRegex(ValueError, "a[.]" + field):
                    check_panels(self.live, bad)

    def test_schema_mismatch_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "fields"):
            check_panels(self.live, dict(self.saved, b={}))
        del self.saved["c"]
        with self.assertRaisesRegex(ValueError, "names"):
            check_panels(self.live, self.saved)

    def test_shared_read_preserves_distinct_soft_targets(self):
        rows = [[0, 136, 8, 9, 0, 0], [20, 136, 8, 9, 0, 4]]
        scores = [[2., 1., 0., 0., 0., 0., 0., 0.], [0., 0., 0., 0., 3., 1., 0., 0.]]
        clean, soft = score_many(rows, scores, [[0., 0.], [.25, .5]])
        self.assertEqual(clean["both"], 1)
        self.assertEqual(clean["risk"], clean["nll"])
        self.assertEqual(soft["nll"], clean["nll"])
        self.assertAlmostEqual(soft["risk"] - clean["risk"], .625)
        with self.assertRaises(ValueError):
            score_many(rows, scores, [[0., 0.], [.5]])

    def test_strength_changes_only_the_support_of_each_row(self):
        cue_key = [0.5] * 48
        support = [1., 0., -1., 0.]
        source = cue_key + support + cue_key + support[::-1]
        scaled = attenuate(source, .75)
        expected = [.75, 0., -.75, 0.]
        self.assertEqual(scaled, cue_key + expected + cue_key + expected[::-1])
        self.assertEqual(source, cue_key + support + cue_key + support[::-1])
        for bad in (0., -1., 1.01, math.nan):
            with self.assertRaises(ValueError):
                attenuate(source, bad)
        with self.assertRaises(ValueError):
            attenuate(source[:-1], 1.)

    def test_corner_selection_is_independent_of_report_order(self):
        costs = dict.fromkeys(reversed(CORNERS), .75)
        self.assertEqual(choose_corner(costs), "00")
        costs["10"] = .5
        self.assertEqual(choose_corner(costs), "10")
        costs["01"] = math.nan
        with self.assertRaises(ValueError):
            choose_corner(costs)
        del costs["01"]
        with self.assertRaises(ValueError):
            choose_corner(costs)


if __name__ == "__main__":
    unittest.main()
