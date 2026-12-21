# SPDX-License-Identifier: AGPL-3.0-or-later
"""Matched supervision and paired scoring without a model download."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
try:
    import binding_cue_contrasts as study
finally:
    sys.path.pop(0)


class CueContrasts(unittest.TestCase):
    def setUp(self):
        self.ids = [0, 1, 0, 3, 0, 1, 1, 3]
        self.variants = {0: (4, 5, 6), 1: (7, 8, 9)}

    def test_only_cue_changes_and_label_budget_is_fixed(self):
        rows = list(study.panels(self.ids, (2, 4), 2, self.variants, 11, [10]))
        self.assertEqual(rows, list(study.panels(self.ids, iter((2, 4)), 2, self.variants, 11, [10])))
        expected = {"literal_far": [0, 1, 5, 8], "literal_near": [0, 1, 6, 9],
                    "alias_far": [4, 7, 5, 8], "alias_near": [4, 7, 6, 9]}
        self.assertEqual([x[0] for x in rows], list(expected))
        for name, ids, shape, labels in rows:
            self.assertEqual(shape, [4, 4])
            self.assertEqual(labels, [1, 1, 0, 0])
            self.assertEqual(ids[2::4], expected[name])
            ids[2::4] = [0, 1] * 2
            self.assertEqual(ids, self.ids * 2)

    def test_invalid_substitution_never_reaches_reader(self):
        base = Mock(pairs=[10])
        for bad in ([2, 2, 4], [4, 7, 5], [4, 5, 3], [4, 5, 10],
                    [4, 5, 11], [False, 5, 6], [4, 5], None):
            with self.assertRaises(ValueError):
                list(study.calibrate(base, self.ids, [2, 4], 2, {**self.variants, 0: bad}, 11))
        for ids, shape, cue in [(self.ids[1:], [2, 4], 2), (self.ids, [2, 4], True),
                                (self.ids, [2, 4], 3), (self.ids, [2, 4], 0)]:
            with self.assertRaises(ValueError):
                list(study.calibrate(base, ids, shape, cue, self.variants, 11))
        base.cue_match_support.assert_not_called()

    def test_unsupported_fit_remains_visible(self):
        base = Mock(pairs=[10])
        base.cue_match_support.side_effect = [
            {"pooled": s, "lags": []} for s in ("flat", "eligible", "inverted", "eligible")]
        result = list(study.calibrate(base, self.ids, [2, 4], 2, self.variants, 11))
        self.assertEqual([len(x[2]) for x in result], [0, 2, 0, 2])
        self.assertEqual(base.calibrate_cue_match.call_count, 2)
        self.assertEqual(base.calibrate_cue_match.call_args_list,
                         base.calibrate_shared_cue_match.call_args_list)

    def test_direction_panels_preserve_positions_and_use_complementary_controls(self):
        source = self.ids + [1, 0, 0, 3, 1, 0, 1, 3]
        variants = {0: (4, 5, 6, 7), 1: (8, 9, 10, 11)}
        panels = study.direction_panels(source, [4, 4], 2, variants, 13,
                                        [0, 1, 1, 0], [1], [12])
        seen = {}
        for key, x, shape, labels in panels:
            self.assertEqual(shape, [8, 4])
            self.assertEqual(labels, [1] * 4 + [0] * 4)
            seen[key] = x[2::4]
            x[2::4] = source[2::4] * 2
            self.assertEqual(x, source * 2)
        self.assertEqual(seen, {
            "toward": [4, 8, 4, 8, 6, 10, 6, 10],
            "alias_only": [4, 9, 5, 8, 6, 10, 6, 10],
            "negative_only": [4, 8, 4, 8, 6, 11, 7, 10],
            "both": [4, 9, 5, 8, 6, 11, 7, 10],
            "reversed": [5, 8, 4, 9, 7, 10, 6, 11],
            "between": [4, 9, 4, 9, 6, 11, 6, 11],
            "complement": [5, 8, 5, 8, 7, 10, 7, 10],
            "away": [5, 9, 5, 9, 7, 11, 7, 11],
        })

    def test_direction_checks_per_name_not_just_overall_frequency(self):
        variants = {0: (4, 5, 6, 7), 1: (8, 9, 10, 11)}

        def first(mask, subset, table=variants, source=self.ids * 2):
            return next(study.direction_panels(source, [4, 4], 2, table, 13,
                                                mask, subset, [12]))

        valid = [0, 0, 1, 1]
        for mask in ([0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 1, True], [0, 1], [0, 0, 1, 2]):
            with self.assertRaises(ValueError):
                first(mask, [1])
        for subset in ([], [0, 0], [0, 1], [True], [9]):
            with self.assertRaises(ValueError):
                first(valid, subset)
        for bad in ((4, 5, 6), (4, 5, 6, 8), (4, 5, 6, 12)):
            with self.assertRaises(ValueError):
                first(valid, [1], {**variants, 0: bad})
        with self.assertRaises(ValueError):
            first(valid, [1], source=self.ids + self.ids[:4] * 2)

    def test_paired_wins_require_both_in_the_same_context(self):
        alias = [1., 0., 0., 0., 1., 1., 0., 0., 1.]
        absent = [0., 0., 1., 0., 0., 1., 0., 1., 0.]
        self.assertEqual(study.paired_score(alias, absent, [0, 1, 0], 2, 3),
                         dict(rows=3, alias=1, absent=2, both=1))
        self.assertEqual(study.paired_score(alias, absent[::-1], [0, 1, 0], 2, 3)["both"], 0)
        for bad in ([0.] * 8, alias[:-1] + [float("nan")]):
            with self.assertRaises(ValueError):
                study.paired_score(bad, absent, [0, 1, 0], 2, 3)

    def test_equal_totals_need_not_mean_the_same_pairs_survived(self):
        yes, tie, no = [1., 0.], [1., 1.], [0., 1.]
        original = (yes + tie, no + no)
        swapped = (tie + yes, no + no)
        result = study.paired_order_score(original, swapped, [0, 0], 1, 2)
        self.assertEqual(result["primary"], result["swapped"])
        self.assertEqual(result["primary"]["both"], 1)
        self.assertEqual([result[k] for k in ("stable", "lost", "gained", "neither")],
                         [0, 1, 1, 0])
        unchanged = study.paired_order_score(original, original, [0, 0], 1, 2)
        self.assertEqual(unchanged["stable"], 1)
        self.assertEqual(unchanged["neither"], 1)
        with self.assertRaises(ValueError):
            study.paired_order_score(original, (yes + yes, no), [0, 0], 1, 2)


if __name__ == "__main__":
    unittest.main()
