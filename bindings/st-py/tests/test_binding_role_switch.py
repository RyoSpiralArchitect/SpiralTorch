# SPDX-License-Identifier: AGPL-3.0-or-later
"""No model, extension, external packages or downloads required."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
try:
    import binding_role_switch as study
finally:
    sys.path.pop(0)


class RoleSwitch(unittest.TestCase):
    def setUp(self):
        self.args = (range(8, 32), [32, 33], 34, 35, range(8))
        self.ids, self.targets = study.prepare(*self.args)

    def test_only_marker_changes_but_both_names_remain_in_both_roles(self):
        switched, targets = study.prepare(*self.args, exchange=True)
        self.assertEqual(self.targets, targets)
        self.assertEqual(len(self.ids), 96 * study.STEPS)
        self.assertEqual(len(set(tuple(self.ids[i:i+11]) for i in range(0, len(self.ids), 11))), 96)
        for i, gold in enumerate(targets):
            row = self.ids[i*11:(i+1)*11]
            role = i // 48
            self.assertEqual(row[0], 32 + role)
            self.assertEqual(row[1:3], row[5:7][::-1])
            self.assertIn(row[9], row[1:3])
            self.assertEqual(row[3] if row[1+role] == row[9] else row[7], gold)
            self.assertEqual(row[1:], self.ids[(i % 48)*11+1:(i % 48+1)*11])
            self.assertEqual(switched[i*11:(i+1)*11], row[:1]+row[5:9]+row[1:5]+row[9:])
            j = i ^ 1
            self.assertEqual(row[:9], self.ids[j*11:j*11+9])
            self.assertNotEqual(row[9], self.ids[j*11+9])

    def test_marker_cannot_alias_a_token_or_item_variant(self):
        for markers in ([32, 32], [8, 33], [32, 1], [True, 33], [34, 33], [32]):
            with self.assertRaises(ValueError):
                study.prepare(self.args[0], markers, *self.args[2:])

    def test_wrong_direction_and_ties_are_not_switches(self):
        def logits(labels):
            return [float(j == t) for t in labels for j in range(8)]
        y = self.targets
        score = lambda z: study.score(z, y, 8)
        self.assertEqual(score(logits(y))["complete"], 12)
        self.assertEqual(score(logits(y[:48] * 2))["switched"], 0)
        opposite = score(logits(y[48:] + y[:48]))
        self.assertEqual((opposite["switched"], opposite["reversed"]), (0, 48))
        tied = logits(y)
        tied[1] = 1.
        self.assertEqual(score(tied)["switched"], 47)
        self.assertEqual(score(tied)["complete"], 11)
        tied[1] = float("nan")
        with self.assertRaises(ValueError):
            score(tied)
        with self.assertRaises(ValueError):
            study.score(logits(y), y[:48] * 2, 8)


if __name__ == "__main__":
    unittest.main()
