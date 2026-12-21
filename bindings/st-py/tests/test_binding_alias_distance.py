# SPDX-License-Identifier: AGPL-3.0-or-later
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
try:
    import binding_alias_distance as study
finally:
    sys.path.pop(0)


class AliasDistance(unittest.TestCase):
    def setUp(self):
        self.banks = {"near": range(40, 64), "far": range(64, 88)}
        self.args = (range(8, 32), self.banks, [32, 33], 34, 35, range(8))

    def test_only_cue_varies_and_people_keep_their_item_after_rotation(self):
        original = list(study.panels(*self.args))[0][1]
        for offset in range(6):
            (_, near, targets), (_, far, other) = study.panels(*self.args, rotate=offset)
            self.assertEqual(targets, other)
            self.assertEqual(len(targets), 192)
            for i, t in enumerate(targets):
                k = i * 11
                row = near[k:k+11]
                self.assertEqual(far[k:k+11], row[:9]+[row[9]+24]+row[10:])
                self.assertEqual(row[:3]+row[4:7]+row[8:],
                                 original[k:k+3]+original[k+4:k+7]+original[k+8:k+11])
                self.assertEqual({row[3], row[7]} == {original[k+3], original[k+7]}, offset == 0)
                r = row[0]-32
                self.assertEqual(t, {row[1+r]: row[3], row[5+r]: row[7]}.get(row[9]-32, 34))

    def test_invalid_panels(self):
        for rotation in (-1, 6, True):
            with self.assertRaises(ValueError):
                list(study.panels(*self.args, rotate=rotation))
        self.banks["far"] = range(63, 87)
        with self.assertRaises(ValueError):
            list(study.panels(*self.args))

    def test_a_wrong_runner_up_is_not_an_over_rejection(self):
        z = [2,0,1, 2,0,3, 2,0,2, 1,1,3, 2,0,3, 1,2,0, 1,2,2]
        result = study.errors(z, [0]*4+[2]*3, 3, 2)
        self.assertEqual(result, dict(answer=[0], over_reject=[1], reject_tie=[2],
                         rank_miss=[3], reject=[4], false_accept=[5], absent_tie=[6]))
        self.assertEqual(study.errors([1,0], [1], 2, 1)["false_accept"], [0])
        for bad in ([0], [float("nan"), 1], [1, float("inf")]):
            with self.assertRaises(ValueError):
                study.errors(bad, [0], 2, 1)


if __name__ == "__main__":
    unittest.main()
