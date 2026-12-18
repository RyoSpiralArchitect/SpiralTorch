# SPDX-License-Identifier: AGPL-3.0-or-later
"""No model, extension, external packages or downloads required."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
try:
    import binding_role_presence as study
finally:
    sys.path.pop(0)


class RolePresence(unittest.TestCase):
    def setUp(self):
        self.args = (range(8, 32), range(32, 56), [56, 57], 58, 59, [6, 7, 2, 3, 4, 5, 0, 1])
        self.ids, self.y = study.prepare(*self.args)

    def test_matched_counterfactuals(self):
        swapped, gold = study.prepare(*self.args, exchange=True)
        other, labels = study.prepare(*self.args, alternate=True)
        self.assertEqual(self.y, gold)
        self.assertEqual(len(self.ids), 192 * 11)
        self.assertEqual(len({tuple(self.ids[i:i+11]) for i in range(0, len(self.ids), 11)}), 192)
        for i, y in enumerate(self.y):
            x = self.ids[i*11:(i+1)*11]
            role = i // 96
            self.assertEqual(x[0], 56 + role)
            person = x[9] - 24
            self.assertEqual(x.count(person), 1)
            self.assertEqual(y, {x[1+role]: x[3], x[5+role]: x[7]}.get(person, 58))
            j = (i + 96) % 192
            self.assertEqual(self.ids[j*11+1:(j+1)*11], x[1:])
            k = (i // 96 * 96) + (i + 48) % 96
            self.assertEqual(self.ids[k*11:(k+1)*11], x[:1]+x[2:0:-1]+x[3:5]+x[6:4:-1]+x[7:])
            self.assertEqual(swapped[i*11:(i+1)*11], x[:1]+x[5:9]+x[1:5]+x[9:])
            self.assertEqual(other[i*11:(i+1)*11], [t ^ 1 if p in (3, 7) else t for p, t in enumerate(x)])
            self.assertEqual(labels[i], 58 if y == 58 else y ^ 1)

    def test_strict_winners_and_marker_blind_control(self):
        def rows(answers):
            return [float(j == t) for t in answers for j in range(60)]
        perfect = rows(self.y)
        score = study.score(perfect, self.y, 60, 58)
        self.assertEqual([score[k] for k in ("present", "absent", "paired", "complete")], [96, 96, 96, 48])
        blind = study.score(rows(self.y[:96] * 2), self.y, 60, 58)
        self.assertEqual(blind["present"] + blind["absent"], 96)
        self.assertEqual(blind["paired"], 0)
        perfect[59] = 1.
        tie = study.score(perfect, self.y, 60, 58)
        self.assertEqual((tie["paired"], tie["complete"]), (95, 47))
        perfect[0] = float("nan")
        with self.assertRaises(ValueError):
            study.score(perfect, self.y, 60, 58)

    def test_reject_invalid_contracts(self):
        for index, value in enumerate((range(23), range(8, 32), [56, 56], True, -1, range(9))):
            args = list(self.args)
            args[index] = value
            with self.assertRaises(ValueError):
                study.prepare(*args)
        with self.assertRaises(ValueError):
            study.prepare(*self.args, alternate=1)
        with self.assertRaises(ValueError):
            study.score([0.] * (192 * 60), [58] * 192, 60, 58)


if __name__ == "__main__":
    unittest.main()
