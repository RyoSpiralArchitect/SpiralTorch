from fractions import Fraction as F
import json
from pathlib import Path
import runpy
import unittest

api = runpy.run_path(str(Path(__file__).with_name("audit_role_response.py")))


def changed(before, after, weak=0):
    return api["response"](
        tuple(map(api["margin"], before)), tuple(map(api["margin"], after)), weak
    )


class TestRoleResponse(unittest.TestCase):
    def test_recorded_training_replay(self):
        saved = json.loads(
            Path(__file__).with_name("recorded-role-response.json").read_bytes()
        )
        self.assertEqual(api["audit"](), saved)
        self.assertEqual(
            (saved["new_model_calls"], saved["new_updates"], saved["test_prefixes"]),
            (0, 0, 0),
        )

    def test_common_gap_cancels_and_row_offsets_are_irrelevant(self):
        r = changed([[2, 2], [9, 9]], [[11, 10], [3, 4]])
        self.assertEqual((r["rank"], r["center"], r["movement"]), (0, 1, "trade"))
        self.assertEqual(r["rank_sign"], "not_distinguished")

    def test_rounding_alone_can_look_like_marker_sensitivity(self):
        r = changed([[0, 0], [0, 2**24]], [[1, 0], [0, 2**24]])
        self.assertEqual(r["rank"], F(1, 2))
        self.assertEqual(r["rank_sign"], "not_distinguished")

    def test_rank_gain_and_loss_are_symmetric_under_lane_swap(self):
        a, b = [[0, 2], [1, 0]], [[3, 2], [2, 0]]
        up, swap, down = changed(a, b), changed(a[::-1], b[::-1], 1), changed(b, a)
        self.assertEqual((up["rank"], up["center"]), (2, 1))
        self.assertEqual((swap["rank"], swap["center"]), (2, -1))
        self.assertEqual((up["rank_sign"], down["rank_sign"]), ("up", "down"))
        self.assertTrue(
            up["both_correct"] and not up["before_open"] and up["after_open"]
        )

    def test_f32_cells_include_midpoints_at_bins_zero_and_overflow(self):
        cell = api["cell"]
        self.assertEqual(cell(-0.0), (0, -F(1, 2**150), F(1, 2**150)))
        u = 2.0**-149
        self.assertEqual(cell(u)[1], cell(0.0)[2])
        self.assertEqual(cell(1.0)[1:], (1 - F(1, 2**25), 1 + F(1, 2**24)))
        top = float.fromhex("0x1.fffffep127")
        self.assertEqual(cell(top)[2], 2**128 - 2**103)
        self.assertEqual(cell(-top)[1], -cell(top)[2])
        for value in (True, 1 / 3, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                cell(value)


if __name__ == "__main__":
    unittest.main()
