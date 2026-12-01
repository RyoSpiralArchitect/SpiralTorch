"""Replay the frozen probe and exercise its weak-lane, radius and orientation checks."""

import copy
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parent
api = runpy.run_path(str(ROOT / "audit_role_margin.py"))


class MarginProbe(unittest.TestCase):
    def test_replay(self):
        self.assertEqual(
            api["audit"](), json.loads((ROOT / "role-margin-summary.json").read_bytes())
        )

    def test_direction_at_ties(self):
        for a, b, label in [
            (-1, -2, "wrong_way"),
            (-1, -1, "flat"),
            (-1, 0, "right_short"),
            (0, 0, "flat"),
            (0, 1, "crossed"),
            (1, -1, "initially_positive"),
        ]:
            self.assertEqual(api["direction"](a, b), label)

    def test_rejects_changed_data_and_float_budget(self):
        fold = json.loads((ROOT / "role-margin-results.json").read_bytes())["folds"][0]
        frame = json.loads((ROOT / "role-margin-train.json").read_bytes())["folds"][0][
            "train"
        ][0]
        trial = fold["trials"][0]
        radius = fold["radius"]
        goal = trial["proposal"]["target_margin"]
        for mode in (
            "lane",
            "id",
            "logits",
            "distance",
            "gain",
            "outside",
            "not stored f32",
        ):
            t = copy.deepcopy(trial)
            p = t["proposal"]
            if mode == "lane":
                t["weak"] = 1 - t["weak"]
            elif mode == "id":
                p["tokens"].reverse()
            elif mode == "logits":
                t["scores"]["local"][t["weak"]][0] += 1.0
            elif mode == "distance":
                p["max_distance"] *= 2
            elif mode == "gain":
                p["measured_gain"] *= 2
            elif mode == "outside":
                p["candidate_role"] = [1.0, 0.0, 0.0]
            else:
                p["candidate_role"] = [0.1, 0.0, 0.0]
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                api["checked"](t, frame, radius, goal)


if __name__ == "__main__":
    unittest.main()
