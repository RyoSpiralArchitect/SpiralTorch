import copy
from collections import Counter
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study


class ObjectiveTests(unittest.TestCase):
    def test_registered_schedule_and_no_split_overlap(self):
        p = study.plan()
        keys = study.members(p["rows"])
        calls = list(study.schedule(p))
        self.assertEqual(Counter(op for op, _, _ in calls), {"score": 128, "update": 144})
        for op, _, key in calls:
            self.assertEqual(keys[key]["split"], "eval" if op == "score" else "train")
        for seed, sequence in p["orders"].items():
            for arm in study.ARMS:
                self.assertEqual([k for op, owner, k in calls if op == "update" and owner == f"{seed}/{arm}"], sequence)
        bad = copy.deepcopy(p)
        bad["rows"][-1]["gold_index"] ^= 1
        with self.assertRaises(ValueError):
            study.validate(bad)

    def test_a_color_bias_is_not_query_binding(self):
        p = study.plan()
        held = [r for r in p["rows"] if r["split"] == "eval"]
        def score(r, direction):
            i = r["gold_index"]
            v = [0., 1.] if direction is None else [float(j == i) for j in (0, 1)]
            m = v[i]-v[1-i]
            w = math.log1p(math.exp(-m))
            return dict(choice_logits=v, gold_minus_best_rival=m, gold_id=r["choices"][i],
                        menu_winner_id=r["choices"][int(v[1]>v[0])], greedy_id=1,
                        target_tokens=1, contrasted_tokens=1, within_nll=w, coverage_nll=2., full_nll=2.+w)
        scores = {f"{s}/{arm}": [score(r, None if arm == "full" else True) for r in held]
                  for s in p["orders"] for arm in study.ARMS}
        a = study.summarize(p, scores)
        self.assertTrue(a["better_query_binding_in_every_order"] and a["lower_conditional_loss_in_every_order"])
        for s in p["orders"]:
            self.assertEqual(a["endpoints"][f"{s}/full"]["strict_correct"], 8)
            self.assertEqual(a["within_minus_full"][s]["both_correct"], 8)
        scores["13/full"][0]["menu_winner_id"] = -1
        with self.assertRaises(ValueError):
            study.summarize(p, scores)


if __name__ == "__main__":
    unittest.main()
