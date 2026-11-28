"""Verify the prospective synthetic split and its scale-matched control without a decoder."""
from collections import Counter
import json
import math
from pathlib import Path
import runpy
import unittest


api = runpy.run_path(str(Path(__file__).resolve().parents[3] / "examples/compare_token_cue_magnitude.py"))
plan = json.loads(api["PLAN"].read_bytes())


class CueMagnitudePlan(unittest.TestCase):
    def test_blind_split(self):
        folds = api["materialize"](plan)
        self.assertEqual(api["fingerprint"](folds), plan["split_id"])
        markers = [0, 1, 2, 4, 6, 7, 8, 9, 10]
        self.assertEqual(sorted(m for f in folds for m in f["held_out"]), markers)
        unique_tails = set()
        for f in folds:
            held = set(f["held_out"])
            self.assertEqual(len(held), 3)
            for part, expected in [("train", set(markers)-held), ("test", set(markers))]:
                rows = f[part]
                self.assertEqual(len(rows), len(expected)*8)
                groups = {}
                for (marker, *tail), target in rows:
                    self.assertFalse(held.intersection(tail))
                    self.assertEqual(target, [1, 4, 7][markers.index(marker)%3])
                    groups.setdefault(tuple(tail), []).append(marker)
                self.assertEqual(len(groups), 8)
                self.assertTrue(all(sorted(ms) == sorted(expected) for ms in groups.values()))
                self.assertFalse(unique_tails.intersection(groups))
                unique_tails.update(groups)
            self.assertEqual(Counter(t for ids,t in f["test"] if ids[0] in held), {1:8,4:8,7:8})
        train = sum(len(f["train"]) for f in folds)
        test = sum(len(f["test"]) for f in folds)
        self.assertEqual(plan["budget"], dict(model_updates=0,cue_updates=36,
                         native_gradient_calls=3*4*train, scored_logits=4*test))

    def test_sign_matched_training_energy(self):
        xs = [-1., -0.25, -0., 0.125, 0.25, 0.75]
        radii = api["radii"](xs)
        for sign in ("negative", "positive"):
            group = [x for x in xs if api["side"](x)==sign]
            self.assertAlmostEqual(sum(x*x for x in group), len(group)*radii[sign]**2)
        self.assertEqual(radii["zero"], 0.)
        self.assertAlmostEqual(api["radii"]([0., 0.5])["negative"], math.sqrt(0.125))
        self.assertEqual(api["radii"]([-0.]), dict(negative=0., positive=0., zero=0.))


if __name__ == "__main__":
    unittest.main()
