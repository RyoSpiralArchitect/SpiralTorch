"""Verify the prospective synthetic split and its scale-matched control without a decoder."""
from collections import Counter
import json
import hashlib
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

    def test_saved_scores_reproduce_all_gates(self):
        folder = api["PLAN"].parent
        data = json.loads((folder/"cue-magnitude-inputs.json").read_bytes())
        report = json.loads((folder/"cue-magnitude-results.json").read_bytes())
        self.assertEqual(data["folds"], api["materialize"](plan))
        self.assertEqual(report["split_id"], api["fingerprint"](data["folds"]))
        self.assertEqual(report["plan_sha256"], hashlib.sha256(api["PLAN"].read_bytes()).hexdigest())
        self.assertEqual(report["counts"], plan["budget"])
        coordinates = {int(m): s for m,s in report["input_coordinates"].items()}
        self.assertEqual(set(coordinates), set(range(11))-{3,5})
        self.assertTrue(all(-1. <= s <= 1. for s in coordinates.values()))
        groups, passed = {}, []

        def check(rows, claimed):
            self.assertEqual(len(rows), claimed["n"])
            self.assertEqual(sum(r["target_rank"]==1 for r in rows), claimed["top1"])
            self.assertEqual(math.fsum(r["nll"] for r in rows)/len(rows), claimed["mean_nll"])
            return claimed["mean_nll"]

        def better(values):
            return values["coordinate"] < min(values[a] for a in ("unit_polarity","rms_polarity"))

        self.assertEqual(len(report["folds"]), len(data["folds"]))
        for inputs, result in zip(data["folds"], report["folds"]):
            self.assertEqual((inputs["seed"],inputs["held_out"]), (result["seed"],result["held_out"]))
            self.assertEqual(result["rms_radius"], api["radii"]([coordinates[ids[0]] for ids,_ in inputs["train"]]))
            losses = {}
            for arm in plan["arms"]:
                output = result["arms"][arm]
                self.assertEqual(len(output["per_prefix"]), len(inputs["test"]))
                self.assertEqual(len(output["cue"]), 3)
                held = []
                for (ids,y),row in zip(inputs["test"],output["per_prefix"]):
                    self.assertTrue(math.isfinite(row["nll"]) and row["nll"]>=0)
                    self.assertTrue(1 <= row["target_rank"] <= plan["vocab"])
                    if ids[0] in inputs["held_out"]:
                        held.append(row)
                        groups.setdefault((arm,y), []).append(row)
                        groups.setdefault((arm,"unseen"), []).append(row)
                    else:
                        groups.setdefault((arm,"seen"), []).append(row)
                losses[arm] = check(held, output["unseen"])
            passed.append(better(losses))
            self.assertEqual(passed[-1], result["unseen_win"])
        for arm in plan["arms"]:
            for part in ("seen","unseen"):
                check(groups[arm,part], report[part][arm])
        for y in plan["targets"]:
            passed.append(better({a:check(groups[a,y],report["unseen_by_target"][str(y)][a]) for a in plan["arms"]}))
        coverage = any(len({abs(s) for s in coordinates.values() if s*sign>0})>1 for sign in (1,-1))
        self.assertEqual(report["magnitude_coverage"], coverage)
        self.assertEqual(report["primary_gate_passed"], coverage and all(passed))


if __name__ == "__main__":
    unittest.main()
