from collections import Counter, defaultdict
import json
from pathlib import Path
import runpy
import unittest


api = runpy.run_path(
    str(Path(__file__).resolve().parents[3] / "examples/learn_token_cue_axis.py")
)
plan = json.loads(api["PLAN"].read_bytes())


class RetrievalDesign(unittest.TestCase):
    def test_registered_inputs(self):
        folds = api["materialize"](plan)
        self.assertEqual(api["digest"](folds), plan["input_id"])
        self.assertEqual(
            json.loads((api["BENCH"] / "axis-retrieval-inputs.json").read_bytes()),
            dict(folds=folds, input_id=plan["input_id"]),
        )
        self.assertEqual(sorted(m for f in folds for m in f["held"]), plan["markers"])
        used = set()
        for f in folds:
            for part in ("train", "test"):
                groups = defaultdict(list)
                codes = set()
                for row in f[part]:
                    m, left, a, b, right, c, d, e = row["ids"]
                    self.assertNotEqual(left, right)
                    self.assertEqual(
                        (row["gold"], row["foil"]),
                        (left, right) if m % 2 == 0 else (right, left),
                    )
                    self.assertTrue(
                        {left, right} <= set(plan["payloads"])
                        and {a, b, c, d, e} <= set(plan["noise"])
                    )
                    if part == "train":
                        self.assertFalse(set(row["ids"]) & set(f["held"]))
                    codes.add((a, b, c, d, e))
                    groups[tuple(row["ids"][1:])].append(row)
                self.assertEqual((len(codes), len(groups)), (3, 18))
                self.assertFalse(used & codes)
                used |= codes
                for rs in groups.values():
                    markers = {x["ids"][0] for x in rs}
                    self.assertEqual(
                        markers,
                        set(plan["markers"])
                        - (set(f["held"]) if part == "train" else set()),
                    )
                    self.assertEqual(len(markers), len(rs))
                    if part == "train":
                        self.assertEqual(
                            Counter(x["sham"] for x in rs),
                            Counter(x["gold"] for x in rs),
                        )
                        self.assertEqual(sum(x["sham"] == x["gold"] for x in rs), 2)
                if part == "train":
                    for m in markers:
                        by = [r for r in f[part] if r["ids"][0] == m]
                        self.assertEqual(sum(r["sham"] == r["ids"][1] for r in by), 9)
        train = sum(len(f["train"]) for f in folds)
        test = sum(len(f["test"]) for f in folds)
        self.assertEqual(
            plan["budget"],
            dict(
                axis_fits=6,
                origin_gradient_queries=2 * train,
                cue_gradient_queries=4 * 4 * train,
                cue_updates=48,
                scored_logits=5 * test,
                model_updates=0,
            ),
        )

    def test_published_outcomes_can_be_recounted_without_a_model(self):
        audit = runpy.run_path(str(api["BENCH"] / "audit_axis_retrieval.py"))["audit"]()
        self.assertEqual(
            audit,
            json.loads((api["BENCH"] / "axis-retrieval-summary.json").read_bytes()),
        )

    def test_both_correct_requires_strict_margins_and_the_same_frame(self):
        rs = [
            ({"ids": [m, 6, i, 7]}, {"nll": 1.0, "top1": False, "margin": v})
            for i, vs in enumerate([(1, 1), (0, 1), (-1, 1)])
            for m, v in enumerate(vs)
        ]
        self.assertEqual(api["aggregate"](list(reversed(rs)))["both_correct"], 1)
        for bad in (rs[:-1], rs + [rs[-1]]):
            with self.assertRaises(ValueError):
                api["aggregate"](bad)


if __name__ == "__main__":
    unittest.main()
