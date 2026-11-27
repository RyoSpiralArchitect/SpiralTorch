import copy
import json
import math
from pathlib import Path
import re
import unittest

import pilot as p
from readback import decompose, from_scores


class ProtocolTests(unittest.TestCase):
    def test_saved_scores_refuse_a_changed_primary_or_lane_claim(self):
        here = Path(__file__).parent
        rows = [json.loads(line) for line in (here / "scores.jsonl").read_bytes().splitlines()]
        actual = json.loads((here / "results.json").read_bytes())
        reg = actual["registered"]
        self.assertEqual(len(from_scores(reg, rows)["paired"]), 3)
        for key, value in (("mean_delta_nll", 1.), ("decision", "lower_in_all_orders")):
            with self.assertRaisesRegex(ValueError, "wrong primary result"):
                from_scores({**reg, key: value}, rows)
        changed = copy.deepcopy(reg)
        changed["learned_minus_fixed"][0]["earlier_delta_nll"] += 0.01
        with self.assertRaisesRegex(ValueError, "wrong cue distance"):
            from_scores(changed, rows)

    def test_readback_splits_candidate_mass_from_choice(self):
        mass, within = decompose(-math.log(0.18), math.log(0.18 / 0.42))
        self.assertAlmostEqual(mass, -math.log(0.60))
        self.assertAlmostEqual(within, -math.log(0.30))
        self.assertEqual(decompose(1001., -1000.), (1., 1000.))
        with self.assertRaisesRegex(ValueError, "invalid implied"):
            decompose(0., 0.)

    @staticmethod
    def symbolic_rows():
        vocab = {}
        def encode(text):
            return [vocab.setdefault(w, len(vocab)) for w in re.findall(r"[A-Za-z]+|[.;]", text)]
        rows = p.texts()
        for r in rows:
            r.update(ids=encode(r["prompt"]), gold_id=encode(r["gold"])[0], foil_id=encode(r["foil"])[0])
        return rows

    def test_train_orders_and_balanced_unseen_groups(self):
        rows = self.symbolic_rows()
        plan = p.protocol(rows)
        p.validate(plan)
        self.assertEqual(len(set(tuple(v) for v in plan["orders"].values())), 3)
        for order in plan["orders"].values():
            self.assertEqual(set(order), {r["key"] for r in rows if r["split"] == "train"})
        broken = copy.deepcopy(plan)
        broken["data"][0]["ids"].reverse()
        with self.assertRaisesRegex(ValueError, "cue position"):
            p.validate(broken)
        broken = copy.deepcopy(plan)
        broken["orders"]["13"][0] = rows[-1]["key"]
        with self.assertRaisesRegex(ValueError, "recipe or train order"):
            p.validate(broken)

    def test_journal_cannot_skip_or_substitute_a_call(self):
        ledger = []
        for op, budget in (("score", 128), ("update", 144)):
            for i in range(1, budget + 1):
                fields = dict(owner="13/fixed", key=str(i))
                ledger.extend([dict(kind="begin", operation=op, index=i, **fields), dict(kind=op, **fields)])
        p.check_calls(ledger)
        with self.assertRaisesRegex(ValueError, "wrong executed calls"):
            p.check_calls(ledger[:-1])
        with self.assertRaisesRegex(ValueError, "unbound call"):
            p.check_calls([*ledger[:-1], {**ledger[-1], "owner": "13/learned"}])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            p.check_calls([ledger[0], *ledger])


if __name__ == "__main__":
    unittest.main()
