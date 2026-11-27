import copy
import re
import unittest

import pilot as p


class ProtocolTests(unittest.TestCase):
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
