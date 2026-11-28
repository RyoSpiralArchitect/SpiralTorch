"""Score replay rejects a changed vocabulary row, candidate orientation or aggregate."""

import copy
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parent
api = runpy.run_path(str(ROOT / "audit_paired_role.py"))


class PairedRoleReplay(unittest.TestCase):
    def test_saved_evidence(self):
        self.assertEqual(
            api["audit"](), json.loads((ROOT / "paired-role-summary.json").read_bytes())
        )

    def test_corrupted_scores(self):
        frame = json.loads((ROOT / "paired-role-inputs.json").read_bytes())["folds"][0][
            "test"
        ][0]
        scores = json.loads((ROOT / "paired-role-results.json").read_bytes())["folds"][
            0
        ]["scores"]["rank"][0]
        for kind in (
            "wrong vocabulary",
            "reversed candidates",
            "missing lane",
            "tampered margin",
            "unrelated logit",
        ):
            f, rows = copy.deepcopy((frame, scores))
            if kind == "wrong vocabulary":
                rows[0]["logits"].pop()
            elif kind == "reversed candidates":
                f[2], f[3] = f[3], f[2]
            elif kind == "missing lane":
                rows.pop()
            elif kind == "tampered margin":
                rows[1]["margin"] += 1
            else:
                rows[1]["logits"][0] += 10
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                api["checked_pair"](rows, f)
        pair = api["checked_pair"](scores, frame)
        with self.assertRaises(ValueError):
            api["check_summary"](
                [pair],
                dict(pairs=2, both_correct=0, both_wrong=0, same_payload=1, tied=0),
            )


if __name__ == "__main__":
    unittest.main()
