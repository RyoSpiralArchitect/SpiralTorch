"""Replay receipts, not models. Check that altered call order, owners and scores fail closed."""
import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import study


class SavedResultTests(unittest.TestCase):
    def test_original_result_matches_registered_calls(self):
        summary = study.audit(study.plan(), HERE / "events.jsonl")
        self.assertEqual(summary, json.loads((HERE / "results.json").read_bytes()))
        saved = json.loads((HERE / "path.json").read_bytes())
        self.assertEqual(saved["journal"], summary["journal"])
        self.assertEqual({k: v["checkpoint"] for k, v in saved["owners"].items()}, summary["checkpoints"])

    def test_rejects_changed_evidence_without_model(self):
        events = [json.loads(line) for line in (HERE / "events.jsonl").read_bytes().splitlines()]
        ui = next(i for i,e in enumerate(events) if e["kind"] == "end" and e["op"] == "update")
        si = next(i for i,e in enumerate(events) if e["kind"] == "end" and e["op"] == "score")
        damage = [
            lambda es: es.__delitem__(si-1),
            lambda es: es[ui]["data"]["ray"]["geometry"].update(origin_id="sha256:wrong"),
            lambda es: es[ui]["data"]["ray"].update(realized_l2=0.),
            lambda es: es[si]["data"]["report"].update(gold_id=-1),
            lambda es: es[-1].update(counts=dict(update=143, score=128)),
        ]
        with TemporaryDirectory() as temp:
            for i, corrupt in enumerate(damage):
                es = copy.deepcopy(events)
                corrupt(es)
                path = Path(temp) / str(i)
                study.pilot.save(path, b"\n".join(map(study.canonical, es)))
                with self.subTest(case=i), self.assertRaises(ValueError):
                    study.audit(study.plan(), path)
