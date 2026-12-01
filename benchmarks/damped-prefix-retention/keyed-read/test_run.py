"""Study contracts; --native additionally exercises both real APIs on made-up token IDs."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as runner
from run import c


class ContractTests(unittest.TestCase):
    def test_registered_calls_are_split_and_paired(self):
        p = c.registered()
        calls = list(c.schedule(p))
        self.assertEqual(Counter(t[0] for t in calls), dict(direction=48, update=144, score=128))
        self.assertEqual(len(calls), len(set(calls)))
        self.assertTrue(all(key.startswith("eval/" if op == "score" else "train/") for op, _, _, key in calls))
        for order, keys in p["orders"].items():
            for arm in c.ARMS:
                self.assertEqual([k for op, o, a, k in calls if (op, o, a) == ("update", order, arm)], keys)
        for left, right in zip(calls[::2], calls[1::2]):
            self.assertEqual(left[:2] + left[3:], right[:2] + right[3:])
            self.assertNotEqual(left[2], right[2])

    def test_directions_normalize_members_before_averaging(self):
        a = c.unit(struct.pack("<2f", 1, 0), 1)
        b = c.unit(struct.pack("<2f", -1e-20, 0), 1)
        self.assertEqual(c.mean_unit_length([a, b]), 0.)
        self.assertEqual(c.mean_unit_length([a, a]), 1.)
        for raw in [struct.pack("<2f", 0, 0), struct.pack("<2f", math.inf, 0)]:
            with self.assertRaises(ValueError):
                c.unit(raw, 1)

    def test_gate_is_inclusive_and_must_hold_in_every_order(self):
        p = dict(orders=["a", "b"], nll_floor=.001)
        endpoints = {f"{o}/{a}": dict(both_correct=int(a=="keyed"), within_nll=.001 if a=="uniform" else 0.)
                     for o in p["orders"] for a in c.ARMS}
        sizes = dict(uniform=.5, keyed=.5)
        self.assertTrue(c.decisions(p, endpoints, sizes)["behavior_gate"])
        self.assertFalse(c.decisions(p, endpoints, sizes)["keyed_more_coherent"])
        endpoints["b/keyed"]["within_nll"] = .000001
        self.assertFalse(c.decisions(p, endpoints, sizes)["behavior_gate"])
        endpoints["b/keyed"].update(both_correct=0, within_nll=0.)
        self.assertFalse(c.decisions(p, endpoints, sizes)["behavior_gate"])

    def test_tied_query_does_not_count_as_a_correct_pair(self):
        entries = []
        for lane, margin in enumerate([1., 0.]):
            nll = math.log1p(math.exp(-margin))
            row = dict(choices=[1, 2], gold_index=0, block=0, swap=0, lane=lane)
            report = dict(choice_logits=[margin, 0.], gold_id=1, gold_minus_best_rival=margin, menu_winner_id=1,
                          greedy_id=1, target_tokens=1, contrasted_tokens=1, within_nll=nll, full_nll=nll, coverage_nll=0.)
            entries.append((row, report))
        self.assertEqual(c.metrics(entries)["both_correct"], 0)
        self.assertEqual(c.metrics(entries)["ties"], 1)
        with self.assertRaises(ValueError):
            c.metrics(entries[:1])

    def test_negative_dot_alone_is_not_a_matched_gradient_ray(self):
        p = dict(member_step_l2=1/256, relative_step_tolerance=.001, controls=dict(trainable_values=6))
        g = dict(origin_id="old", result_id="new", trainable_values=6, realized_l2=1/256,
                 gradient_l2=1., gradient_dot_step=-1/256)
        ray = dict(geometry=g, gradient_l2=1., gradient_dot_step=-1/256, relative_vector_error=0.,
                   realized_l2=1/256, requested_l2=1/256, mode="geometry", lora=None,
                   method="selected_parameter_gradient_ray_f32.v1")
        c.check_ray(p, ray, "old", "new")
        g["gradient_dot_step"] = ray["gradient_dot_step"] = -1e-8
        with self.assertRaisesRegex(ValueError, "negative-gradient ray"):
            c.check_ray(p, ray, "old", "new")

    def test_new_destination_cannot_reuse_the_plan_under_the_same_parent(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"one"
            runner.claim_attempt(dest, "fixture-plan", "fixture-extension")
            original = (dest/"attempt.json").read_bytes()
            with self.assertRaises(FileExistsError):
                runner.claim_attempt(Path(tmp)/"two", "fixture-plan", "another-extension")
            self.assertFalse((Path(tmp)/"two").exists())
            self.assertEqual(original, (Path(tmp)/".keyed-read-fixture-plan.attempt.json").read_bytes())


def synthetic_plan(base):
    rows = []
    for split, n in [("train", 24), ("eval", 16)]:
        for i in range(n):
            rows.append(dict(key=f"fabricated/{split}/{i}", split=split, block=i//4, swap=i//2%2, lane=i%2,
                             ids=[1 if split == "train" else 2, i//10+1, i%10+1, 3], choices=[7, 8], gold_index=i%2))
    keys = [r["key"] for r in rows if r["split"] == "train"]
    return dict(rows=rows, orders={"a": keys, "b": keys[::-1], "c": keys[7:]+keys[:7]}, site="transformer.h.1.mlp",
                controls=dict(trainable_values=6), options=dict(initial_gate=0, rotation="quarter_turn",
                learnable_retention=False, strength=.5, retention=.75), objective_mix=1., member_step_l2=1/256,
                relative_step_tolerance=.001, base_model_identity=base.base_model_identity, nll_floor=.001,
                budgets=dict(seconds=600))


class NativeStudyTests(unittest.TestCase):
    def test_tiny_native_runner_replays_its_exact_evidence(self):
        import spiraltorch as st
        sys.path.insert(0, str(HERE.parents[2]/"bindings/st-py/tests"))
        from test_native_damped_prefix_transport import load_base

        base = load_base()
        p = synthetic_plan(base)
        counts = Counter()
        fake_pin = sha256(c.canonical(p)).hexdigest()
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"fixture"
            runner.claim_attempt(dest, fake_pin, "synthetic-test")
            with (dest/"events.jsonl").open("xb") as journal:
                def event(kind, **fields):
                    journal.write(c.canonical(dict(kind=kind, **fields)) + b"\n")
                event("start", plan=fake_pin, extension="synthetic-test", sources=runner.sources(),
                      threads=dict.fromkeys(runner.THREADS, "1"))
                runner.exercise(st, base, p, dest, event, counts)
                event("complete", counts=counts, seconds=0., foreign_ml=[])
            result = runner.check_evidence(p, dest, "synthetic-test", fake_pin)
            self.assertEqual(result["counts"], c.COUNTS)
            self.assertEqual(len(result["endpoints"]), 8)
            self.assertEqual(len(list(dest.glob("*-??.json"))), 14)
            with (dest/runner.filename("c", "keyed", 12)).open("ab") as stream:
                stream.write(b" ")
            with self.assertRaisesRegex(ValueError, "checkpoint bytes"):
                runner.check_evidence(p, dest, "synthetic-test", fake_pin)


class EvidenceTests(unittest.TestCase):
    def test_replay_checks_the_raw_directions_and_checkpoint_arm(self):
        # Construct a small, intentionally tied transcript, not model output.
        # A single basis-vector descent has an exactly representable f32 step.
        base_id = "sha256:" + "a"*64
        p = synthetic_plan(SimpleNamespace(base_model_identity=base_id))
        pin = sha256(c.canonical(p)).hexdigest()
        rows = {r["key"]: r for r in p["rows"]}
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"fabricated"
            runner.claim_attempt(dest, pin, "not-a-binary")
            stream = []
            def event(kind, **data):
                stream.append(dict(kind=kind, **data))

            def state(order, arm, step):
                ts = [dict(name=k, shape=[3], role="parameter", requires_grad=True,
                           values=[step/256 if k == "gate" else 0., 0., 0.]) for k in ("gate", "bias")]
                ts.append(dict(name="retention_logit", shape=[], role="parameter", requires_grad=False,
                               values=[1.0986123]))
                recipe = dict(schema=c.SCHEMAS[arm], features=3, rotation="quarter_turn", strength=.5, max_values=1_048_576)
                blob = c.canonical(dict(schema="spiraltorch.geometry_adapter_artifact.v1", policy="full_prefix_f32_no_cache.v1",
                                        base_model_identity=base_id, training=True, placements=[dict(
                                            path=p["site"], training=True, recipe=recipe, tensors=ts)]))
                if step in (0, 12, 24):
                    (dest/runner.filename(order, arm, step)).write_bytes(blob)
                return "sha256:" + sha256(blob).hexdigest()

            event("start", plan=pin, extension="not-a-binary", sources=runner.sources(),
                  threads=dict.fromkeys(runner.THREADS, "1"))
            origins = {arm: state("initial", arm, 0) for arm in c.ARMS}
            event("origins", ids=origins)
            counts, steps, endpoints, raw = Counter(), Counter(), {}, bytearray()
            loss = math.log(2)
            obj = dict(mix=1., target_tokens=1, contrasted_tokens=1, rival_ids=1, declared_ce=loss, loss=loss)
            for op, order, arm, key in c.schedule(p):
                who = order, arm
                before = endpoints.get(who, origins[arm])
                counts[op] += 1
                call = dict(op=op, order=order, arm=arm, key=key, number=counts[op], before=before)
                event("begin", **call)
                if op == "score":
                    row = rows[key]
                    data = dict(report=dict(choice_logits=[0., 0.], gold_id=row["choices"][row["gold_index"]],
                        gold_minus_best_rival=0., menu_winner_id=7, greedy_id=7, within_nll=loss,
                        coverage_nll=0., full_nll=loss, target_tokens=1, contrasted_tokens=1))
                elif op == "direction":
                    vec = struct.pack("<6f", -1., 0., 0., 0., 0., 0.)
                    raw.extend(vec)
                    data = dict(objective=obj, digest=sha256(vec).hexdigest())
                else:
                    steps[who] += 1
                    after = endpoints[who] = state(order, arm, steps[who])
                    motion = dict(gradient_l2=1., realized_l2=1/256, gradient_dot_step=-1/256)
                    ray = dict(**motion, geometry=dict(**motion, origin_id=before, result_id=after, trainable_values=6),
                               method="selected_parameter_gradient_ray_f32.v1", mode="geometry", lora=None,
                               relative_vector_error=0., requested_l2=1/256)
                    data = dict(objective=obj, ray=ray, after=after, retention=runner.earlier.RETENTION)
                event("end", **call, result=data)
            event("complete", counts=counts, seconds=0., foreign_ml=[])
            (dest/"events.jsonl").write_bytes(b"".join(c.canonical(e) + b"\n" for e in stream))
            gradients = dest/"directions.f32le"
            gradients.write_bytes(raw)
            replay = lambda: runner.check_evidence(p, dest, "not-a-binary", pin)
            result = replay()
            self.assertEqual(result["counts"], c.COUNTS)
            self.assertEqual(result["mean_unit_lengths"], dict(uniform=1., keyed=1.))
            self.assertFalse(result["behavior_gate"])
            with gradients.open("ab") as f:
                f.write(b"extra")
            with self.assertRaisesRegex(ValueError, "additional work"):
                replay()
            gradients.write_bytes(raw)
            checkpoint = dest/runner.filename("a", "keyed", 12)
            wrong = (dest/runner.filename("a", "uniform", 12)).read_bytes()
            checkpoint.write_bytes(wrong)
            with self.assertRaisesRegex(ValueError, "checkpoint bytes"):
                replay()
            with self.assertRaisesRegex(ValueError, "transport recipe"):
                c.check_artifact(wrong, "sha256:"+sha256(wrong).hexdigest(), base_id, "keyed", p["site"], 3)


if __name__ == "__main__":
    native = "--native" in sys.argv
    tests = unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests)
    tests.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(EvidenceTests))
    if native:
        tests.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(NativeStudyTests))
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful())
