"""Public byte LM bindings: portable construction plus opt-in real GPU learning."""
import ast
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
import unittest

import spiraltorch as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from byte_release_evidence import retain, encoded as evidence_json
SPEC = importlib.util.spec_from_file_location("byte_example", ROOT / "bindings/st-py/examples/resident_byte_geometry_lm.py")
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)
NAMES = (
    "ByteLmBatch", "ByteDecoderGeometryPlan", "ByteDecoderPlan", "ByteDecoderCheckpoint",
    "ByteDecoderCheckpointSnapshot", "ResidentByteBatch", "ResidentByteDecoder",
    "ByteDecoderForward", "ByteDecoderGradients",
)
MODES = ("none", "headwise", "mixture", "query_mixture") + example.METRICS


def qualification_plan():
    plan = example.make_plan()
    retain("decoder_input", lambda: {
        "initial-checkpoint.json": plan.initial_checkpoint().to_json(),
        "windows.json": evidence_json([list(b"abcde"), list(b"xyzxy")]),
    })
    return plan


def batch():
    return st.nn.ByteLmBatch.from_windows([b"abcde", b"xyzxy"])


def values(tensor):
    return tensor.snapshot().read_values()


def bits(values):
    return struct.pack(f"<{len(values)}f", *values)


def gradients(model):
    forward = model.forward(model.prepare_batch(batch()))
    loss = forward.next_byte_loss()
    return loss, model.backward(forward, loss.prediction_gradient_tensor())


def step(model, data, rate=0.125):
    forward = model.forward(data)
    loss = forward.next_byte_loss()
    gradients = model.backward(forward, loss.prediction_gradient_tensor())
    model.sgd(gradients, rate).read()
    return values(loss.loss_tensor())[0]


class BytePortable(unittest.TestCase):
    def test_exports_and_stubs(self):
        namespace = {}
        exec("from spiraltorch.nn import *", namespace)
        classes = {n.name: n for n in ast.parse((ROOT / "bindings/st-py/spiraltorch/__init__.pyi").read_text()).body
                   if isinstance(n, ast.ClassDef)}
        exposed = {n.target.id for n in classes["_NnModule"].body if isinstance(n, ast.AnnAssign)}
        for name in NAMES:
            self.assertIn(name, st.nn.__all__)
            self.assertIs(namespace[name], getattr(st._rs.nn, name))
            self.assertIn("_Nn" + name, classes)
            self.assertIn(name, exposed)
            with self.assertRaises(TypeError):
                getattr(st.nn, name)()
        methods = {n.name for n in classes["_NnResidentByteDecoder"].body if isinstance(n, ast.FunctionDef)}
        for name in ("sgd_with_rates_clipped", "adamw_with_rates_clipped", "router_only_rates"):
            self.assertIn(name, methods)
            if st.wgpu_kernel_reports_available():
                self.assertTrue(callable(getattr(st.nn.ResidentByteDecoder, name)))
        backward = next(n for n in classes["_NnResidentByteDecoder"].body
                        if isinstance(n, ast.FunctionDef) and n.name == "backward")
        self.assertIn("retain_geometry_split", [a.arg for a in backward.args.kwonlyargs])
        self.assertIn("retain_geometry_pair_block", [a.arg for a in backward.args.kwonlyargs])
        self.assertIn("retain_geometry_router_block", [a.arg for a in backward.args.kwonlyargs])
        methods = {n.name for n in classes["_NnByteDecoderGradients"].body if isinstance(n, ast.FunctionDef)}
        for name in ("block_stack_input_gradient_tensor", "geometry_input_gradient_tensor",
                     "geometry_drive_gradient_tensor", "geometry_pair_bias_gradient_tensor",
                     "geometry_router_logits_gradient_tensor"):
            self.assertIn(name, methods)
            if st.wgpu_kernel_reports_available():
                self.assertTrue(callable(getattr(st.nn.ByteDecoderGradients, name)))

    def test_bytes_and_document_boundaries(self):
        data = st.nn.ByteLmBatch.from_documents([b"012345", bytes([0, 255, 128, 64])], [(0, 2), (1, 0)], 3)
        self.assertEqual(data.shape, (2, 3))
        self.assertEqual(data.input_bytes, b"234" + bytes([0, 255, 128]))
        self.assertEqual(data.target_bytes, b"345" + bytes([255, 128, 64]))
        for windows in ([], [b"a"], [b"ab", b"xyz"]):
            with self.assertRaises(ValueError):
                st.nn.ByteLmBatch.from_windows(windows)
        for windows in (["abc"], [[1, 2, 3]], [bytearray(b"abc")]):
            with self.assertRaises(TypeError):
                st.nn.ByteLmBatch.from_windows(windows)
        for selection, steps in (([(0, 4)], 2), ([(1, 0)], 1), ([(0, 0)], 0)):
            with self.assertRaises(ValueError):
                st.nn.ByteLmBatch.from_documents([b"012345"], selection, steps)
        for selection, steps in (([(False, 0)], 1), ([(0, True)], 1), ([(0, 0)], True)):
            with self.assertRaises(TypeError):
                st.nn.ByteLmBatch.from_documents([b"abc"], selection, steps)

    def test_all_geometry_modes_share_checkpoint_protocol(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                plan = example.make_plan(mode)
                self.assertEqual(plan.input_shape, (2, 4, 4))
                self.assertEqual(plan.output_shape, (2, 4, 256))
                self.assertEqual((plan.block_count, plan.position_capacity, plan.embedding_width), (1, 4, 4))
                checkpoint = plan.initial_checkpoint()
                restored = st.nn.ByteDecoderCheckpoint.from_json(checkpoint.to_json())
                self.assertEqual(restored.attempted_revision, 0)
                self.assertIsNone(restored.adamw_config)
                self.assertEqual(restored.to_json(), checkpoint.to_json())
                self.assertEqual(restored.plan().parameter_layout(), plan.parameter_layout())
                layout = plan.parameter_layout()
                self.assertEqual(layout["head"][1], layout["count"])
                if mode == "none":
                    self.assertIsNone(plan.causal_geometry)
                    self.assertIsNone(layout["geometry"])
                else:
                    self.assertEqual(plan.causal_geometry.contextual, mode == "query_mixture")
                    if mode in example.METRICS:
                        self.assertEqual(plan.causal_geometry.pair_metric, mode)
                    self.assertEqual(layout["geometry"]["all"][0], 2)

    def test_geometry_validation_and_immutable_builders(self):
        plan = example.make_plan("query_mixture")
        before = plan.initial_checkpoint().to_json()
        g = plan.causal_geometry
        with self.assertRaises(ValueError):
            g.with_pair_metric("fisher")
        with self.assertRaises(ValueError):
            g.with_mixture([example.METRICS[0]] * 2, [[0.] * 4], [[1.] * 4])
        with self.assertRaises(ValueError):
            g.with_mixture(list(example.METRICS), [[0.] * 8], [[0.] * 8])
        with self.assertRaises(ValueError):
            g.with_head_pair_metrics([[example.METRICS[0]]])
        with self.assertRaises(ValueError):
            g.with_query_projections([])
        with self.assertRaises(ValueError):
            plan.with_causal_geometry(g)
        with self.assertRaises(ValueError):
            plan.with_initial_geometry_raw_gains([[math.nan, 0.]])
        self.assertFalse(g.with_pair_metric(example.METRICS[0]).contextual)
        self.assertTrue(g.contextual)
        self.assertNotEqual(plan.with_initial_geometry_raw_gains([[0., 0.]]).initial_checkpoint().to_json(), before)
        self.assertEqual(plan.initial_checkpoint().to_json(), before)

    def test_checkpoint_rejects_nonzero_router_weight_lost_to_zero(self):
        original = example.make_plan("query_mixture").initial_checkpoint().to_json()
        record = json.loads(original)
        values = record["model"]["geometry"]["mixture"]["raw_logits"][0]
        for tiny in (1e-50, -1e-50):
            values[0] = tiny
            with self.subTest(tiny=tiny), self.assertRaisesRegex(ValueError, "model parameter underflows float32"):
                st.nn.ByteDecoderCheckpoint.from_json(json.dumps(record))
        values[0] = -(2.0**-149)
        restored = st.nn.ByteDecoderCheckpoint.from_json(json.dumps(record))
        logits = json.loads(restored.to_json())["model"]["geometry"]["mixture"]["raw_logits"]
        self.assertLess(logits[0][0], 0.)

    def test_checkpoint_bounds_and_rejections(self):
        original = example.make_plan().initial_checkpoint().to_json()
        with self.assertRaises(ValueError):
            st.nn.ByteDecoderCheckpoint.from_json(original, max_bytes=len(original.encode()) - 1)
        record = json.loads(original)
        for key, value in (("schema", "unknown"), ("update_rule", "adam"), ("extra", 1)):
            changed = dict(record, **{key: value})
            with self.assertRaises(ValueError):
                st.nn.ByteDecoderCheckpoint.from_json(json.dumps(changed))
        record["attempted_revision"] = "18446744073709551615"
        self.assertEqual(st.nn.ByteDecoderCheckpoint.from_json(json.dumps(record)).attempted_revision, 2**64 - 1)

    def test_router_only_rates_are_portable_and_reject_inactive_selections(self):
        for mode in ("none", "headwise"):
            with self.assertRaises(ValueError):
                example.make_plan(mode).router_only_rates(0, logit_rate=0.25)
        shared = example.make_plan("mixture")
        layout = shared.parameter_layout()
        expected = [0.] * layout["count"]
        expected[layout["geometry"]["mixture_logits"][0]] = 0.25
        self.assertEqual(shared.router_only_rates(0, logit_rate=0.25), expected)
        with self.assertRaises(ValueError):
            shared.router_only_rates(0, logit_rate=0.25, query_weight_rate=0.5)

        plan = example.make_plan("query_mixture")
        layout = plan.parameter_layout()
        start, end = layout["geometry"]["query_projections"][0]
        self.assertEqual(end - start, 2)  # linear weight and bias
        expected = [0.] * layout["count"]
        expected[start] = 0.125
        self.assertEqual(plan.router_only_rates(0, query_weight_rate=0.125), expected)
        expected[layout["geometry"]["mixture_logits"][0]] = 0.25
        restored = st.nn.ByteDecoderCheckpoint.from_json(plan.initial_checkpoint().to_json()).plan()
        for owner in (plan, restored):
            self.assertEqual(owner.router_only_rates(0, logit_rate=0.25, query_weight_rate=0.125), expected)
            with self.assertRaises(TypeError):
                owner.router_only_rates(False, logit_rate=0.25)
            with self.assertRaises(TypeError):
                owner.router_only_rates(0, query_weight_rate=True)
            with self.assertRaises(ValueError):
                owner.router_only_rates(1, logit_rate=0.25)
            with self.assertRaises(ValueError):
                owner.router_only_rates(0)
            from decimal import Decimal
            for rate in (-0.01, math.nan, math.inf, 1e100, 1e-40, 1e-50, Decimal("1e-500")):
                with self.assertRaises(ValueError):
                    owner.router_only_rates(0, logit_rate=rate, query_weight_rate=0.25)

    def test_router_contrast_checkpoint_matches_the_two_head_fixture(self):
        spec = importlib.util.spec_from_file_location(
            "router_contrast", ROOT / "bindings/st-py/examples/byte_router_contrast.py")
        contrast = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(contrast)
        plan = contrast.make_plan(st)
        payload = plan.initial_checkpoint().to_json()
        restored = st.nn.ByteDecoderCheckpoint.from_json(payload)
        self.assertEqual(restored.to_json(), payload)
        owner = restored.plan()
        layout = owner.parameter_layout()
        self.assertEqual(layout, plan.parameter_layout())
        self.assertEqual(plan.input_shape, (2, 2, 4))
        self.assertEqual(plan.output_shape, (2, 2, 256))
        slots = layout["geometry"]
        for arm, control, slot in (
            ("shared", "logit_rate", slots["mixture_logits"][0]),
            ("contextual", "query_weight_rate", slots["query_projections"][0][0]),
        ):
            rate = contrast.RATES[arm]
            expected = [0.] * layout["count"]
            expected[slot] = rate
            self.assertEqual(bits(owner.router_only_rates(0, **{control: rate})), bits(expected))

        def nonzero(table):
            width = table["shape"][1]
            return {divmod(i, width): x for i, x in enumerate(table["values"]) if x}

        def linear(graph):
            self.assertEqual(graph["stages"], [dict(kind="linear", weight=0, bias=1, gelu=False)])
            weight, bias = graph["parameters"]
            self.assertFalse(any(bias["values"]))
            return nonzero(weight)

        model = json.loads(payload)["model"]
        self.assertEqual(nonzero(model["token"]), {(ord("c"), 0): 1., (ord("+"), 1): 1., (ord("-"), 1): -1.})
        self.assertFalse(nonzero(model["position"]))
        block, = model["blocks"]
        self.assertEqual(block["heads"], 2)
        self.assertEqual(linear(block["pre"]), {(i, i): 1. for i in range(4)})
        # The Rust checkpoint packs Q, K and V side by side. Only V reads c.
        self.assertEqual(linear(block["qkv"]), {(0, 8): 1., (0, 10): 1.})
        self.assertEqual(linear(block["output"]), {(0, 2): 1., (2, 2): -1.})
        self.assertFalse(linear(block["feed_forward"]))
        self.assertEqual(linear(model["head"]), {(2, ord("A")): 4., (2, ord("B")): -4.})
        geometry = model["geometry"]
        self.assertEqual(linear(geometry["projection"]), {(1, 0): 1.})
        self.assertEqual(geometry["curvature"], -1.)
        self.assertEqual(geometry["raw_decay"], [0.])
        self.assertEqual(geometry["raw_phase"], [0.])
        self.assertEqual(geometry["raw_gains"], [[0., 0.]])
        mixture = geometry["mixture"]
        self.assertEqual(mixture["metrics"], ["poincare_squared.v1", "euclidean_chord_squared.v1"])
        self.assertEqual(mixture["scales"], [[0.5, 3.] * 2])
        self.assertEqual(mixture["raw_logits"], [[0.] * 4])
        query, = mixture["query_projections"]
        self.assertFalse(linear(query))

    def test_cpu_only_execution_rejects_explicitly(self):
        if st.wgpu_kernel_reports_available():
            self.skipTest("requires CPU-only artifact")
        plan = example.make_plan()
        for call in (plan.compile_training_wgpu, plan.initial_checkpoint().restore_wgpu):
            with self.assertRaisesRegex(NotImplementedError, "wgpu"):
                call()


@unittest.skipUnless(os.environ.get("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS") == "1", "real WGPU opt-in")
class ByteGpu(unittest.TestCase):
    def test_clipped_sgd_uses_only_active_norm_and_retains_raw_gradients(self):
        model = qualification_plan().compile_training_wgpu()
        _, derivative = gradients(model)
        raw = [values(t) for t in derivative.parameter_gradient_tensors()]
        before = [values(t) for t in model.parameter_tensors()]
        active = model.parameter_layout()["head"][1] - 1
        rates = [0.0] * len(before)
        rates[active] = 0.125
        norm = math.sqrt(math.fsum(x * x for x in raw[active]))
        whole = math.sqrt(math.fsum(x * x for tensor in raw for x in tensor))
        limit = struct.unpack("<f", struct.pack("<f", 0.01))[0]
        retain("sgd_before", lambda: {"gradients.json": evidence_json(raw), "parameters.json": evidence_json(before),
                                       "controls.json": evidence_json(dict(rates=rates, max_norm=limit))})
        self.assertGreater(norm, limit)
        self.assertGreater(whole, norm)
        wrong_norm_effect = max(abs(rates[active] * x * limit * (1 / norm - 1 / whole))
                                for x in raw[active])
        self.assertGreater(wrong_norm_effect, 3e-6)
        revision = model.sgd_with_rates_clipped(derivative, rates, max_norm=limit).read()
        retain("sgd_clock", lambda: {"revision.json": evidence_json(revision)})
        self.assertEqual(revision, 1)
        after = [values(t) for t in model.parameter_tensors()]
        retain("sgd_after", lambda: {"parameters.json": evidence_json(after)})
        for index, (old, new) in enumerate(zip(before, after)):
            if index != active:
                self.assertEqual(bits(old), bits(new))
            else:
                self.assertNotEqual(bits(old), bits(new))
                for original, gradient, actual in zip(old, raw[index], new):
                    expected = original - rates[index] * gradient * limit / norm
                    self.assertAlmostEqual(actual, expected, delta=3e-7 * max(1.0, abs(expected)))
        for original, retained in zip(raw, derivative.parameter_gradient_tensors()):
            observed = bits(values(retained))
            retain("sgd_retained_gradient", lambda: {"expected.bin": bits(original), "observed.bin": observed})
            self.assertEqual(bits(original), observed)

    def test_clipped_query_learning_resumes_from_one_identical_boundary(self):
        for adamw in (False, True):
            with self.subTest(adamw=adamw):
                model = qualification_plan().compile_training_wgpu()
                if adamw:
                    model.enable_adamw()
                layout = model.parameter_layout()
                frozen = {i for start, end in layout["geometry"]["query_projections"] for i in range(start, end)}
                initial = [values(t) for t in model.parameter_tensors()]

                def advance(owner, freeze=True):
                    loss, derivative = gradients(owner)
                    rate = 0.005 if adamw else 0.125
                    rates = [0.0 if freeze and i in frozen else rate for i in range(layout["count"])]
                    if adamw:
                        decays = [0.01] * len(rates)
                        for i in range(*layout["geometry"]["all"]):
                            decays[i] = 0.0
                        update = owner.adamw_with_rates_clipped(derivative, rates, max_norm=0.01,
                                                               weight_decays=decays)
                    else:
                        update = owner.sgd_with_rates_clipped(derivative, rates, max_norm=0.01)
                    return update, loss.loss_tensor()

                first_update, first_loss = advance(model)
                capture = model.checkpoint_snapshot()
                second_update, second_loss = advance(model)
                saved = capture.read().to_json()
                retain("query_saved", lambda: {"checkpoint.json": saved, "controls.json": evidence_json(dict(adamw=adamw))})
                restored = st.nn.ByteDecoderCheckpoint.from_json(saved).restore_wgpu()
                boundary = restored.checkpoint_snapshot().read().to_json()
                retain("query_restored", lambda: {"expected.json": saved, "observed.json": boundary})
                self.assertEqual(boundary, saved)
                resumed_update, resumed_loss = advance(restored)
                first_clock = first_update.read()
                retain("query_clock", lambda: {"revision.json": evidence_json(first_clock)})
                self.assertEqual(first_clock, 1)
                second_clock = second_update.read()
                retain("query_clock", lambda: {"revision.json": evidence_json(second_clock)})
                self.assertEqual(second_clock, 2)
                resumed_clock = resumed_update.read()
                retain("query_clock", lambda: {"revision.json": evidence_json(resumed_clock)})
                self.assertEqual(resumed_clock, 2)
                left_loss, right_loss = bits(values(second_loss)), bits(values(resumed_loss))
                retain("query_losses", lambda: {"expected.bin": left_loss, "observed.bin": right_loss})
                self.assertEqual(left_loss, right_loss)
                expected = model.checkpoint_snapshot().read().to_json()
                observed = restored.checkpoint_snapshot().read().to_json()
                retain("query_checkpoint", lambda: {"expected.json": expected, "observed.json": observed})
                self.assertEqual(expected, observed)
                final = [values(t) for t in model.parameter_tensors()]
                retain("query_parameters", lambda: {"initial.json": evidence_json(initial), "final.json": evidence_json(final)})
                for i in frozen:
                    self.assertEqual(bits(initial[i]), bits(final[i]))
                geometry = range(*layout["geometry"]["all"])
                self.assertTrue(any(bits(initial[i]) != bits(final[i]) for i in geometry if i not in frozen))
                if adamw:
                    for i, slot in enumerate(json.loads(expected)["optimizer"]["slots"]):
                        self.assertEqual(slot["steps"], 0 if i in frozen else 2)
                self.assertTrue(math.isfinite(values(first_loss)[0]))
                for freeze in (False, True):
                    a, left = advance(model, freeze)
                    b, right = advance(restored, freeze)
                    left_clock, right_clock = a.read(), b.read()
                    retain("query_continued_clock", lambda: {"expected.json": evidence_json(left_clock),
                                                            "observed.json": evidence_json(right_clock)})
                    self.assertEqual(left_clock, right_clock)
                    left_bits, right_bits = bits(values(left)), bits(values(right))
                    retain("query_continued_loss", lambda: {"expected.bin": left_bits, "observed.bin": right_bits})
                    self.assertEqual(left_bits, right_bits)
                    expected = model.checkpoint_snapshot().read().to_json()
                    observed = restored.checkpoint_snapshot().read().to_json()
                    retain("query_continued_checkpoint", lambda: {"expected.json": expected, "observed.json": observed})
                    self.assertEqual(expected, observed)

    def test_clipped_adamw_moments_use_one_norm_across_active_tensors(self):
        model = qualification_plan().compile_training_wgpu()
        model.enable_adamw()
        beta1, beta2, _ = model.adamw_config
        _, derivative = gradients(model)
        raw = [values(t) for t in derivative.parameter_gradient_tensors()]
        before = [bits(values(t)) for t in model.parameter_tensors()]
        layout = model.parameter_layout()
        active = (layout["token_embedding"], layout["head"][1] - 1)
        rates = [0.0] * len(before)
        rates[active[0]], rates[active[1]] = 0.005, 0.01
        norm = math.sqrt(math.fsum(x * x for i in active for x in raw[i]))
        limit = struct.unpack("<f", struct.pack("<f", 0.01))[0]
        retain("moments_before", lambda: {"gradients.json": evidence_json(raw),
                                           "parameters.bin": b"".join(before),
                                           "controls.json": evidence_json(dict(rates=rates, max_norm=limit))})
        self.assertGreater(norm, limit)
        revision = model.adamw_with_rates_clipped(derivative, rates, max_norm=limit,
                                                  weight_decays=[0.02] * len(rates)).read()
        retain("moments_clock", lambda: {"revision.json": evidence_json(revision)})
        checkpoint = model.checkpoint_snapshot().read().to_json()
        retain("moments_after", lambda: {"checkpoint.json": checkpoint})
        state = json.loads(checkpoint)["optimizer"]
        for i, (slot, tensor) in enumerate(zip(state["slots"], model.parameter_tensors())):
            if i not in active:
                self.assertEqual(bits(values(tensor)), before[i])
                self.assertEqual(slot["steps"], 0)
                self.assertEqual(bits(slot["first"]), bytes(len(raw[i]) * 4))
                self.assertEqual(bits(slot["second"]), bytes(len(raw[i]) * 4))
                continue
            self.assertEqual(slot["steps"], 1)
            self.assertNotEqual(bits(values(tensor)), before[i])
            for gradient, first, second in zip(raw[i], slot["first"], slot["second"]):
                clipped = gradient * limit / norm
                expected_first = (1 - beta1) * clipped
                expected_second = (1 - beta2) * clipped * clipped
                self.assertAlmostEqual(first, expected_first, delta=3e-6 * max(abs(expected_first), 1e-30))
                self.assertAlmostEqual(second, expected_second, delta=3e-6 * max(abs(expected_second), 1e-30))

    def test_clipped_controls_and_ownership_reject_before_model_mutation(self):
        for adamw in (False, True):
            with self.subTest(adamw=adamw):
                model = example.make_plan().compile_training_wgpu()
                foreign = example.make_plan().compile_training_wgpu()
                if adamw:
                    model.enable_adamw()
                    foreign.enable_adamw()
                _, derivative = gradients(model)
                name = "adamw_with_rates_clipped" if adamw else "sgd_with_rates_clipped"
                update = getattr(model, name)
                rates = [0.005] * model.parameter_layout()["count"]
                original = model.checkpoint_snapshot().read().to_json()
                for limit in (0.0, -0.0, -1.0, math.nan, math.inf, 1e-100, 1e100):
                    with self.assertRaises(ValueError):
                        update(derivative, rates, max_norm=limit)
                for invalid in ([], [-0.1] * len(rates), [math.nan] * len(rates)):
                    with self.assertRaises(ValueError):
                        update(derivative, invalid, max_norm=0.01)
                if adamw:
                    for decays in ([], [-0.1] * len(rates), [math.inf] * len(rates)):
                        with self.assertRaises(ValueError):
                            update(derivative, rates, max_norm=0.01, weight_decays=decays)
                with self.assertRaises(TypeError):
                    update(derivative, rates)
                with self.assertRaises(ValueError):
                    getattr(foreign, name)(derivative, rates, max_norm=0.01)
                self.assertEqual(model.checkpoint_snapshot().read().to_json(), original)
                self.assertEqual(foreign.attempted_updates, 0)
                before = [bits(values(t)) for t in model.parameter_tensors()]
                self.assertEqual(update(derivative, [0.0] * len(rates), max_norm=2**-149).read(), 1)
                self.assertEqual([bits(values(t)) for t in model.parameter_tensors()], before)
                with self.assertRaises(ValueError):
                    update(derivative, rates, max_norm=0.01)
                self.assertEqual(model.attempted_updates, 1)

    def test_clipped_frozen_nonfinite_gradients_still_reject_atomically(self):
        for adamw in (False, True):
            with self.subTest(adamw=adamw):
                model = example.make_plan().compile_training_wgpu()
                if adamw:
                    model.enable_adamw()
                before = [bits(values(t)) for t in model.parameter_tensors()]
                old_optimizer = json.loads(model.checkpoint_snapshot().read().to_json()).get("optimizer")
                forward = model.forward(model.prepare_batch(batch()))
                huge = model.tensor_device().upload([2, 4, 256], [3e38] * 2048)
                bad = model.backward(forward, huge.mul(huge))
                update = model.adamw_with_rates_clipped if adamw else model.sgd_with_rates_clipped
                rejected = update(bad, [0.0] * len(before), max_norm=0.01)
                with self.assertRaises(ValueError):
                    rejected.read()
                self.assertEqual(model.attempted_updates, 1)
                self.assertEqual([bits(values(t)) for t in model.parameter_tensors()], before)
                self.assertEqual(json.loads(model.checkpoint_snapshot().read().to_json()).get("optimizer"), old_optimizer)
                _, good = gradients(model)
                self.assertEqual(update(good, [0.005] * len(before), max_norm=0.01).read(), 2)

    def test_adamw_geometry_history_and_exact_resume(self):
        for mode in ("none", "query_mixture"):
            with self.subTest(mode=mode):
                model = example.make_plan(mode).compile_training_wgpu()
                self.assertIsNone(model.adamw_config)
                for config in ({"beta1": 1.0}, {"epsilon": 1e-50}, {"beta2": math.nan}):
                    with self.assertRaises(ValueError):
                        model.enable_adamw(**config)
                model.enable_adamw()
                with self.assertRaises(ValueError):
                    model.enable_adamw()

                def update(owner, frozen=False):
                    data = owner.prepare_batch(batch())
                    forward = owner.forward(data)
                    loss = forward.next_byte_loss()
                    gradients = owner.backward(forward, loss.prediction_gradient_tensor())
                    layout = owner.parameter_layout()
                    rates = [0.005] * layout["count"]
                    decays = [0.01] * layout["count"]
                    if layout["geometry"]:
                        for i in range(*layout["geometry"]["all"]):
                            rates[i] = 0.0 if frozen else 0.005
                            decays[i] = 0.0
                    owner.adamw_with_rates(gradients, rates, weight_decays=decays).read()
                    return values(loss.loss_tensor())[0]

                first = update(model)
                capture = model.checkpoint_snapshot()
                second = update(model, True)
                saved = capture.read()
                self.assertEqual(saved.attempted_revision, 1)
                self.assertEqual(saved.adamw_config, model.adamw_config)
                record = json.loads(saved.to_json())
                self.assertEqual(record["schema"], "spiraltorch.nn.byte_decoder_checkpoint.v6")
                self.assertEqual(record["update_rule"], "adamw_zero_rate_freeze.v1")
                resumed = st.nn.ByteDecoderCheckpoint.from_json(saved.to_json()).restore_wgpu()
                self.assertEqual(update(resumed, True), second)
                for freeze in (False, True):
                    self.assertEqual(update(model, freeze), update(resumed, freeze))
                    self.assertEqual(model.checkpoint_snapshot().read().to_json(), resumed.checkpoint_snapshot().read().to_json())
                self.assertLess(second, first)
                data = model.prepare_batch(batch())
                forward = model.forward(data)
                gradient = model.backward(forward, forward.next_byte_loss().prediction_gradient_tensor())
                before = model.attempted_updates
                for bad in (1e-50, -0.1, math.nan, math.inf):
                    with self.assertRaises(ValueError):
                        model.adamw(gradient, bad)
                with self.assertRaises(ValueError):
                    model.adamw_with_rates(gradient, [])
                with self.assertRaises(ValueError):
                    model.sgd(gradient, 0.1)
                self.assertEqual(model.attempted_updates, before)
                self.assertEqual(model.adamw(gradient, 0.001).read(), before + 1)

    def test_all_modes_train_resume_and_retain(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                plan = example.make_plan(mode)
                model = plan.compile_training_wgpu()
                self.assertNotEqual(model.tensor_device().adapter_info()["device_type"], "Cpu")
                data = model.prepare_batch(batch())
                self.assertEqual(data.shape, (2, 4))
                self.assertEqual(values(data.targets_tensor()), [98., 99., 100., 101., 121., 122., 120., 121.])
                first = step(model, data)
                capture = model.checkpoint_snapshot()
                second = step(model, data)
                saved = capture.read()
                self.assertEqual(saved.attempted_revision, 1)
                with self.assertRaisesRegex(RuntimeError, "consumed"):
                    capture.read()
                restored = st.nn.ByteDecoderCheckpoint.from_json(saved.to_json()).restore_wgpu()
                other = restored.prepare_batch(batch())
                self.assertEqual(step(restored, other), second)
                third, third_restored = step(model, data), step(restored, other)
                self.assertEqual(third, third_restored)
                self.assertLess(third, first)
                self.assertEqual([values(t) for t in model.parameter_tensors()],
                                 [values(t) for t in restored.parameter_tensors()])
                forward = restored.forward(other)
                retained = forward.prediction_tensor()
                self.assertEqual(forward.parameter_revision, 3)
                if mode == "none":
                    self.assertIsNone(forward.geometry_pair_bias_tensor(0))
                else:
                    self.assertEqual(forward.geometry_pair_bias_tensor(0).shape, (2, 2, 4, 4))
                mixture = forward.geometry_mixture_weights_tensor(0)
                if mode in ("mixture", "query_mixture"):
                    self.assertEqual(mixture.shape, (2, 4) if mode == "mixture" else (2, 2, 4, 4))
                else:
                    self.assertIsNone(mixture)
                expected = values(retained)
                del model, restored, data, other, forward
                gc.collect()
                self.assertEqual(values(retained), expected)

    def test_query_controls_rates_external_biases_and_ownership(self):
        model = example.make_plan().compile_training_wgpu()
        device = model.tensor_device()
        data = model.prepare_batch(batch())
        z = device.upload([2, 2, 4], [0.03] * 16)
        pair = device.upload([2, 2, 4, 4], [0.02] * 64)
        forward = model.forward(data, z_biases=[z], pair_biases=[pair])
        loss = forward.next_byte_loss()
        seed = loss.prediction_gradient_tensor()
        full = model.backward(forward, seed)
        stopped = model.backward(forward, seed, query_pullback="stop_coordinates")
        self.assertEqual((full.query_pullback, stopped.query_pullback), ("full", "stop_coordinates"))
        self.assertNotEqual(values(full.embedding_output_gradient_tensor()), values(stopped.embedding_output_gradient_tensor()))
        self.assertEqual(full.z_bias_gradient_tensor(0).shape, z.shape)
        self.assertEqual(full.pair_bias_gradient_tensor(0).shape, pair.shape)
        with self.assertRaises(IndexError):
            full.z_bias_gradient_tensor(1)
        with self.assertRaises(ValueError):
            model.backward(forward, seed, query_pullback="typo")
        with self.assertRaises(ValueError):
            model.forward(data, pair_biases=[])
        good = model.backward(forward, seed)
        foreign = example.make_plan().compile_training_wgpu()
        with self.assertRaises(ValueError):
            foreign.sgd(good, 0.1)
        for rates in ([], [-0.1] * model.parameter_layout()["count"], [math.nan] * model.parameter_layout()["count"]):
            with self.assertRaises(ValueError):
                model.sgd_with_rates(good, rates)
        self.assertEqual(model.attempted_updates, 0)
        before = [values(t) for t in model.parameter_tensors()]
        self.assertEqual(model.sgd_with_rates(good, [0.] * len(before)).read(), 1)
        self.assertEqual([values(t) for t in model.parameter_tensors()], before)
        with self.assertRaises(ValueError):
            model.sgd(good, 0.1)
        with self.assertRaises(ValueError):
            model.backward(forward, seed)
        current = model.forward(data)
        self.assertIsNone(model.backward(current, current.next_byte_loss().prediction_gradient_tensor()).pair_bias_gradient_tensor(0))

    def test_selected_geometry_pair_shares_the_external_derivative_only_when_supplied(self):
        model = example.make_plan().compile_training_wgpu()
        device = model.tensor_device()
        data = model.prepare_batch(batch())
        z = device.upload([2, 2, 4], [0.125, -0.25, 0.375, -0.5] * 4)
        pair = device.upload([2, 2, 4, 4], [
            32.0 if k > q else (q + 1) * (k - 1) / 16
            for _ in range(4) for q in range(4) for k in range(4)
        ])
        forward = model.forward(data, z_biases=[z], pair_biases=[pair])
        seed = forward.next_byte_loss().prediction_gradient_tensor()
        with self.assertRaises(TypeError):
            model.backward(forward, seed, retain_geometry_pair_block=False)
        with self.assertRaisesRegex(ValueError, "causal geometry block"):
            model.backward(forward, seed, retain_geometry_pair_block=1)
        ordinary = model.backward(forward, seed)
        self.assertIsNone(ordinary.geometry_pair_bias_gradient_tensor(0))
        selected = model.backward(forward, seed, retain_geometry_pair_block=0)
        self.assertIsNone(selected.geometry_drive_gradient_tensor())
        with self.assertRaises(IndexError):
            selected.geometry_pair_bias_gradient_tensor(1)
        with self.assertRaises(TypeError):
            selected.geometry_pair_bias_gradient_tensor(False)
        score = selected.geometry_pair_bias_gradient_tensor(0)
        self.assertEqual(score.shape, pair.shape)
        saved = bits(values(score))
        self.assertEqual(saved, bits(values(ordinary.pair_bias_gradient_tensor(0))))
        self.assertEqual(saved, bits(values(selected.pair_bias_gradient_tensor(0))))
        self.assertEqual([bits(values(t)) for t in ordinary.parameter_gradient_tensors()],
                         [bits(values(t)) for t in selected.parameter_gradient_tensors()])
        self.assertEqual(model.sgd(selected, 0.01).read(), 1)
        current = model.forward(data)
        internal = model.backward(current, current.next_byte_loss().prediction_gradient_tensor(),
                                  retain_geometry_pair_block=0, retain_geometry_split=True)
        self.assertIsNone(internal.pair_bias_gradient_tensor(0))
        self.assertIsNotNone(internal.geometry_drive_gradient_tensor())
        self.assertTrue(any(values(internal.geometry_pair_bias_gradient_tensor(0))))
        del model, selected, ordinary, forward, current, internal
        self.assertEqual(saved, bits(values(score)))

    def test_router_only_sgd_uses_the_query_weight_vjp_and_freezes_the_bias(self):
        plan = example.make_plan("query_mixture")
        model = plan.compile_training_wgpu()
        start, _ = model.parameter_layout()["geometry"]["query_projections"][0]
        data = model.prepare_batch(batch())
        forward = model.forward(data)
        seed = forward.next_byte_loss().prediction_gradient_tensor()
        grad = model.backward(forward, seed, retain_geometry_router_block=0)
        self.assertTrue(any(values(grad.geometry_router_logits_gradient_tensor(0))))
        weight_grad = values(grad.parameter_gradient_tensors()[start])
        largest = max(map(abs, weight_grad))
        self.assertGreater(largest, 0.)
        # Resolve a small, nonzero step even for the tiny synthetic projection.
        rate = 2. ** (-8 - math.floor(math.log2(largest)))
        rates = model.router_only_rates(0, query_weight_rate=rate)
        self.assertEqual(rates, plan.router_only_rates(0, query_weight_rate=rate))
        before = [values(t) for t in model.parameter_tensors()]
        self.assertEqual(model.sgd_with_rates(grad, rates).read(), 1)
        for i, tensor in enumerate(model.parameter_tensors()):
            after = values(tensor)
            if i == start:
                self.assertNotEqual(bits(before[i]), bits(after))
                for x, g, y in zip(before[i], weight_grad, after):
                    self.assertAlmostEqual(y, x - rate * g, delta=1e-7)
            else:
                self.assertEqual(bits(before[i]), bits(after))
        restored = model.checkpoint_snapshot().read().restore_wgpu()
        self.assertEqual(restored.router_only_rates(0, query_weight_rate=rate), rates)

    def test_router_logits_keep_each_query_before_the_parameter_reduction(self):
        for mode in ("mixture", "query_mixture", "headwise"):
            with self.subTest(mode=mode):
                model = example.make_plan(mode).compile_training_wgpu()
                forward = model.forward(model.prepare_batch(batch()))
                seed = forward.next_byte_loss().prediction_gradient_tensor()
                with self.assertRaises(TypeError):
                    model.backward(forward, seed, retain_geometry_router_block=False)
                with self.assertRaisesRegex(ValueError, "mixture block"):
                    model.backward(forward, seed, retain_geometry_router_block=1)
                if mode == "headwise":
                    with self.assertRaisesRegex(ValueError, "mixture block"):
                        model.backward(forward, seed, retain_geometry_router_block=0)
                plain = model.backward(forward, seed)
                self.assertIsNone(plain.geometry_router_logits_gradient_tensor(0))
                if mode == "headwise":
                    continue
                grad = model.backward(forward, seed, retain_geometry_router_block=0)
                self.assertIsNone(grad.geometry_pair_bias_gradient_tensor(0))
                self.assertIsNone(grad.geometry_drive_gradient_tensor())
                with self.assertRaises(IndexError):
                    grad.geometry_router_logits_gradient_tensor(1)
                with self.assertRaises(TypeError):
                    grad.geometry_router_logits_gradient_tensor(True)
                router = grad.geometry_router_logits_gradient_tensor(0)
                self.assertEqual(router.shape, forward.geometry_mixture_weights_tensor(0).shape)
                saved = values(router)
                self.assertTrue(any(saved))
                slot = model.parameter_layout()["geometry"]["mixture_logits"][0]
                raw = values(grad.parameter_gradient_tensors()[slot])
                self.assertEqual(bits(raw), bits(values(plain.parameter_gradient_tensors()[slot])))
                if mode == "mixture":
                    self.assertEqual(router.shape, (2, 4))
                    self.assertEqual(bits(saved), bits(raw))
                else:
                    self.assertEqual(router.shape, (2, 2, 4, 4))
                    for i, expected in enumerate(raw):
                        h, k = divmod(i, 4)
                        terms = [saved[((b * 2 + h) * 4 + q) * 4 + k] for b in range(2) for q in range(4)]
                        self.assertAlmostEqual(math.fsum(terms), expected,
                                               delta=1e-6 * math.fsum(map(abs, terms)) + 1e-12)
                self.assertEqual(model.sgd(grad, 0.01).read(), 1)
                del model, forward, plain, grad, seed
                self.assertEqual(bits(saved), bits(values(router)))

    def test_geometry_split_keeps_the_two_resident_paths_without_changing_training(self):
        model = example.make_plan().compile_training_wgpu()
        forward = model.forward(model.prepare_batch(batch()))
        seed = forward.next_byte_loss().prediction_gradient_tensor()
        ordinary = model.backward(forward, seed)
        self.assertIsNone(ordinary.block_stack_input_gradient_tensor())
        self.assertIsNone(ordinary.geometry_input_gradient_tensor())
        self.assertIsNone(ordinary.geometry_drive_gradient_tensor())
        split = model.backward(forward, seed, retain_geometry_split=True)
        blocks = split.block_stack_input_gradient_tensor()
        geometry = split.geometry_input_gradient_tensor()
        drive = split.geometry_drive_gradient_tensor()
        total = split.embedding_output_gradient_tensor()
        self.assertEqual(bits(values(blocks.add(geometry))), bits(values(total)))
        self.assertEqual(bits(values(total)), bits(values(ordinary.embedding_output_gradient_tensor())))
        self.assertEqual((blocks.shape, geometry.shape, total.shape), ((2, 4, 4),) * 3)
        self.assertEqual(drive.shape, (2, 4, 2))
        # This plan projects 4 embedding coordinates to 2 drive coordinates.
        # Recompute only the linear VJP, not the geometry or another forward.
        slot = model.parameter_layout()["geometry"]["projection"][0]
        weight = values(model.parameter_tensors()[slot])
        d, g = values(drive), values(geometry)
        self.assertEqual((len(weight), len(d), len(g)), (8, 16, 32))
        for row in range(8):
            for col in range(4):
                a = weight[2 * col] * d[2 * row]
                b = weight[2 * col + 1] * d[2 * row + 1]
                self.assertAlmostEqual(g[4 * row + col], a + b, delta=1e-6 * (abs(a) + abs(b)) + 1e-12)
        retained = bits(d)
        stopped = model.backward(forward, seed, query_pullback="stop_coordinates", retain_geometry_split=True)
        self.assertEqual(bits(values(blocks)), bits(values(stopped.block_stack_input_gradient_tensor())))
        self.assertNotEqual(retained, bits(values(stopped.geometry_drive_gradient_tensor())))
        self.assertEqual(model.sgd(split, 0.01).read(), 1)
        with self.assertRaises(ValueError):
            model.backward(forward, seed, retain_geometry_split=True)
        del split, model, forward
        self.assertEqual(retained, bits(values(drive)))

        plain = example.make_plan("none").compile_training_wgpu()
        forward = plain.forward(plain.prepare_batch(batch()))
        seed = forward.next_byte_loss().prediction_gradient_tensor()
        with self.assertRaisesRegex(ValueError, "requires causal geometry"):
            plain.backward(forward, seed, retain_geometry_split=True)
        with self.assertRaisesRegex(ValueError, "causal geometry block"):
            plain.backward(forward, seed, retain_geometry_pair_block=0)
        self.assertIsNone(plain.backward(forward, seed).geometry_input_gradient_tensor())

    def test_nonfinite_seed_rejects_atomic_update_and_recovers(self):
        model = example.make_plan().compile_training_wgpu()
        data = model.prepare_batch(batch())
        before = [values(t) for t in model.parameter_tensors()]
        forward = model.forward(data)
        huge = model.tensor_device().upload([2, 4, 256], [3e38] * 2048)
        bad = model.backward(forward, huge.mul(huge))
        update = model.sgd(bad, 0.125)
        with self.assertRaises(ValueError):
            update.read()
        self.assertEqual(model.attempted_updates, 1)
        self.assertEqual([values(t) for t in model.parameter_tensors()], before)
        self.assertTrue(math.isfinite(step(model, data)))


if __name__ == "__main__":
    unittest.main()
