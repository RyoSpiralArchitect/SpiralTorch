"""The same projected geometry router fixture as the WASM client, CPU only."""

import base64
import hashlib
import importlib.abc
import json
import math
import struct
import sys
import unittest
from collections import Counter, UserDict
from decimal import Decimal, localcontext
from pathlib import Path

FOREIGN = {"torch", "transformers", "peft", "accelerate", "numpy", "safetensors"}


class NativeOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in FOREIGN:
            raise AssertionError("projected query routing must not import " + fullname)


if __name__ == "__main__":
    if FOREIGN.intersection(sys.modules):
        raise RuntimeError(
            "query routing requires a fresh process without foreign ML modules"
        )
    sys.meta_path.insert(0, NativeOnly())

import spiraltorch as st  # noqa: E402 - install the forbidden-import guard first.

INITIAL_NN_EXPORTS = tuple(st.nn.__all__)
INITIAL_NATIVE_EXPORTS = tuple(st._rs.nn.__all__)

FIXTURE = (
    Path(__file__).resolve().parents[2] / "fixtures" / "projected_query_mixture.json"
)


def equal_columns(*columns):
    """Match zip(strict=True) for the sized fixture arrays on Python 3.8."""
    if len({len(column) for column in columns}) > 1:
        raise ValueError("fixture columns differ in length")
    return zip(*columns)


class TestProjectedQueryMixture(unittest.TestCase):
    def test_initial_nn_exports_include_query_optimizer(self):
        self.assertIn("QueryGeometryAdamW", INITIAL_NN_EXPORTS)
        namespace = {}
        exec("from spiraltorch.nn import *", namespace)
        self.assertIs(namespace["QueryGeometryAdamW"], st.nn.QueryGeometryAdamW)

    @staticmethod
    def model(*, one_head=False):
        fixture = (
            FIXTURE.parents[1] / "st-wasm/tests/native_causal_lm_cache_fixture.json"
        )
        weights = json.loads(fixture.read_text())
        config = weights["cases"][0]["config"]
        if one_head:
            config = json.dumps({**json.loads(config), "n_head": 1})
        return st.NativeCausalLm.from_gpt2(
            config,
            st.SafeTensorArchive.from_bytes(base64.b64decode(weights["weights"])),
        )

    def test_query_adamw_preserves_frozen_clocks_and_rejects_stale_losses(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        base = self.model()
        gate = base.query_geometry(c["layer"], c["parameters"], **controls)
        opt = gate.adamw(0.8, 0.95, 1e-5)
        self.assertIsInstance(opt, st.nn.QueryGeometryAdamW)

        def loss(o):
            return o.router().qkv_loss_gradients(c["windows"], [2, 5], labels=c["labels"])

        first = loss(opt)
        one = opt.step(first, 0.125, 0.0, 0.05, 0.01)
        self.assertEqual(opt.steps, (0, 0))
        self.assertEqual(one.steps, (1, 0))
        self.assertEqual(one.router().qkv_weights, gate.qkv_weights)
        raw, pin = one.checkpoint_with_id()
        self.assertEqual(pin, "sha256:" + hashlib.sha256(raw).hexdigest())
        restored = self.model().restore_query_adamw(raw, pin)
        self.assertEqual(restored.config, opt.config)
        self.assertEqual(restored.revision, 1)
        self.assertEqual(restored.checkpoint_with_id(), (raw, pin))

        def advance(o):
            return o.step(loss(o), 0.0, 0.25, 0.1, 0.01)

        two = advance(restored)
        self.assertEqual(two.steps, (1, 1))
        self.assertEqual(two.revision, 2)
        self.assertEqual(two.router().parameters, one.router().parameters)
        self.assertEqual(two.checkpoint_with_id(), advance(one).checkpoint_with_id())
        for stale in (first, loss(one)):
            with self.assertRaises(ValueError):
                restored.step(stale, 0.1, 0.1, 0.0, 0.0)
        with self.assertRaises(ValueError):
            base.restore_query_geometry(raw, pin)
        with self.assertRaises(ValueError):
            base.restore_query_adamw(raw[:-1], pin)
        with self.assertRaises(TypeError):
            gate.adamw(False, 0.9, 1e-5)
        with self.assertRaises(TypeError):
            opt.step(first, True, 0.1, 0.0, 0.0)
        with self.assertRaises(ValueError):
            opt.step(first, 0.1, 1e-100, 0.0, 0.0)

    def test_fixed_v1_checkpoint_matches_wasm_fixture(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        v = json.loads(
            FIXTURE.with_name("query_geometry_checkpoint_v1.json").read_text()
        )
        raw = base64.b64decode(v["payload_base64"], validate=True)
        gate = self.model().restore_query_geometry(raw, v["id"])
        self.assertEqual(gate.score_basis, "signed_poincare")
        self.assertTrue(gate.uses_innovation_energy)
        self.assertEqual(gate.parameters, c["parameters"])
        # Exact dyadic ramp, not the decoder's original projection.
        self.assertEqual(gate.qkv_weights, [(i - 13) / 16 for i in range(27)])
        self.assertEqual(gate.checkpoint_with_id(), (raw, v["id"]))

    def test_joint_checkpoint_is_pinned_and_resumes_on_a_fresh_base(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_energy(c["layer"], c["parameters"], **controls)
        gate = gate.with_score_basis("signed_cosine")

        def update(router):
            step = router.qkv_loss_gradients(c["windows"], [2, 5], labels=c["labels"])
            return step.sgd_joint(0.125, 0.25)

        trained = update(gate)
        state, pin = trained.checkpoint_with_id()
        self.assertIsInstance(state, bytes)
        self.assertEqual(pin, "sha256:" + hashlib.sha256(state).hexdigest())
        base = self.model()
        restored = base.restore_query_geometry(state, pin)
        self.assertTrue(restored.uses_innovation_energy)
        self.assertEqual(restored.score_basis, "signed_cosine")
        self.assertEqual(restored.qkv_weights, trained.qkv_weights)
        self.assertEqual(restored.checkpoint_with_id(), (state, pin))
        self.assertEqual(
            update(restored).checkpoint_with_id(), update(trained).checkpoint_with_id()
        )
        with self.assertRaises(ValueError):
            base.restore_query_geometry(state, gate.checkpoint_with_id()[1])
        with self.assertRaises(ValueError):
            base.restore_query_geometry(state[:-1], pin)
        with self.assertRaises(ValueError):
            base.with_readout_accumulator("f64").restore_query_geometry(state, pin)
        with self.assertRaises(TypeError):
            base.restore_query_geometry(bytearray(state), pin)
        with self.assertRaises(TypeError):
            base.restore_query_geometry(state, 1)

    def test_joint_query_updates_use_the_same_snapshot_and_a_fresh_cache(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        x, y = c["windows"], c["labels"]
        weights = gate.qkv_weights
        parent = gate.prefill(x[:2])
        old = gate.loss_gradients(x, [2, 5], labels=y)
        step = gate.qkv_loss_gradients(x, [2, 5], labels=y)
        self.assertIsNone(old.qkv_gradients)
        self.assertEqual(len(step.qkv_gradients), 27)
        self.assertEqual(old.gradients, step.gradients)
        self.assertEqual(step.target_tokens, 5)
        with self.assertRaises(ValueError):
            old.sgd_joint(0.1, 0.1)
        with self.assertRaises(ValueError):
            step.merge(old)
        with self.assertRaises(TypeError):
            step.sgd_joint(0.1, False)
        with self.assertRaises(ValueError):
            gate.qkv_loss_gradients(x, [2, 5], labels=[-100] * 10)
        next_gate = step.sgd_joint(gate_rate=0.5, qkv_rate=0.5)
        self.assertEqual(gate.qkv_weights, weights)
        self.assertNotEqual(next_gate.qkv_weights, weights)
        self.assertEqual(next_gate.parameters, old.sgd(0.5).parameters)
        for branch, root in [(gate, parent), (next_gate, next_gate.prefill(x[:2]))]:
            cached = root.with_suffix(x[2:4]).next_logits()
            full, _ = branch.forward(x[:4], [1, 4], last_only=True)
            self.assertEqual(len(cached), len(full))
            for a, b in zip(cached, full):
                self.assertAlmostEqual(a, b, delta=1e-5)

    def test_merge_weights_active_targets_not_microbatches(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        ids, labels = c["windows"], c["labels"]
        left = gate.loss_gradients(ids[:5], [1, 5], labels=labels[:5])
        right = gate.loss_gradients(ids[5:], [1, 5], labels=labels[5:])
        dense = gate.loss_gradients(ids, [2, 5], labels=labels)
        joint = left.merge(right)
        self.assertEqual([left.target_tokens, right.target_tokens, joint.target_tokens], [2, 3, 5])
        self.assertAlmostEqual(joint.loss, dense.loss, delta=1e-6)
        for field in ("feature_centers", "feature_variances", "gradients"):
            for x, y in equal_columns(getattr(joint, field), getattr(dense, field)):
                self.assertAlmostEqual(x, y, delta=1e-6)
        changed = joint.sgd(c["rate"]).loss_gradients(ids, [2, 5])
        with self.assertRaises(ValueError):
            left.merge(changed)
        with self.assertRaises(TypeError):
            left.merge(right.gradients)

    def test_prefix_features_match_one_active_position_per_row(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        ids = c["windows"][:4] + c["windows"][5:9]
        rows = gate.prefix_features(ids, [2, 4])
        self.assertEqual(len(rows), 6)
        for i in range(2):
            labels = [-100] * 10
            labels[i * 5 + 4] = 1
            loss = gate.loss_gradients(c["windows"], [2, 5], labels=labels)
            self.assertEqual(rows[3 * i : 3 * i + 3], loss.feature_centers)
        self.assertEqual(gate.prefix_pivot(ids, [2, 4]), [(x + y) / 2 for x, y in zip(rows, rows[3:])])
        with self.assertRaises(ValueError):
            gate.prefix_features(ids, [1, 4])
        with self.assertRaises(TypeError):
            gate.prefix_features([False], [1, 1])
        with self.assertRaises(ValueError):
            gate.prefix_features([11], [1, 1])

    def test_prefix_only_strata_and_exact_tail(self):
        model = self.model(one_head=True)
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_energy(c["layer"], [0.0, 1.0], **controls)
        rows = [c["windows"][:4], c["windows"][5:9]]
        scores = gate.prefix_energy(rows[0] + rows[1], [2, 4])
        self.assertEqual(gate.prefix_features(rows[0] + rows[1], [2, 4]), scores)
        self.assertEqual(len(scores), 2)
        for row, score in zip(rows, scores):
            step = gate.loss_gradients(row + [1], [1, 5], labels=[-100] * 4 + [1])
            self.assertAlmostEqual(step.feature_centers[0], score, places=6)
        self.assertEqual(gate.prefix_energy([2, 4], [2, 1]), [0.0, 0.0])
        order = gate.energy_batch_order
        bins = gate.energy_strata
        self.assertEqual(bins([0, 1, 4, 5, 3, 2, 0], 3), [0, 0, 2, 2, 1, 1])
        self.assertEqual(bins([1, 0, 1, 0, 0, -0.0], 3), [2, 0, 2, 0, 1, 1])
        self.assertEqual(bins([2] * 6 + [1], 2), [])
        with self.assertRaises(TypeError):
            bins(scores, True)
        self.assertEqual(order([0, 1, 4, 5, 3, 2, 0], 3), [0, 2, 4, 1, 3, 5, 6])
        self.assertEqual(order([2] * 6, 2), list(range(6)))
        with self.assertRaises(ValueError):
            gate.prefix_energy([1], [1, 3])
        with self.assertRaises(TypeError):
            order(scores, True)
        with self.assertRaises(TypeError):
            order([False, 1.0], 2)
        for values in ([], [1, -1], [0, -1e-50], [0, math.nan], [math.inf], [1e50]):
            with self.assertRaises(ValueError):
                bins(values, 2)
            with self.assertRaises(ValueError):
                order(values, 2)
        with self.assertRaises(ValueError):
            order(scores, 0)

    def test_query_energy_restores_both_independent_choices(self):
        model = self.model(one_head=True)
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        layer, params = c["layer"], c["parameters"][:2]
        with self.assertRaises(ValueError):
            model.query_energy(layer, params * 2, **controls)
        with self.assertRaises(TypeError):
            model.query_energy(layer, [True, 0.5], **controls)
        gate = model.query_energy(layer, params, **controls)
        self.assertTrue(gate.uses_innovation_energy)
        self.assertFalse(gate.uses_source_energy)
        radial = gate.with_signed_source_axis(2).with_signed_source_energy()
        self.assertIsNone(radial.source_axis)
        self.assertTrue(radial.uses_source_energy)
        self.assertFalse(radial.with_signed_source_axis(1).uses_source_energy)
        ids = c["windows"][:4]
        base, w = gate.forward(ids, [1, 4])
        z, wr = radial.forward(ids, [1, 4])
        self.assertEqual(w, wr)
        self.assertNotEqual(base, z)
        step = radial.loss_gradients(c["windows"], [2, 5], labels=c["labels"])
        self.assertEqual(len(step.gradients), 2)
        self.assertNotEqual(step.gradients[1], 0.0)
        self.assertEqual(step.sgd_intercepts(c["rate"]).parameters[1], params[1])
        trained = step.sgd(c["rate"])
        self.assertTrue(trained.uses_innovation_energy and trained.uses_source_energy)
        new = model.query_energy(layer, trained.parameters, **controls)
        restored = new.with_signed_source_energy()
        root = restored.prefill(ids[:2], max_cache_values=65)
        tail = root.with_suffix(ids[2:])
        self.assertEqual((root.cache_values, tail.cache_values), (39, 65))
        self.assertEqual(tail.next_logits(), trained.forward(ids, [1, 4])[0])
        with self.assertRaises(ValueError):
            restored.prefill(ids, max_cache_values=64)

    def test_query_gate_distance_controls(self):
        model = self.model(one_head=True)
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_energy(c["layer"], c["parameters"][:2], **controls)
        gate = gate.with_score_basis("signed_poincare")
        step = gate.loss_gradients(c["windows"], [2, 5], labels=c["labels"])
        (variance,) = step.feature_variances
        self.assertGreater(variance, 0)
        distance = 1 / 32
        adaptive = step.step_variance_at_distance(distance, 1 / 64)
        replay = step.step_variance_at_distance(distance, 1 / 64, reference_variance=variance)
        self.assertEqual(adaptive.parameters, replay.parameters)
        self.assertNotEqual(adaptive.parameters, step.step_variance_at_distance(distance, 1 / 64, 1.0).parameters)
        for new in (adaptive, step.step_at_distance(distance), step.step_centered_at_distance(distance)):
            self.assertAlmostEqual(math.dist(gate.parameters, new.parameters), distance, places=6)
            self.assertEqual(new.score_basis, gate.score_basis)
            self.assertLess(sum(g * (v - p) for g, v, p in zip(step.gradients, new.parameters, gate.parameters)), 0)
        for args in [(False, 1), (0, True), (0, 1, False)]:
            with self.assertRaises(TypeError):
                step.step_variance_at_distance(*args)
        for args in [(-1, 1), (0, 0), (1, math.nan), (0, 1, -1e-100), (0, 1, math.inf)]:
            with self.assertRaises(ValueError):
                step.step_variance_at_distance(*args)
        self.assertEqual(step.step_variance_at_distance(0, 1).parameters, gate.parameters)

    def test_prefix_pivot_calibrates_and_preserves_log_odds(self):
        model = self.model(one_head=True)
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_energy(c["layer"], c["parameters"][:2], **controls)
        gate = gate.with_score_basis("signed_cosine")
        ids = c["windows"][:4] + c["windows"][5:9]
        p = gate.prefix_pivot(ids, [2, 4])
        self.assertEqual(p, [sum(gate.prefix_energy(ids, [2, 4])) / 2])
        b, w = gate.parameters
        self.assertEqual(gate.pivot_logits(p), [b + p[0] * w])
        step = gate.loss_gradients(c["windows"], [2, 5], labels=c["labels"])
        locked = step.step_pivot_at_distance(1 / 32, p, mobility=0)
        self.assertEqual(locked.score_basis, "signed_cosine")
        self.assertAlmostEqual(math.dist(gate.parameters, locked.parameters), 1 / 32)
        self.assertAlmostEqual(locked.pivot_logits(p)[0], gate.pivot_logits(p)[0])
        self.assertNotEqual(locked.parameters, step.step_pivot_at_distance(1 / 32, p, 1).parameters)
        for args in [(False, p, 0), (0, p, True), (0, [True], 1)]:
            with self.assertRaises(TypeError):
                step.step_pivot_at_distance(*args)
        with self.assertRaises(TypeError):
            gate.pivot_logits(Counter({7: 1}))
        with self.assertRaises(TypeError):
            step.step_pivot_at_distance(0, Counter({7: 1}), 0)
        for bad in ([], p + p, [math.nan], [1e60]):
            with self.assertRaises(ValueError):
                gate.pivot_logits(bad)
            with self.assertRaises(ValueError):
                step.step_pivot_at_distance(0, bad, 0)
        for bad in (-0.001, math.nan, 1.1):
            with self.assertRaises(ValueError):
                step.step_pivot_at_distance(0, p, bad)
        with self.assertRaises(ValueError):
            gate.prefix_pivot(ids, [1, 4])

    def test_signed_pair_score_keys_train_and_restore(self):
        model = self.model(one_head=True)
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_energy(c["layer"], c["parameters"][:2], **controls)
        self.assertEqual(gate.score_basis, "metric")
        for bad in ["axis:3", "axis:02", "cosine", "signed_cosine "]:
            with self.assertRaises(ValueError):
                gate.with_score_basis(bad)
        with self.assertRaises(TypeError):
            gate.with_score_basis(False)
        ids = c["windows"][:4]
        for key in ("signed_cosine", "signed_tangent", "signed_poincare"):
            chosen = gate.with_score_basis(key)
            step = chosen.loss_gradients(c["windows"], [2, 5], labels=c["labels"])
            trained = step.sgd(c["rate"])
            (mu,) = step.feature_centers
            self.assertGreater(mu, 0)
            gb, gw = step.gradients
            b, w = chosen.parameters
            dw = gw - mu * gb
            centered = step.sgd_centered(c["rate"])
            self.assertEqual(centered.score_basis, key)
            self.assertAlmostEqual(centered.parameters[0], b - c["rate"] * (gb - mu * dw), places=6)
            self.assertAlmostEqual(centered.parameters[1], w - c["rate"] * dw, places=6)
            rebuilt = model.query_energy(c["layer"], centered.parameters, **controls)
            ctx = rebuilt.with_score_basis(key).prefill(ids[:2], max_cache_values=73)
            self.assertEqual(ctx.with_suffix(ids[2:]).next_logits(), centered.forward(ids, [1, 4])[0])
            with self.assertRaises(TypeError):
                step.sgd_centered(True)
            for rate in [-1.0, math.inf, math.nan, 1e-200]:
                with self.assertRaises(ValueError):
                    step.sgd_centered(rate)
            self.assertEqual(step.sgd_centered(0.0).parameters, chosen.parameters)
            self.assertEqual(trained.score_basis, key)
            self.assertNotEqual(trained.parameters, chosen.parameters)
            new = model.query_energy(c["layer"], trained.parameters, **controls)
            restored = new.with_score_basis(trained.score_basis)
            root = restored.prefill(ids[:2], max_cache_values=73)
            tail = root.with_suffix(ids[2:])
            self.assertEqual((root.cache_values, tail.cache_values), (43, 73))
            self.assertEqual(tail.next_logits(), trained.forward(ids, [1, 4])[0])
            with self.assertRaises(ValueError):
                restored.prefill(ids, max_cache_values=72)
        self.assertEqual(gate.score_basis, "metric")

    def test_signed_source_rebuild_preserves_nonzero_axis(self):
        model = self.model(one_head=True)
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_geometry(c["layer"], c["parameters"][:4], **controls)
        signed = gate.with_signed_source_axis(2)
        self.assertFalse(signed.uses_innovation_energy)
        step = signed.loss_gradients(c["windows"], [2, 5], labels=c["labels"])
        trained = step.sgd(c["rate"])
        self.assertEqual(trained.source_axis, 2)
        fresh = model.query_geometry(c["layer"], trained.parameters, **controls)
        restored = fresh.with_signed_source_axis(trained.source_axis)
        ids = c["windows"][:4]
        expected = trained.forward(ids, [1, 4])[0]
        self.assertNotEqual(
            fresh.with_signed_source_axis(0).forward(ids, [1, 4])[0], expected
        )
        child = restored.prefill(ids[:2]).with_suffix(ids[2:])
        self.assertEqual(child.next_logits(), expected)

    def test_signed_query_sources_keep_history_and_survive_training(self):
        model = self.model()
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_geometry(c["layer"], c["parameters"], **controls)
        signed = gate.with_signed_source_axis(0)
        self.assertIsNone(gate.source_axis)
        self.assertEqual(signed.source_axis, 0)
        with self.assertRaises(TypeError):
            gate.with_signed_source_axis(False)
        with self.assertRaises(ValueError):
            gate.with_signed_source_axis(1)  # Head dimension is one.
        prompt = c["windows"][:4]
        z, w = gate.forward(prompt, [1, 4])
        logits, weights = signed.forward(prompt, [1, 4])
        self.assertEqual(weights, w)
        self.assertNotEqual(logits, z)
        loss = signed.loss_gradients(c["windows"], [2, 5], labels=c["labels"])
        self.assertTrue(any(loss.gradients[1::2]))
        update = loss.sgd(c["rate"])
        self.assertEqual(update.source_axis, 0)
        self.assertEqual(loss.sgd_intercepts(c["rate"]).source_axis, 0)
        self.assertNotEqual(update.parameters, signed.parameters)
        restored = model.query_geometry(c["layer"], update.parameters, **controls)
        restored = restored.with_signed_source_axis(update.source_axis)
        expected = update.forward(prompt, [1, 4])
        self.assertEqual(restored.forward(prompt, [1, 4]), expected)
        root = restored.prefill(prompt[:2], max_cache_values=80)
        self.assertEqual(root.cache_values, 50)
        child = root.with_suffix(prompt[2:])
        self.assertEqual(child.cache_values, 80)
        self.assertEqual(child.next_logits(), expected[0])
        self.assertEqual(root.cache_values, 50)
        with self.assertRaises(ValueError):
            restored.prefill(prompt, max_cache_values=79)

    def test_query_geometry_learns_and_continues_from_tokens_alone(self):
        model = self.model()
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        params, windows, labels = c["parameters"], c["windows"], c["labels"]
        ids = windows[:4] + windows[5:9]
        gate = model.query_geometry(c["layer"], params, **controls)
        self.assertIsInstance(gate, st.nn.QueryGeometryRouter)
        mapped = Counter(str(i) for i in range(len(windows)))
        with self.assertRaises(TypeError):
            gate.forward(ids, {0: 2, 1: 4})
        with self.assertRaises(TypeError):
            gate.loss_gradients(mapped, [2, 5], labels=labels)
        with self.assertRaises(TypeError):
            gate.loss_gradients(windows, [2, 5], labels=mapped)
        base = model.forward(ids, [2, 4]).values()
        logits, probs = gate.forward(ids, [2, 4], last_only=False)
        self.assertEqual((len(logits), len(probs)), (88, 48))
        # Same current token, position and previous token. Only the first ID differs.
        last = [6, 14, 22]
        self.assertTrue(any(abs(probs[i] - probs[i + 24]) > 1e-6 for i in last))
        short = model.query_geometry(c["layer"], params, **{**controls, "decay": 0.0})
        _, recent = short.forward(ids, [2, 4])
        for i in last:
            self.assertEqual(recent[i], recent[i + 24])
        loss = gate.loss_gradients(windows, [2, 5], labels=labels)
        self.assertIsInstance(loss, st.nn.QueryGeometryLoss)
        self.assertEqual(loss.target_tokens, 5)
        expected = 0.0
        for row, target in enumerate(labels[1:5] + labels[6:]):
            if target != -100:
                z = logits[11 * row : 11 * row + 11]
                expected += math.log(sum(math.exp(v) for v in z)) - z[target]
        self.assertAlmostEqual(loss.loss, expected / 5, places=6)
        self.assertTrue(any(loss.gradients[1::2]))
        updated = loss.sgd(c["rate"])
        offsets = loss.sgd_intercepts(c["rate"])

        def f32(value):
            return struct.unpack("f", struct.pack("f", value))[0]

        expected_offsets = [
            f32(p - f32(f32(c["rate"]) * g))
            for p, g in zip(params[::2], loss.gradients[::2])
        ]
        self.assertEqual(offsets.parameters[::2], expected_offsets)
        self.assertEqual(offsets.parameters[1::2], params[1::2])
        with self.assertRaises(TypeError):
            loss.sgd_intercepts(True)
        self.assertNotEqual(updated.parameters, params)
        self.assertEqual(loss.sgd(0.0).parameters, params)
        self.assertEqual(gate.parameters, params)
        self.assertEqual(model.forward(ids, [2, 4]).values(), base)
        full, weights = updated.forward(ids[:4], [1, 4])
        # KV + coordinates: 15 per token. Fixed gate + mean + probabilities: 19.
        root = updated.prefill(ids[:2], max_cache_values=79)
        self.assertIsInstance(root, st.nn.QueryGeometryContext)
        child = root.with_suffix(ids[2:4])
        split = root.with_suffix([3]).with_suffix([4])
        self.assertEqual(
            (root.token_count, root.cache_values, child.cache_values), (2, 49, 79)
        )
        for branch in (child, split):
            self.assertEqual(
                branch.last_weights, [weights[i + j] for i in last for j in range(2)]
            )
            for got, want in equal_columns(branch.next_logits(), full):
                self.assertAlmostEqual(got, want, delta=2e-6)
        with self.assertRaises(ValueError):
            child.with_suffix([5])
        with self.assertRaises(ValueError):
            updated.prefill(ids[:2], max_cache_values=48)
        with self.assertRaises(ValueError):
            loss.sgd(1e-100)
        with self.assertRaises(TypeError):
            model.query_geometry(0, params, **{**controls, "decay": True})
        for key, value in (
            ("decay", -1e-50),
            ("decay", 1e-50),
            ("decay", 1 - 1e-12),
            ("radius", 0.990000001),
        ):
            with self.assertRaises(ValueError):
                model.query_geometry(0, params, **{**controls, key: value})
        with self.assertRaises(ValueError):
            model.query_geometry(0, params[:-1], **controls)
        with self.assertRaises(ValueError):
            gate.loss_gradients(windows, [2, 5], labels=[-100] * 10)

    def test_metric_derivatives_against_independent_interval_distance(self):
        # On the 1-D ball the distance is the absolute difference of
        # endpoint primitives. No pair-score formula or VJP code is reused.
        def score(x, y, raw, curvature):
            root = (-curvature).sqrt()

            def phi(z):
                return ((1 + root * z) / (1 - root * z)).ln() / root

            return -(1 + raw.exp()).ln() * (phi(x) - phi(y)) ** 2

        def bits(x):
            return struct.unpack("<I", struct.pack("<f", x))[0]

        cases = json.loads(FIXTURE.with_name("metric_pair_vjp.json").read_text())
        with localcontext() as ctx:
            ctx.prec = 180
            for case in cases:
                args = case["args"]
                x, y, raw, k = args
                mix = st.nn.ProjectedQueryMixture.from_metric_pair(
                    [1, 1, 2, 1], [x, y], [raw], k, [100, -100] * 2
                )
                self.assertEqual(mix.weights, [1, 0] * 2)
                g = mix.backward([0, 0, 1, 0]).metric_gradients()
                got = [*g.coordinates, *g.raw_gain, g.curvature]
                self.assertEqual(len(got), 4)
                for i, value in enumerate(got):
                    probe = [Decimal.from_float(float(v)) for v in args]
                    h = Decimal("1e-32") * (abs(probe[i]) or 1)
                    probe[i] += h
                    plus = score(*probe)
                    probe[i] -= 2 * h
                    target = float((plus - score(*probe)) / (2 * h))
                    # The exact derivative at coincident endpoints is zero;
                    # JSON round trips may discard its sign.
                    rounded = struct.unpack("<f", struct.pack("<f", target))[0]
                    self.assertEqual(rounded, case["expected"][i])
                    error = 0 if value == rounded else abs(bits(value) - bits(rounded))
                    self.assertLessEqual(error, 2, (args, i))

    def test_masked_chart_tokens_only_hide_the_token_term(self):
        c = json.loads(FIXTURE.with_name("lm_metric_encoder.json").read_text())
        model = self.model()
        enc = model.metric_encoder(
            0, 2, c["parameters"], c["raw_gain"], curvature=c["curvature"], radius=c["radius"]
        )
        ids = c["transfer"]
        hide = [ids[2], ids[0]]
        masked = enc.with_masked_chart_tokens(hide)
        hide.clear()
        masked.masked_chart_tokens.clear()
        self.assertEqual(masked.masked_chart_tokens, [9, 10])
        self.assertEqual(enc.masked_chart_tokens, [])
        self.assertEqual(masked.with_masked_chart_tokens((0,)).masked_chart_tokens, [0])
        direct = enc.coordinates(ids, [1, 4])
        pos = enc.with_chart_source("position").coordinates(ids, [1, 4])
        self.assertEqual(masked.coordinates(ids, [1, 4]), pos[:2] + direct[2:4] + pos[4:6] + direct[6:])
        self.assertEqual(masked.with_masked_chart_tokens([]).coordinates(ids, [1, 4]), direct)
        token = masked.with_chart_source("token")
        x = token.coordinates(ids, [1, 4])
        self.assertEqual(x[:2], x[4:6])
        loss = token.loss_gradients(ids, [1, 4])
        self.assertEqual(loss.target_tokens, 3)
        updated = loss.sgd(1, 0, 0)
        self.assertEqual(updated.masked_chart_tokens, [9, 10])
        prefix = updated.prefill(ids[:2])
        child = prefix.with_suffix(ids[2:])
        expected = updated.logits(ids, [1, 4])
        for a, b in equal_columns(child.next_logits(), expected):
            self.assertAlmostEqual(a, b, delta=2e-6)
        with self.assertRaises(ValueError):
            updated.prefill(ids, max_cache_values=child.cache_values - 1)
        for bad in ([1, 1], [11], [True], [-1], [1.5], {0: 1}, range(12)):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                enc.with_masked_chart_tokens(bad)

    def test_projective_plane_is_tied_to_the_product_loss(self):
        c = json.loads(FIXTURE.with_name("lm_metric_encoder.json").read_text())
        q = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        model = self.model()
        controls = {k: q[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_geometry(0, q["parameters"], **controls)
        p = c["parameters"] + [1, -2, 0, 3, 0.25, 2, 1, -4]
        base = model.metric_encoder(
            0, 4, p, c["raw_gain"], curvature=c["curvature"], radius=c["radius"]
        )
        left = base.with_query_policy(gate)
        right = base.with_product_metric("complex_projective")
        x = right.rotated_projective_plane(1, 3, 0.5)
        self.assertEqual(right.parameters, p)
        self.assertNotEqual(x.parameters, p)
        args = (q["windows"], [2, 5])
        a, b = left.product(x).loss_gradients(*args, labels=q["labels"])
        probe = left.product(x).probe_projective_plane(*args, 1, 1, 3, 0.25, labels=q["labels"])
        self.assertIn("ProjectivePlaneProbe", INITIAL_NN_EXPORTS)
        self.assertIn("ProjectivePlaneChoice", INITIAL_NN_EXPORTS)
        self.assertIn("ProjectiveTangentStep", INITIAL_NN_EXPORTS)
        ra, rb, ray = left.product(x).search_projective_tangent(
            *args, 1, 0.25, labels=q["labels"]
        )
        self.assertIsInstance(ray, st.nn.ProjectiveTangentStep)
        ray.lengths.clear()
        ray.losses.clear()
        self.assertEqual(ray.lengths[0], 0)
        self.assertEqual(ray.losses[0], b.loss)
        self.assertEqual(ray.losses[ray.selected], rb.loss)
        self.assertEqual(ray.target_tokens, b.target_tokens)
        replay = 0 < ray.selected < len(ray.lengths) - 1
        self.assertEqual(ray.forward_passes, len(ray.lengths) + replay)
        self.assertEqual(ray.backward_passes, 1 + (ray.selected != 0))
        self.assertAlmostEqual(ray.gradient_norm, math.hypot(*b.projective_tangent_gradients()))
        fresh = left.product(ray.encoder).loss_gradients(*args, labels=q["labels"])
        self.assertEqual(ra.policy_gradients, fresh[0].policy_gradients)
        self.assertEqual(rb.gradients, fresh[1].gradients)
        for index, radius in ((0, 0.25), (True, 0.25), (1, True), (1, 0), (1, 1.1)):
            with self.assertRaises((ValueError, TypeError)):
                left.product(x).search_projective_tangent(*args, index, radius)
        with self.assertRaises((ValueError, TypeError)):
            left.product(x).search_projective_tangent(*args, 1, 0.25, labels=[0])
        da, db, choice = left.product(x).select_projective_gradients(
            *args, 1, 0.25, 2, labels=q["labels"]
        )
        self.assertIsInstance(choice, st.nn.ProjectivePlaneChoice)
        self.assertIn(choice.axes, ((1, 2), (1, 3)))
        self.assertEqual(choice.candidates, 2)
        self.assertEqual(choice.initial_gradient, b.projective_plane_gradient(*choice.axes))
        ma, mb, selected = left.product(x).adaptive_projective_gradients(
            *args, 1, *choice.axes, 0.25, labels=q["labels"]
        )
        self.assertEqual(choice.probe is None, selected is None)
        if selected is not None:
            self.assertEqual(choice.probe.losses, selected.losses)
        self.assertEqual(da.policy_gradients, ma.policy_gradients)
        self.assertEqual(db.gradients, mb.gradients)
        for limit in (True, 1, 1.5, 33):
            with self.assertRaises((ValueError, TypeError)):
                left.product(x).select_projective_gradients(*args, 1, 0.25, limit)
        with self.assertRaises((ValueError, TypeError)):
            left.product(x).select_projective_gradients(*args, 1, 0.25, 2, labels=[0])
        self.assertIsInstance(probe, st.nn.ProjectivePlaneProbe)
        self.assertEqual(probe.losses[1], b.loss)
        self.assertEqual(probe.target_tokens, b.target_tokens)
        self.assertEqual(probe.angular_curvature, (sum(probe.losses[::2]) - 2 * b.loss) / 0.25**2)
        self.assertEqual(probe.encoder.parameters, x.rotated_projective_plane(1, 3, probe.angle).parameters)
        probe.losses.clear()
        self.assertEqual(probe.losses[1], b.loss)
        for bad in (True, math.nan, 0.0, math.inf, 0.8):
            with self.assertRaises((ValueError, TypeError)):
                left.product(x).probe_projective_plane(*args, 1, 1, 3, bad)
            with self.assertRaises((ValueError, TypeError)):
                left.product(x).adaptive_projective_gradients(*args, 1, 1, 3, bad)
        with self.assertRaises(TypeError):
            left.product(x).probe_projective_plane(*args, True, 1, 3, 0.25)
        g = b.projective_plane_gradient(1, 3)
        da, db, trial = left.product(x).adaptive_projective_gradients(
            *args, 1, 1, 3, 0.25, labels=q["labels"]
        )
        self.assertEqual(trial is None, abs(g) * 0.25 > 8 * 2**-23 * max(1, abs(b.loss)))
        expected_a, expected_b = a, b
        if trial is not None:
            self.assertEqual(trial.losses, probe.losses)
            self.assertEqual(trial.angle, probe.angle)
            expected_a, expected_b = left.product(probe.encoder).loss_gradients(
                *args, labels=q["labels"]
            )
        self.assertEqual(da.policy_gradients, expected_a.policy_gradients)
        self.assertEqual(db.gradients, expected_b.gradients)
        self.assertEqual(da.loss, db.loss)
        self.assertTrue(math.isfinite(g))
        self.assertEqual(g, -b.projective_plane_gradient(3, 1))
        self.assertEqual(b.sgd_projective_plane(1, 3, 0).parameters, x.parameters)
        slopes = b.projective_tangent_gradients()
        self.assertEqual(len(slopes), 2)
        self.assertAlmostEqual(slopes[0], (
            b.projective_plane_gradient(1, 2) + b.projective_plane_gradient(0, 3)
        ) / 2, places=6)
        self.assertAlmostEqual(slopes[1], (g - b.projective_plane_gradient(0, 2)) / 2, places=6)
        slopes.clear()
        self.assertEqual(len(b.projective_tangent_gradients()), 2)
        self.assertEqual(b.sgd_projective_tangent(0, 0.25).parameters, x.parameters)
        updated = b.sgd_projective_tangent(16, max_norm=0.25)
        self.assertEqual(updated.product_metric, "complex_projective")
        self.assertEqual(updated.raw_gain, x.raw_gain)
        for bad in (True, 0, -1, math.inf, math.nan, 1.01):
            with self.assertRaises((ValueError, TypeError)):
                b.sgd_projective_tangent(16, bad)
        self.assertEqual(
            b.sgd_projective_plane(1, 3, 16).parameters,
            x.rotated_projective_plane(1, 3, -16 * g).parameters,
        )
        for loss in (a, x.loss_gradients(*args, labels=q["labels"])):
            with self.assertRaises(ValueError):
                loss.projective_tangent_gradients()
            with self.assertRaises(ValueError):
                loss.sgd_projective_tangent(0, 0.25)
            with self.assertRaises(ValueError):
                loss.projective_plane_gradient(1, 3)
        for bad in (True, -1, 1.5, 2, 3, 4, 2**32):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                b.projective_plane_gradient(bad, 3)
        for bad in (True, -1, math.inf, math.nan, 1e-100):
            with self.assertRaises((ValueError, TypeError)):
                b.sgd_projective_plane(1, 3, bad)

    def test_product_metric_choice_owns_the_winning_distance_and_both_gradients(self):
        c = json.loads(FIXTURE.with_name("lm_metric_encoder.json").read_text())
        q = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        model = self.model()
        controls = {k: q[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_geometry(0, q["parameters"], **controls)
        chart = model.metric_encoder(
            0, 2, c["parameters"], c["raw_gain"], curvature=c["curvature"], radius=c["radius"]
        )
        left = chart.with_chart_source("position").with_query_policy(gate)
        right = chart.with_chart_source("token").with_product_metric("complex_projective")
        pair = left.product(right)
        args = (q["windows"], [2, 5])
        self.assertIn("ProductMetricChoice", INITIAL_NN_EXPORTS)
        for side in [0, 1]:
            a, b, result = pair.select_metric_gradients(*args, side, labels=q["labels"])
            self.assertIsInstance(result, st.nn.ProductMetricChoice)
            result.metrics.clear()
            result.losses.clear()
            keys = result.metrics
            self.assertEqual(keys[0], (left, right)[side].product_metric)
            self.assertCountEqual(keys, ["poincare", "fisher_rao", "complex_projective"])
            fresh = []
            for key in keys:
                alt = left.product(right.with_product_metric(key)) if side else left.with_product_metric(key).product(right)
                fresh.append(alt.loss_gradients(*args, labels=q["labels"]))
            self.assertEqual(result.losses, [x.loss for x, _ in fresh])
            self.assertEqual(result.forward_passes, 3 if result.selected == 2 else 4)
            self.assertEqual(result.target_tokens, 5)
            self.assertEqual(a.loss, result.losses[result.selected])
            self.assertLessEqual(a.loss, result.losses[0])
            index = result.selected
            picked = result.encoder
            del result
            self.assertEqual(picked.product_metric, keys[index])
            for got, expected in equal_columns((a, b), fresh[index]):
                self.assertEqual(got.gradients, expected.gradients)
                self.assertEqual(got.policy_gradients, expected.policy_gradients)
                self.assertEqual(got.curvature_gradient, expected.curvature_gradient)
                self.assertEqual(got.raw_gain_gradients, expected.raw_gain_gradients)
            updated = (a.sgd_joint(8, 1, 1, 16), b.sgd(8, 1, 1))
            self.assertEqual(updated[side].product_metric, keys[index])
            next_pair = updated[0].product(updated[1])
            ids = c["transfer"]
            cached = next_pair.prefill(ids[:2]).with_suffix(ids[2:]).next_logits()
            for x, y in equal_columns(cached, next_pair.forward(ids, [1, 4])[0]):
                self.assertAlmostEqual(x, y, delta=2e-6)
        for invalid in [True, -1, 2, "0", 0.5]:
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                pair.select_metric_gradients(*args, invalid)
        with self.assertRaises(ValueError):
            pair.select_metric_gradients(*args, 0, labels=[-100] * 10)

    def test_metric_fit_reuses_the_trained_winner_and_keeps_the_input_gate(self):
        c = json.loads(FIXTURE.with_name("lm_metric_encoder.json").read_text())
        q = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        model = self.model()
        controls = {k: q[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_geometry(0, q["parameters"], **controls)
        chart = model.metric_encoder(
            0, 2, c["parameters"], c["raw_gain"], curvature=c["curvature"], radius=c["radius"]
        )
        left = chart.with_chart_source("position").with_query_policy(gate)
        right = chart.with_chart_source("token").with_product_metric("complex_projective")
        pair = left.product(right)
        args = (q["windows"], [2, 5])
        self.assertIn("ProductMetricFit", INITIAL_NN_EXPORTS)
        for side in [0, 1]:
            result = pair.fit_metric_policy(
                *args, side, 2, intercept_rate=0.25, slope_rate=2, labels=q["labels"]
            )
            self.assertIsInstance(result, st.nn.ProductMetricFit)
            self.assertEqual((result.steps, result.target_tokens), (2, 5))
            self.assertEqual((result.forward_passes, result.backward_passes), (9, 6))
            result.trace.clear()
            result.losses.clear()
            result.metrics.clear()
            self.assertEqual(result.metrics[0], (left, right)[side].product_metric)
            policies, trace = [], []
            for key in result.metrics:
                a = left if side else left.with_product_metric(key)
                b = right.with_product_metric(key) if side else right
                for step in range(3):
                    loss, _ = a.product(b).loss_gradients(*args, labels=q["labels"])
                    trace.append(loss.loss)
                    if step < 2:
                        a = loss.sgd_policy(0.25, 2)
                policies.append(a.policy_parameters)
            self.assertEqual(result.trace, trace)
            self.assertEqual(result.losses, trace[2::3])
            self.assertLessEqual(result.losses[result.selected], result.losses[0])
            encoders = (result.left, result.right)
            self.assertEqual(encoders[side].product_metric, result.metrics[result.selected])
            self.assertEqual(result.left.policy_parameters, policies[result.selected])
            del result
            winner = encoders[0].product(encoders[1])
            ids = c["transfer"]
            cached = winner.prefill(ids[:2]).with_suffix(ids[2:]).next_logits()
            for x, y in equal_columns(cached, winner.forward(ids, [1, 4])[0]):
                self.assertAlmostEqual(x, y, delta=2e-6)
        self.assertEqual(left.policy_parameters, q["parameters"])
        for bad in (0, 9, True, 1.5, "1", 2**32):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                pair.fit_metric_policy(*args, 1, bad, intercept_rate=0, slope_rate=1)
        for bad in (True, math.nan, -1, 1e-100, "2"):
            with self.assertRaises((ValueError, TypeError)):
                pair.fit_metric_policy(*args, 1, 2, intercept_rate=0, slope_rate=bad)
        with self.assertRaises(ValueError):
            pair.fit_metric_policy(*args, 0, 1, intercept_rate=1, slope_rate=0, labels=[-100] * 10)

    def metric_bank_inputs(self):
        c = json.loads(FIXTURE.with_name("lm_metric_encoder.json").read_text())
        q = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        model = self.model()
        controls = {k: q[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_geometry(0, q["parameters"], **controls)
        chart = model.metric_encoder(
            0, 2, c["parameters"], c["raw_gain"], curvature=c["curvature"], radius=c["radius"]
        )
        pair = chart.with_query_policy(gate).product(chart.with_chart_source("token"))
        args = (q["windows"], [2, 5])
        return pair, args, chart, q

    def test_metric_bank_steers_at_fixed_radius(self):
        pair, args, _, _ = self.metric_bank_inputs()
        prompt = [8, 2, 3, 4]
        bank = pair.policy_bank(1, suffix_len=3, separate_gates=True)
        bank = bank.step(*args, intercept_rate=0.25, slope_rate=2)

        def fit(**options):
            return bank.refine_chart_ranked(
                *args, prompt, [1, 4], radius=0.125, retain=0, **options
            )

        def weights(state):
            return state.recall(prompt)[1].parameters

        plain, zero, guided = fit(), fit(margin_steering=0), fit(margin_steering=0.5)
        self.assertEqual(weights(plain.bank), weights(zero.bank))
        for result in (plain, zero):
            self.assertIsNone(result.margin_cosine)
            self.assertIsNone(result.margin_gradient_norm)
            self.assertEqual(result.bank.forward_passes - bank.forward_passes, 4)
        self.assertEqual(guided.bank.forward_passes - bank.forward_passes, 5)
        self.assertTrue(-1 < guided.margin_cosine < 0)
        self.assertGreater(guided.margin_gradient_norm, 0)
        self.assertAlmostEqual(
            guided.gradient_norm,
            plain.gradient_norm * math.sqrt(1 - 0.75 * guided.margin_cosine**2),
            places=12,
        )
        self.assertNotEqual(weights(plain.bank), weights(guided.bank))
        for result in (plain, guided):
            self.assertEqual(result.applied_radius, 0.125)
            self.assertAlmostEqual(math.dist(weights(bank), weights(result.bank)), 0.125, places=6)
            self.assertLess(result.proposal, result.before)
        self.assertGreater(guided.retained_margin, plain.retained_margin)
        for bad in (True, math.nan, math.inf, -1, 1.01, "1"):
            with self.assertRaises((ValueError, TypeError)):
                fit(margin_steering=bad)

    def test_metric_bank_per_prompt_steering(self):
        pair, args, _, _ = self.metric_bank_inputs()
        bank = pair.policy_bank(1, suffix_len=3, separate_gates=True)
        bank = bank.step(*args, intercept_rate=0.25, slope_rate=2)
        a = [8, 2, 3, 4]
        b = [1, 2, 3, 4]

        def fit(refs, scope, strength=0.5):
            return bank.refine_chart_ranked(
                *args, refs, [len(refs) // 4, 4], radius=0.125, retain=0,
                margin_steering=strength, margin_scope=scope,
            )

        def weights(result):
            return result.bank.recall(a)[1].parameters

        singles = [fit(ref, "mean") for ref in (a, b)]
        worst = min(singles, key=lambda x: x.margin_cosine)
        self.assertIsNone(worst.margin_conflicts)
        self.assertLess(worst.margin_cosine, 0)
        batch = fit(a + b, "per_prompt")
        self.assertEqual(batch.margin_conflicts, sum(r.margin_cosine < 0 for r in singles))
        self.assertAlmostEqual(batch.margin_cosine, worst.margin_cosine, places=6)
        self.assertAlmostEqual(batch.margin_gradient_norm, worst.margin_gradient_norm, places=9)
        self.assertEqual(batch.bank.forward_passes - bank.forward_passes, 3 + 2 * batch.trials)
        self.assertTrue(batch.applied)
        self.assertEqual(weights(batch), weights(fit(b + a, "per_prompt")))
        repeated = fit(a + a, "per_prompt")
        self.assertEqual(repeated.margin_conflicts, 2)
        self.assertEqual(weights(repeated), weights(singles[0]))
        off = fit(a + b, "per_prompt", 0)
        self.assertIsNone(off.margin_conflicts)
        self.assertEqual(off.bank.forward_passes - bank.forward_passes, 2 + 2 * off.trials)
        for bad in ("", "MEAN", "per_prompt ", None, True, 1):
            with self.assertRaises((ValueError, TypeError)):
                fit(a + b, bad, 0)

    def test_metric_bank_checkpoint_is_template_bound(self):
        pair, args, _, _ = self.metric_bank_inputs()
        empty = pair.policy_bank(1, suffix_len=3, separate_gates=True)
        bank = empty.step(*args, intercept_rate=0.25, slope_rate=2)
        payload, pin = bank.checkpoint_with_id()
        self.assertIsInstance(payload, bytes)
        self.assertEqual(pin, "sha256:" + hashlib.sha256(payload).hexdigest())
        restored = empty.restore_checkpoint(payload, pin)
        self.assertEqual(restored.checkpoint_with_id(), (payload, pin))
        self.assertEqual(restored.losses, bank.losses)
        self.assertEqual(restored.metrics, bank.metrics)
        self.assertEqual(restored.prefill([8, 2, 3, 4]).next_logits(),
                         bank.prefill([8, 2, 3, 4]).next_logits())
        for bad in (bank, pair.policy_bank(0, suffix_len=3, separate_gates=True)):
            with self.assertRaises(ValueError):
                bad.restore_checkpoint(payload, pin)
        with self.assertRaises(ValueError):
            empty.restore_checkpoint(payload[:-1], pin)
        with self.assertRaises(TypeError):
            empty.restore_checkpoint(bytearray(payload), pin)
        self.assertEqual(empty.contexts, 0)

    def test_metric_bank_pairs_finite_endpoints(self):
        pair, args, _, _ = self.metric_bank_inputs()
        bank = pair.policy_bank(1, suffix_len=3, separate_gates=True)
        bank = bank.step(*args, intercept_rate=0.25, slope_rate=2)
        refs = [8, 2, 3, 4, 1, 2, 3, 4]

        def fit(scope, retain=0, prompts=refs, **options):
            return bank.refine_chart_ranked(
                *args, prompts, [len(prompts) // 4, 4], radius=0.125, retain=retain,
                margin_steering=0.5, margin_scope=scope, **options
            )

        def weights(state):
            return state.recall(refs[:4])[1].parameters

        mean, per, chosen = fit("mean"), fit("per_prompt"), fit("paired")
        self.assertGreater(mean.retained_margin, per.retained_margin)
        self.assertNotEqual(weights(mean.bank), weights(per.bank))
        self.assertEqual(chosen.applied_margin_scope, "mean")
        self.assertEqual((chosen.radii_tried, chosen.trials), (1, 2))
        self.assertEqual(chosen.bank.forward_passes - bank.forward_passes, 8)
        self.assertEqual(chosen.bank.refinements, bank.refinements + 1)
        self.assertEqual(weights(chosen.bank), weights(mean.bank))
        for field in ("proposal", "retained_margin", "gradient_norm", "margin_cosine",
                      "margin_gradient_norm", "margin_conflicts", "applied_radius"):
            self.assertEqual(getattr(chosen, field), getattr(mean, field))
        # A later rejected endpoint must not replace the first valid endpoint.
        between = (mean.retained_margin + per.retained_margin) / 2
        one = fit("paired", between)
        self.assertEqual((one.applied_margin_scope, one.rank_rejections), ("mean", 1))
        self.assertEqual(weights(one.bank), weights(mean.bank))
        half = fit("paired", 0.995)
        self.assertEqual((half.applied_radius, half.radii_tried, half.trials), (0.0625, 2, 4))
        self.assertEqual(weights(half.bank), weights(fit(half.applied_margin_scope, 0.995).bank))
        stopped = fit("paired", 1)
        self.assertEqual((stopped.applied_margin_scope, stopped.applied_radius), (None, 0))
        self.assertEqual((stopped.trials, stopped.radii_tried, stopped.rank_rejections), (10, 5, 10))
        self.assertEqual(stopped.bank.forward_passes - bank.forward_passes, 24)
        self.assertEqual(weights(stopped.bank), weights(bank))
        same = fit("paired", prompts=refs[:4] * 2)
        self.assertEqual((same.applied_margin_scope, same.trials), ("mean", 1))
        blocked = fit("paired", anchors=args[0], anchor_shape=args[1])
        self.assertEqual((blocked.applied_margin_scope, blocked.radii_tried, blocked.trials),
                         (None, 0, 0))

    def test_ranked_session_across_batches(self):
        pair, args, _, _ = self.metric_bank_inputs()
        bank = pair.policy_bank(1, suffix_len=3, separate_gates=True)
        bank = bank.step(*args, intercept_rate=0.25, slope_rate=2)
        self.assertIn("RankedChartSession", INITIAL_NN_EXPORTS)
        refs = [8, 2, 3, 4, 1, 2, 3, 4]
        opts = dict(radius=0.125, retain=0.995, margin_steering=0.5, margin_scope="paired")
        source = refs.copy()
        root = bank.ranked_chart_session(source, [2, 4], **opts)
        source[:] = [0] * len(source)
        self.assertIsInstance(root, st.nn.RankedChartSession)
        self.assertIsNone(root.last)
        self.assertEqual(root.bank.forward_passes - bank.forward_passes, 1)
        self.assertEqual((root.remaining_steps, root.committed_margin), (16, 1))
        first = root.advance(*args)
        fork = first.advance(*args)
        fixed = bank.refine_chart_ranked(*args, refs, [2, 4], max_steps=2, **opts)
        self.assertEqual(fork.bank.forward_passes, fixed.bank.forward_passes)
        self.assertEqual(fork.committed_margin, fixed.committed_margin)
        self.assertEqual(fork.bank.prefill(refs[:4]).next_logits(), fixed.bank.prefill(refs[:4]).next_logits())
        branch = first.advance([2, 1, 2, 3, 4, 5], [1, 6])
        self.assertEqual((branch.applied_steps, branch.remaining_steps), (2, 14))
        self.assertIsInstance(branch.last, st.nn.ProductMetricRefinement)
        self.assertLess(branch.last.final_loss, branch.last.initial_loss)
        self.assertGreaterEqual(branch.committed_margin, opts["retain"])
        self.assertNotEqual(branch.last.before, fork.last.before)
        self.assertEqual(first.applied_steps, 1)
        self.assertEqual(root.applied_steps, 0)
        self.assertEqual(first.remaining_steps, 15)
        with self.assertRaises(ValueError):
            first.advance([1, 2, 3, 5, 4], [1, 5])
        with self.assertRaises(ValueError):
            bank.ranked_chart_session(refs, [2, 4], anchors=[1], **opts)
        with self.assertRaises(ValueError):
            bank.ranked_chart_session(refs, [2, 4], **{**opts, "margin_scope": "other"})
        strict = bank.ranked_chart_session(refs, [2, 4], **{**opts, "retain": 1})
        stopped = strict.advance(*args)
        self.assertEqual((stopped.applied_steps, stopped.remaining_steps), (0, 0))
        self.assertEqual(stopped.committed_margin, 1)
        self.assertLess(stopped.last.retained_margin, stopped.committed_margin)
        with self.assertRaisesRegex(ValueError, "closed"):
            stopped.advance(*args)

    def test_ranked_series_pins_original_margins_and_prefill_pins_the_bank(self):
        pair, args, _, _ = self.metric_bank_inputs()
        bank = pair.policy_bank(1, suffix_len=3, separate_gates=True)
        bank = bank.step(*args, intercept_rate=0.25, slope_rate=2)
        prompt = [8, 2, 3, 4]
        refs = prompt + [1, 2, 3, 4]

        def fit(state, retain=0.995, **kwargs):
            return state.refine_chart_ranked(
                *args, refs, [2, 4], radius=0.125, retain=retain,
                margin_steering=0.5, margin_scope="paired", **kwargs
            )

        def ratio(state):
            ratios = []
            for ids in (refs[:4], refs[4:]):
                base, now = (b.prefill(ids).next_logits() for b in (bank, state))
                winner = base.index(max(base))

                def gap(row):
                    return row[winner] - max(row[:winner] + row[winner + 1:])

                ratios.append(gap(now) / gap(base))
            return min(ratios)

        old = bank.prefill(prompt)
        first = fit(bank)
        rolling = fit(first.bank)
        self.assertLess(ratio(rolling.bank), 0.995)
        series = fit(bank, max_steps=2)
        self.assertEqual(series.applied_steps, 2)
        self.assertGreaterEqual(series.committed_margin, 0.995)
        self.assertAlmostEqual(series.committed_margin, ratio(series.bank), places=6)
        self.assertEqual(series.initial_loss, first.before)
        self.assertLess(series.final_loss, first.final_loss)
        self.assertLess(series.applied_radius, rolling.applied_radius)
        self.assertEqual(series.bank.forward_passes - bank.forward_passes,
                         7 + 2 * (first.trials + series.trials))
        fresh = series.bank.prefill(prompt, max_cache_values=512)
        self.assertNotEqual(old.next_logits(), fresh.next_logits())
        for state, snapshot in ((bank, old), (series.bank, fresh)):
            a, b = state.recall(prompt)
            direct = a.product(b).prefill(prompt)
            self.assertEqual(snapshot.next_logits(), direct.next_logits())
            self.assertEqual(snapshot.with_suffix([7]).next_logits(), direct.with_suffix([7]).next_logits())

        floor = fit(bank, 0).committed_margin
        stopped = fit(bank, floor, max_steps=16)
        self.assertFalse(stopped.applied)
        self.assertEqual((stopped.applied_steps, stopped.bank.refinements), (1, 2))
        self.assertLess(stopped.retained_margin, floor)
        self.assertEqual(stopped.committed_margin, floor)
        self.assertEqual(stopped.final_loss, stopped.before)
        for bad in (0, 17, -1, True, 1.5, "2", 2**65):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                fit(bank, max_steps=bad)
        with self.assertRaises(ValueError):
            bank.prefill(prompt, max_cache_values=1)

    def test_metric_bank_ranked_refinement(self):
        pair, args, _, _ = self.metric_bank_inputs()
        prompt = [8, 2, 3, 4]
        bank = pair.policy_bank(1, suffix_len=3, separate_gates=True)
        bank = bank.step(*args, intercept_rate=0.25, slope_rate=2)

        def logits(state):
            left, right = state.recall(prompt)
            return left.product(right).forward(prompt, [1, 4], last_only=True)[0]

        base = logits(bank)
        top = base.index(max(base))

        def gap(z):
            return z[top] - max(z[:top] + z[top + 1 :])

        self.assertGreater(gap(base), 0)
        for options in ({}, dict(anchors=[1], anchor_shape=[1, 1])):
            fit = bank.refine_chart_ranked(
                *args, prompt, [1, 4], radius=0.0625, retain=0.5, **options
            )
            after = logits(fit.bank)
            self.assertEqual(fit.protected_rank, int(bool(options)))
            self.assertIn(fit.trials, range(1, 6))
            self.assertLessEqual(fit.rank_rejections, fit.trials)
            self.assertEqual(fit.bank.forward_passes - bank.forward_passes, 2 + 2 * fit.trials)
            self.assertGreaterEqual(gap(after), 0.5 * gap(base))
            if fit.applied:
                self.assertEqual(fit.applied_radius, 0.0625 / 2 ** (fit.trials - 1))
                self.assertEqual(fit.retained_margin, gap(after) / gap(base))
                self.assertLess(fit.proposal, fit.before)
            else:
                self.assertEqual((fit.applied_radius, after), (0, base))
        # Full radius loses more than 0.18% of the gap; half stays inside.
        fit = bank.refine_chart_ranked(*args, prompt, [1, 4], radius=0.125, retain=0.9982)
        self.assertEqual((fit.applied_radius, fit.trials, fit.rank_rejections), (0.0625, 2, 1))
        self.assertEqual(fit.retained_margin, gap(logits(fit.bank)) / gap(base))
        self.assertGreaterEqual(fit.retained_margin, 0.9982)
        self.assertLess(fit.proposal, fit.before)
        refused = bank.refine_chart_ranked(*args, prompt, [1, 4], radius=0.125, retain=1)
        self.assertEqual((refused.applied_radius, refused.trials, refused.rank_rejections), (0, 5, 5))
        self.assertEqual(logits(refused.bank), base)
        blocked = bank.refine_chart_ranked(
            *args, prompt, [1, 4], radius=0.125, retain=1, anchors=args[0], anchor_shape=args[1]
        )
        self.assertEqual((blocked.trials, blocked.retained_margin, blocked.applied), (0, None, False))
        self.assertEqual(bank.refinements, 0)
        for options in (
            dict(anchors=[1]),
            dict(anchor_shape=[1, 1]),
            dict(anchors=[], anchor_shape=[1, 1]),
        ):
            with self.assertRaises((ValueError, TypeError)):
                bank.refine_chart_ranked(*args, prompt, [1, 4], radius=0.125, retain=0, **options)
        for bad in (True, math.nan, math.inf, -1, 1.01):
            with self.assertRaises((ValueError, TypeError)):
                bank.refine_chart_ranked(*args, prompt, [1, 4], radius=0.125, retain=bad)
        for refs in ([2, 3], [8, 2, 3, 5], [True, 2, 3, 4]):
            with self.assertRaises((ValueError, TypeError)):
                bank.refine_chart_ranked(*args, refs, [1, 4], radius=0.125, retain=0)

    def test_metric_bank_ranked_slope_limit(self):
        pair, args, _, _ = self.metric_bank_inputs()
        bank = pair.policy_bank(1, suffix_len=1, separate_gates=True)
        bank = bank.step(*args, intercept_rate=0.25, slope_rate=2)

        def fit(limit=None, radius=0.125):
            return bank.refine_chart_ranked(
                *args, [4], [1, 1], radius=radius, retain=1, max_unseen_norm=limit
            )

        def slopes(state):
            return state.recall([4])[1].parameters

        plain = fit()
        self.assertIsNone(plain.reference_rank)
        self.assertIsNone(plain.visible_fraction)
        self.assertIsNone(plain.unseen_norm)
        self.assertEqual(plain.visibility_rejections, 0)
        measured = fit(2)
        self.assertEqual(slopes(plain.bank), slopes(measured.bank))
        self.assertEqual((measured.reference_rank, measured.trials), (1, 1))
        self.assertGreater(measured.unseen_norm, 0)
        self.assertTrue(0 <= measured.visible_fraction < 1)

        # Independent rank-one projection on the raw token-4 embedding.
        fixture = FIXTURE.parents[1] / "st-wasm/tests/native_causal_lm_cache_fixture.json"
        data = base64.b64decode(json.loads(fixture.read_text())["weights"])
        header = 8 + struct.unpack_from("<Q", data)[0]
        token = json.loads(data[8:header])["wte.weight"]
        self.assertEqual((token["dtype"], token["shape"][1]), ("F32", 3))
        x = struct.unpack_from("<3f", data, header + token["data_offsets"][0] + 4 * 3 * 4)
        delta = [b - a for a, b in equal_columns(slopes(bank), slopes(measured.bank))]
        self.assertEqual(delta[::4], [0, 0])
        seen = total = 0.0
        for offset in (1, 5):
            row = delta[offset : offset + 3]
            dot = sum(a * b for a, b in equal_columns(row, x))
            seen += dot**2 / sum(a**2 for a in x)
            total += sum(a**2 for a in row)
        self.assertAlmostEqual(measured.unseen_norm, math.sqrt(total - seen), places=12)
        self.assertAlmostEqual(measured.visible_fraction, math.sqrt(seen / total), places=12)
        self.assertEqual(fit(measured.unseen_norm).applied_radius, 0.125)
        limit = 0.75 * measured.unseen_norm
        half = fit(limit)
        self.assertEqual((half.applied_radius, half.trials), (0.0625, 2))
        self.assertEqual((half.visibility_rejections, half.rank_rejections), (1, 0))
        self.assertLessEqual(half.unseen_norm, limit)
        self.assertEqual(half.retained_margin, 1)
        self.assertEqual(slopes(half.bank), slopes(fit(radius=0.0625).bank))
        blocked = fit(0)
        self.assertEqual((blocked.applied, blocked.visibility_rejections), (False, 5))
        self.assertEqual(slopes(blocked.bank), slopes(bank))
        self.assertGreater(blocked.unseen_norm, 0)
        for bad in (True, math.nan, math.inf, -1, "0"):
            with self.assertRaises((ValueError, TypeError)):
                fit(bad)

    def test_metric_bank_recalls_observed_suffix_and_owns_returned_pair(self):
        pair, args, chart, q = self.metric_bank_inputs()
        options = dict(intercept_rate=0.25, slope_rate=2)
        self.assertIn("ProductMetricBank", INITIAL_NN_EXPORTS)
        self.assertIn("ProductMetricRecall", INITIAL_NN_EXPORTS)
        self.assertIn("ProductMetricAlignment", INITIAL_NN_EXPORTS)
        self.assertIn("ProductMetricRefinement", INITIAL_NN_EXPORTS)
        labels = [-100] * 4 + [5] + [-100] * 4 + [7]
        for side in [0, 1]:
            bank = pair.policy_bank(side, suffix_len=3, separate_gates=True)
            self.assertIsInstance(bank, st.nn.ProductMetricBank)
            self.assertEqual((bank.factor, bank.suffix_len, bank.separate_gates), (side, 3, True))
            self.assertEqual(bank.losses, [])
            a, _, choice = pair.select_metric_gradients(*args, side, labels=labels)
            run = bank.step(*args, **options)
            run.metrics.clear()
            run.losses.clear()
            self.assertEqual((run.contexts, run.steps, bank.steps), (1, 1, 0))
            self.assertEqual((run.metrics, run.losses), (choice.metrics, choice.losses))
            self.assertEqual(run.forward_passes, choice.forward_passes)
            self.assertEqual(run.selected, choice.selected)
            learned = run.recall([8, 2, 3, 4])
            fit_chart = run.refine_chart(*args, radius=0.0625)
            self.assertIsInstance(fit_chart, st.nn.ProductMetricRefinement)
            self.assertEqual(fit_chart.metric, learned[side].product_metric)
            self.assertGreaterEqual(fit_chart.gradient_norm, 0)
            if fit_chart.applied:
                self.assertLess(fit_chart.proposal, fit_chart.before)
            tuned = fit_chart.bank
            self.assertEqual((fit_chart.protected_rank, fit_chart.anchor_drift), (0, 0))
            del fit_chart
            self.assertEqual((run.refinements, tuned.refinements, tuned.steps), (0, 1, 1))
            frozen = run.refine_chart_protected(*args, *args, radius=0.0625)
            self.assertGreater(frozen.protected_rank, 0)
            self.assertFalse(frozen.applied)
            self.assertEqual((frozen.gradient_norm, frozen.anchor_drift), (0, 0))
            self.assertEqual(frozen.bank.forward_passes, run.forward_passes + 1)
            anchor = q["windows"][:1]
            guarded = run.refine_chart_protected(*args, anchor, [1, 1], radius=0.0625)
            self.assertEqual(guarded.protected_rank, 1)
            after = guarded.bank.recall([2, 3, 4])[side]
            before_coord = learned[side].coordinates(anchor, [1, 1])
            after_coord = after.coordinates(anchor, [1, 1])
            self.assertEqual(
                max(abs(a - b) for a, b in zip(before_coord, after_coord)),
                guarded.anchor_drift if guarded.applied else 0,
            )
            for ids, dims in (([], [1, 1]), ([True], [1, 1]), ([0] * 129, [129, 1])):
                with self.assertRaises((ValueError, TypeError)):
                    run.refine_chart_protected(*args, ids, dims, radius=0.125)
            self.assertEqual(tuned.recall([2, 3, 4])[0].policy_parameters, learned[0].policy_parameters)
            with self.assertRaises(ValueError):
                bank.refine_chart(*args, radius=0.125)
            for bad in (True, "1", math.nan, math.inf, 0, -1, 1.01):
                with self.assertRaises((ValueError, TypeError)):
                    run.refine_chart(*args, radius=bad)
            limits = dict(max_squared=0, min_gap=0)
            self.assertEqual(bank.recall_nearby([2, 3, 4], chart, **limits).source, "empty")
            hit = run.recall_nearby([8, 2, 3, 4], chart, **limits)
            self.assertIsInstance(hit, st.nn.ProductMetricRecall)
            self.assertEqual((hit.source, hit.nearest_squared, hit.rival_squared), ("exact", None, None))
            nearby = run.recall_nearby([8, 3, 4], chart.with_chart_source("position"), **limits)
            self.assertEqual((nearby.source, nearby.nearest_squared, nearby.rival_squared), ("neighbor", 0, None))
            position = chart.with_chart_source("position")
            fit = run.align_chart(position, [8, 3, 4], [2, 3, 4], ridge=0.25)
            self.assertIsInstance(fit, st.nn.ProductMetricAlignment)
            self.assertFalse(fit.applied)
            self.assertEqual((fit.paired_tokens, fit.before_squared, fit.proposal_squared), (3, 0, 0))
            self.assertLessEqual(fit.protected_rank, 3)
            self.assertEqual(fit.anchor_drift, 0)
            fitted = fit.chart
            del fit
            self.assertEqual(fitted.parameters, position.parameters)
            views = run.align_views(position, [8, 3, 4], [7, 3, 4], ridge=0.25)
            self.assertIsInstance(views, st.nn.ProductMetricAlignment)
            self.assertEqual((views.applied, views.paired_tokens, views.before_squared), (False, 3, 0))
            self.assertEqual(views.chart.parameters, position.parameters)
            for other in ([2, 3, 4], [8, 3, 4], [7], [7, 3, 99]):
                with self.assertRaises(ValueError):
                    run.align_views(chart, [8, 3, 4], other, ridge=1)
            for bad in (False, "1", math.nan, math.inf, 0, -1):
                with self.assertRaises((ValueError, TypeError)):
                    run.align_views(chart, [8, 3, 4], [7, 3, 4], ridge=bad)
                with self.assertRaises((ValueError, TypeError)):
                    run.align_chart(chart, [8, 3, 4], [2, 3, 4], ridge=bad)
            with self.assertRaises(ValueError):
                run.align_chart(chart, [8, 3, 4], [2, 3], ridge=1)
            with self.assertRaises(ValueError):
                run.align_chart(chart, [2, 3, 4], [2, 3, 4], ridge=1)
            with self.assertRaises(ValueError):
                run.align_chart(chart, [8, 3, 4] * 43, [2, 3, 4] * 43, ridge=1)
            for bad in (True, "1", math.nan, math.inf, -1):
                with self.assertRaises((ValueError, TypeError)):
                    run.recall_nearby([2, 3, 4], chart, max_squared=bad, min_gap=0)
                with self.assertRaises((ValueError, TypeError)):
                    run.recall_nearby([2, 3, 4], chart, max_squared=1, min_gap=bad)
            del run
            self.assertEqual(nearby.left.policy_parameters, learned[0].policy_parameters)
            self.assertEqual(nearby.right.product_metric, learned[1].product_metric)
            self.assertEqual(learned[side].product_metric, choice.encoder.product_metric)
            self.assertEqual(learned[0].policy_parameters, a.sgd_policy(0.25, 2).policy_parameters)
            self.assertEqual(bank.recall([2, 3, 4])[0].policy_parameters, q["parameters"])
            with self.assertRaises(ValueError):
                bank.recall([3, 4])
            with self.assertRaises(ValueError):
                bank.step([1, 2, 3, 4, 5, 6, 2, 3, 5, 7], [2, 5], **options)
            with self.assertRaises(ValueError):
                bank.step(*args, intercept_rate=-1, slope_rate=1)
        for bad in (True, 1.5, 9, -1):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                pair.policy_bank(0, bad, True)
        with self.assertRaises(TypeError):
            pair.policy_bank(0, 1, "false")

    def test_metric_tracker_owns_policy_and_forks_without_mutation(self):
        c = json.loads(FIXTURE.with_name("lm_metric_encoder.json").read_text())
        q = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        model = self.model()
        controls = {k: q[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_geometry(0, q["parameters"], **controls)
        chart = model.metric_encoder(
            0, 2, c["parameters"], c["raw_gain"], curvature=c["curvature"], radius=c["radius"]
        )
        pair = chart.with_query_policy(gate).product(chart.with_chart_source("token"))
        args = (q["windows"], [2, 5])
        options = dict(intercept_rate=0.25, slope_rate=2, labels=q["labels"])
        self.assertIn("ProductMetricTracker", INITIAL_NN_EXPORTS)
        for side in [0, 1]:
            start = pair.track_metric_policy(side, switch_cost=0)
            self.assertIsInstance(start, st.nn.ProductMetricTracker)
            self.assertEqual((start.factor, start.steps, start.switches), (side, 0, 0))
            self.assertEqual(start.losses, [])
            a, _, choice = pair.select_metric_gradients(*args, side, labels=q["labels"])
            tracked = start.step(*args, **options)
            tracked.losses.clear()
            tracked.credit.clear()
            tracked.metrics.clear()
            self.assertEqual(tracked.losses, choice.losses)
            self.assertEqual(tracked.metrics, choice.metrics)
            self.assertEqual(tracked.selected, choice.selected)
            self.assertEqual(tracked.forward_passes, choice.forward_passes)
            self.assertEqual(tracked.target_tokens, choice.target_tokens)
            self.assertEqual(tracked.credit, [0.0] * len(choice.metrics))
            self.assertEqual(tracked.left.policy_parameters, a.sgd_policy(0.25, 2).policy_parameters)
            self.assertEqual(tracked.steps, 1)
            with self.assertRaises(ValueError):
                start.step(*args, intercept_rate=-1, slope_rate=0)
            with self.assertRaises(ValueError):
                start.step(*args, intercept_rate=0, slope_rate=1, labels=[-100] * 10)
            self.assertEqual(start.step(*args, **options).losses, tracked.losses)
            self.assertEqual(start.steps, 0)
            self.assertEqual(start.left.policy_parameters, q["parameters"])
            held = pair.track_metric_policy(side, 1000)
            fork = held.step(*args, **options)
            self.assertEqual((fork.switch_cost, fork.selected), (1000, 0))
            self.assertEqual(fork.step(*args, **options).steps, 2)
        for bad in (True, -1, "1", float("inf"), float("nan")):
            with self.assertRaises((ValueError, TypeError)):
                pair.track_metric_policy(1, bad)
        with self.assertRaises(ValueError):
            pair.track_metric_policy(2, 0)

    def test_metric_race_keeps_real_prefixes_and_owns_both_endpoints(self):
        c = json.loads(FIXTURE.with_name("lm_metric_encoder.json").read_text())
        q = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        model = self.model()
        controls = {k: q[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_geometry(0, q["parameters"], **controls)
        chart = model.metric_encoder(
            0, 2, c["parameters"], c["raw_gain"], curvature=c["curvature"], radius=c["radius"]
        )
        left = chart.with_chart_source("position").with_query_policy(gate)
        right = chart.with_chart_source("token").with_product_metric("complex_projective")
        pair = left.product(right)
        args = (q["windows"], [2, 5])
        options = dict(intercept_rate=0.25, slope_rate=2, labels=q["labels"])
        self.assertIn("ProductMetricRace", INITIAL_NN_EXPORTS)
        self.assertIn("ProductMetricBudget", INITIAL_NN_EXPORTS)
        for side in [0, 1]:
            run = pair.budget_metric_policy(*args, side, budget=16, **options)
            self.assertIsInstance(run, st.nn.ProductMetricBudget)
            run.horizons.clear()
            run.continuation.clear()
            decision = run.search
            self.assertIsInstance(decision, st.nn.ProductMetricRace)
            n = decision.updates[decision.selected]
            self.assertEqual(len(run.horizons), n+1)
            self.assertEqual(run.horizons[0], 5)
            self.assertEqual(run.reused_endpoint, n < run.horizons[-1])
            self.assertEqual(run.backward_passes, 16)
            self.assertEqual(run.forward_passes, 19 - int(run.reused_endpoint))
            self.assertEqual(len(run.continuation), 16 - sum(decision.updates))
            final, frozen, tail = run.left, run.right, run.continuation
            del run
            control = decision.left
            for ce in tail:
                loss = control.product(frozen).loss_gradients(*args, labels=q["labels"])[0]
                self.assertEqual(loss.loss, ce)
                control = loss.sgd_policy(0.25, 2)
            self.assertEqual(control.policy_parameters, final.policy_parameters)
            full = pair.fit_metric_policy(*args, side, 4, **options)
            race = pair.race_metric_policy(*args, side, 4, **options)
            self.assertIsInstance(race, st.nn.ProductMetricRace)
            race.metrics.clear()
            race.updates.clear()
            race.trace.clear()
            self.assertEqual(race.metrics, full.metrics)
            self.assertEqual(race.target_tokens, full.target_tokens)
            self.assertEqual(race.updates[race.selected], 4)
            self.assertEqual(race.backward_passes, sum(race.updates))
            self.assertEqual(race.forward_passes, race.backward_passes + len(race.metrics))
            expected = []
            for i, n in enumerate(race.updates):
                self.assertIn(n, range(1, 5))
                expected.extend(full.trace[5*i:5*i+n+1])
            self.assertEqual(race.trace, expected)
            learned = race.left, race.right
            self.assertEqual(learned[side].product_metric, full.metrics[race.selected])
            loss = full.losses[race.selected]
            del race
            winner = learned[0].product(learned[1])
            self.assertEqual(winner.loss_gradients(*args, labels=q["labels"])[0].loss, loss)
            ids = c["transfer"]
            cached = winner.prefill(ids[:2]).with_suffix(ids[2:]).next_logits()
            for x, y in equal_columns(cached, winner.forward(ids, [1, 4])[0]):
                self.assertAlmostEqual(x, y, delta=2e-6)
        self.assertEqual(left.policy_parameters, q["parameters"])
        for bad in (0, 2, 25, True, 3.5, "3", 2**32):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                pair.budget_metric_policy(*args, 1, bad, **options)
        for bad in (0, 9, True, 1.5, "1", 2**32):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                pair.race_metric_policy(*args, 1, bad, **options)
        with self.assertRaises(ValueError):
            pair.race_metric_policy(*args, 1, 3, intercept_rate=-1, slope_rate=1)
        with self.assertRaises(ValueError):
            pair.race_metric_policy(*args, 0, 3, intercept_rate=0, slope_rate=1, labels=[-100]*10)

    def test_metric_product_has_one_objective_two_partials_and_forked_cache(self):
        c = json.loads(FIXTURE.with_name("lm_metric_encoder.json").read_text())
        q = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        model = self.model()
        token = model.metric_encoder(
            0, 1, [0.125, -2, 3, 1], c["raw_gain"], curvature=-0.625, radius=0.9375
        ).with_chart_source("token")
        pos = model.metric_encoder(
            0, 2, c["parameters"], c["raw_gain"], curvature=c["curvature"], radius=c["radius"]
        ).with_chart_source("position")
        controls = {k: q[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_geometry(0, q["parameters"], **controls)
        left = pos.with_query_policy(gate)
        with self.assertRaises(ValueError):
            pos.product(token)
        with self.assertRaises(ValueError):
            left.product(left)
        pair = left.product(token)
        self.assertIsInstance(pair, st.nn.MetricProduct)
        ids = c["transfer"]
        before, weights = pair.forward(ids, [1, 4])
        self.assertEqual(weights, gate.forward(ids, [1, 4])[1])
        self.assertNotEqual(before, left.logits(ids, [1, 4]))
        self.assertEqual(left.product_metric, "poincare")
        for bad in ("", "fisher", "Fisher_Rao", "fisher_rao ", "poincare\0"):
            with self.assertRaises(ValueError):
                left.with_product_metric(bad)
        with self.assertRaises(ValueError):
            token.with_product_metric("fisher_rao")  # one logit cannot vary on the simplex
        with self.assertRaises(ValueError):
            token.with_product_metric("complex_projective")
        rays = left.with_product_metric("complex_projective")
        self.assertEqual(rays.forward(ids, [1, 4]), left.forward(ids, [1, 4]))
        projected = rays.product(token)
        pz, pw = projected.forward(ids, [1, 4])
        self.assertEqual(pw, weights)
        self.assertNotEqual(pz, before)
        pa, pb = projected.loss_gradients(q["windows"], [2, 5], labels=q["labels"])
        self.assertEqual(pa.loss, pb.loss)
        self.assertTrue(any(pa.gradients))
        next_rays = pa.sgd_joint(8, 1, 1, 16)
        self.assertEqual(next_rays.product_metric, "complex_projective")
        fisher = left.with_product_metric("fisher_rao")
        self.assertEqual(fisher.coordinates(ids, [1, 4]), left.coordinates(ids, [1, 4]))
        self.assertEqual(fisher.forward(ids, [1, 4]), left.forward(ids, [1, 4]))
        mixed = fisher.product(token)
        z, mix = mixed.forward(ids, [1, 4])
        self.assertEqual(weights, mix)
        self.assertNotEqual(z, before)
        fa, fb = mixed.loss_gradients(q["windows"], [2, 5], labels=q["labels"])
        updated = fa.sgd_joint(8, 1, 1, 16)
        self.assertEqual(updated.product_metric, "fisher_rao")
        self.assertEqual(fb.sgd(1, 0, 0).product_metric, "poincare")
        reverted = fisher.with_product_metric("poincare").product(token)
        self.assertEqual(reverted.forward(ids, [1, 4])[0], before)
        a, b = pair.loss_gradients(q["windows"], [2, 5], labels=q["labels"])
        self.assertEqual(a.loss, b.loss)
        self.assertEqual((a.target_tokens, b.target_tokens), (5, 5))
        self.assertTrue(any(a.policy_gradients))
        self.assertIsNone(b.policy_gradients)
        self.assertEqual((len(a.gradients), len(b.gradients)), (8, 4))
        first = a.sgd_joint(8, 1, 1, 16)
        second = b.sgd(8, 1, 1)
        self.assertNotEqual(first.parameters, left.parameters)
        self.assertNotEqual(second.parameters, token.parameters)
        learned = first.product(second)
        self.assertEqual(pair.forward(ids, [1, 4]), (before, weights))
        for current in (
            pair, learned, mixed, updated.product(fb.sgd(8, 1, 1)),
            projected, next_rays.product(pb.sgd(8, 1, 1)),
        ):
            z, w = current.forward(ids, [1, 4])
            root = current.prefill(ids[:2])
            self.assertIsInstance(root, st.nn.MetricProductContext)
            tail = root.with_suffix(ids[2:])
            self.assertEqual(tail.last_weights, w[6:8] + w[14:16] + w[22:])
            self.assertEqual(root.token_count, 2)
            for x, y in equal_columns(z, tail.next_logits()):
                self.assertAlmostEqual(x, y, delta=2e-6)
            with self.assertRaises(ValueError):
                current.prefill(ids, max_cache_values=tail.cache_values - 1)

    def test_metric_query_policy_trains_and_forks_on_the_local_decoder(self):
        c = json.loads(FIXTURE.with_name("lm_metric_encoder.json").read_text())
        q = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        model = self.model()
        enc = model.metric_encoder(
            c["layer"], c["dimension"], c["parameters"], c["raw_gain"],
            curvature=c["curvature"], radius=c["radius"],
        )
        controls = {k: q[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        ids = c["transfer"]
        shape = [1, len(ids)]

        def loss(e):
            return e.loss_gradients(q["windows"], [2, 5], labels=q["labels"])

        self.assertEqual(enc.chart_source, "combined")
        for key in ("Combined", "positions", "", "token\0"):
            with self.assertRaises(ValueError):
                enc.with_chart_source(key)
        with self.assertRaises(TypeError):
            enc.with_chart_source(None)
        for key in ("position", "token"):
            branch = enc.with_chart_source(key)
            self.assertEqual(branch.chart_source, key)
            self.assertNotEqual(branch.coordinates(ids, shape), enc.coordinates(ids, shape))
            self.assertEqual(loss(branch).sgd(1, 0, 0).chart_source, key)
            restored = branch.with_chart_source("combined")
            self.assertEqual(restored.forward(ids, shape), enc.forward(ids, shape))
            with self.assertRaises(ValueError):
                branch.coordinates([11], [1, 1])
        self.assertEqual(enc.chart_source, "combined")
        self.assertIsNone(enc.policy_parameters)
        self.assertIsNone(loss(enc).policy_gradients)
        self.assertEqual(enc.forward(ids, shape)[1], [0.5] * 24)
        with self.assertRaises(ValueError):
            loss(enc).sgd_joint(1, 1, 1, 1)
        with self.assertRaises(ValueError):
            loss(enc).sgd_policy(0, 0)
        with self.assertRaises(ValueError):
            enc.with_query_policy(model.query_geometry(1, q["parameters"], **controls))
        for energy, factory in enumerate((model.query_geometry, model.query_energy)):
            gate = factory(q["layer"], q["parameters"], **controls)
            expected_weights = gate.forward(ids, shape)[1]
            e = enc.with_query_policy(gate.with_signed_source_axis(0))
            self.assertEqual(e.policy_uses_energy, bool(energy))
            self.assertEqual(e.policy_decay, q["decay"])
            self.assertEqual(e.policy_parameters, gate.parameters)
            self.assertEqual(e.without_query_policy().forward(ids, shape), enc.forward(ids, shape))
            self.assertEqual(e.coordinates(ids, shape), enc.coordinates(ids, shape))
            before, weights = e.forward(ids, shape)
            self.assertEqual(weights, expected_weights)
            self.assertNotEqual(before, enc.logits(ids, shape))
            root = e.prefill(ids[:2])
            g = loss(e)
            self.assertEqual(g.target_tokens, 5)
            self.assertTrue(any(g.policy_gradients[1::2]))
            self.assertEqual(g.sgd(1, 1, 1).policy_parameters, gate.parameters)
            gate_only = g.sgd_joint(0, 0, 0, q["rate"])
            for rates in [(True, 1), (1, False)]:
                with self.assertRaises(TypeError):
                    g.sgd_policy(*rates)
            with self.assertRaises(ValueError):
                g.sgd_policy(1, 1e-100)
            bias = g.sgd_policy(intercept_rate=q["rate"], slope_rate=0)
            slopes = g.sgd_policy(0, q["rate"])
            self.assertEqual(bias.policy_parameters[1::2], gate.parameters[1::2])
            self.assertEqual(slopes.policy_parameters[::2], gate.parameters[::2])
            self.assertEqual(bias.policy_parameters[::2], gate_only.policy_parameters[::2])
            self.assertEqual(slopes.policy_parameters[1::2], gate_only.policy_parameters[1::2])
            self.assertEqual(slopes.parameters, e.parameters)
            self.assertNotEqual(gate_only.policy_parameters, gate.parameters)
            self.assertEqual(gate_only.coordinates(ids, shape), enc.coordinates(ids, shape))
            joint = g.sgd_joint(1, 1, 1, q["rate"])
            self.assertEqual(joint.policy_parameters, gate_only.policy_parameters)
            self.assertNotEqual(joint.parameters, e.parameters)
            self.assertLess(loss(joint).loss, g.loss)
            self.assertEqual(joint.policy_uses_energy, bool(energy))
            self.assertEqual(e.policy_parameters, gate.parameters)
            for snapshot, prefix in [(e, root), (joint, joint.prefill(ids[:2]))]:
                z, w = snapshot.forward(ids, shape)
                tail = prefix.with_suffix(ids[2:])
                self.assertEqual(tail.last_weights, w[6:8] + w[14:16] + w[22:])
                self.assertEqual(prefix.token_count, 2)
                for a, b in equal_columns(tail.next_logits(), z):
                    self.assertAlmostEqual(a, b, delta=2e-6)
                with self.assertRaises(ValueError):
                    snapshot.prefill(ids, max_cache_values=tail.cache_values - 1)
            with self.assertRaises(TypeError):
                g.sgd_joint(0, 0, 0, True)

    def test_metric_encoder_transfers_without_a_coordinate_table(self):
        c = json.loads(FIXTURE.with_name("lm_metric_encoder.json").read_text())
        model = self.model()
        args = [c[k] for k in ("layer", "dimension", "parameters", "raw_gain")]
        enc = model.metric_encoder(*args, curvature=c["curvature"], radius=c["radius"])
        edge = model.metric_encoder(*args, curvature=c["curvature"], radius=0.99)
        same = model.metric_encoder(*args, curvature=edge.curvature, radius=edge.radius)
        self.assertEqual(same.radius, 0.99)
        ids = c["transfer"]
        enc.parameters[0] = enc.raw_gain[0] = 123
        self.assertEqual((enc.parameters, enc.raw_gain), tuple(args[2:]))
        self.assertEqual((enc.layer, enc.dimension, enc.radius), (0, 2, 0.875))
        origin = enc.coordinates(ids, [1, 4])
        self.assertEqual(origin[:4], enc.coordinates(ids[:2], [1, 2]))
        route = st.nn.ProjectedQueryMixture.from_metric_pair(
            [1, 3, 4, 2], origin, enc.raw_gain, enc.curvature, [0.0] * 24
        )
        reference = model.router_logits(enc.layer, route, ids)
        self.assertEqual(reference, enc.logits(ids, [1, 4]))
        self.assertEqual(len(enc.logits(ids, [1, 4], last_only=False)), 44)
        root = enc.prefill(ids[:2])

        def loss(e):
            return e.loss_gradients(c["windows"], [1, 5], labels=c["labels"])

        start = loss(enc)
        self.assertEqual(start.target_tokens, 2)
        self.assertEqual(len(start.gradients), 8)
        self.assertEqual(len(start.raw_gain_gradients), 3)
        self.assertNotEqual(start.curvature_gradient, 0)
        updated = start.sgd(c["rate"], 0, 0)
        self.assertLess(loss(updated).loss, start.loss)
        self.assertEqual(updated.raw_gain, enc.raw_gain)
        self.assertEqual(updated.curvature, enc.curvature)
        self.assertNotEqual(updated.coordinates(ids, [1, 4]), origin)
        logits = updated.logits(ids, [1, 4])
        self.assertNotEqual(logits, reference)
        both = start.sgd(0, c["rate"], c["rate"])
        self.assertEqual(both.parameters, enc.parameters)
        self.assertNotEqual(both.raw_gain, enc.raw_gain)
        self.assertNotEqual(both.curvature, enc.curvature)
        for prefix, expect in [(root, reference), (updated.prefill(ids[:2]), logits)]:
            tail = prefix.with_suffix(ids[2:])
            self.assertEqual((prefix.token_count, tail.token_count), (2, 4))
            for a, b in equal_columns(tail.next_logits(), expect):
                self.assertAlmostEqual(a, b, delta=2e-6)
            with self.assertRaises(ValueError):
                enc.prefill(ids, max_cache_values=tail.cache_values - 1)
        with self.assertRaises(TypeError):
            start.sgd(True, 0, 0)
        with self.assertRaises(ValueError):
            model.metric_encoder(*args, curvature=-1, radius=0.990000001)
        with self.assertRaises(ValueError):
            enc.loss_gradients([1, 2], [1, 2], labels=[-100])
        with self.assertRaises(ValueError):
            root.with_suffix([11])

    def test_metric_only_lm_step_and_fresh_cache(self):
        case = json.loads(FIXTURE.with_name("lm_metric_pair.json").read_text())
        model = self.model()
        layer, ids, labels = case["layer"], case["windows"], case["labels"]
        x, gain, k = case["coordinates"], case["raw_gain"], case["curvature"]
        projection = case["projection"]
        factory = st.nn.ProjectedQueryMixture.from_metric_pair
        route = factory(case["shape"], x, gain, k, projection)
        before, _, grad = model.router_loss_gradients(layer, route, ids, labels=labels)
        original = model.router_logits(layer, route, ids[:-1])
        metric = grad.metric_gradients()
        del grad
        self.assertIsInstance(metric, st.nn.MetricPairGradients)
        self.assertEqual(len(metric.coordinates), 4)
        self.assertEqual(len(metric.raw_gain), 3)
        self.assertGreater(metric.curvature, 0)
        metric.coordinates[0] = metric.raw_gain[0] = 999
        for bad in (float("nan"), -1, 1e-100, 100):
            with self.assertRaises(ValueError):
                metric.sgd(bad, 0, 0)
        with self.assertRaises(TypeError):
            metric.sgd(0, True, 0)
        for rates in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]:
            p = metric.sgd(*rates)
            self.assertIsInstance(p, st.nn.MetricPairParameters)
            p.coordinates[0] = p.raw_gain[0] = 999
            self.assertEqual(p.coordinates == x, not rates[0])
            self.assertEqual(p.raw_gain == gain, not rates[1])
            self.assertEqual(p.curvature == k, not rates[2])
            new = factory(case["shape"], p.coordinates, p.raw_gain, p.curvature, projection)
            after, _, _ = model.router_loss_gradients(layer, new, ids, labels=labels)
            logits = model.router_logits(layer, new, ids[:-1])
            if any(rates):
                self.assertLess(after, before)
                self.assertNotEqual(logits, original)
            else:
                self.assertEqual(after, before)
                self.assertEqual(logits, original)
            prefix = factory(
                [1, 3, 2, 1], p.coordinates[:2], p.raw_gain, p.curvature, projection[:12]
            )
            root = model.router_prefill(layer, prefix, ids[:2], max_cache_values=68)
            tail = root.with_metric_suffix(ids[2:-1], p.coordinates[2:], projection[12:])
            for a, b in equal_columns(tail.next_logits(), logits):
                self.assertAlmostEqual(a, b, delta=2e-6)
        self.assertEqual(model.router_logits(layer, route, ids[:-1]), original)

    def test_metric_pullback_requires_the_matching_source(self):
        make = st.nn.ProjectedQueryMixture
        raw = make([1, 1, 2, 2, 2], [0.0] * 8, [0.0] * 4)
        with self.assertRaisesRegex(ValueError, "metric pair"):
            raw.backward([1.0] * 4).metric_gradients()
        x = [0.0, 0.75]
        mix = make.from_metric_pair([1, 1, 2, 1], x, [0.0], -1, [0.0] * 4)
        x[1] = 2.0
        read = mix.causal_attention([1, 1], [0, 0], [1, 0], 1)
        g = read.backward([0, 1]).router.metric_gradients()
        self.assertEqual(g.coordinates, read.backward_router([0, 1]).metric_gradients().coordinates)
        self.assertEqual(g.sgd(0, 0, 0).coordinates, [0.0, 0.75])

    def test_metric_router_reaches_native_decoder_and_reuses_gradients(self):
        model = self.model()
        case = json.loads(FIXTURE.with_name("lm_metric_pair.json").read_text())
        args = [
            case[k]
            for k in ("shape", "coordinates", "raw_gain", "curvature", "projection")
        ]
        layer, ids, labels = case["layer"], case["windows"], case["labels"]
        context = ids[:-1]
        factory = st.nn.ProjectedQueryMixture.from_metric_pair
        router = factory(*args)
        self.assertEqual(router.shape, [1, 3, 4, 4, 2])
        mapped = Counter(str(i) for i in range(len(ids)))
        with self.assertRaises(TypeError):
            model.router_loss_gradients(layer, router, mapped, labels=labels)
        with self.assertRaises(TypeError):
            model.router_loss_gradients(layer, router, ids, labels=mapped)
        original = model.forward(context, [1, 4]).values()
        logits = model.router_logits(layer, router, context, last_only=False)
        self.assertEqual(len(logits), 44)
        self.assertNotEqual(logits, original)
        self.assertEqual(model.router_logits(layer, router, context), logits[-11:])
        loss, count, grad = model.router_loss_gradients(
            layer, router, ids, labels=labels
        )
        self.assertIsInstance(grad, st.nn.ProjectedQueryGradients)
        self.assertEqual(count, 2)
        expected = 0
        for i, target in enumerate(labels[1:]):
            if target != -100:
                z = logits[i * 11 : (i + 1) * 11]
                expected += math.log(sum(map(math.exp, z))) - z[target]
        self.assertAlmostEqual(loss, expected / count, places=6)
        table = grad.sgd_shared_logits(case["rate"])
        self.assertTrue(any(table))
        updated = factory(*args, table)
        self.assertNotEqual(model.router_logits(layer, updated, context), logits[-11:])
        after, _, _ = model.router_loss_gradients(layer, updated, ids, labels=labels)
        self.assertLess(after, loss)
        x, p = case["coordinates"], case["projection"]
        prefix = factory([1, 3, 2, 1], x[:2], args[2], args[3], p[:12], table)
        with self.assertRaises(ValueError):
            model.router_prefill(layer, prefix, context[:2], max_cache_values=41)
        root = model.router_prefill(layer, prefix, context[:2], max_cache_values=68)
        self.assertIsInstance(root, st.nn.ProjectedQueryContext)
        self.assertEqual((root.token_count, root.cache_values), (2, 42))
        with self.assertRaises(ValueError):
            root.with_score_suffix(context[2:], [0.0] * 48, p[12:])
        with self.assertRaises(ValueError):
            root.with_metric_suffix(context[2:], x[2:], p)
        with self.assertRaises(ValueError):
            root.with_metric_suffix([3], [1.0], p[12:18])
        child = root.with_metric_suffix(context[2:], x[2:], p[12:])
        one = root.with_metric_suffix([3], x[2:3], p[12:18])
        split = one.with_metric_suffix([4], x[3:], p[18:])
        self.assertEqual((child.token_count, child.cache_values), (4, 68))
        self.assertEqual(
            root.next_logits(), model.router_logits(layer, prefix, context[:2])
        )
        expected = model.router_logits(layer, updated, context)
        for branch in (child, split):
            self.assertEqual(
                branch.last_weights,
                [updated.weights[i] for i in (6, 7, 14, 15, 22, 23)],
            )
            for got, want in equal_columns(branch.next_logits(), expected):
                self.assertAlmostEqual(got, want, delta=2e-6)
        with self.assertRaises(ValueError):
            child.with_metric_suffix([5], [0.0], p[:6])

        # Same asymmetric [H,Q,S,3] channels as query_mixture.cjs.
        def scores(start, end):
            return [
                value
                for h in range(3)
                for t in range(start, end)
                for j in range(end)
                for value in ((h + 1) * x[j], -((x[t] - x[j]) ** 2), x[t] * x[j])
            ]

        proj = [(i * 5 % 13) / 8 for i in range(36)]
        raw = st.nn.ProjectedQueryMixture([1, 3, 2, 2, 3], scores(0, 2), proj[:18])
        full = st.nn.ProjectedQueryMixture([1, 3, 4, 4, 3], scores(0, 4), proj)
        plain = model.router_prefill(layer, raw, context[:2], max_cache_values=57)
        tail = plain.with_score_suffix(context[2:], scores(2, 4), proj[18:])
        reference = model.router_logits(layer, full, context)
        self.assertTrue(
            any(
                abs(a - b) > 2e-6
                for a, b in equal_columns(reference, original[-11:])
            )
        )
        self.assertEqual(
            tail.last_weights,
            [full.weights[12 * h + 9 + k] for h in range(3) for k in range(3)],
        )
        for got, want in equal_columns(tail.next_logits(), reference):
            self.assertAlmostEqual(got, want, delta=2e-6)
        self.assertEqual(model.forward(context, [1, 4]).values(), original)
        self.assertEqual(model.router_loss_gradients(layer, router, ids)[1], 4)
        with self.assertRaises(ValueError):
            model.router_loss_gradients(layer, router, ids, labels=[-100] * 5)
        with self.assertRaises(ValueError):
            model.router_logits(2, router, context)
        with self.assertRaises(ValueError):
            factory(args[0], [0, 0, 0, 1], *args[2:])
        with self.assertRaises(ValueError):
            factory([1, 1, 512, 256], [], [], -1, [])

    def test_projection_and_repeatable_pullback(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        for name in (
            "ProjectedQueryMixture",
            "ProjectedQueryGradients",
            "ProjectedQueryAttention",
            "ProjectedQueryAttentionGradients",
        ):
            self.assertIn(name, st.nn.__all__)
            self.assertIn(name, INITIAL_NATIVE_EXPORTS)
            self.assertIs(getattr(st.nn, name), getattr(st._rs.nn, name))
        tape = st.nn.ProjectedQueryMixture(
            fixture["shape"], fixture["components"], fixture["projection"]
        )
        self.assertEqual(tape.execution_backend, "rust_f32_cpu")
        self.assertEqual(tape.shape, fixture["shape"])
        self.assertEqual(tape.projection_shape, [1, 3, 4])
        self.assertEqual(tape.weights, fixture["weights"])
        self.assertEqual(tape.output, fixture["output"])
        fixture["components"][0] = 99
        fixture["projection"][0] = 99
        tape.weights[0] = 99
        self.assertEqual(tape.weights, fixture["weights"])
        for _ in range(2):
            grad = tape.backward(fixture["seed"])
            self.assertIsInstance(grad, st.nn.ProjectedQueryGradients)
            self.assertEqual(grad.components, fixture["grad_components"])
            self.assertEqual(grad.projection, fixture["grad_projection"])
        self.assertEqual(tape.backward([0.0] * 12).projection, [0.0] * 12)

    def test_three_way_pullback_is_local_in_the_second_batch(self):
        case = json.loads(FIXTURE.read_text(encoding="utf-8"))["three_way"]
        batch, heads, queries, keys, channels = case["shape"]
        rows = batch * heads * queries
        active = case["logical_row"]
        projected = case["projection_row"]
        logits = [0.0] * (rows * channels)
        logits[projected * channels : (projected + 1) * channels] = case["logits"]
        seed = [0.0] * (rows * keys)
        seed[active * keys : (active + 1) * keys] = case["seed"]
        tape = st.nn.ProjectedQueryMixture(
            case["shape"], case["scores_per_row"] * rows, logits
        )
        gradients = tape.backward(seed)

        def check(values, selected, expected, other):
            width = len(expected)
            self.assertEqual(len(values), rows * width)
            for i, actual in enumerate(values):
                row, col = divmod(i, width)
                target = expected[col] if row == selected else other[col]
                self.assertAlmostEqual(actual, target, delta=2e-6 if target else 0)

        check(tape.weights, active, case["weights"], [1 / 3] * channels)
        check(tape.output, active, case["output"], [4 / 3, 0])
        check(
            gradients.components,
            active,
            case["grad_components"],
            [0] * (keys * channels),
        )
        check(gradients.projection, projected, case["grad_projection"], [0] * channels)

    def test_numeric_inputs_reject_mappings_before_indexing(self):
        make = st.nn.ProjectedQueryMixture
        shape = [1, 1, 1, 1, 2]
        scores, logits = [1, 3], [0, 0]
        cases = [
            (dict(enumerate(shape)), scores, logits),
            (shape, Counter({"a": 1, "b": 3}), logits),
            (shape, scores, UserDict(enumerate(logits))),
            (shape, scores, logits, {0: 0, 1: 0}),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaisesRegex(TypeError, "mapping"):
                make(*args)
        tape = make(tuple(shape), range(1, 4, 2), logits)
        with self.assertRaisesRegex(TypeError, "mapping"):
            tape.backward(Counter({"x": 1}))
        self.assertEqual(tape.backward([1]).projection, [-0.5, 0.5])
        with self.assertRaisesRegex(TypeError, "mapping"):
            make.from_metric_pair(dict(enumerate(shape[:4])), [0], [0], -1, logits)

    def test_projection_rounds_once_after_key_cancellation(self):
        # With equal logits, the first derivative for [4, 0] is the seed.
        tape = st.nn.ProjectedQueryMixture([1, 1, 1, 5, 2], [4, 0] * 5, [0, 0])
        for tail in (-2.0**-100, 0.0, 2.0**-100):
            seed = [2.0**100, 1, 2.0**-24, tail, -(2.0**100)]
            expected = 1 + (2.0**-23 if tail > 0 else 0)
            self.assertEqual(tape.backward(seed).projection, [expected, -expected])

    def test_rejects_invalid_copies(self):
        with self.assertRaises(TypeError):
            st.nn.ProjectedQueryGradients()
        make = st.nn.ProjectedQueryMixture
        shape = [1, 1, 1, 1, 2]
        with self.assertRaisesRegex(ValueError, "budget"):
            make([1, 1, 1, 524289, 2], [], [])
        for bad in (shape[:-1], [1, 1, 1, 1, 1], [1, 1, 0, 1, 2]):
            with self.assertRaises(ValueError):
                make(bad, [0, 0], [0, 0])
        with self.assertRaises(TypeError):
            make([True, 1, 1, 1, 2], [0, 0], [0, 0])
        for bad in ([1], [0, 0, 0], [0, float("nan")]):
            with self.assertRaises(ValueError):
                make(shape, bad, [0, 0])
            with self.assertRaises(ValueError):
                make(shape, [0, 0], bad)
        tape = make(shape, [1, 3], [0, 0])
        for seed in ([], [float("inf")], [0, 1]):
            with self.assertRaises(ValueError):
                tape.backward(seed)
        self.assertEqual(tape.backward([1]).projection, [-0.5, 0.5])

    def test_shared_logits_and_broadcast_pullback(self):
        case = json.loads(FIXTURE.read_text(encoding="utf-8"))["shared"]
        tape = st.nn.ProjectedQueryMixture(
            case["shape"],
            case["components"],
            case["projection"],
            shared_logits=case["shared_logits"],
        )
        case["shared_logits"][0] = 0
        self.assertEqual(tape.output, case["output"])
        grad = tape.backward(case["seed"])
        del tape
        self.assertEqual(grad.projection, case["grad_projection"])
        grad.sum_for_shared_logits()[0] = 0
        self.assertEqual(grad.sum_for_shared_logits(), case["grad_shared_logits"])

    def test_rectangular_table_matches_preadded_projection(self):
        case = json.loads(FIXTURE.read_text(encoding="utf-8"))["rectangular"]
        make = st.nn.ProjectedQueryMixture
        args = (case["shape"], case["components"])
        tape = make(*args, case["projection"], case["shared_logits"])
        reference = make(*args, case["preadded"])
        self.assertEqual(tape.weights, reference.weights)
        self.assertEqual(tape.output, reference.output)
        grad = tape.backward(case["seed"])
        local = reference.backward(case["seed"]).projection
        self.assertEqual(grad.projection, local)
        shared = grad.sum_for_shared_logits()
        self.assertEqual(len(shared), 6)
        for i, value in enumerate(shared):
            self.assertAlmostEqual(value, local[i] + local[i + 6], delta=1e-6)

    def test_shared_logits_can_start_at_zero_and_reject_invalid_tables(self):
        make = st.nn.ProjectedQueryMixture
        shape = [1, 1, 2, 1, 2]
        args = (shape, [0, 4, 0, 4], [0] * 4)
        for tape in (make(*args), make(*args, None), make(*args, [0, 0])):
            self.assertEqual(tape.backward([1, 1]).sum_for_shared_logits(), [-2, 2])
            self.assertEqual(tape.backward([1, -1]).sum_for_shared_logits(), [0, 0])
        for bad in ([], [1], [1] * 4, [0, float("inf")]):
            with self.assertRaises(ValueError):
                make(*args, bad)
        with self.assertRaises(TypeError):
            make(*args, [1, True])
        with self.assertRaises(ValueError):
            make(shape, args[1], [3e38] * 4, [3e38, 0])
        # The local derivatives fit; only the requested shared sum overflows.
        grad = make(*args).backward([3e38, 3e38])
        with self.assertRaises(ValueError):
            grad.sum_for_shared_logits()
        with self.assertRaises(ValueError):
            grad.sgd_shared_logits(0)
        self.assertEqual(len(grad.projection), 4)

    def test_joint_read_returns_direct_qkv_and_router_gradients(self):
        case = json.loads(FIXTURE.read_text(encoding="utf-8"))["causal_read"]
        mix = st.nn.ProjectedQueryMixture(case["shape"], case["components"], case["projection"])
        read = mix.causal_attention(case["query"], case["key"], case["value"], 1, 1, 1)
        first = read.backward([1, 0])
        self.assertIsInstance(first, st.nn.ProjectedQueryAttentionGradients)
        self.assertEqual(first.query, [0, 0])
        self.assertEqual(first.key, [0, 0, 0])
        self.assertEqual(first.value, [0.5, 0.5, 0])
        self.assertEqual(first.router.components, case["grad_components"])
        self.assertEqual(first.router.projection, case["grad_projection"])
        self.assertEqual(first.router.sgd_shared_logits(0.125), case["next_table"])
        second = read.backward([0, 1])
        del read, mix
        second.query[1] = second.key[0] = second.value[2] = 999
        self.assertEqual(second.query[0], 0)
        self.assertAlmostEqual(second.query[1], -40 / 9, delta=1e-6)
        self.assertAlmostEqual(second.key[0], -20 / 9, delta=1e-6)
        self.assertEqual(second.key[1:], [-second.key[0], 0])
        for value in second.value:
            self.assertAlmostEqual(value, 1 / 3)
        with self.assertRaises(TypeError):
            st.nn.ProjectedQueryAttentionGradients()

    def test_causal_read_trains_the_router_not_the_qkv(self):
        case = json.loads(FIXTURE.read_text(encoding="utf-8"))["causal_read"]
        make = st.nn.ProjectedQueryMixture
        mix = make(case["shape"], case["components"], case["projection"])
        qkv = (case["query"], case["key"], case["value"])
        self.assertEqual(mix.causal_attention(*qkv, 1).output[0], 0)
        self.assertLess(mix.causal_attention(*qkv, 1, 1).output[0], 1)
        value = case["value"].copy()
        read = mix.causal_attention(
            case["query"], case["key"], value, 1, query_offset=1, key_lag=1
        )
        del mix
        value[1] = 999
        read.output[0] = 999
        self.assertIsInstance(read, st.nn.ProjectedQueryAttention)
        self.assertEqual(read.output[0], 2)
        self.assertAlmostEqual(read.output[1], 16 / 3, delta=1e-6)
        grad = read.backward_router([read.output[0] - 1, 0])
        del read
        self.assertEqual(grad.components, case["grad_components"])
        self.assertEqual(grad.projection, case["grad_projection"])
        self.assertEqual(grad.sum_for_shared_logits(), [-2, 2])
        grad.sgd_shared_logits(0.125)[0] = 999
        table = grad.sgd_shared_logits(learning_rate=0.125)
        self.assertEqual(table, case["next_table"])
        cached = make([1, 1, 1, 3, 2], case["components"][:6], [0, 0], table)
        next_read = cached.causal_attention([1], *qkv[1:], 1, 1, 1)
        self.assertLess(abs(next_read.output[0] - 1), 0.1)
        self.assertEqual(next_read.backward_router([1]).sgd_shared_logits(0), table)

    def test_common_score_shift_preserves_the_shared_table(self):
        mix = st.nn.ProjectedQueryMixture([1, 1, 1, 2, 2], [2, -2, 2, -2], [0, 0])
        read = mix.causal_attention([1], [40, 0], [1, 0], 1, 1)
        grad = read.backward_router([1e18])
        self.assertGreater(grad.components[0], 2)
        self.assertEqual(grad.components[0], -grad.components[2])
        self.assertEqual(grad.sgd_shared_logits(0.125), [0, 0])
        # Three score cotangents do not in general sum to zero after f32 rounding.
        mix = st.nn.ProjectedQueryMixture([1, 1, 1, 3, 2], [2, -2] * 3, [0, 0])
        read = mix.causal_attention([1], [1, 0, -3], [1, 0, 0], 1, 2)
        grad = read.backward_router([1e18])
        self.assertGreater(grad.components[0], 1e16)
        self.assertEqual(grad.sgd_shared_logits(0.125), [0, 0])

    def test_causal_read_rejects_bad_inputs_and_rates(self):
        make = st.nn.ProjectedQueryMixture
        mix = make([1, 1, 1, 2, 2], [2, -2, -2, 2], [0, 0])
        args = ([1], [1, 1], [0, 4])
        for dim, offset in ((0, 0), (1, 2), (2**20, 0)):
            with self.assertRaises(ValueError):
                mix.causal_attention(*args, dim, offset)
        with self.assertRaises(TypeError):
            mix.causal_attention(*args, 1, 1, True)
        with self.assertRaises(ValueError):
            mix.causal_attention([], *args[1:], 1)
        read = mix.causal_attention(*args, 1, 1)
        for seed in ([], [float("nan")], [1, 1]):
            with self.assertRaises(ValueError):
                read.backward_router(seed)
            with self.assertRaises(ValueError):
                read.backward(seed)
        grad = read.backward_router([1])
        for rate in (-1, float("nan"), 1e-70, 3e38):
            with self.assertRaises(ValueError):
                grad.sgd_shared_logits(rate)
        with self.assertRaises(TypeError):
            grad.sgd_shared_logits(True)
        self.assertEqual(grad.sgd_shared_logits(0.125), [0.25, -0.25])


if __name__ == "__main__":
    unittest.main()
