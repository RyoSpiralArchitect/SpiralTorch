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
