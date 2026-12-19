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

    def test_shared_gain_step_and_gate_only_control(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        base = self.model()
        gate = base.query_geometry(c["layer"], c["parameters"], **controls)
        loss = gate.paired_loss_gradients(c["windows"], [2, 5], pair_mix=0.5)
        self.assertEqual(gate.raw_gain, c["raw_gain"])
        self.assertEqual(loss.step_at_distance(0.125).raw_gain, gate.raw_gain)
        next_gate = loss.step_with_gain_at_distance(0.125)
        self.assertLess((next_gate.raw_gain - gate.raw_gain) * loss.raw_gain_gradient, 0)
        self.assertAlmostEqual(
            math.dist(gate.parameters + [gate.raw_gain],
                      next_gate.parameters + [next_gate.raw_gain]), 0.125, delta=1e-6
        )
        self.assertEqual(next_gate.qkv_weights, gate.qkv_weights)
        restored = base.restore_query_geometry(*next_gate.checkpoint_with_id())
        self.assertEqual(restored.raw_gain, next_gate.raw_gain)
        control = gate.with_raw_gain(next_gate.raw_gain)
        self.assertEqual(control.parameters, gate.parameters)
        with self.assertRaises(ValueError):
            loss.merge(control.paired_loss_gradients(c["windows"], [2, 5], pair_mix=0.5))
        for bad in (False, float("nan"), float("inf"), 1e-100):
            with self.assertRaises((ValueError, TypeError)):
                gate.with_raw_gain(bad)
        for bad in (False, -1.0, float("inf")):
            with self.assertRaises((ValueError, TypeError)):
                loss.step_with_gain_at_distance(bad)

    def test_self_bias_is_separate_from_the_gain(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        model = self.model()
        gate = model.query_geometry(c["layer"], c["parameters"], **controls)
        self.assertEqual(gate.self_bias, 0.0)
        biased = gate.with_self_bias(-0.25)
        loss = biased.paired_loss_gradients(c["windows"], [2, 5], pair_mix=0.5)
        self.assertEqual(loss.step_with_gain_at_distance(0.125).self_bias, -0.25)
        learned = loss.step_with_gain_and_self_at_distance(0.125)
        self.assertLess((learned.self_bias + 0.25) * loss.self_bias_gradient, 0)
        self.assertAlmostEqual(
            math.dist(biased.parameters + [biased.raw_gain, biased.self_bias],
                      learned.parameters + [learned.raw_gain, learned.self_bias]),
            0.125, delta=1e-6,
        )
        self.assertEqual(learned.qkv_weights, gate.qkv_weights)
        restored = model.restore_query_geometry(*learned.checkpoint_with_id())
        self.assertEqual(restored.self_bias, learned.self_bias)
        with self.assertRaises(ValueError):
            loss.merge(gate.paired_loss_gradients(c["windows"], [2, 5], pair_mix=0.5))
        for bad in (False, float("inf"), float("nan"), 1e-100):
            with self.assertRaises((ValueError, TypeError)):
                gate.with_self_bias(bad)
        for bad in (True, -0.5, float("nan")):
            with self.assertRaises((ValueError, TypeError)):
                loss.step_with_gain_and_self_at_distance(bad)

    def test_split_gain_reserves_squared_distance(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        base = self.model()
        gate = base.query_geometry(c["layer"], c["parameters"], **controls)
        loss = gate.paired_loss_gradients(c["windows"], [2, 5], pair_mix=0.5)
        split = loss.step_split_gain_at_distance
        self.assertEqual(split(0, 0.5).checkpoint_with_id(), gate.checkpoint_with_id())
        self.assertEqual(
            split(0.125, 0).checkpoint_with_id(),
            loss.step_at_distance(0.125).checkpoint_with_id(),
        )
        self.assertEqual(split(0.125, 1).parameters, gate.parameters)
        moved = split(0.125, gain_share=0.25)
        delta = moved.raw_gain - gate.raw_gain
        self.assertAlmostEqual(abs(delta), 0.0625, delta=1e-6)
        self.assertLess(delta * loss.raw_gain_gradient, 0)
        self.assertAlmostEqual(
            math.dist(moved.parameters, gate.parameters), 0.125 * math.sqrt(0.75), delta=1e-6
        )
        self.assertEqual(moved.qkv_weights, gate.qkv_weights)
        for bad in (False, "0.5", None, -1e-20, 1.01, math.nan, math.inf):
            with self.assertRaises((ValueError, TypeError)):
                split(0.125, bad)
        with self.assertRaises((ValueError, TypeError)):
            split(True, 0.5)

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

    def test_ordered_mass_and_detached_prompt_kl(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.with_signed_source_axis(0).blend(
            gate.with_score_basis("signed_tangent"),
            gate.with_score_basis("signed_poincare"),
            [0.0] * 18,
        )
        ids = c["windows"][:4] + c["windows"][5:9]
        raw, _ = blend.forward(ids, [2, 4], last_only=True)
        x, y = list(reversed(raw)), [i % 5 for i in range(len(raw))]
        left, right = [0, 1, 2, 3], [0, 2, 1, 3]
        teacher = blend.compose_pair_mass_logits(2, raw, x, left, y, right)
        n = len(raw) // 2
        for i in range(2):
            r = slice(i * n, (i + 1) * n)
            mid = blend.pair_mass_logits(raw[r], x[r], left)
            self.assertEqual(teacher[r], blend.pair_mass_logits(mid, y[r], right))
        identical = blend.distill_loss_gradients(ids, [2, 4], raw)
        self.assertEqual(identical.loss, 0.0)
        self.assertFalse(any(identical.gradients))
        loss = blend.distill_loss_gradients(ids, [2, 4], teacher)
        self.assertEqual(loss.target_tokens, 2)
        self.assertGreater(loss.loss, 0)
        self.assertTrue(any(loss.gradients))
        with self.assertRaises(ValueError):
            blend.compose_pair_mass_logits(2, raw, x, left, y, [0, 0])
        for bad in (teacher[:-1], [float("inf")] * len(raw)):
            with self.assertRaises(ValueError):
                blend.distill_loss_gradients(ids, [2, 4], bad)

    def test_signed_pair_residual_and_cached_contrasts(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.with_signed_source_axis(0).blend(
            gate.with_score_basis("signed_tangent"),
            gate.with_score_basis("signed_poincare"),
            [0.0] * 18,
        ).with_query_axis(0)
        ids = c["windows"][:4] + c["windows"][5:9]
        pairs = [0, 1, 2, 3]
        raw, s, v = blend.forward_pair_evidence(ids, [2, 4], pairs)
        self.assertEqual((raw, s), blend.forward_pair_rows(ids, [2, 4]))
        self.assertEqual(len(v), 4)
        ctx = blend.prefill_pair(ids[:1])
        self.assertEqual(ctx.pair_value_contrasts(pairs), [0., 0.])
        tail = ctx.with_suffix(ids[1:4])
        self.assertLess(math.dist(v[:2], tail.pair_value_contrasts(pairs)), 1e-6)
        self.assertLess(math.dist([-v[0], -v[1]], tail.pair_value_contrasts([1, 0, 3, 2])), 1e-6)
        z = [0.] * (len(raw) // 2)
        z[1] = 1.
        t = [1., 0.] + z[2:]
        gain = blend.fit_pair_residual(1, z, t, pairs, [0.5], [1., 0.])
        self.assertAlmostEqual(gain, 4., places=7)
        corrected = blend.pair_residual_logits(1, z, pairs, [0.5], [1., 0.], gain)
        self.assertLess(math.dist(corrected, t), 1e-6)
        for bad in ([1.], [1., float("nan")], [True, -1.], [2., 0.]):
            with self.assertRaises((TypeError, ValueError)):
                blend.fit_pair_residual(1, z, t, pairs, [0.5], bad)
        for bad in (float("inf"), True, -9.):
            with self.assertRaises((TypeError, ValueError)):
                blend.pair_residual_logits(1, z, pairs, [0.5], [1., 0.], bad)

    def binding_curve_fixture(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        p = gate.blend(gate, gate, [0.] * 18)
        pairs = [0, 1, 2, 3]
        z = ([0., 0., math.log(3), math.log(3)] + [0.]*7)*6
        f = ([1., 0., 0.]*2 + [1., -1.])*6
        w = [2., 0., 0.]
        r = math.log(3)/4
        g = [r, -r, 3*r]
        axes = dict(first_coordinates=[0.]*6, second_coordinates=[1.]*6)
        return p, pairs, z, f, w, g, axes

    def test_matched_attention_calibration_only_attenuates_the_last_parameter(self):
        blend, pairs, *_ = self.binding_curve_fixture()
        train = [2, 1, 0, 3, 2, 6, 0, 3]
        held = [3, 1, 0, 2, 3, 6, 0, 2]
        pin = blend.checkpoint_with_id()
        raw = blend.fit_matched_binding_attention(train, [2, 4], [0, 2], pairs, 1)
        saved = raw.copy()
        calibrate = blend.calibrate_matched_binding_attention
        head = calibrate(held, [2, 4], [0, 2], pairs, 1, raw)
        self.assertEqual(raw, saved)
        self.assertEqual(head[:-1], raw[:-1])
        self.assertLessEqual(0., head[-1])
        self.assertLessEqual(head[-1], raw[-1])
        # A silent head remains silent, but must not skip input validation.
        silent = raw[:-1] + [0.]
        self.assertEqual(calibrate(held, [2, 4], [0, 2], pairs, 1, silent), silent)
        for labels, params in [([0, 1], silent), ([True, 2], raw), ([0], raw),
                               ([0, 2], raw[:-1]), ([0, 2], raw[:-1]+[9.])]:
            with self.assertRaises((ValueError, TypeError)):
                calibrate(held, [2, 4], labels, pairs, 1, params)
        self.assertEqual(blend.checkpoint_with_id(), pin)

    def test_binding_readout_owns_its_pairs_and_never_uses_adjusted_cache(self):
        blend, pairs, *_ = self.binding_curve_fixture()
        train = [2, 1, 0, 3, 2, 6, 0, 3]
        held = [3, 1, 0, 2, 3, 6, 0, 2]
        raw = blend.fit_matched_binding_attention(train, [2, 4], [0, 2], pairs, 1)
        args = (held, [2, 4], [0, 2], pairs, 1, raw)
        head = blend.calibrate_matched_binding_attention(*args)
        readout = blend.calibrate_binding_readout(*args)
        self.assertIsInstance(readout, st.nn.QueryBindingReadout)
        saved = readout.checkpoint_with_id()
        pairs.reverse()
        raw[-1] = 0.
        readout.offsets[0] = 8.
        self.assertEqual(readout.pairs, [0, 1, 2, 3])
        self.assertEqual(readout.parameters, head)
        self.assertEqual(readout.checkpoint_with_id(), saved)
        loaded = blend.restore_binding_readout(*saved)
        self.assertEqual(loaded.checkpoint_with_id(), saved)
        ctx = blend.prefill_pair(train[:2]).with_suffix(train[2:4])
        z, w = ctx.binding_attention(loaded.pairs, 1, head)
        expected = blend.binding_prior_logits(1, z, loaded.pairs, loaded.offsets)
        self.assertEqual(readout.cached(ctx, 1), (expected, w))
        self.assertEqual(loaded.cached(ctx, 1), (expected, w))
        self.assertLess(math.dist(loaded.forward(train[:4], [1, 4], 1)[0], expected), 1e-5)
        self.assertEqual(ctx.binding_attention(loaded.pairs, 1, head), (z, w))
        other = blend.with_query_axis(0)
        with self.assertRaises(ValueError):
            loaded.cached(other.prefill(train[:4]), 1)
        with self.assertRaises(ValueError):
            loaded.cached(blend.prefill_top1(train[:4]), 1)
        with self.assertRaises(ValueError):
            other.restore_binding_readout(*saved)
        with self.assertRaises(ValueError):
            blend.restore_binding_readout(saved[0][:-1], saved[1])
        with self.assertRaises((TypeError, ValueError)):
            readout.forward(train, [2, 4], True)
        with self.assertRaises(ValueError):
            blend.calibrate_binding_readout(held, [2, 4], [2, 3], pairs, 1, raw)

    def test_item_mass_needs_both_labels_and_an_active_head(self):
        blend, pairs, *_ = self.binding_curve_fixture()
        ids = [2, 1, 0, 3, 2, 6, 0, 3]
        head = [0.] * blend.binding_attention_parameter_count()
        reader = blend.calibrate_binding_readout(ids, [2, 4], [0, 2], pairs, 1, head)
        before = reader.checkpoint_with_id()
        disabled = reader.calibrate_item_mass(ids, [2, 4], [0, 6], 1)
        self.assertEqual(reader.item_mass_mix, 0.)
        self.assertFalse(reader.uses_cue_excess)
        with self.assertRaises(ValueError):
            reader.cue_lift_weights(ids, [2, 4], 1)
        with self.assertRaises(ValueError):
            reader.forward_with_cue(ids, [2, 4], 1)
        with self.assertRaises((TypeError, ValueError)):
            reader.forward_with_cue(ids, [2, 4], True)
        with self.assertRaises(ValueError):
            reader.calibrate_excess_item_mass(ids, [2, 4], [0, 6], 1)
        with self.assertRaises(ValueError):
            reader.calibrate_adaptive_item_mass(ids, [2, 4], [0, 6], 1)
        self.assertFalse(reader.uses_cue_match)
        self.assertFalse(reader.has_cue_calibration)
        repeated = [2, 2, 0, 3, 1, 1, 0, 3]
        self.assertEqual(reader.mine_cue_negatives(repeated, [2, 4], 1), [1, 2])
        for method in (reader.mine_cue_negatives, reader.calibrate_cue_contrast):
            for bad in (ids, repeated[:-1], [1] * 8, [99] * 8):
                with self.assertRaises(ValueError):
                    method(bad, [2, 4], 1)
            for cue in (True, 0, -1, 4):
                with self.assertRaises((ValueError, TypeError, OverflowError)):
                    method(repeated, [2, 4], cue)
        self.assertEqual(reader.cue_match_scores(ids, [2, 4], 0), [0., 0.])
        self.assertEqual(reader.cue_match_lags(ids, [2, 4], 0), [0, 0])
        self.assertEqual(reader.calibrated_cue_lags, [])
        self.assertEqual(reader.cue_swap, [])
        for bad in ((-1, 1), (True, 1), (0, False), (0, 0), (0, 2**32 - 1)):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                reader.with_cue_swap(*bad)
        twin = reader.with_cue_swap(0, 1)
        self.assertEqual(twin.cue_sites, [])
        self.assertIsNone(twin.cue_route_weight)
        self.assertIsNone(twin.record_item_offset)
        self.assertEqual(twin.record_contrast_gain, 0.)
        self.assertEqual(twin.record_mass_mix, 0.)
        self.assertIsNone(twin.record_alias_rule)
        self.assertEqual(twin.record_alias_gain, 0.)
        self.assertIsNone(twin.record_boundary_rule)
        self.assertIsNone(twin.record_boundary_reject)
        self.assertIsNone(twin.record_boundary_pivot)
        self.assertEqual(twin.record_boundary_gain, 0.)
        self.assertEqual(twin.record_direction_gain, 0.)
        self.assertFalse(twin.uses_fused_record_direction)
        self.assertEqual(twin.record_direction_pairs, [])
        self.assertEqual(twin.record_direction_triples, [])
        self.assertEqual(twin.record_query_field_anchors, [])
        self.assertEqual(twin.record_query_field_contrasts, [])
        self.assertIsNone(twin.record_query_field_rule)
        self.assertIsNone(twin.record_query_field_max_turn)
        self.assertIsNone(twin.record_query_fallback_gain)
        with self.assertRaisesRegex(ValueError, "requires fused references"):
            twin.with_record_query_fallback(twin)

        def field_fit(rule, turn=0.008, anchors=(1,)):
            return twin.calibrate_record_query_field(
                ids, [2, 4], [0, 6], 2, anchors, [2, 4, 5], turn, rule
            )

        for rule in ("parallel", "ambient"):
            with self.assertRaisesRegex(ValueError, "requires a fitted boundary"):
                field_fit(rule)
        with self.assertRaisesRegex(ValueError, "unknown query field rule"):
            field_fit("cosine")
        with self.assertRaisesRegex(ValueError, "too many query field anchors"):
            field_fit("parallel", anchors=[0] * 257)
        with self.assertRaises((ValueError, TypeError)):
            field_fit("ambient", turn=True)
        resolve = twin.resolve_record_directions
        by_rule = twin.resolve_record_directions_with_rule
        guarded = twin.resolve_record_directions_with_drift
        def guarded_fit(turn, sources=(1, 2, 7, 3, 8), contrasts=(1, 4, 5)):
            return twin.calibrate_guarded_record_direction(
                ids, [2, 4], [0, 6], 2, sources, contrasts, max_turn=turn
            )
        with self.assertRaisesRegex(ValueError, "requires a fitted boundary"):
            guarded_fit(0.008)
        def nearby_fit(turn, sources=(1, 2, 7, 3, 8)):
            return twin.calibrate_nearby_record_direction(
                ids, [2, 4], [0, 6], 2, sources, [1, 4, 5], max_turn=turn
            )
        with self.assertRaisesRegex(ValueError, "requires a fitted boundary"):
            nearby_fit(0.008)
        with self.assertRaisesRegex(ValueError, "too many record direction sources"):
            nearby_fit(0., [0] * 1281)
        with self.assertRaises((ValueError, TypeError)):
            nearby_fit(True)
        with self.assertRaisesRegex(ValueError, "max_turn"):
            nearby_fit(float("nan"))
        def transported_fit(turn, contrasts=(1, 4, 5)):
            return twin.calibrate_transported_record_direction(
                ids, [2, 4], [0, 6], 2, [1, 2, 7, 3, 8], contrasts, max_turn=turn
            )
        with self.assertRaisesRegex(ValueError, "requires a fitted boundary"):
            transported_fit(0.008)
        with self.assertRaisesRegex(ValueError, "too many record direction triples"):
            transported_fit(0., [0] * 769)
        with self.assertRaises((ValueError, TypeError)):
            transported_fit(False)
        with self.assertRaisesRegex(ValueError, "max_turn"):
            transported_fit(-0.1)
        with self.assertRaisesRegex(ValueError, "too many record direction sources"):
            guarded_fit(0., sources=[0] * 1281)
        with self.assertRaisesRegex(ValueError, "too many record direction triples"):
            guarded_fit(0., contrasts=[0] * 769)
        for invalid in (False, None, "0.1", -0.01, float("nan"), float("inf"), 3.15):
            with self.subTest(fit_turn=invalid), self.assertRaises((TypeError, ValueError)) as ex:
                guarded_fit(invalid)
            self.assertNotIn("requires a fitted boundary", str(ex.exception))
            with self.subTest(max_turn=invalid), self.assertRaises((TypeError, ValueError)) as ex:
                guarded([1, 2, 7, 3, 8], [1, 4, 5], max_turn=invalid)
            self.assertNotIn("requires a fitted boundary", str(ex.exception))
        with self.assertRaisesRegex(ValueError, "requires a fitted boundary"):
            guarded([1, 2, 7, 3, 8], [1, 4, 5], 0.001)
        with self.assertRaisesRegex(ValueError, "too many record direction sources"):
            guarded([0] * 1281, [1, 4, 5], 0.)
        with self.assertRaisesRegex(ValueError, "too many record direction triples"):
            guarded([1, 2, 7, 3, 8], [0] * 769, 0.)
        for rule in ("strong_tangent", "cosine", "paired_cosine", "chord_cosine", "tangent_cosine", "tangent_agreement"):
            with self.assertRaisesRegex(ValueError, "requires a fitted boundary"):
                by_rule([1, 2, 7, 3, 8], [1, 4, 5], rule)
        with self.assertRaisesRegex(ValueError, "unknown query source rule"):
            by_rule([1, 2, 7, 3, 8], [1, 4, 5], "nearest")
        with self.assertRaisesRegex(ValueError, "too many record direction sources"):
            by_rule([0] * 1281, [1, 4, 5], "cosine")
        with self.assertRaisesRegex(ValueError, "requires a fitted boundary"):
            resolve([1, 2, 7, 3, 8], [1, 4, 5])
        with self.assertRaisesRegex(ValueError, "too many record direction sources"):
            resolve([0] * 1281, [1, 4, 5])
        with self.assertRaisesRegex(ValueError, "too many record direction triples"):
            resolve([1, 2, 7, 3, 8], [0] * 769)
        with self.assertRaises((ValueError, TypeError)):
            resolve([1, 2, True, 3, 8], [1, 4, 5])
        with self.assertRaisesRegex(ValueError, "requires a fitted boundary"):
            twin.calibrate_consensus_record_direction(ids, [2, 4], [0, 6], 2, [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "too many record direction triples"):
            twin.calibrate_consensus_record_direction(ids, [2, 4], [0, 6], 2, [0] * 769)
        for fit_direction in (twin.calibrate_record_direction, twin.calibrate_fused_record_direction):
            with self.assertRaisesRegex(ValueError, "requires a fitted boundary"):
                fit_direction(ids, [2, 4], [0, 6], 2, [1, 2])
            with self.assertRaisesRegex(ValueError, "too many record direction pairs"):
                fit_direction(ids, [2, 4], [0, 6], 2, [0] * 513)
        for rule in ("uniform", "radial", "reverse", "signed_linear", "signed_mobius", "signed_geometric_mobius"):
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, "expected cue-conditioned alias reader"):
                twin.calibrate_record_boundary(ids, [2, 4], [0, 6], 2, 6, rule)
        with self.assertRaisesRegex(ValueError, "unknown record boundary rule"):
            twin.calibrate_record_boundary(ids, [2, 4], [0, 6], 2, 6, "off")
        with self.assertRaises(TypeError):
            twin.calibrate_record_boundary(ids, [2, 4], [0, 6], 2, 6, None)
        with self.assertRaises((ValueError, TypeError)):
            twin.calibrate_record_boundary(ids, [2, 4], [0, 6], 2, True, "uniform")
        for rule in ("mentioned", "pair_first", "unknown", None):
            with self.assertRaises((ValueError, TypeError)):
                twin.calibrate_record_aliases(ids, [2, 4], [0, 6], 2, rule)
        with self.assertRaises((TypeError, ValueError)):
            twin.calibrate_record_aliases(ids, [2, 4], [0], 2, "mentioned")
        self.assertIsNone(twin.cue_response)
        self.assertEqual(twin.cue_response_mix, 0.)
        self.assertEqual(twin.read_batch_size(2, 4, 2), 2)
        for bad in ((0, 4, 2), (True, 4, 2), (2, 4, 1), (2, 4, 4)):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                twin.read_batch_size(*bad)
        for kind in ("mobius", "clipped_linear", "unknown", None):
            with self.assertRaises((ValueError, TypeError)):
                twin.calibrate_cue_response(ids, [2, 4], [0, 6], 2, kind)
        with self.assertRaises(ValueError):
            twin.calibrate_record_mass(ids, [2, 4], [0, 6], 2)
        with self.assertRaises((ValueError, TypeError)):
            twin.calibrate_record_mass(ids, [2, 4], [0], 2)
        for bad in (0, True, 0.5, -1, 2**32):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                twin.calibrate_record_contrast(ids, [2, 4], [0, 2], 2, bad)
        with self.assertRaises(ValueError):
            twin.calibrate_cue_route(ids * 4, [8, 4], [1, 0] * 4, 2)
        with self.assertRaises(ValueError):
            reader.calibrate_cue_route(ids * 4, [8, 4], [1, 0] * 4, 2)
        for bad in (True, 0.5, -1, 1, 2**32):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                reader.with_cue_swap_site(0, 1, bad)
        focused = reader.with_cue_swap_site(1, 1, 0)
        site_pin = focused.checkpoint_with_id()
        self.assertEqual(site_pin[0][:8], b"STQBRO09")
        restored = blend.restore_binding_readout(*site_pin)
        self.assertEqual(restored.cue_sites, [1, 2])
        self.assertEqual(restored.cue_swap, [1, 1])
        self.assertEqual(restored.cue_match_scores(ids, [2, 4], 3),
                         focused.cue_match_scores(ids, [2, 4], 3))
        with self.assertRaises(ValueError):
            focused.with_cue_swap_site(0, 1, 0)
        pin = twin.checkpoint_with_id()
        self.assertEqual(pin[0][:8], b"STQBRO08")
        clone = blend.restore_binding_readout(*pin)
        self.assertEqual(clone.cue_swap, [0, 1])
        exchanged = [ids[i ^ 1] if i % 4 < 2 else x for i, x in enumerate(ids)]
        self.assertEqual(twin.cue_match_scores(ids, [2, 4], 2),
                         clone.cue_match_scores(exchanged, [2, 4], 2))
        with self.assertRaises(ValueError):
            twin.cue_match_scores(ids, [2, 4], 1)
        with self.assertRaises(ValueError):
            twin.with_cue_swap(0, 1)
        with self.assertRaises(ValueError):
            reader.cue_match_lags(ids[1:], [2, 4], 1)
        with self.assertRaises(ValueError):
            reader.calibrate_lagged_cue_match(ids, [2, 4], [1], 1)
        with self.assertRaises(ValueError):
            reader.calibrate_lagged_cue_contrast(ids, [2, 4], 0)
        with self.assertRaises(ValueError):
            reader.calibrate_shared_cue_contrast(ids, [2, 4], 0)
        with self.assertRaises(ValueError):
            reader.cue_contrast_support(ids, [2, 4], 0)
        for labels in ([0], [1, 1], [0, 0], [1, 2], [True, 0]):
            with self.assertRaises((TypeError, ValueError)):
                reader.cue_match_support(ids, [2, 4], labels, 1)
            with self.assertRaises((TypeError, ValueError)):
                reader.calibrate_shared_cue_match(ids, [2, 4], labels, 1)
            with self.assertRaises((TypeError, ValueError)):
                reader.calibrate_cue_match(ids, [2, 4], labels, 1)
        for cue in (True, 0, -1, 4):
            with self.assertRaises((TypeError, ValueError, OverflowError)):
                reader.calibrate_cue_match(ids, [2, 4], [1, 0], cue)
        for flag in (True, False):
            kept = reader.calibrate_guarded_item_mass(ids, [2, 4], [0, 6], 1, match_cue=flag)
            self.assertFalse(kept.uses_cue_match)
            self.assertEqual(kept.checkpoint_with_id(), before)
        with self.assertRaises(TypeError):
            reader.calibrate_guarded_item_mass(ids, [2, 4], [0, 6], 1, match_cue=1)
        self.assertEqual(disabled.item_mass_gain, 0.)
        self.assertEqual(disabled.checkpoint_with_id(), before)
        self.assertEqual(before[0][:8], b"STQBRO01")
        for bad in ([0], [0, 2], [6, 6], [999, 6], [0, True]):
            with self.assertRaises((TypeError, ValueError)):
                reader.calibrate_item_mass(ids, [2, 4], bad, 1)
        self.assertEqual(reader.checkpoint_with_id(), before)

    def test_route_schema_rejects_bad_offsets_without_mutating_reader(self):
        blend, pairs, *_ = self.binding_curve_fixture()
        ids = [2, 1, 0, 3, 2, 6, 0, 3]
        head = [0.] * blend.binding_attention_parameter_count()
        reader = blend.calibrate_binding_readout(ids, [2, 4], [0, 2], pairs, 1, head)
        route = reader.with_cue_swap(0, 3)
        before = route.checkpoint_with_id()
        self.assertEqual(route.cue_route_fields, [])
        for bad in ([], [0], [1, 1], [1, 0], [0, 3], [0, True], [0, -1], [0, 1.5], range(65)):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                route.calibrate_cue_route_fields([2] * 56, [8, 7], [1, 0] * 4, 6, bad)
        self.assertEqual(route.checkpoint_with_id(), before)

    def test_neutral_query_blend_uses_plain_logits_and_its_own_cache(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        model = self.model()
        gate = model.query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.blend(gate, gate.with_self_bias(0.75), [0.] * 18)
        pin = blend.checkpoint_with_id()
        ids = c["windows"][:4]
        expected = model.forward(ids, [1, 4], last_only=True).values()
        control = blend.without_query_bias()
        saved = control.checkpoint_with_id()
        restored = model.restore_query_blend(*saved)
        self.assertEqual(restored.without_query_bias().checkpoint_with_id(), saved)
        self.assertNotEqual(blend.forward(ids, [1, 4], last_only=True)[0], expected)
        logits, _ = restored.forward(ids, [1, 4], last_only=True)
        self.assertLess(math.dist(logits, expected), 1e-5)
        ctx = control.prefill_pair(ids[:2]).with_suffix(ids[2:])
        self.assertLess(math.dist(ctx.next_logits(), expected), 1e-5)
        self.assertEqual(blend.checkpoint_with_id(), pin)

    def test_matched_attention_checks_cue_and_item_identity(self):
        blend, pairs, *_ = self.binding_curve_fixture()
        ids = [2, 1, 0, 3, 2, 6, 0, 3]
        pin = blend.checkpoint_with_id()
        fit = blend.fit_matched_binding_attention
        head = fit(ids, [2, 4], [0, 2], pairs, 1)
        self.assertEqual(len(head), blend.binding_attention_parameter_count())
        self.assertEqual(head, fit(ids[4:] + ids[:4], [2, 4], [2, 0], pairs, 1))
        full = blend.forward_binding_attention(ids, [2, 4], pairs, 1, head)
        ctx = blend.prefill_pair(ids[:2]).with_suffix(ids[2:4])
        for out, first in zip(full, ctx.binding_attention(pairs, 1, head)):
            self.assertLess(math.dist(out[:len(first)], first), 1e-5)
        self.assertEqual(pin, blend.checkpoint_with_id())
        for bad, labels in [(ids[:4]*2, [0, 2]), (ids[:-1]+[4], [0, 2]),
                            (ids, [0, 1]), (ids, [2, 9]), (ids, [0, True])]:
            with self.assertRaises((ValueError, TypeError)):
                fit(bad, [2, 4], labels, pairs, 1)

    def test_attention_binding_reads_the_whole_prefix_without_slot_labels(self):
        blend, pairs, *_ = self.binding_curve_fixture()
        ids = [2, 1, 0, 3, 5, 6, 1, 0]
        pin = blend.checkpoint_with_id()
        params = blend.fit_binding_attention(ids, [2, 4], [0, 2], pairs, 1)
        self.assertEqual(len(params), blend.binding_attention_parameter_count())
        z, weights = blend.forward_binding_attention(ids, [2, 4], pairs, 1, params)
        ctx = blend.prefill_pair(ids[:2]).with_suffix(ids[2:4])
        a, b = ctx.binding_attention(pairs, 1, params)
        self.assertLess(math.dist(a, z[:11]), 1e-5)
        self.assertLess(math.dist(b, weights[:4]), 1e-5)
        self.assertEqual(b[1], 0.)
        self.assertAlmostEqual(sum(b), 1., places=6)
        self.assertEqual(pin, blend.checkpoint_with_id())
        for bad in ([0], [1, 10], [True, 1]):
            with self.assertRaises((ValueError, TypeError)):
                blend.fit_binding_attention(ids, [2, 4], bad, pairs, 1)
        for bad in (params[:-1], params[:-1]+[9.], [math.nan]+params[1:]):
            with self.assertRaises(ValueError):
                ctx.binding_attention(pairs, 1, bad)

    def test_transport_completes_an_unseen_edge_not_unseen_directions(self):
        # Four equally separated item centroids in the tied input/output table.
        path = FIXTURE.parents[1] / "st-wasm/tests/native_causal_lm_cache_fixture.json"
        fixture = json.loads(path.read_text())
        data = bytearray(base64.b64decode(fixture["weights"]))
        start = 8 + struct.unpack_from("<Q", data)[0]
        offset = json.loads(data[8:start])["wte.weight"]["data_offsets"][0]
        corners = [1, 1, 1, 1, -1, -1, -1, 1, -1, -1, -1, 1]
        struct.pack_into("<24f", data, start + offset, *(corners * 2))
        model = st.NativeCausalLm.from_gpt2(
            fixture["cases"][0]["config"], st.SafeTensorArchive.from_bytes(bytes(data))
        )
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = model.query_geometry(c["layer"], c["parameters"], **controls)
        p = gate.blend(gate, gate, [0.] * 18)
        pairs = [0, 4, 1, 5, 2, 6, 3, 7]
        q = [1., 0., 0.] * 2
        # Witness token i+1 stands for item i. Only three of four edges are anchors.
        anchors = []
        for i in range(3):
            anchors.extend(q + [float((t == i) - (t == i+1)) for t in range(4)])
        ids = [1, 2, 2, 3, 3, 0]
        full = p.fit_binding_input_transport(3, pairs, ids, anchors)
        part = p.fit_binding_input_transport(2, pairs, ids[:4], anchors[:20])
        self.assertEqual((full.rank, part.rank), (3, 2))
        # Edge 3 -> 0, with 25% of its cyclic neighbor mixed in and polarity reversed.
        f = q + [.5, .25, 0., -.75]
        oriented = full.orient_features(1, [0, 1], f, .75)
        self.assertEqual(oriented, q + [-.5, -.25, 0., .75])
        self.assertAlmostEqual(full.alignments(1, [0, 1], f)[0], -2.5 / math.sqrt(7))
        self.assertEqual(part.orient_features(1, [0, 1], f, .75), f)
        self.assertEqual(full.orient_features(1, [1, 0], f, .75), f)
        # A wrong second ID can also clear the threshold: not a slot validator.
        self.assertAlmostEqual(full.alignments(1, [0, 2], f)[0], -2 / math.sqrt(7))
        z = [0.] * 11
        z[3], z[0] = 1., 1.
        for features, winner in [(f, 0), (oriented, 3)]:
            out = p.binding_pair_logits(1, z, pairs, features, [2., 0., 0.])
            self.assertEqual(out.index(max(out)), winner)

    def test_learned_item_transport_orients_support_before_readout(self):
        blend, pairs, z, features, weights, *_ = self.binding_curve_fixture()
        f = features[:8]
        inv = f[:6] + [-1., 1.]
        original = inv.copy()
        frame = blend.fit_binding_input_transport(1, pairs, [0, 2], f)
        self.assertIsInstance(frame, st.nn.QueryBindingTransport)
        self.assertEqual(frame.pairs, pairs)
        self.assertEqual(frame.rank, 1)
        self.assertAlmostEqual(frame.alignments(1, [0, 2], inv)[0], -1.)
        corrected = frame.orient_features(1, [0, 2], inv, .75)
        self.assertEqual(inv, original)
        self.assertEqual(corrected, f)
        self.assertEqual(frame.orient_features(1, [0, 2], inv, 1.), inv)
        self.assertEqual(frame.orient_features(1, [2, 2], inv, 0.), inv)
        def read(x):
            return blend.binding_pair_logits(1, z[:11], pairs, x, weights)

        self.assertEqual(read(corrected), read(f))
        self.assertNotEqual(read(corrected), read(inv))
        for bad in (True, math.nan, -.1, 1.01):
            with self.assertRaises((ValueError, TypeError)):
                frame.orient_features(1, [0, 2], inv, bad)
        with self.assertRaises(ValueError):
            blend.fit_binding_input_transport(2, pairs, [0, 2]*2, f + inv)
        with self.assertRaises(ValueError):
            frame.alignments(1, [0], f)

    def test_input_alignment_uses_two_ordered_token_ids_per_row(self):
        p, pairs, _, f, *_ = self.binding_curve_fixture()
        read = p.binding_input_alignments
        scores = read(3, pairs, [0, 2, 2, 0, 2, 2], f[:24])
        self.assertAlmostEqual(abs(scores[0]), 1.)
        self.assertEqual(scores[1:], [-scores[0], 0.])
        self.assertEqual(read(1, pairs, [0, 2], f[:6] + [.5, .5]), [0.])
        for bad in ([1], [1, 2, 3], [1, 11], [True, 1], [1, -1]):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                read(1, pairs, bad, f[:8])
        with self.assertRaises(ValueError):
            read(1, pairs, [0, 2], f[:7] + [math.nan])

    def test_item_spread_routes_on_features_alone(self):
        p, pairs, z, f, w, g, axes = self.binding_curve_fixture()
        strengths = [.5] * 3 + [1.] * 3
        f[6::8] = strengths
        f[7::8] = [-s for s in strengths]
        spread = p.binding_item_spreads(6, pairs, f)
        self.assertEqual(spread, strengths)
        self.assertEqual(p.binding_item_spreads(1, pairs, f[:6] + [.5, .5]), [0.])
        self.assertEqual(p.binding_item_spreads(1, pairs, f[:6] + [.25, 1.]), [.375])
        for bad in (f[:-1], [1., 1.] + f[2:], f[:-1] + [math.nan], f[:-1] + [1.01]):
            with self.assertRaises(ValueError):
                p.binding_item_spreads(6, pairs, bad)
        with self.assertRaises(ValueError):
            p.binding_item_spreads(6, [0, 1, 2, 0], f)
        prob = [1/(1 + 3**(s*(1-s+2*s*u)-1))
                for s, u in equal_columns(strengths, [.8]*3 + [.2]*3)]
        start, end, bounds = [0.]*6, [1.]*6, [.5, 1.]
        low, high, gain = p.fit_soft_pair_binding_signed_path(
            6, z, [0]*6, [3]*6, prob, pairs, f, w, g, g, start, end, spread, bounds, **axes,
        )
        self.assertLess(math.dist([low, high], [.8, .2]), 1e-6)
        self.assertGreater(gain, 0.)
        fresh = p.binding_item_spreads(1, pairs, f[:6] + [.75, -.75])
        u, = p.signed_binding_path_mix_weights(1, [0.], [1.], fresh, bounds, [low, high])
        with self.assertRaises(TypeError):
            p.signed_binding_path_mix_weights(1, [0.], [1.], fresh, bounds, Counter({"low":1, "high":1}))
        self.assertAlmostEqual(u, .5, places=6)

    def test_switch_gate_accepts_only_the_calibrated_changed_winner(self):
        blend, *_ = self.binding_curve_fixture()
        def row(a, b):
            return [a, b] + [-2.]*9
        base = row(1., 0.) + row(3., 0.) + row(1., 0.)
        candidate = row(0., 3.) + row(0., 1.) + row(0., 3.)
        candidate[-1] = 3.  # second maximum tied outside the first two tokens
        fit = blend.fit_soft_switch_gate
        threshold, gain = fit(3, base, candidate, [1]*3, [0]*3, [.125, 1., 0.])
        self.assertEqual(threshold, .5)
        self.assertGreater(gain, 0.)
        read = blend.switch_gate_logits
        self.assertEqual(read(3, base, candidate, threshold), candidate[:11] + base[11:])
        self.assertEqual(read(3, base, candidate, .75), base)
        self.assertEqual(read(3, base, candidate, 0.), candidate[:22] + base[22:])
        self.assertEqual(fit(3, base, candidate, [0]*3, [1]*3, [0.]*3), (1., 0.))
        for bad in (True, math.nan, -.1, 1.01):
            with self.assertRaises((ValueError, TypeError)):
                read(3, base, candidate, bad)
            with self.assertRaises((ValueError, TypeError)):
                fit(3, base, candidate, [0]*3, [1]*3, [0., 0., bad])
        with self.assertRaises(ValueError):
            fit(3, base, candidate, [0]*3, [1, 1, 11], [0.]*3)

    def test_binding_lift_can_fix_a_miss_outside_the_expert_interval(self):
        p, pairs, z, f, w, g, axes = self.binding_curve_fixture()
        f[6::8], f[7::8] = [.5]*6, [-.5]*6
        route, exposure = [.5]*6, [1., .5, 0.]*2
        prob = [1/(1 + math.exp(2*(g[0]+.4*e*(1-g[0])) - math.log(3))) for e in exposure]
        args = pairs, f, w, g, g, route
        u, gain = p.fit_soft_pair_binding_lift(
            6, z, [0]*6, [3]*6, prob, *args, exposure, **axes,
        )
        self.assertAlmostEqual(u, .4, places=6)
        self.assertGreater(gain, 0.)
        before = p.routed_binding_mix_logits(6, z, *args, [0., 1.], **axes)
        def read(e, fraction):
            return p.lifted_binding_mix_logits(6, z, *args, e, fraction, **axes)
        self.assertEqual(read(exposure, 0.), before)
        after = read(exposure, u)
        self.assertLess(before[0], before[2])
        self.assertGreater(after[0], after[2])
        self.assertEqual(after[22:33], before[22:33])
        for bad in (True, math.nan, -.1, 1.1):
            with self.assertRaises((ValueError, TypeError)):
                read(exposure, bad)
            with self.assertRaises((ValueError, TypeError)):
                read([bad]*6, 0.)

    def test_refitting_focused_coordinates_separates_a_flat_signed_profile(self):
        p, pairs, z, f, w, g, axes = self.binding_curve_fixture()
        start, end = [0.]*6, [1.]*6
        t = [.25, .4375, .4375, .5625, .5625, .75]
        # The four inner rows exactly cancel the outer two in the linear
        # first moment. Focusing increases only the inner lever arms.
        prob = [.375, .75, .75, .25, .25, .625]
        def calibrate(pos, bounds):
            return p.fit_soft_pair_binding_signed_path(
                6, z, [0]*6, [3]*6, prob, pairs, f, w, g, g, start, end, pos, bounds, **axes,
            )
        span = [.25, .75]
        q = p.binding_focus_coordinates(6, t, span, 5.)
        low, high, gain = calibrate(t, span)
        self.assertEqual(low, high)
        self.assertAlmostEqual(low, .5, places=6)
        unit = [0., 1.]
        old = p.signed_binding_path_mix_weights(6, start, end, q, unit, [low, high])
        self.assertEqual(old, [low]*6)
        left, right, saved = calibrate(q, unit)
        self.assertLess(left, low)
        self.assertGreater(right, high)
        self.assertGreater(saved, gain)
        mixed = p.signed_binding_path_mix_weights(6, start, end, q, unit, [left, right])
        self.assertLess(mixed[1], mixed[3])

    def test_mixture_of_calibrated_binding_curves(self):
        p, pairs, z, f, w, g, axes = self.binding_curve_fixture()
        r = g[0]
        train = (6, z, [0, 1, 0, 1, 2, 3], pairs, f, w)
        args = (6, z, pairs, f, w)
        u = p.fit_pair_binding_mix(*train, g, g, **axes)
        self.assertAlmostEqual(u, (1+math.log(2)/math.log(3))/2, places=6)
        out = p.mixed_binding_logits(*args, g, g, u, **axes)
        self.assertAlmostEqual(out[0]-out[2], math.log(2), places=6)
        self.assertEqual(p.fit_pair_binding_mix(*train, g, g), 0.)
        route = [0.]*3 + [1.]*3
        labels = [0, 2, 3, 0, 1, 2]
        ends = p.fit_pair_binding_router(6, z, labels, pairs, f, w, g, g, route, **axes)
        self.assertIsInstance(ends, tuple)
        self.assertAlmostEqual(ends[0], 1-u, places=6)
        self.assertAlmostEqual(ends[1], u, places=6)
        def soft(alt, prob):
            return p.fit_soft_pair_binding_router(
                6, z, [0]*6, alt, prob, pairs, f, w, g, g, route, **axes,
            )
        expected = soft([3]*6, [2/3]*3 + [1/3]*3)
        self.assertIsInstance(expected, tuple)
        self.assertLess(math.dist(expected, ends), 1e-8)
        def retain(levels, pooled, conditional):
            return p.fit_soft_pair_binding_retention(
                6, z, [0]*6, [3]*6, [2/3]*3 + [1/3]*3, pairs, f, w,
                g, g, [0.]*6, pooled, conditional, levels, **axes,
            )
        frac = retain(route, [.1]*2, [.9]*2)
        self.assertIsInstance(frac, tuple)
        self.assertLess(math.dist(frac, [(v-.1)/.8 for v in expected]), 1e-8)
        values = p.retained_binding_mix_weights(6, [0.]*6, [.1]*2, [.9]*2, route, frac)
        self.assertLess(math.dist(values, [expected[int(i)] for i in route]), 1e-8)
        knots = [.25, .375, .625, .75]
        def calibrate(t, keep, probs, bounds=knots):
            return p.fit_soft_pair_binding_width(
                6, z, [0]*6, [3]*6, probs, pairs, f, w, g, g, route, [.1]*2, [.9]*2,
                t, bounds, keep, **axes,
            )
        labels = [1/(1 + 3**(2*v - 1)) for v in [.3]*3 + [.7]*3]
        def fit_path(start, end):
            return p.fit_soft_pair_binding_path(
                6, z, [0]*6, [3]*6, labels, pairs, f, w, g, g, start, end, **axes,
            )
        middle = [.5]*6
        path = fit_path(middle, route)
        self.assertIsInstance(path, tuple)
        self.assertAlmostEqual(path[0], .4, places=6)
        self.assertGreater(path[1], 0.)
        self.assertEqual(fit_path(route, route), (0., 0.))
        mixed = p.binding_path_mix_weights(6, middle, route, path[0])
        self.assertLess(math.dist(mixed, [.3]*3 + [.7]*3), 1e-7)
        for bad in ([.1], [True]*6, [float("nan")]*6, [2.]*6):
            with self.assertRaises((ValueError, TypeError)):
                fit_path(middle, bad)
            with self.assertRaises((ValueError, TypeError)):
                p.binding_path_mix_weights(6, bad, route, 1.)
        for bad in (True, float("nan"), -.1):
            with self.assertRaises((ValueError, TypeError)):
                p.binding_path_mix_weights(6, middle, route, bad)
        positions = [.5, .375, .25, .75, .625, .5]
        span = [.25, .75]
        desired = [.1, .25, .4, .6, .75, .9]
        prob = [1/(1 + 3**(2*v - 1)) for v in desired]
        def radial(x, bounds):
            return p.fit_soft_pair_binding_radial_path(
                6, z, [0]*6, [3]*6, prob, pairs, f, w, g, g, middle, route, x, bounds, **axes,
            )
        profile = radial(positions, span)
        self.assertIsInstance(profile, tuple)
        self.assertLess(math.dist(profile[:2], [.8, .2]), 1e-7)
        self.assertGreater(profile[2], 0.)
        weights = p.radial_binding_path_mix_weights(6, middle, route, positions, span, profile[:2])
        self.assertLess(math.dist(weights, desired), 1e-7)
        for bad in ([.1], [True, .2], [0., float("nan")], [.5, .5]):
            with self.assertRaises((ValueError, TypeError)):
                radial(positions, bad)
        with self.assertRaises(ValueError):
            radial(positions[:-1], span)
        with self.assertRaises(ValueError):
            p.radial_binding_path_mix_weights(6, middle, route, positions, span, profile)
        # The two positions have identical radii, but opposite target preferences.
        sides = [.375]*3 + [.625]*3
        low, high, saved = p.fit_soft_pair_binding_signed_path(
            6, z, [0]*6, [3]*6, labels, pairs, f, w, g, g, [0.]*6, [1.]*6, sides, span, **axes,
        )
        self.assertLess(math.dist([low, high], [.1, .9]), 1e-7)
        self.assertGreater(saved, 0.)
        def signed(x, bounds, profile):
            return p.signed_binding_path_mix_weights(6, [0.]*6, [1.]*6, x, bounds, profile)
        self.assertLess(math.dist(signed(sides, span, [low, high]), [.3]*3 + [.7]*3), 1e-7)
        self.assertEqual(signed(sides, span, [.25, .75]), signed(sides[::-1], span, [.75, .25]))
        for bad in ([True, .75], [.5], [0., float("inf")], [0., 2.]):
            with self.assertRaises((ValueError, TypeError)):
                signed(sides, span, bad)
        with self.assertRaises(ValueError):
            signed(sides, [.5, .5], [0., 1.])
        def focus(x, slope):
            return p.binding_focus_coordinates(6, x, span, slope)
        near = [.4375]*3 + [.5625]*3
        plain, sharp = focus(near, 1.), focus(near, 5.)
        self.assertEqual(plain, sides)
        self.assertEqual(sharp, [.1875]*3 + [.8125]*3)
        amount, gain = fit_path(plain, sharp)
        self.assertAlmostEqual(amount, .4, places=6)
        self.assertGreater(gain, 0.)
        learned = p.binding_path_mix_weights(6, plain, sharp, amount)
        self.assertLess(math.dist(learned, [.3]*3 + [.7]*3), 1e-7)
        for bad in (True, .999, float("nan"), float("inf")):
            with self.assertRaises((ValueError, TypeError)):
                focus(near, bad)
        for bad in (near[1:], [True]*6, [1.01]*6):
            with self.assertRaises((ValueError, TypeError)):
                focus(bad, 2.)
        source = [.46875025]*3 + [.53124975]*3
        fitted = calibrate(source, [0., 1.], labels)
        self.assertIsInstance(fitted, tuple)
        self.assertEqual(fitted[0], .5)
        self.assertGreater(fitted[1], 0.)
        self.assertEqual(calibrate(route, [0., 1.], labels), (1., 0.))
        for bad in ([0.], [False, 1.], [0., 1.1]):
            with self.assertRaises((ValueError, TypeError)):
                calibrate(source, bad, labels)
        with self.assertRaises(ValueError):
            calibrate(source, [0., 1.], labels, [.2, .5, .5, .8])
        with self.assertRaises(ValueError):
            calibrate(source[1:], [0., 1.], labels)
        def anchored(t, points=knots, keep=frac):
            return p.anchored_binding_mix_weights(
                6, route, [.1]*2, [.9]*2, t, points, keep,
            )
        positions = [.2500001, .375, .5, .625, .75, .9]
        actual = anchored(positions)
        self.assertEqual([actual[i] for i in (0, 4, 5)], [.9]*3)
        self.assertEqual([actual[1], actual[3]], [values[0], values[-1]])
        self.assertAlmostEqual(actual[2], (values[0]+values[-1])/2, places=12)
        def transition(t, width):
            return p.anchored_binding_mix_weights(
                6, route, [.1]*2, [.9]*2, t, knots, frac, center_width=width,
            )
        self.assertEqual(transition(positions, 1.), actual)
        self.assertEqual(transition(positions, None), actual)
        inner = [.425, .46875, .499999, .5, .53125, .575]
        self.assertEqual(transition(inner, 0.), values)
        half = transition(inner, .5)
        self.assertEqual([half[0], half[-1]], [values[0], values[-1]])
        self.assertAlmostEqual(half[3], actual[2], places=12)
        self.assertNotEqual(half[1], values[0])
        for width in (True, -1., 1.1, float("nan"), 1e-300):
            with self.assertRaises((ValueError, TypeError)):
                transition(inner, width)
        for bad in (knots[1:], [0., .5, .5, 1.], [False, .25, .5, 1.]):
            with self.assertRaises((ValueError, TypeError)):
                anchored(positions, bad)
        with self.assertRaises(ValueError):
            anchored(positions[1:])
        with self.assertRaises(ValueError):
            anchored(positions, keep=[0., 1.1])
        self.assertEqual(retain(route, ends, ends), (0., 0.))
        for bad in ([1.], [1., True], [0., float("nan")]):
            with self.assertRaises((ValueError, TypeError)):
                retain(route, bad, ends)
            with self.assertRaises((ValueError, TypeError)):
                p.retained_binding_mix_weights(6, [0.]*6, ends, ends, route, bad)
        with self.assertRaises(ValueError):
            retain(route[1:], ends, ends)
        self.assertEqual(soft([1]*6, [.5]*6), (1., 1.))
        for bad in ([2]*5, [True]*6, [8]*6, [-1]*6):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                soft(bad, [0.]*6)
        for bad in ([.5]*5, [True]*6, [1.01]*6, [float("nan")]*6):
            with self.assertRaises((ValueError, TypeError)):
                soft([2]*6, bad)
        pred = p.routed_binding_mix_logits(*args, g, g, route, ends, **axes)
        support = p.supported_binding_mix_weights
        bounds = [.25, .75]
        self.assertEqual(support(3, [.25]*3, [0., .5], [1., 0.], [.25, .375, .5], bounds),
                         [.75, .4375, .125])
        for t, expected in ((.25, pred), (.5, out), (.75, pred)):
            adjusted = support(6, route, [u, u], ends, [t]*6, bounds)
            self.assertEqual(p.routed_binding_mix_logits(*args, g, g, adjusted, [0., 1.], **axes),
                             expected)
        for bad in ([1., 0.], [.5]*2, [0., True], [0., float("nan")], [.5]):
            with self.assertRaises((ValueError, TypeError)):
                support(6, route, ends, ends, route, bad)
        with self.assertRaises(ValueError):
            support(6, route, ends, ends, route[1:], bounds)
        self.assertAlmostEqual(pred[0]-pred[2], -math.log(2), places=6)
        self.assertAlmostEqual(pred[33]-pred[35], math.log(2), places=6)
        self.assertEqual(p.fit_pair_binding_router(*train, g, g, [.2]*6, **axes), (u, u))
        self.assertEqual(p.routed_binding_mix_logits(*args, g, g, route, [u, u], **axes), out)
        for bad in (route[1:], [True]*6, [1.01]*6, [float("nan")]*6):
            with self.assertRaises((ValueError, TypeError)):
                p.fit_pair_binding_router(*train, g, g, bad, **axes)
            with self.assertRaises((ValueError, TypeError)):
                p.routed_binding_mix_logits(*args, g, g, bad, ends, **axes)
        for bad in ([.2], [0., True], [0., -1.], [0., float("inf")]):
            with self.assertRaises((ValueError, TypeError)):
                p.routed_binding_mix_logits(*args, g, g, [0.]*6, bad, **axes)
        for val in (0., 1.):
            self.assertEqual(p.mixed_binding_logits(*args, g, g, val, **axes),
                             p.curved_binding_logits(*args, g, coordinates=[val]*6))
        for bad in ([r, 0.], [r, True, 0.], [0., 1., 1.], [r, float("inf"), 0.]):
            with self.assertRaises((ValueError, TypeError)):
                p.fit_pair_binding_mix(*train, bad, g)
        for bad in (True, 1.5, float("nan")):
            with self.assertRaises((ValueError, TypeError)):
                p.mixed_binding_logits(*args, g, g, bad)
        with self.assertRaises(ValueError):
            p.mixed_binding_logits(*args, g, g, 0., second_coordinates=[1.])

    def test_source_affinity_intervention_preserves_pair_masses(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.blend(gate, gate, [0.] * 18)
        z = [0., 1., 3., -2.] + [7.] * 7
        pairs = [0, 1, 2, 3]
        t = [0.6, 1.]
        scores = blend.binding_source_affinity_logits(2, z*2, pairs, t)
        self.assertLess(math.dist(blend.binding_source_affinities(2, scores, pairs), t), 1e-6)
        self.assertAlmostEqual(scores[1]-scores[0], math.log(9), places=6)
        self.assertAlmostEqual(scores[2]-scores[3], math.log(9), places=6)
        self.assertEqual(scores[11], scores[12])
        self.assertEqual(scores[4:11], z[4:])
        for i in [0, 2, 11, 13]:
            self.assertAlmostEqual(
                math.log(sum(map(math.exp, scores[i:i+2]))),
                math.log(sum(map(math.exp, (z*2)[i:i+2]))), places=6,
            )
        for bad in ([True], [], [0.], [float("nan")], [1.01]):
            with self.assertRaises((ValueError, TypeError)):
                blend.binding_source_affinity_logits(1, z, pairs, bad)
        with self.assertRaises(ValueError):
            blend.binding_source_affinity_logits(1, [0.]*11, pairs, [.5])

    def test_curve_routes_by_source_affinity_at_constant_item_odds(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.blend(gate, gate, [0.] * 18)
        pairs = [0, 1, 2, 3]
        z, _, _, f = blend.forward_pair_binding(c["windows"][:4], [1, 4], pairs, [0, 1, 2])
        x = [1.] + [0.] * ((len(f) - 2) // 2 - 1)
        features = x + x + [1., -1.]
        size = len(blend.fit_pair_binding(1, z, [0], pairs, features))
        weights = [2.] + [0.] * (size - 1)
        r = math.log(3)/4

        def row(gap):
            u, v = min(gap, 0.), min(-gap, 0.)
            return [u, v, u+math.log(3), v+math.log(3)] + [-20.] * (len(z)-4)

        train = row(100.) * 4 + row(0.) * 4
        t = blend.binding_source_affinities(8, train, pairs)
        self.assertLess(math.dist(t, [0.]*4 + [1.]*4), 1e-10)
        info = blend.binding_curve_factors(8, train, pairs, features*8, weights, r, coordinates=t)
        self.assertLess(math.dist(info, [1., 0.]*4 + [0., 1.]*4), 1e-6)
        self.assertEqual(blend.select_binding_curve_groups(info, 1, 1, 1), [3])
        # New source odds, with different winners. Item odds are still 1:3.
        test = row(-2*math.acosh(5.)) + row(2*math.acosh(1.25))
        v = blend.binding_source_affinities(2, test, pairs)
        self.assertLess(math.dist(v, [.2, .8]), 1e-6)

        def risk(g, coordinates, target):
            out = blend.curved_binding_logits(2, test, pairs, features*2, weights, g,
                                              coordinates=coordinates)
            loss = 0.
            for i, p in enumerate(target):
                j = i*len(z)
                a, b, d, e = (math.exp(k) for k in out[j:j+4])
                q = (a+b)/(a+b+d+e)
                loss -= (p*math.log(q) + (1.-p)*math.log1p(-q))/2
            return loss

        for linked in (True, False):
            y = [0, 2, 2, 2, 0, 0, 0, 2] if linked else [0, 2]*4
            args = (8, train, y, pairs, features*8, weights)
            g = blend.fit_pair_binding_curve(*args, reference_gain=r, coordinates=t)
            baseline = blend.fit_pair_binding_curve(*args, reference_gain=r)
            self.assertLess(math.dist(baseline, (r, r, r)), 1e-6)
            self.assertLess(math.dist(g, (r, -r, 3*r) if linked else (r, r, r)), 1e-6)
            target = [1/(1+3**(1-2*u)) for u in (.2, .8)] if linked else [.5, .5]
            correct = risk(g, v, target)
            default = risk(baseline, None, target)
            reversed_axis = risk(g, v[::-1], target)
            if linked:
                self.assertLess(correct, default)
                self.assertLess(default, reversed_axis)
            else:
                self.assertLess(math.dist([correct, default, reversed_axis], [math.log(2)]*3), 1e-6)
        for bad in ([True]*8, [-1.]*8, [float("nan")]*8, [0.]*7):
            with self.assertRaises((ValueError, TypeError)):
                blend.fit_pair_binding_curve(*args, coordinates=bad)
        with self.assertRaises(ValueError):
            blend.binding_source_affinities(8, train, [0, 1, 2, 0])

    def test_binding_changes_pair_mass_not_source_odds(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.blend(gate, gate, [0.] * 18)
        ids, pairs, pos = c["windows"][:4], [0, 1, 2, 3], [0, 1, 2]
        z, s, v, f = blend.forward_pair_binding(ids, [1, 4], pairs, pos)
        self.assertEqual((z, s, v), blend.forward_pair_evidence(ids, [1, 4], pairs))
        ctx = blend.prefill_pair(ids[:1]).with_suffix(ids[1:])
        self.assertLess(math.dist(f, ctx.pair_binding_features(pairs, pos)), 1e-6)
        x = [0.] * ((len(f) - 2) // 2)
        x[0] = 1.
        toy = (x + x + [1., -1.]) * 4
        raw = [0.] * (4 * len(z))
        w = blend.fit_pair_binding(4, raw, [0, 1, 1, 2], pairs, toy)
        self.assertAlmostEqual(w[0], math.log(3)/2, places=6)
        prior = [-2.] + [0.] * (len(w) - 1)
        def calibrate(labels, weights):
            return blend.calibrate_pair_binding(4, raw, labels, pairs, toy, weights)
        adjusted = calibrate([0, 1, 1, 2], prior)
        self.assertIsInstance(adjusted, st.nn.QueryBindingCalibration)
        self.assertAlmostEqual(adjusted.gain, -math.log(3)/4, places=10)
        self.assertEqual(adjusted.informative_rows, 4)
        self.assertEqual(adjusted.weights, w)
        skew = [0.] * len(z)
        skew[:2] = [math.log(3)] * 2
        scores = raw + skew * 4
        labels = [0, 0, 1, 2, 0, 1, 2, 3]
        weights = [2.] + [0.] * (len(w) - 1)
        levels = blend.binding_pair_commitments(8, scores, pairs, toy * 2)
        self.assertLess(math.dist(levels, [0.] * 4 + [0.5] * 4), 1e-6)
        gains = blend.fit_pair_binding_profile(8, scores, labels, pairs, toy * 2, weights)
        self.assertLess(math.dist(gains, (math.log(3)/4, -3*math.log(3)/4)), 1e-6)
        def apply_profile(values):
            return blend.profiled_binding_logits(8, scores, pairs, toy * 2, weights, values)
        out = apply_profile(gains)
        self.assertAlmostEqual(out[0] - out[2], math.log(3), places=6)
        self.assertAlmostEqual(out[-len(z)], out[-len(z)+2], places=6)
        self.assertEqual(apply_profile((1., 1.)), blend.binding_pair_logits(8, scores, pairs, toy * 2, weights))
        guarded = blend.guarded_binding_logits(8, scores, pairs, toy * 2, weights, [1., 1.], 0.)
        self.assertEqual(guarded, raw + apply_profile((1., 1.))[len(raw):])
        opposite = [0., 0.] + skew[:2] + skew[4:]
        both = 2 * skew + 2 * opposite
        axis = blend.binding_pair_concordances(4, both, pairs, toy, weights)
        self.assertLess(math.dist(axis, [.5, .5, -.5, -.5]), 1e-6)
        directional = blend.fit_pair_binding_concordance(4, both, [0, 2, 0, 2], pairs, toy, weights)
        self.assertLess(math.dist(directional, [math.log(3)/2, -math.log(3)/2]), 1e-6)
        def direct(g, ref=None):
            return blend.concordant_binding_logits(4, both, pairs, toy, weights, g, reference_gain=ref)
        balanced = direct(directional)
        opposed_rows = 4 * skew + 4 * opposite
        opposed_labels = [0, 1, 2, 3, 0, 1, 0, 2]
        def oppose(w):
            g = blend.fit_pair_binding_opposition(8, opposed_rows, opposed_labels, pairs, toy * 2, w)
            return g, blend.opposition_binding_logits(8, opposed_rows, pairs, toy * 2, w, g)
        endpoint, changed = oppose(weights)
        ref = blend.calibrate_pair_binding(8, opposed_rows, opposed_labels, pairs, toy * 2, weights)
        self.assertEqual(endpoint[0], ref.gain)
        self.assertAlmostEqual(sum(endpoint), math.log(3), places=6)
        original_rows = blend.profiled_binding_logits(8, opposed_rows, pairs, toy * 2, weights, [ref.gain]*2)
        self.assertEqual(changed[:len(raw)], original_rows[:len(raw)])
        self.assertAlmostEqual(changed[-len(z)] - changed[2-len(z)], math.log(3), places=6)
        self.assertEqual(oppose(prior), (tuple(-v for v in endpoint), changed))
        with self.assertRaises(TypeError):
            blend.opposition_binding_logits(8, opposed_rows, pairs, toy * 2, weights, [1., False])
        tied = blend.fit_pair_binding_curve(8, opposed_rows, opposed_labels, pairs, toy * 2, weights)
        self.assertEqual(tied, (*endpoint, endpoint[1]))
        self.assertEqual(blend.curved_binding_logits(8, opposed_rows, pairs, toy * 2, weights, tied), changed)
        levels = opposite * 4 + ([0., 0., math.log(7), math.log(7)] + opposite[4:]) * 4
        curve = blend.fit_pair_binding_curve(8, levels, [0, 1, 2, 3] * 2, pairs, toy * 2, weights)
        self.assertAlmostEqual(curve[0], math.log(21)/8, places=6)
        info = blend.binding_curve_factors(8, levels, pairs, toy * 2, weights, math.log(3)/4)
        self.assertEqual(len(info), 16)
        self.assertLess(math.dist(info[:8], [.5]*8), 1e-6)
        select = type(blend).select_binding_curve_groups
        self.assertEqual(select(info, 4, 2, 2), [0, 1])
        self.assertEqual(select([3., 0., 3., 0., 0., 2.], 0, 1, 2), [0, 2])
        self.assertEqual(select([0., 0.], 0, 1, 1), [])
        with self.assertRaises(TypeError):
            select([True, 1.], 0, 1, 1)
        with self.assertRaises(ValueError):
            select(info, 1, 2, 1)
        with self.assertRaises(TypeError):
            blend.binding_curve_factors(8, levels, pairs, toy * 2, weights, False)
        args = (8, levels, [0, 1, 2, 3] * 2, pairs, toy * 2, weights)
        self.assertEqual(blend.fit_pair_binding_curve(*args, reference_gain=curve[0]), curve)
        for fit, size in ((blend.fit_pair_binding_opposition, 2), (blend.fit_pair_binding_curve, 3)):
            self.assertEqual(fit(*args, reference_gain=-0.4), (-0.4,) * size)
            self.assertEqual(fit(*args, reference_gain=0.), (0.,) * size)
            self.assertEqual(fit(*args, reference_gain=0.4)[0], 0.4)
            with self.assertRaises(TypeError):
                fit(*args, reference_gain=True)
            with self.assertRaises(ValueError):
                fit(*args, reference_gain=1.1)
        def curved(g):
            return blend.curved_binding_logits(8, levels, pairs, toy * 2, weights, g)
        adjusted = curved(curve)
        adapted = curved(blend.fit_pair_binding_curve(*args, reference_gain=0.4))
        for i in range(0, len(levels), len(z)):
            self.assertAlmostEqual(adjusted[i], adjusted[i+2], places=6)
            self.assertAlmostEqual(adapted[i], adapted[i+2], places=6)
        with self.assertRaises(ValueError):
            curved(endpoint)
        with self.assertRaises(TypeError):
            curved([1., 0., False])
        for i in range(0, len(both), len(z)):
            self.assertAlmostEqual(balanced[i], balanced[i+2], places=6)
        n = len(z) * 2
        # A fallback must equal the f32 row seen by Rust, not the f64 Python input.
        original = list(struct.unpack(f"<{n}f", struct.pack(f"<{n}f", *both[n:])))
        self.assertEqual(direct([1., 1.], 0.), direct([1., 1.])[:n] + original)
        with self.assertRaises(TypeError):
            direct(directional, False)
        with self.assertRaises(ValueError):
            direct([0., math.nan])
        with self.assertRaises(TypeError):
            blend.guarded_binding_logits(8, scores, pairs, toy * 2, weights, gains, False)
        for bad in ([0.], [0., True], [0., math.nan], [1., -2.]):
            with self.assertRaises((ValueError, TypeError)):
                apply_profile(bad)
        cached = ctx.pair_binding_features(pairs, pos)
        self.assertEqual(blend.binding_input_alignments(1, pairs, ids[1:3], f),
                         blend.binding_input_alignments(1, pairs, ids[1:3], cached))
        self.assertLess(math.dist(blend.binding_item_spreads(1, pairs, f),
                                  blend.binding_item_spreads(1, pairs, cached)), 1e-6)
        a = blend.profiled_binding_logits(1, z, pairs, f, weights, gains)
        b = blend.profiled_binding_logits(1, ctx.next_logits(), pairs, cached, weights, gains)
        self.assertLess(math.dist(a, b), 1e-5)
        a = blend.concordant_binding_logits(1, z, pairs, f, weights, directional)
        b = blend.concordant_binding_logits(1, ctx.next_logits(), pairs, cached, weights, directional)
        self.assertLess(math.dist(a, b), 1e-5)
        a = blend.opposition_binding_logits(1, z, pairs, f, weights, endpoint)
        b = blend.opposition_binding_logits(1, ctx.next_logits(), pairs, cached, weights, endpoint)
        self.assertLess(math.dist(a, b), 1e-5)
        a = blend.curved_binding_logits(1, z, pairs, f, weights, curve)
        b = blend.curved_binding_logits(1, ctx.next_logits(), pairs, cached, weights, curve)
        self.assertLess(math.dist(a, b), 1e-5)
        t = blend.binding_source_affinities(1, z, pairs)
        u = blend.binding_source_affinities(1, ctx.next_logits(), pairs)
        self.assertLess(math.dist(t, u), 1e-6)
        a = blend.curved_binding_logits(1, z, pairs, f, weights, curve, coordinates=t)
        b = blend.curved_binding_logits(1, ctx.next_logits(), pairs, cached, weights, curve, coordinates=u)
        self.assertLess(math.dist(a, b), 1e-5)
        reference = [curve[0]]*3
        a = blend.mixed_binding_logits(1, z, pairs, f, weights, reference, curve, .7, second_coordinates=t)
        b = blend.mixed_binding_logits(1, ctx.next_logits(), pairs, cached, weights,
                                       reference, curve, .7, second_coordinates=u)
        self.assertLess(math.dist(a, b), 1e-5)
        routed = blend.routed_binding_mix_logits(1, ctx.next_logits(), pairs, cached, weights,
                                                reference, curve, [.75], [.1, .9], second_coordinates=u)
        self.assertLess(math.dist(a, routed), 1e-5)
        def guarded(logits, values, affinity):
            weight = blend.supported_binding_mix_weights(
                1, [.75], [.2, .4], [.1, .9], affinity, [.25, .75])
            return blend.routed_binding_mix_logits(1, logits, pairs, values, weights,
                                                   reference, curve, weight, [0., 1.],
                                                   second_coordinates=affinity)
        self.assertLess(math.dist(guarded(z, f, t), guarded(ctx.next_logits(), cached, u)), 1e-5)
        self.assertEqual(calibrate([0, 1, 2, 3], prior).gain, 0.)
        self.assertEqual(calibrate([0]*4, [0.]*len(w)).informative_rows, 0)
        with self.assertRaises(ValueError):
            calibrate([0]*3, prior)
        with self.assertRaises(TypeError):
            calibrate([0]*4, [True]*len(w))
        out = blend.binding_pair_logits(4, raw, pairs, toy, w)
        self.assertAlmostEqual(out[0] - out[2], math.log(3), places=6)
        self.assertEqual(out[0], out[1])
        self.assertEqual(out[4:len(z)], raw[4:len(z)])
        for bad in ([1, 1, 2], [0, 1, 4], [0, 1], [True, 1, 2]):
            with self.assertRaises((ValueError, TypeError)):
                ctx.pair_binding_features(pairs, bad)
        with self.assertRaises(ValueError):
            blend.binding_pair_logits(4, raw, pairs, toy, w[:-1])

    def test_frame_transports_binding_and_round_trips_through_cache(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}

        def bind(model):
            gate = model.query_geometry(0, [0.25, 1.5, -0.5, 0.75], **controls)
            return gate.blend(gate.with_score_basis("signed_cosine"),
                              gate.with_score_basis("odd_past"), [0.25, -0.5] * 3)

        frame = [0., -1., 0., 1., 0., 0., 0., 0., 1.]
        with self.assertRaises(ValueError):
            bind(self.model(one_head=True)).with_query_frame(frame)

        # Only the test copy's first Q and K biases are zeroed, never V.
        path = FIXTURE.parents[1] / "st-wasm/tests/native_causal_lm_cache_fixture.json"
        fixture = json.loads(path.read_text())
        data = bytearray(base64.b64decode(fixture["weights"]))
        start = 8 + struct.unpack_from("<Q", data)[0]
        bias = json.loads(data[8:start])["h.0.attn.c_attn.bias"]["data_offsets"][0]
        struct.pack_into("<6f", data, start + bias, *([0.] * 6))
        config = {**json.loads(fixture["cases"][0]["config"]), "n_head": 1}
        model = st.NativeCausalLm.from_gpt2(json.dumps(config), st.SafeTensorArchive.from_bytes(bytes(data)))
        p = bind(model).with_query_axis(1)
        original = p.checkpoint_with_id()
        rotated = p.with_query_frame(frame)
        self.assertEqual(p.checkpoint_with_id(), original)
        self.assertEqual(rotated.query_directions, [-1., 0., 0.])
        q = model.restore_query_blend(*rotated.checkpoint_with_id())
        ids, pairs, pos = c["windows"][:4], [0, 1, 2, 3], [0, 1, 2]
        z, _, _, f = p.forward_pair_binding(ids, [1, 4], pairs, pos)
        ctx = q.prefill_pair(ids[:2]).with_suffix(ids[2:])
        w = [0., 1., 0., 2., 3., 0., 0., 0., 0.]
        moved = p.transport_pair_binding(w, frame)
        self.assertEqual(moved, [3., -2., 0., -1., 0., 0., 0., 0., 0.])
        source = [1., 0., 0., 0., 1., 0., 1., 0.]
        target = [0., 1., 0., -1., 0., 0., 0., -1.]
        partial = p.fit_pair_alignment(1, pairs, source, target)
        self.assertIsInstance(partial, st.nn.QueryFrameAlignment)
        self.assertEqual(partial.ranks, [2])
        self.assertIsNone(partial.frame)
        self.assertLess(max(partial.max_relative_errors), 1e-6)
        self.assertLess(math.dist(partial.transport_pair_binding(w), moved), 1e-6)
        for i in (2, 6):
            bad = w.copy()
            bad[i] = 1.
            with self.assertRaises(ValueError):
                partial.transport_pair_binding(bad)
        third = [0., 0., 1., 0., 0., 0., 0., 0.]
        full = p.fit_pair_alignment(2, pairs, source + third, target + third)
        self.assertEqual(full.ranks, [3])
        self.assertLess(math.dist(full.frame, frame), 1e-6)
        for bad in (target[:-1], [float("nan")] * 8):
            with self.assertRaises(ValueError):
                p.fit_pair_alignment(1, pairs, source, bad)
        with self.assertRaises(TypeError):
            p.fit_pair_alignment(1, pairs, source, [True] * 8)
        a = p.binding_pair_logits(1, z, pairs, f, w)
        b = q.binding_pair_logits(1, ctx.next_logits(), pairs, ctx.pair_binding_features(pairs, pos), moved)
        self.assertLess(math.dist(a, b), 1e-5)
        for bad in (frame[:-1], [float("nan")] * 9, [0.] * 9, [True] * 9):
            with self.assertRaises((ValueError, TypeError)):
                p.with_query_frame(bad)
            with self.assertRaises((ValueError, TypeError)):
                p.transport_pair_binding(w, bad)

    def test_pair_tempering_uses_local_contrasts(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.blend(gate, gate, [0.] * 18)
        ids = c["windows"][:4]
        pairs = [0, 1, 2, 3]
        ctx = blend.prefill_pair(ids[:1]).with_suffix(ids[1:])
        width = len(ctx.next_logits())
        z = [2., 0., -2., 4.] + [0.] * (width - 4)
        targets = [0, 0, 1, 0]
        contrasts = [-1., 0.] * 4
        alpha = blend.fit_pair_tempering(4, z * 4, targets, pairs, contrasts)
        self.assertAlmostEqual(alpha, 1 - math.log(3)/2, places=12)
        out = blend.tempered_pair_logits(4, z * 4, pairs, contrasts, alpha)
        self.assertAlmostEqual(out[0] - out[1], math.log(3), places=6)
        self.assertEqual(out[2:width], z[2:])
        raw, _, v = blend.forward_pair_evidence(ids, [1, 4], pairs)
        self.assertLess(math.dist(
            blend.tempered_pair_logits(1, raw, pairs, v, alpha),
            blend.tempered_pair_logits(1, ctx.next_logits(), pairs,
                                       ctx.pair_value_contrasts(pairs), alpha),
        ), 1e-5)
        for bad in (True, -0.01, 1.1, float("nan")):
            with self.assertRaises((ValueError, TypeError)):
                blend.tempered_pair_logits(1, z, pairs, [1., 0.], bad)
        for bad in ([1., 2.], [1.], [True, 1.]):
            with self.assertRaises((ValueError, TypeError)):
                blend.fit_pair_tempering(1, z, [0], pairs, bad)

    def test_prefix_pair_coupling_learns_the_joint_rule(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.blend(gate, gate, [0.] * 18)
        width = len(blend.prefill_pair(c["windows"][:1]).next_logits())
        raw = [0.] * (4 * width)
        labels = [0, 1, 1, 0]
        args = ([0, 1], [-.5, .5, -.5, .5], [-.25, -.25, .25, .25], [1.] * 4)
        fit = blend.fit_pair_coupling(4, raw, labels, *args, True)
        self.assertEqual(blend.fit_pair_coupling(4, raw, labels, *args, False), (0.,) * 4)
        # Balanced XOR cancels the other three derivatives exactly.
        x, w = math.sqrt(.4), 0.
        for _ in range(128):
            w += x / (1 + math.exp(w * x))
        self.assertLess(math.dist(fit, [0., 0., 0., w]), 1e-10)
        z = blend.coupled_pair_logits(4, raw, *args, fit, True)
        for i, label in enumerate(labels):
            self.assertAlmostEqual(z[i*width+label] - z[i*width+1-label], w*x, places=6)
        for bad in ([True, 1, 1, 0], [0, 1, 1], [0, 1, 1, 2]):
            with self.assertRaises((ValueError, TypeError)):
                blend.fit_pair_coupling(4, raw, bad, *args, True)
        for bad in ([True] * 4, [3.] * 4, [0.], [float("nan")] * 4):
            with self.assertRaises((ValueError, TypeError)):
                blend.coupled_pair_logits(4, raw, *args, bad, True)

    def test_routed_pair_scales_and_cached_signal(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.with_signed_source_axis(0).blend(
            gate.with_score_basis("signed_tangent"),
            gate.with_score_basis("signed_poincare"),
            [0.0] * 18,
        ).with_query_axis(0)
        ids = c["windows"][:4] + c["windows"][5:9]
        raw, signals = blend.forward_pair_rows(ids, [2, 4])
        self.assertEqual(raw, blend.forward(ids, [2, 4], last_only=True)[0])
        self.assertEqual(len(signals), 2)
        ordinary = blend.prefill(ids[:4])
        self.assertIsNone(ordinary.pair_signal)
        with self.assertRaises(ValueError):
            blend.prefill_pair(ids[:4], max_cache_values=ordinary.cache_values)
        budget = ordinary.cache_values + 1
        prefix = blend.prefill_pair(ids[:2], max_cache_values=budget)
        tail = prefix.with_suffix(ids[2:4])
        self.assertEqual(tail.cache_values, budget)
        self.assertAlmostEqual(tail.pair_signal, signals[0], places=6)
        self.assertLess(math.dist(tail.next_logits(), ordinary.next_logits()), 1e-5)
        pairs = [0, 1, 2, 3]
        z = [2., 0., 1., -1.] + [0.] * (len(raw) // 2 - 4)
        teacher = [2., 1., 0., -1.] + z[4:] + z
        route = [-1., -0.]
        scales = blend.fit_routed_pair_scales(2, z * 2, teacher, pairs, route)
        self.assertLess(math.dist(scales, [2., 0.5, 1., 1.]), 1e-7)
        actual = blend.routed_pair_logits(2, z * 2, pairs, route, scales)
        self.assertLess(math.dist(actual, teacher), 1e-6)
        for bad in ([1., 1.], [1.], [True, -1.], [float("nan"), -1.]):
            with self.assertRaises((ValueError, TypeError)):
                blend.fit_routed_pair_scales(2, z * 2, teacher, pairs, bad)
        for bad in (scales[:3], [True, 1., 1., 1.], [1., 1., -1., 1.]):
            with self.assertRaises((ValueError, TypeError)):
                blend.routed_pair_logits(1, z, pairs, [-1.], bad)

    def test_matched_item_prior_uses_only_calibration_labels(self):
        blend, pairs, *_ = self.binding_curve_fixture()
        tail = [0.0] * 7
        ref = ([4., 4., 0., 0.] + tail) * 2
        a = [3., 3., 0., 0.] + tail
        b = [1., 1., 0., 0.] + tail
        fit = blend.fit_matched_binding_prior
        apply = blend.binding_prior_logits
        offsets = fit(2, ref, a + b, [0, 2], pairs)
        self.assertEqual(offsets, [0., 2.])
        self.assertEqual(fit(2, ref, a + b, [2, 0], pairs), [0., 0.])
        out = apply(1, b, pairs, offsets)
        self.assertGreater(out[2], out[0])
        self.assertEqual(out[4:], tail)
        self.assertEqual(apply(1, a, pairs, offsets) + out, apply(2, a + b, pairs, offsets))
        for bad in ([0], [0, 1], [1, 99], [True, 2]):
            with self.assertRaises((ValueError, TypeError)):
                fit(2, ref, a + b, bad, pairs)
        with self.assertRaises(ValueError):
            fit(1, a, b, [2], pairs)
        with self.assertRaises(ValueError):
            fit(2, ref, a + b, [0, 2], [0, 1, 1, 2])
        for bad in ([1.], [1., 9.], [1., float("nan")], [True, 0.]):
            with self.assertRaises((ValueError, TypeError)):
                apply(1, a, pairs, bad)

    def test_pair_scale_detached_binary_factors(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.with_signed_source_axis(0).blend(
            gate.with_score_basis("signed_tangent"),
            gate.with_score_basis("signed_poincare"),
            [0.0] * 18,
        )
        pairs = [0, 1, 2, 3]
        row, _ = blend.forward(c["windows"][:4], [1, 4], last_only=True)
        z = [2.0, 0.0, 1.0, -1.0] + [0.0] * (len(row) - 4)
        self.assertEqual(blend.pair_scale_logits(1, z, pairs, 1, 1), z)
        scaled = blend.pair_scale_logits(1, z, pairs, 2, 0.5)
        self.assertLess(math.dist(scaled[:4], [2.0, 1.0, 0.0, -1.0]), 1e-6)
        self.assertEqual(scaled[4:], z[4:])
        split = blend.fit_pair_scales(1, z, scaled, pairs)
        self.assertLess(math.dist(split, (2.0, 0.5)), 1e-6)
        tied = blend.fit_pair_scales(1, z, scaled, pairs, tied=True)
        self.assertEqual(tied[0], tied[1])
        self.assertTrue(0.5 < tied[0] < 2)
        with self.assertRaises((ValueError, TypeError)):
            blend.fit_pair_scales(1, z, scaled, pairs, tied=1)
        with self.assertRaises(ValueError):
            blend.fit_pair_scales(1, z, scaled[:-1], pairs)
        # Swapping the two binary log-odds exchanges the middle logits.
        cost = (math.e - 1) / sum(map(math.exp, z))
        measures = blend.pair_scale_gradients(1, z, z, pairs, 2, 0.5)
        for value, expected in equal_columns(measures, (cost, cost, -2 * cost)):
            self.assertAlmostEqual(value, expected, delta=1e-7)
        for bad in (True, -1, float("inf")):
            with self.assertRaises((ValueError, TypeError)):
                blend.pair_scale_logits(1, z, pairs, bad, 1)
        with self.assertRaises(ValueError):
            blend.pair_scale_gradients(1, z, z[1:], pairs, 1, 1)
        z[:5] = [2.0**30, 0.0, 2.0**30, 0.0, 2.0**30]
        with self.assertRaisesRegex(ValueError, "preserve"):
            blend.pair_scale_logits(1, z, pairs, 1, 0)

    def test_pair_mass_retains_reference_outside_vocab_pairs(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.with_signed_source_axis(0).blend(
            gate.with_score_basis("signed_tangent"),
            gate.with_score_basis("signed_poincare"),
            [0.0] * 18,
        )
        windows = c["windows"]
        prior, _ = blend.forward(windows[:4] + windows[5:9], [2, 4], last_only=True)
        row = prior[: len(prior) // 2]
        train = [0,0,5, 0,1,0, 1,2,1, 1,3,7, 2,4,0, 2,5,5, 3,6,7, 3,7,1]
        pairs = blend.discover_mass_pairs(train, [8, 3], 2)
        self.assertEqual(pairs, [0, 5, 1, 7])
        self.assertEqual(blend.discover_mass_pairs(train * 2, [16, 3], 3), [])
        for data, shape, minimum in (
            (train, [8, 3], 1),
            (train, [7, 3], 2),
            (train + [0, 0, 0], [9, 3], 2),
            (train[:-1] + [len(row)], [8, 3], 2),
            ([], [65536, 3], 2),
        ):
            with self.assertRaises(ValueError):
                blend.discover_mass_pairs(data, shape, minimum)
        quartets = [
            token
            for i, edge in enumerate([(0, 5), (7, 1), (5, 0), (1, 7)])
            for j in range(4)
            for token in (i, j, edge[j % 2])
        ]
        controlled = blend.discover_controlled_mass_pairs
        self.assertEqual(controlled(quartets, [16, 3], min_contexts=2), pairs)
        self.assertEqual(controlled(quartets * 2, [32, 3], 3), [])
        changed = quartets[:]
        changed[8] = 5  # A nuisance switch changed the answer.
        self.assertEqual(controlled(changed, [16, 3], 2), [])
        for data, shape in ((quartets[:-3], [15, 3]), (quartets, [8, 3]), (train, [8, 3])):
            with self.assertRaises(ValueError):
                controlled(data, shape, 2)
        pairs = controlled(quartets, [16, 3], 2)
        out = blend.pair_mass_logits(row, [0.0] * len(row), pairs)
        self.assertEqual(out[0], out[5])
        self.assertEqual(out[1], out[7])
        self.assertEqual(out[2:5], row[2:5])
        loss = blend.paired_mass_loss_gradients(
            windows, [2, 5], pair_mix=0.5, reference=prior, pairs=pairs
        )
        self.assertTrue(any(loss.gradients))
        self.assertAlmostEqual(loss.loss, blend.paired_loss_gradients(windows, [2, 5], pair_mix=0.5).loss)
        for bad in ([], [0, 5, 5, 7], [0, len(row)]):
            with self.assertRaises(ValueError):
                blend.pair_mass_logits(row, row, bad)
        with self.assertRaises(ValueError):
            blend.paired_mass_loss_gradients(
                windows, [2, 5], pair_mix=0.5, reference=row, pairs=pairs
            )

    def test_blend_masks_targets_and_preserves_the_expert_snapshots(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        base = self.model()
        gate = base.query_geometry(c["layer"], c["parameters"], **controls)
        a = gate.with_signed_source_axis(0)
        b = gate.with_score_basis("signed_tangent")
        d = gate.with_score_basis("signed_poincare")
        snapshots = [expert.checkpoint_with_id() for expert in (a, b, d)]
        blend = a.blend(b, d, [0.0] * 18)
        self.assertIsInstance(blend, st.nn.QueryGeometryBlend)
        ids = c["windows"]
        ce = blend.loss_gradients(ids, [2, 5], labels=c["labels"])
        self.assertIsInstance(ce, st.nn.QueryGeometryBlendLoss)
        self.assertEqual(ce.target_tokens, 5)
        self.assertEqual(len(ce.gradients), 18)
        static = ce.step_at_distance(0.125, intercepts_only=True)
        self.assertEqual(static.parameters[1::2], [0.0] * 9)
        self.assertNotEqual(static.parameters[::2], blend.parameters[::2])
        fit = blend.paired_loss_gradients(ids, [2, 5], pair_mix=0.5).step_at_distance(0.125)
        self.assertNotEqual(fit.parameters[1::2], blend.parameters[1::2])
        data, pin = fit.checkpoint_with_id()
        fresh = base.restore_query_blend(data, pin)
        self.assertEqual(fresh.checkpoint_with_id(), (data, pin))
        ctx = fresh.prefill(ids[:2]).with_suffix(ids[2:4])
        self.assertIsInstance(ctx, st.nn.QueryGeometryBlendContext)
        self.assertEqual(len(ctx.last_weights), 9)
        self.assertEqual(ctx.token_count, 4)
        tilt = fresh.with_key_tilt()
        self.assertIsNone(fresh.query_axis)
        self.assertIsNone(fresh.query_directions)
        vectors = [1.0, -1.0, 0.0]
        projected = fresh.with_query_directions(vectors)
        self.assertEqual(projected.query_directions, vectors)
        self.assertEqual(projected.feature_kind, "query_directions")
        self.assertEqual(projected.prefill(ids[:4]).cache_values, ctx.cache_values + 3)
        restored = base.restore_query_blend(*projected.checkpoint_with_id())
        self.assertEqual(restored.query_directions, vectors)
        for mode, stride in (
            ("signed", 4),
            ("magnitude", 4),
            ("additive", 3),
            ("amplitude", 4),
            ("competition", 4),
            ("square", 4),
            ("radial_odd", 5),
            ("radial_even", 5),
        ):
            aligned = projected.with_value_alignment(mode)
            self.assertEqual(aligned.feature_kind, "query_value_" + mode)
            self.assertEqual(aligned.query_directions, vectors)
            self.assertEqual(len(aligned.parameters), 9 * stride)
            self.assertEqual(
                aligned.without_value_alignment().checkpoint_with_id(),
                projected.checkpoint_with_id(),
            )
            state = aligned.checkpoint_with_id()
            if mode.startswith("radial_"):
                parent = projected.with_value_alignment("amplitude")
                branch = parent.with_amplitude_interaction(magnitude_only=mode == "radial_even")
                self.assertEqual(branch.checkpoint_with_id(), state)
                grad = branch.paired_loss_gradients(ids, [2, 5], pair_mix=0.5)
                self.assertEqual(len(grad.feature_gram), 75)
                with self.assertRaises((TypeError, ValueError)):
                    grad.step_amplitude_interaction_at_distance(False)
                changed = grad.step_amplitude_interaction_at_distance(0.125)
                self.assertNotEqual(changed.checkpoint_with_id(), state)
                self.assertEqual(
                    changed.without_amplitude_interaction().checkpoint_with_id(),
                    parent.checkpoint_with_id(),
                )
            if mode == "amplitude":
                proxy = aligned.with_amplitude_proxy(1.0, -8.0)
                self.assertEqual(proxy.feature_kind, "query_value_square")
                with self.assertRaises(ValueError):
                    aligned.with_amplitude_proxy(1.0, float("nan"))
            else:
                with self.assertRaises(ValueError):
                    aligned.with_amplitude_proxy(1.0, -8.0)
            self.assertEqual(base.restore_query_blend(*state).checkpoint_with_id(), state)
            with self.assertRaises(ValueError):
                aligned.with_value_alignment(mode)
        with self.assertRaises(ValueError):
            fresh.with_value_alignment("signed")
        with self.assertRaises(ValueError):
            projected.with_value_alignment("unknown")
        for bad in ([1.0], [0.0] * 3, [1.0, 2.0, 1.0], [float("nan")] * 3):
            with self.assertRaises((TypeError, ValueError)):
                fresh.with_query_directions(bad)
        with self.assertRaises(ValueError):
            fresh.fit_query_directions(list(ids) * 4, [8, 5], pair_mix=0.5)
        axis = tilt.with_query_axis(0)
        self.assertFalse(axis.uses_key_tilt)
        self.assertEqual(axis.feature_kind, "query_axis")
        self.assertEqual(axis.parameters, fresh.parameters)
        selected = base.restore_query_blend(*axis.checkpoint_with_id())
        self.assertEqual(selected.query_axis, 0)
        self.assertEqual(selected.prefill(ids[:4]).cache_values, ctx.cache_values + 1)
        self.assertIsNone(selected.with_key_tilt().query_axis)
        for bad in (True, 1, -1, 0.5, "0"):
            with self.assertRaises((TypeError, ValueError, OverflowError)):
                fresh.with_query_axis(bad)
        self.assertFalse(fresh.uses_key_tilt)
        self.assertTrue(tilt.uses_key_tilt)
        self.assertEqual(tilt.parameters, fresh.parameters)
        payload, digest = tilt.checkpoint_with_id()
        self.assertNotEqual(digest, pin)
        self.assertEqual(payload[8:], data[8:])
        with self.assertRaises(ValueError):
            base.restore_query_blend(payload, pin)
        loaded = base.restore_query_blend(payload, digest)
        self.assertTrue(loaded.uses_key_tilt)
        self.assertEqual(loaded.with_key_tilt().checkpoint_with_id(), (payload, digest))
        tail = loaded.prefill(ids[:1]).with_suffix(ids[1:4])
        self.assertEqual(tail.cache_values, ctx.cache_values + 4 * 3)
        logits, weights = loaded.forward(ids[:4], [1, 4], last_only=True)
        self.assertNotEqual(weights, fresh.forward(ids[:4], [1, 4], last_only=True)[1])
        for x, y in equal_columns(logits, tail.next_logits()):
            self.assertAlmostEqual(x, y, delta=1e-5)
        self.assertEqual(snapshots, [e.checkpoint_with_id() for e in (a, b, d)])
        with self.assertRaises(ValueError):
            base.restore_query_blend(data[:-1], pin)
        with self.assertRaises(ValueError):
            a.blend(b, d, [math.inf] * 18)
        with self.assertRaises((ValueError, TypeError)):
            blend.paired_loss_gradients(ids, [2, 5], pair_mix=True)

    def test_quadratic_branch_is_a_reversible_signed_extension(self):
        case = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: case[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        model = self.model()
        gate = model.query_geometry(case["layer"], case["parameters"], **controls)
        base = gate.with_signed_source_axis(0).blend(
            gate.with_score_basis("signed_tangent"),
            gate.with_score_basis("signed_poincare"), [0.] * 18,
        )
        slopes = [0.2, 0.1, -0.3] * 3
        signed = base.with_key_residual(slopes)
        for invalid in (base, base.with_key_tilt(), base.with_key_residual(slopes, magnitude_only=True)):
            with self.assertRaises((ValueError, TypeError)):
                invalid.with_quadratic_residual(slopes)
        for bad in (slopes[1:], [math.inf] * 9):
            with self.assertRaises((ValueError, TypeError)):
                signed.with_quadratic_residual(bad)
        for square, kind in ((False, "radial_key_interaction"), (True, "radial_key_radius_squared")):
            branch = signed.with_quadratic_residual([0.] * 9, radius_squared=square)
            self.assertEqual(branch.feature_kind, kind)
            loss = branch.paired_loss_gradients(case["windows"], [2, 5], pair_mix=0.5)
            self.assertEqual(len(loss.gradients), 36)
            self.assertEqual(len(loss.feature_mean_squares), 9)
            gram = loss.feature_gram
            self.assertEqual(len(gram), 48)
            for h in range(3):
                offset = 16 * h
                self.assertEqual(gram[offset], 1.)
                self.assertEqual(gram[offset+5:offset+16:5], loss.feature_mean_squares[3*h:3*h+3])
            shaped = loss.step_gram_at_distance(0.125, damping=1/256)
            self.assertAlmostEqual(math.dist(shaped.parameters, branch.parameters), 0.125, places=6)
            self.assertNotEqual(shaped.parameters, loss.step_rms_at_distance(0.125, 1/256).parameters)
            for bad in (True, -1., 1e-12, math.nan, math.inf):
                with self.assertRaises((ValueError, TypeError)):
                    loss.step_gram_at_distance(0.125, bad)
            with self.assertRaises((ValueError, TypeError)):
                loss.step_gram_at_distance(False, 1/256)
            next_gate = loss.step_quadratic_residual_at_distance(0.125)
            self.assertAlmostEqual(math.dist(branch.parameters, next_gate.parameters), 0.125, places=6)
            saved = model.restore_query_blend(*next_gate.checkpoint_with_id())
            self.assertEqual(saved.feature_kind, kind)
            self.assertEqual(saved.without_quadratic_residual().checkpoint_with_id(), signed.checkpoint_with_id())
            with self.assertRaises((ValueError, TypeError)):
                loss.step_quadratic_residual_at_distance(True)

    def test_blend_expert_contrast_teaches_only_the_selector(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.with_signed_source_axis(0).blend(
            gate.with_score_basis("signed_tangent"),
            gate.with_score_basis("signed_poincare"), [0.] * 18,
        )
        block = c["windows"] + [1, 3, 2, 4, 5, 6, 3, 2, 4, 7]
        dual = blend.with_key_residual([0.2, 0.1, -0.3] * 3)
        def teach(rows, contrast):
            return dual.expert_contrast_gradients(rows, [4, 5], pair_mix=0.5, contrast_mix=contrast)

        costs = blend.calibrate_pairs(block * 2, [8, 5], pair_mix=0.5).risks[:6]
        def relative(offset):
            return dual.expert_log_risk_gradients(
                block, [4, 5], pair_mix=0.5, contrast_mix=0.5, offset=offset,
            )

        log_fit = relative(1/256)
        raw_fit = teach(block, 0.5)
        self.assertEqual(log_fit.expert_pair_risks, costs)
        self.assertEqual(log_fit.feature_gram, raw_fit.feature_gram)
        self.assertNotEqual(log_fit.gradients, raw_fit.gradients)
        update = log_fit.step_rms_at_distance(0.125, damping=1/256)
        self.assertAlmostEqual(math.dist(dual.parameters, update.parameters), 0.125, places=6)
        for bad in (True, 0., -1., 1e-50, 1e50, math.nan, math.inf):
            with self.assertRaises((ValueError, TypeError)):
                relative(bad)

        for mix in (0., 0.5, 1.):
            fit = teach(block, mix)
            self.assertEqual(fit.expert_pair_risks, costs)
            self.assertEqual(fit.target_tokens, 4)
            self.assertEqual(len(fit.gradients), 27)
            if mix == 1.:
                self.assertEqual(fit.gradients[::3], [0.] * 9)
                self.assertEqual(fit.gradients[1::3], [0.] * 9)
        self.assertIsNone(dual.paired_loss_gradients(block, [4, 5], pair_mix=0.5).expert_pair_risks)
        updated = teach(block, 0.5).step_at_distance(0.125)
        self.assertAlmostEqual(math.dist(dual.parameters, updated.parameters), 0.125, places=6)
        for bad in (True, -0.1, math.nan, 2.):
            with self.assertRaises((ValueError, TypeError)):
                teach(block, bad)
        with self.assertRaises(ValueError):
            teach(block[:-1] + [4], 0.5)

    def test_blend_top1_selection_and_cached_suffix(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        a = gate.with_signed_source_axis(0)
        b = gate.with_score_basis("signed_tangent")
        d = gate.with_score_basis("signed_poincare")
        ids = c["windows"][:4]
        tied = a.blend(b, d, [0.0] * 18)
        self.assertEqual(tied.forward_top1(ids, [1, 4]), tied.forward(ids, [1, 4]))
        blend = a.blend(b, d, [0, 0, 0.1, 0, 0, 0] * 3)
        logits, weights = blend.forward_top1(ids, [1, 4], last_only=True)
        self.assertEqual(weights, [0, 1, 0] * 12)
        self.assertEqual(logits, b.forward(ids, [1, 4], last_only=True)[0])
        prefix = blend.prefill_top1(ids[:1], max_cache_values=4096)
        tail = prefix.with_suffix(ids[1:])
        self.assertEqual(tail.last_weights, [0, 1, 0] * 3)
        for x, y in equal_columns(logits, tail.next_logits()):
            self.assertAlmostEqual(x, y, delta=1e-5)
        with self.assertRaises(ValueError):
            blend.forward_top1(ids, [2, 4])
        with self.assertRaises(ValueError):
            blend.prefill_top1(ids, max_cache_values=tail.cache_values - 1)

        self.assertEqual(tied.forward_key_margin(ids, [1, 4], retain=0.5), tied.forward(ids, [1, 4]))
        for retain in (0.25, 0.5, 1.):
            scores, adjusted = blend.forward_key_margin(ids, [1, 4], retain=retain, last_only=True)
            root = blend.prefill_key_margin(ids[:1], retain=retain, max_cache_values=tail.cache_values)
            branch = root.with_suffix(ids[1:])
            self.assertEqual(branch.last_weights, [v for i in (9, 21, 33) for v in adjusted[i:i+3]])
            for x, y in equal_columns(scores, branch.next_logits()):
                self.assertAlmostEqual(x, y, delta=1e-5)
        for bad in (False, True, 0., -1., 1.1, math.nan, math.inf):
            with self.assertRaises((ValueError, TypeError)):
                blend.forward_key_margin(ids, [1, 4], retain=bad)
            with self.assertRaises((ValueError, TypeError)):
                blend.prefill_key_margin(ids, retain=bad)

    def test_key_residual_expands_only_radial_blends(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        base = self.model()
        gate = base.query_geometry(c["layer"], c["parameters"], **controls)
        blend = gate.with_signed_source_axis(0).blend(
            gate.with_score_basis("signed_tangent"), gate.with_score_basis("signed_poincare"),
            [0.2, -0.5, 0.1, 0.8, -0.4, 0.2] * 3,
        )
        ids = c["windows"]
        start = blend.forward(ids[:4], [1, 4], last_only=True)
        self.assertEqual(blend.feature_kind, "radial")
        for scalar in (blend, blend.with_key_tilt()):
            with self.assertRaises(ValueError):
                scalar.without_key_residual()
            with self.assertRaises(ValueError):
                scalar.paired_loss_gradients(ids, [2, 5], pair_mix=0.5).step_key_residual_at_distance(0.125)
        for absolute, kind in [(False, "radial_key_tilt"), (True, "radial_key_magnitude")]:
            dual = blend.with_key_residual([0.] * 9, magnitude_only=absolute)
            self.assertEqual(dual.feature_kind, kind)
            self.assertTrue(dual.uses_key_tilt)
            self.assertEqual(dual.forward(ids[:4], [1, 4], last_only=True), start)
            loss = dual.paired_loss_gradients(ids, [2, 5], pair_mix=0.5)
            self.assertEqual(len(loss.gradients), 27)
            adapted = loss.step_key_residual_at_distance(0.125)
            self.assertEqual(adapted.feature_kind, kind)
            self.assertAlmostEqual(math.dist(dual.parameters, adapted.parameters), 0.125, places=6)
            resumed = base.restore_query_blend(*adapted.checkpoint_with_id())
            self.assertEqual(resumed.without_key_residual().checkpoint_with_id(), blend.checkpoint_with_id())
            for bad in (False, True, -1, math.inf, math.nan):
                with self.assertRaises((ValueError, TypeError)):
                    loss.step_key_residual_at_distance(bad)
            trained = loss.step_at_distance(0.125)
            self.assertEqual(len(loss.feature_mean_squares), 6)
            self.assertTrue(all(0 <= v <= 1 for v in loss.feature_mean_squares))
            rms = loss.step_rms_at_distance(0.125, damping=1/256)
            self.assertEqual(rms.feature_kind, kind)
            self.assertNotEqual(rms.parameters, trained.parameters)
            self.assertAlmostEqual(math.dist(dual.parameters, rms.parameters), 0.125, places=6)
            slopes = loss.step_slope_rms_at_distance(0.125, damping=1/256)
            self.assertEqual(slopes.feature_kind, kind)
            self.assertEqual(slopes.parameters[::3], trained.parameters[::3])
            self.assertNotEqual(slopes.parameters, trained.parameters)
            for h in range(3):
                block = slice(9*h, 9*h+9)
                self.assertAlmostEqual(math.dist(dual.parameters[block], slopes.parameters[block]),
                                       math.dist(dual.parameters[block], trained.parameters[block]), places=6)
            for bad in (False, True, 0, -1, math.inf, math.nan):
                with self.assertRaises((ValueError, TypeError)):
                    loss.step_rms_at_distance(0.125, bad)
                with self.assertRaises((ValueError, TypeError)):
                    loss.step_slope_rms_at_distance(0.125, bad)
            self.assertNotEqual(trained.parameters[2::3], [0.] * 9)
            restored = base.restore_query_blend(*trained.checkpoint_with_id())
            self.assertEqual(restored.feature_kind, kind)
            self.assertEqual(restored.parameters, trained.parameters)
            with self.assertRaises(ValueError):
                dual.calibrate_pairs(ids * 4, [8, 5], pair_mix=0.5)
            with self.assertRaises(ValueError):
                dual.with_key_residual([0.] * 9)
        with self.assertRaises(ValueError):
            blend.with_key_tilt().with_key_residual([0.] * 9)
        for bad in ([True] * 9, [0.] * 8, [math.inf] * 9):
            with self.assertRaises((ValueError, TypeError)):
                blend.with_key_residual(bad)

    def test_calibration_keeps_tied_queries_together_and_falls_back_to_best(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        base = self.model()
        gate = base.query_geometry(c["layer"], c["parameters"], **controls)
        experts = [gate.with_score_basis(k) for k in ("axis:0", "signed_tangent", "signed_poincare")]
        blend = experts[0].blend(experts[1], experts[2], [0.0] * 18)
        ids = c["windows"] * 4
        fit = blend.calibrate_pairs(ids, [8, 5], pair_mix=0.5)
        self.assertIsInstance(fit, st.nn.QueryGeometryCalibration)
        self.assertEqual(len(fit.features), 24)
        self.assertEqual(len(fit.risks), 12)
        costs = [g.paired_loss_gradients(ids[:10], [2, 5], pair_mix=0.5).loss for g in experts]
        for value, expected in equal_columns(fit.risks, costs * 4):
            self.assertAlmostEqual(value, expected, places=5)
        self.assertEqual(fit.best_expert, min(range(3), key=fit.risks.__getitem__))
        self.assertEqual(fit.choices, [fit.best_expert] * 6)
        picked = fit.selector()
        self.assertEqual(picked.parameters, fit.selector(swapped=True).parameters)
        with self.assertRaises(ValueError):
            fit.block_stability(1)  # Only three pairs would remain.
        bigger = blend.calibrate_pairs(ids * 2, [16, 5], pair_mix=0.5)
        stable = bigger.block_stability(pairs_per_block=2)
        self.assertIsInstance(stable, st.nn.QueryGeometryStability)
        self.assertEqual(stable.blocks, 4)
        self.assertEqual(stable.agreements, [4, 4, 4])
        self.assertEqual(stable.choices, bigger.choices)
        self.assertEqual(stable.selector(swapped=True).parameters, picked.parameters)
        for size in (True, 1.5, 0, -1, 3, 8, 2**32 + 2):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                bigger.block_stability(size)
        self.assertEqual(base.restore_query_blend(*picked.checkpoint_with_id()).parameters,
                         picked.parameters)
        self.assertEqual(blend.parameters, [0.0] * 18)
        for data, shape, mix in [(ids[:-1], [8, 5], 0.), (ids[:20], [4, 5], 1.),
                                 (ids, [8, 5], True), (ids, [8, 5], math.nan)]:
            with self.assertRaises((ValueError, TypeError)):
                blend.calibrate_pairs(data, shape, pair_mix=mix)

    def test_paired_query_competes_on_final_targets_only(self):
        c = json.loads(FIXTURE.with_name("query_geometry.json").read_text())
        controls = {k: c[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = self.model().query_geometry(c["layer"], c["parameters"], **controls)
        ids = c["windows"]
        labels = [-100] * 4 + [ids[4]] + [-100] * 4 + [ids[9]]
        ce = gate.loss_gradients(ids, [2, 5], labels=labels)
        zero = gate.paired_loss_gradients(ids, [2, 5], pair_mix=0)
        self.assertEqual((ce.loss, ce.gradients), (zero.loss, zero.gradients))
        pair = gate.paired_loss_gradients(ids, [2, 5], pair_mix=1)
        mixed = gate.paired_loss_gradients(ids, [2, 5], pair_mix=0.5)
        self.assertEqual(mixed.target_tokens, 2)
        self.assertIsNone(mixed.qkv_gradients)
        self.assertAlmostEqual(mixed.loss, (ce.loss + pair.loss) / 2, delta=2e-7)
        self.assertNotEqual(pair.gradients, ce.gradients)
        for g, a, b in equal_columns(mixed.gradients, ce.gradients, pair.gradients):
            self.assertAlmostEqual(g, (a + b) / 2, delta=1e-6)
        for bad in (True, -1e-100, 1.01, math.nan, math.inf, None):
            with self.assertRaises((TypeError, ValueError)):
                gate.paired_loss_gradients(ids, [2, 5], pair_mix=bad)
        with self.assertRaises(ValueError):
            gate.paired_loss_gradients(ids[:5], [1, 5], pair_mix=0.5)
        with self.assertRaises(ValueError):
            gate.paired_loss_gradients(ids[:-1] + [ids[4]], [2, 5], pair_mix=0.5)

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
        for key in ("signed_cosine", "signed_tangent", "signed_poincare", "odd_poincare", "odd_past"):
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
            "QueryFrameAlignment",
            "QueryBindingTransport",
            "QueryBindingCalibration",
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
