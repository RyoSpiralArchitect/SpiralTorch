"""Causal language waves and native QKV training without an external ML runtime."""
from collections import defaultdict
import importlib.abc
import json
from pathlib import Path
import runpy
import struct
import sys
import unittest


class NoForeignML(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "numpy", "transformers", "accelerate", "safetensors"}:
            raise AssertionError("wave attention imported " + fullname)


if __name__ == "__main__":
    sys.meta_path.insert(0, NoForeignML())

import spiraltorch as st  # noqa: E402

fixture = runpy.run_path(str(Path(__file__).with_name("test_native_causal_lm.py")))["fixture"]
IDS = list(range(1, 11))
LABELS = [-100, -100, -100, -100, 5, -100, -100, 8, 9, 10]


def wave_config():
    return dict(curvature=-1.0, temperature=0.55, window=3, frame=[5, 4, 7],
                active=[True, True, True],
                symbols=[dict(id=i, text=chr(65 + i * 711), index=[i % 5, i % 4, i * 3 % 7])
                         for i in range(11)])


class WaveAttentionTests(unittest.TestCase):
    def setUp(self):
        self.model = st.NativeCausalLm.from_gpt2(*fixture())
        self.qkv = st.NativeCausalLmQkvAdamW(self.model, 0)
        self.wave = st.NativeCausalLmWaveAttention(self.qkv, json.dumps(wave_config()))

    def test_native_tensor_and_direct_vjp(self):
        encoder = st.LanguageWaveEncoder(-1.0, 0.55)
        pieces = ["ab", "\u0301", "\U0001f41a", "cd"]
        rows = encoder.encode_causal_pieces(pieces, 3).tolist()
        for i in range(len(pieces)):
            self.assertEqual(encoder.encode_causal_suffix(pieces, i, 3).tolist(), rows[i:])
        for bad in [True, -1, 0.1, 4, 2 ** 64]:
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                encoder.encode_causal_suffix(pieces, bad, 3)
        with self.assertRaises(ValueError):
            encoder.encode_causal_suffix(["", "a"], 1, 3)
        self.assertEqual(len(encoder.encode_causal_suffix(["x"] * 2049, 2048, 64).tolist()), 1)
        wave = encoder.encode_causal_pieces(["A", "\u3042", "st"], 3)
        self.assertEqual(wave.tolist()[:2], encoder.encode_causal_pieces("A\u3042", 3).tolist())
        tape = st.Hypergrad(-1.0, 0.1, 3, 6)
        tape.accumulate_vjp(wave)
        self.assertEqual(tape.gradient(), [v for row in wave.tolist() for v in row])
        w = st.Tensor.zeros(3, 6)
        tape.apply_projected(w)
        self.assertTrue(any(x for row in w.tolist() for x in row))
        self.assertEqual(tape.gradient(), [0.] * 18)
        mapping = defaultdict(lambda: "x", {1: "A"})
        with self.assertRaises(TypeError):
            encoder.encode_causal_pieces(mapping, 2)
        self.assertEqual(dict(mapping), {1: "A"})
        with self.assertRaises(ValueError):
            encoder.encode_causal_pieces(["\U0001f303" * (1 << 19)], 2)
        for pieces, width in [([""], 2), (["x"], True), (["x"], 65), ([], 1), ([0], 2)]:
            with self.assertRaises((TypeError, ValueError)):
                encoder.encode_causal_pieces(pieces, width)

    def test_coefficients_cannot_silently_disappear(self):
        config = wave_config()
        for enabled in (False, True):
            config["active"][1] = enabled
            for value in (1e-50, -1e-50, 1e100, float("nan")):
                with self.assertRaises(ValueError):
                    st.NativeCausalLmWaveAttention(
                        self.qkv, json.dumps(config), coefficients=[0., value, 0., 0., 0., 0.]
                    )
        weights = [0., -(2. ** -149), 0., 0., 0., 0.]
        kept = st.NativeCausalLmWaveAttention(self.qkv, json.dumps(config), coefficients=weights)
        self.assertEqual(kept.coefficients, weights)

    def test_selected_heads_commit_and_reject_as_a_unit(self):
        w = st.NativeCausalLmWaveAttention(self.qkv, json.dumps(wave_config()),
                                           coefficients=[.4, -.25, .2, -.1, .3, .5])
        edit = (IDS[:5], 10, 7)
        conflict = (IDS[:5], 7, 10)
        keep = ([3], 7, 10)
        saved = w.checkpoint_with_id()
        for bad in ([], [0, 0], [1, 0], [2], [True], {0: 0}):
            with self.assertRaises((ValueError, TypeError)):
                w.step_guarded_indexed(*edit, *keep, heads=bad, geometry_rate=64.)
        for bad in [dict(geometry_rate=1e-50), dict(geometry_rate=0.),
                    dict(geometry_rate=64., min_gain=2**53 + 1),
                    dict(geometry_rate=64., max_margin_drop=2**53 + 1),
                    dict(geometry_rate=64., max_fisher_rao=2**53 + 1),
                    dict(geometry_rate=64., min_gain=-1.),
                    dict(geometry_rate=64., max_margin_drop=float("inf")),
                    dict(geometry_rate=64., max_fisher_rao=-1e-100)]:
            with self.assertRaises((ValueError, TypeError)):
                w.step_guarded_indexed(*edit, *keep, heads=[0], **bad)
        veto = w.step_guarded_indexed(*edit, *conflict, heads=[0], geometry_rate=64.)
        self.assertTrue(veto["edit_improved"])
        self.assertFalse(veto["accepted"])
        self.assertEqual(veto["edit_gain"], -veto["control_change"])
        self.assertEqual(saved, w.checkpoint_with_id())
        denied = w.step_guarded_indexed(*edit, *keep, heads=[0],
                                        geometry_rate=64., min_gain=2**53 + 2)
        self.assertFalse(denied["accepted"])
        self.assertEqual(w.checkpoint_with_id(), saved)
        original = w.coefficients
        direct = st.NativeCausalLmWaveAttention.from_bytes(self.model, *saved)
        direct.step_indexed(*edit, geometry_rate=64., qkv_rate=0.)
        step = w.step_guarded_indexed(*edit, *keep, heads=[0], geometry_rate=64.)
        self.assertTrue(step["accepted"] and step["control_logits_identical"])
        self.assertEqual((step["geometry_steps"], step["qkv_steps"]), (1, 0))
        self.assertEqual(w.coefficients[:3], direct.coefficients[:3])
        self.assertEqual(w.coefficients[3:], original[3:])
        after = json.loads(w.probe_atlas(*edit).report_json())
        self.assertEqual(step["edit_candidate"], after["arms"][-1]["contrast"])

    def test_no_loss_or_rate_can_silently_disappear(self):
        from decimal import Decimal
        ids = IDS[:5]
        for x in (Decimal("1e-400"), Decimal("-1e-400")):
            saved = self.wave.checkpoint_with_id()
            with self.assertRaises(TypeError):
                self.wave.step_indexed(ids, 10, 7, geometry_rate=x, qkv_rate=.001)
            with self.assertRaises(TypeError):
                self.wave.step_windows(ids, [1, 5], geometry_rate=.5,
                                       qkv_rate=.001, label_smoothing=x)
            with self.assertRaises(TypeError):
                st.NativeCausalLmWaveAttention(self.qkv, json.dumps(wave_config()),
                                               coefficients=[x] + [0.] * 5)
            self.assertEqual(self.wave.checkpoint_with_id(), saved)
        for margin in (103., 104., 800.):
            fixture_args = fixture(constant_logits=[margin] + [0.] * 10)
            model = st.NativeCausalLm.from_gpt2(*fixture_args)
            w = st.NativeCausalLmWaveAttention(st.NativeCausalLmQkvAdamW(model, 0),
                                              json.dumps(wave_config()))
            saved = w.checkpoint_with_id()
            if margin == 103.:
                self.assertEqual(w.indexed_gradients(ids, 0, 1)["objective_loss"], 2.**-149)
                step = w.step_indexed(ids, 0, 1, geometry_rate=.5, qkv_rate=.001)
                self.assertEqual((step["geometry_steps"], step["qkv_steps"]), (1, 1))
                self.assertEqual(step["objective_loss"], 2.**-149)
                continue
            else:
                with self.assertRaisesRegex(ValueError, "outside f32 range"):
                    w.step_indexed(ids, 0, 1, geometry_rate=.5, qkv_rate=.001)
            self.assertEqual(w.checkpoint_with_id(), saved)

    def test_wave_atlas_and_indexed_readout(self):
        coeff = [.4, -.25, .2, -.1, .3, .5]
        cfg = wave_config()
        cfg["symbols"] = cfg["symbols"][:6]
        w = st.NativeCausalLmWaveAttention(self.qkv, json.dumps(cfg), coefficients=coeff)
        ids = IDS[:5]
        initial_coefficients = w.coefficients
        saved = w.checkpoint_with_id()
        atlas = w.probe_atlas(ids, 10, 7)
        # Exact integer conversion applies to guard bounds, not to the existing clock API.
        self.assertEqual(atlas.frame_json(2**53 + 1), atlas.frame_json(float(2**53)))
        atlas.to_frame(2**53 + 1)
        self.assertIsInstance(atlas, st.CausalLmWaveAtlas)
        self.assertIn("CausalLmWaveAtlas", st.__all__)
        report = json.loads(atlas.report_json())
        self.assertEqual([x["mask"] for x in report["arms"]], list(range(8)))
        self.assertAlmostEqual(sum(report["margin_contributions"]),
                               report["arms"][-1]["margin_from_zero"], places=12)
        route = st.telemetry.AtlasRoute()
        frame = atlas.to_frame(1.)
        self.assertIsInstance(frame, st.telemetry.AtlasFrame)
        self.assertNotIsInstance(frame, st.AtlasFrame)
        self.assertEqual(frame.notes(), ["wave attention layer=0 geometry_steps=0 qkv_steps=0 mask=7"])
        self.assertEqual(json.loads(atlas.frame_json(1.))["notes"], frame.notes())
        route.push_bounded(frame, 2)
        mixed = st.AtlasRoute()
        mixed.push_bounded(st.AtlasFrame([st.AtlasMetric("loss", 0.25)], timestamp=0.), 2)
        mixed.push_bounded(frame, 2)
        beacons = mixed.beacons()
        self.assertEqual(beacons[0]["metrics"], [{"name": "loss", "value": 0.25, "district": None}])
        self.assertEqual(beacons[1], {
            "timestamp": 1.,
            "notes": frame.notes(),
            "metrics": [{"name": m.name, "value": m.value, "district": m.district}
                        for m in frame.metrics()],
        })
        beacons[1]["metrics"].clear()
        self.assertTrue(mixed.beacons(1)[0]["metrics"])
        for metric in json.loads(atlas.frame_json(1.))["metrics"]:
            self.assertAlmostEqual(frame.metric_value(metric["name"]), metric["value"], places=6)
        g = w.indexed_gradients(ids, 10, 7)
        self.assertEqual(g["contrast"], report["arms"][-1]["contrast"])
        self.assertEqual(g["target_tokens"], 1)
        self.assertTrue(any(g["geometry_gradient"]))
        self.assertEqual(len(g["qkv_gradient_f32le"]), 48 * 4)
        self.assertEqual(saved, w.checkpoint_with_id())
        for ts in (True, 0, float("nan"), 1e-50, 1e-9):
            with self.assertRaises((ValueError, TypeError)):
                atlas.to_frame(ts)
        for bad in ((ids, 3, 3), (ids, True, 2), (ids, 7, 11), ([], 1, 2), ([9], 1, 2)):
            for op in (w.probe_atlas, w.indexed_gradients):
                with self.assertRaises((ValueError, TypeError)):
                    op(*bad)
            with self.assertRaises((ValueError, TypeError)):
                w.step_indexed(*bad, geometry_rate=2., qkv_rate=.001)
            self.assertEqual(saved, w.checkpoint_with_id())
        with self.assertRaises(ValueError):
            w.step_indexed(ids, 10, 7, geometry_rate=1., qkv_rate=1e-50)
        self.assertEqual(saved, w.checkpoint_with_id())
        step = w.step_indexed(ids, 10, 7, geometry_rate=2., qkv_rate=0.)
        self.assertEqual((step["geometry_steps"], step["qkv_steps"]), (1, 0))
        self.assertEqual(step["contrast"], g["contrast"])
        self.assertEqual(report, json.loads(atlas.report_json()))
        after = w.probe_atlas(ids, 10, 7)
        route.push_bounded(after.to_frame(2.), 2)
        self.assertEqual((route.len(), route.latest_timestamp()), (2, 2.))
        self.assertEqual(json.loads(after.report_json())["arms"][0], report["arms"][0])
        self.assertNotEqual(w.coefficients, initial_coefficients)

    def test_joint_update_resume_and_prefix(self):
        before = self.qkv.checkpoint_with_id()
        logits = self.wave.logits_f32le(IDS, [2, 5], last_only=False)
        original = self.model.forward(IDS, [2, 5], last_only=False).values()
        self.assertEqual(logits, struct.pack("<110f", *original))
        g = self.wave.gradients(IDS, [2, 5], labels=LABELS)
        self.assertEqual((g["target_tokens"], g["atlas_volume"]), (4, 214))
        self.assertEqual(len(g["qkv_gradient_f32le"]), 48 * 4)
        self.assertEqual(len(g["geometry_gradient"]), 6)
        self.assertTrue(any(g["geometry_gradient"]))
        self.assertEqual(self.wave.geometry_steps, 0)
        report = self.wave.step_windows(IDS, [2, 5], labels=LABELS, geometry_rate=2., qkv_rate=0.)
        self.assertEqual((report["geometry_steps"], report["qkv_steps"]), (1, 0))
        self.assertNotEqual(logits, self.wave.logits_f32le(IDS, [2, 5], last_only=False))
        self.assertEqual(self.wave.logits_f32le(IDS[:3], [1, 3]),
                         self.wave.logits_f32le(IDS, [2, 5], last_only=False)[88:132])
        self.wave.step_windows(IDS, [2, 5], geometry_rate=1., qkv_rate=.01)
        saved = self.wave.checkpoint_with_id()
        copy = st.NativeCausalLmWaveAttention.from_bytes(self.model, *saved)
        self.assertEqual(saved, copy.checkpoint_with_id())
        for m in (self.wave, copy):
            m.step_windows(IDS, [2, 5], geometry_rate=.25, qkv_rate=.001, label_smoothing=.05)
        self.assertEqual(self.wave.checkpoint_with_id(), copy.checkpoint_with_id())
        self.assertEqual(before, self.qkv.checkpoint_with_id())

    def test_suffix_atlas_holds_history_and_survives_training(self):
        wave = st.NativeCausalLmWaveAttention(self.qkv, json.dumps(wave_config()),
                                             coefficients=[.4, -.25, .2, -.1, .3, .5])
        prefix = wave.prefill(IDS[:4])
        before = wave.checkpoint_with_id()
        scores = prefix.logits_f32le()
        view = prefix.probe_suffix_atlas(IDS[4:6], 10, 7)
        report = json.loads(view.report_json())
        whole = json.loads(wave.probe_atlas(IDS[:6], 10, 7).report_json())
        self.assertNotIn("fixed_prefix", whole)
        self.assertEqual(report["fixed_prefix"], {"tokens": 4, "serving_id": wave.serving_id})
        self.assertEqual([a["mask"] for a in report["arms"]], list(range(8)))
        self.assertEqual(report["arms"][-1]["contrast"], whole["arms"][-1]["contrast"])
        self.assertNotEqual(report["arms"][0]["contrast"], whole["arms"][0]["contrast"])
        self.assertAlmostEqual(sum(report["margin_contributions"]),
                               report["arms"][-1]["margin_from_zero"])
        frame = json.loads(view.frame_json(1.))
        self.assertEqual(len(frame["metrics"]), 8)
        self.assertTrue(all(x["district"] == "wave_attention_suffix" for x in frame["metrics"]))
        self.assertEqual(view.to_frame(1.).notes(), frame["notes"])
        for args in [([], 10, 7), ([11], 10, 7), ([1], True, 7), ([1], 10, 10), ([1], 10, 11)]:
            with self.assertRaises((ValueError, TypeError)):
                prefix.probe_suffix_atlas(*args)
        self.assertEqual(wave.checkpoint_with_id(), before)
        wave.step_windows(IDS, [2, 5], geometry_rate=.25, qkv_rate=.001)
        self.assertNotEqual(prefix.serving_id, wave.serving_id)
        self.assertEqual(prefix.probe_suffix_atlas(IDS[4:6], 10, 7).report_json(), view.report_json())
        self.assertEqual(prefix.token_ids, IDS[:4])
        self.assertEqual(prefix.logits_f32le(), scores)

    def test_query_credit_keeps_the_loss_and_guards_the_shared_update(self):
        wave = st.NativeCausalLmWaveAttention(self.qkv, json.dumps(wave_config()),
                                             coefficients=[.4, -.25, .2, -.1, .3, .5])
        edit, keep = (IDS[:5], 10, 7), ([3], 7, 10)
        opts = dict(heads=[0, 1], geometry_rate=64.)
        saved = wave.checkpoint_with_id()
        full = wave.indexed_gradients(*edit)
        parts = [wave.indexed_row_gradients(*edit, i, j) for i, j in [(0, 4), (4, 5)]]
        together = wave.indexed_partition_gradients(*edit, [4, 5])
        self.assertEqual(together.pop("row_ends"), [4, 5])
        self.assertEqual(struct.pack("<12f", *together.pop("span_geometry_gradients")),
                         b"".join(struct.pack("<6f", *g["geometry_gradient"]) for g in parts))
        self.assertEqual(together, full)
        for bad in ([], [0, 5], [2, 1, 5], [4], [4, 4, 5], [2, 6], [True, 5],
                    [-1, 5], [2.5, 5], [2**32, 5], [1, 2, 3, 4, 5, 6]):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                wave.indexed_partition_gradients(*edit, bad)
        self.assertEqual(wave.checkpoint_with_id(), saved)
        self.assertEqual(full, wave.indexed_row_gradients(*edit, 0, 5))
        for g in parts:
            for name in ("contrast", "qkv_gradient_f32le", "objective_loss"):
                self.assertEqual(g[name], full[name])
            self.assertTrue(any(g["geometry_gradient"]))
        for x, y, z in zip(full["geometry_gradient"], *(g["geometry_gradient"] for g in parts)):
            self.assertAlmostEqual(x, y + z, places=7)
        for i, j in [(0, None), (None, 5), (False, 1), (-1, 3), (0, 1.5),
                     (0, 2**32), (3, 3), (4, 2), (0, 6)]:
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                wave.indexed_row_gradients(*edit, i, j)
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                wave.step_guarded_indexed(*edit, *keep, row_start=i, row_end=j, **opts)
        no = wave.step_guarded_indexed(*edit, *keep, row_start=0, row_end=1, **opts)
        self.assertFalse(no["accepted"])
        self.assertEqual(no["geometry_gradient"], [0.] * 6)
        self.assertEqual(wave.checkpoint_with_id(), saved)
        direct = st.NativeCausalLmWaveAttention.from_bytes(self.model, *saved)
        all_rows = wave.step_guarded_indexed(*edit, *keep, row_start=0, row_end=5, **opts)
        self.assertEqual((all_rows.pop("row_start"), all_rows.pop("row_end")), (0, 5))
        self.assertEqual(all_rows.pop("geometry_gradient"), full["geometry_gradient"])
        self.assertEqual(all_rows, direct.step_guarded_indexed(*edit, *keep, **opts))
        self.assertTrue(all_rows["accepted"])
        self.assertEqual(wave.checkpoint_with_id(), direct.checkpoint_with_id())

    def test_wave_cache_is_snapshot_bound_and_atomic(self):
        with self.assertRaises(TypeError):
            st.NativeCausalLmWaveContext()
        self.wave.step_windows(IDS, [2, 5], geometry_rate=.25, qkv_rate=.001)
        frozen = st.NativeCausalLmWaveAttention.from_bytes(
            self.model, *self.wave.checkpoint_with_id())
        branch = self.wave.prefill(IDS[:2])
        self.assertIsInstance(branch, st.NativeCausalLmWaveContext)
        self.assertEqual(branch.serving_id, frozen.serving_id)
        self.assertEqual((branch.geometry_steps, branch.qkv_steps), (1, 1))
        self.assertEqual(branch.cache_values, self.qkv.prefill(IDS[:2]).cache_values + 12)
        before = branch.logits_f32le()
        sibling = branch.with_suffix(IDS[2:5])
        self.assertEqual(sibling.token_ids, IDS[:5])
        self.assertEqual(sibling.logits_f32le(), frozen.logits_f32le(IDS[:5], [1, 5]))
        self.wave.step_windows(IDS, [2, 5], geometry_rate=.25, qkv_rate=.001)
        self.assertNotEqual(branch.serving_id, self.wave.serving_id)
        for token in [True, -1, 1.5, 11, 999999999999999999999999999]:
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                branch.append(token)
        for suffix in [[], [3, 11], [True], IDS]:
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                branch.with_suffix(suffix)
        self.assertEqual(branch.token_ids, IDS[:2])
        self.assertEqual(branch.logits_f32le(), before)
        for token in IDS[2:5]:
            self.assertIsNone(branch.append(token))
        self.assertEqual(branch.logits_f32le(), sibling.logits_f32le())
        size = branch.cache_values
        tight = frozen.prefill(IDS[:5], max_cache_values=size)
        self.assertEqual(tight.max_cache_values, size)
        with self.assertRaises(ValueError):
            tight.append(1)
        with self.assertRaises(ValueError):
            frozen.prefill(IDS[:5], max_cache_values=size - 1)
        self.assertEqual(tight.logits_f32le(), sibling.logits_f32le())

    def test_reject_invalid_without_mutation(self):
        checkpoint = self.wave.checkpoint_with_id()
        for field in ("geometry_rate", "qkv_rate", "weight_decay"):
            for value in (1e-50, -1e-50, 1e100):
                options = dict(geometry_rate=1., qkv_rate=.01, weight_decay=.001)
                options[field] = value
                with self.assertRaises(ValueError):
                    self.wave.step_windows(IDS, [2, 5], **options)
                self.assertEqual(self.wave.checkpoint_with_id(), checkpoint)
        for change in ({"geometry_rate": True}, {"qkv_rate": float("nan")},
                       {"labels": [-100] * 10}, {"label_smoothing": True}):
            options = dict(geometry_rate=1., qkv_rate=.01)
            options.update(change)
            with self.assertRaises((ValueError, TypeError)):
                self.wave.step_windows(IDS, [2, 5], **options)
        with self.assertRaises(ValueError):
            st.NativeCausalLmWaveAttention.from_bytes(self.model, checkpoint[0][:-1], checkpoint[1])
        cfg = wave_config()
        cfg["symbols"][0]["id"] = 1
        with self.assertRaises(ValueError):
            st.NativeCausalLmWaveAttention(self.qkv, json.dumps(cfg))
        self.assertEqual(self.wave.checkpoint_with_id(), checkpoint)


if __name__ == "__main__":
    unittest.main()
