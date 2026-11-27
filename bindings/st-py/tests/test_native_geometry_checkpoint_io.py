"""Installed client: a disk boundary must not change the next native update."""
import base64
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import spiraltorch as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_native_damped_prefix_transport import load_base, MAX_ERROR, PROMPT, SITE

OPTIONS = '{"rotation":"quarter_turn","initial_gate":0,"strength":0.5,"retention":0.75,"learnable_retention":false}'


class CheckpointIOTests(unittest.TestCase):
    def continued(self, attach):
        base = load_base()
        start = getattr(base, attach)(SITE, OPTIONS)

        def update(model, ids, gold):
            g = model.geometry_token_menu_gradients(ids, [7, 8], gold_index=gold, mix=1.)
            return model.step_adaptation_gradient_at_distance(g, mode="geometry", target_l2=1/256)

        middle, _ = update(start, PROMPT, 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "geometry.json"
            identity = st.save_native_geometry(middle, path)
            self.assertEqual(identity, middle.geometry_artifact_id)
            self.assertEqual(path.read_bytes(), middle.geometry_artifact().to_json().encode())
            restored = st.restore_native_geometry(base, path, expected_id=identity)
        expected, ray = update(middle, [6, 3, 4], 1)
        actual, resumed_ray = update(restored, [6, 3, 4], 1)
        self.assertEqual(ray, resumed_ray)
        self.assertNotEqual(identity, actual.geometry_artifact_id)
        self.assertEqual(actual.geometry_artifact().to_json(), expected.geometry_artifact().to_json())
        self.assertEqual(actual.damped_prefix_transport_retention(SITE), start.damped_prefix_transport_retention(SITE))
        self.assertIsNone(base.geometry_artifact_id)
        self.assertEqual(actual.score_token_menu(PROMPT, [7, 8], gold_index=0),
                         expected.score_token_menu(PROMPT, [7, 8], gold_index=0))
        ids = PROMPT + [7]
        full = expected.forward(ids, [1, len(ids)], last_only=True).values()
        cached = st.NativeCausalLmContext(actual, PROMPT).with_suffix([7]).logits().values()
        self.assertEqual(len(cached), len(full))
        self.assertLessEqual(max(abs(a-b) for a,b in zip(full, cached)), MAX_ERROR)

    def test_uniform_continuation(self):
        self.continued("with_damped_prefix_transport")

    def test_keyed_continuation(self):
        self.continued("with_keyed_damped_prefix_transport")

    def test_interrupted_save_does_not_publish_a_partial_checkpoint(self):
        from spiraltorch import native_session_io
        base = load_base()
        model = base.with_damped_prefix_transport(SITE, OPTIONS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"geometry.json"
            with mock.patch.object(native_session_io.os, "fsync", side_effect=OSError("failed sync")):
                with self.assertRaisesRegex(OSError, "failed sync"):
                    st.save_native_geometry(model, path)
            self.assertEqual(list(path.parent.iterdir()), [])
            self.assertEqual(st.save_native_geometry(model, path), model.geometry_artifact_id)

    def test_rejects_wrong_bytes_or_base_without_replacing_files(self):
        self.assertTrue({"save_native_geometry", "restore_native_geometry"}.issubset(st.__all__))
        base = load_base()
        model = base.with_damped_prefix_transport(SITE, OPTIONS)
        fixture = json.loads((HERE.parents[1]/"st-wasm/tests/native_causal_lm_cache_fixture.json").read_bytes())
        config = next(c["config"] for c in fixture["cases"] if c["name"] == "lag/plain")
        other = st.NativeCausalLm.from_gpt2(config, st.SafeTensorArchive.from_bytes(base64.b64decode(fixture["weights"])))
        self.assertNotEqual(other.base_model_identity, base.base_model_identity)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new.json"
            with self.assertRaises(ValueError):
                st.save_native_geometry(base, path)
            self.assertFalse(path.exists())
            identity = st.save_native_geometry(model, path)
            with self.assertRaises(FileExistsError):
                st.save_native_geometry(model, path)
            self.assertEqual(path.read_bytes(), model.geometry_artifact().to_json().encode())
            for m, pin in [(other, identity), (model, identity), (base, "sha256:" + "0"*64)]:
                with self.assertRaises(ValueError):
                    st.restore_native_geometry(m, path, expected_id=pin)
            with path.open("ab") as f:
                f.write(b"\n")
            with self.assertRaises(ValueError):
                st.restore_native_geometry(base, path, expected_id=identity)


if __name__ == "__main__":
    unittest.main()
