"""Shared artificial GPT-2 output head: pinned file to a real geometry step and KV readout."""
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import spiraltorch as st


def fixture():
    p = Path(__file__).resolve().parents[2] / "st-wasm/tests/native_causal_lm_fixture.json"
    case, = [c for c in json.loads(p.read_bytes())["cases"] if any(s["name"] == "accept" for s in c["steps"])]
    assert json.loads(case["config"])["tie_word_embeddings"] is False
    raw = base64.b64decode(case["weights"], validate=True)
    return case, raw, "sha256:" + hashlib.sha256(raw).hexdigest()


def words(values):
    return list(struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values)))


def geometry_steps(base, case):
    assert base.base_model_identity == case["base_id"]
    art = st.GeometryAdapterArtifact.from_json(case["geometry"], case["origin_id"], case["base_id"])
    origin = base.with_geometry(art)
    results = []
    for s in case["steps"]:
        after, r = origin.step_declared_set_geometry_at_distance(
            [2, 0], [1, 2], contrasts=[(1, 0, [1])], target_l2=s["distance"])
        accepted = s["name"] == "accept"
        assert r["accepted"] is accepted and after.base_model_identity == base.base_model_identity
        assert (after.geometry_artifact_id != art.artifact_id) == accepted
        cache = st.NativeCausalLmContext(after, [2], max_cache_values=128)
        logits = cache.logits().values()
        assert max(abs(a-b) for a,b in zip(logits,s["logits"],strict=True)) < 2e-6
        suffix = cache.with_suffix([1, 0])
        assert suffix.geometry_artifact_id == after.geometry_artifact_id
        assert words(suffix.logits().values()) == words(after.forward([2, 1, 0], [1, 3], last_only=True).values())
        results.append(dict(name=s["name"], accepted=accepted, geometry_id=after.geometry_artifact_id,
                            prompt_words=words(logits), suffix_words=words(suffix.logits().values())))
    assert [z["name"] for z in results] == ["accept", "finite_reject"]
    return results


def file_bridge():
    case, raw, pin = fixture()
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "untied.safetensors"
        path.write_bytes(raw)
        events = []
        model = st.NativeCausalLm.from_gpt2_file(case["config"], path, expected_archive_id=pin, progress=events.append)
    assert events[-1].phase == "ready" and events[-1].bytes_read == len(raw)
    assert events[-1].tensors_prepared == events[-1].total_tensors
    owned = st.NativeCausalLm.from_gpt2(case["config"], st.SafeTensorArchive.from_bytes(raw))
    steps = geometry_steps(model, case)
    assert steps == geometry_steps(owned, case)
    return dict(base_id=model.base_model_identity, archive_bytes=len(raw),
                tensors=events[-1].tensors_prepared, steps=steps)


class UntiedImportTests(unittest.TestCase):
    def test_pinned_file_geometry_and_cache(self):
        file_bridge()

    def test_pin_and_budget_fail_before_publication(self):
        case, raw, pin = fixture()
        n, = struct.unpack_from("<Q", raw)
        header = json.loads(raw[8:8+n])
        count = sum(math.prod(v["shape"]) for k, v in header.items() if k != "__metadata__")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "untied.safetensors"
            path.write_bytes(raw)
            for expected, limit, error, phase, size in [
                (pin, count-1, "parameters exceed budget", "header", 8+n),
                ("sha256:"+"0"*64, count, "pinned archive identity", "tensors", len(raw)),
            ]:
                with self.subTest(error=error):
                    events = []
                    with self.assertRaisesRegex(ValueError, error):
                        st.NativeCausalLm.from_gpt2_file(case["config"], path, expected_archive_id=expected,
                                                         max_parameter_elements=limit, progress=events.append)
                    self.assertEqual((events[-1].phase, events[-1].bytes_read), (phase, size))
                    self.assertFalse(any(p.phase in ("assembly", "ready") for p in events))


if __name__ == "__main__":
    if sys.argv[1:] == ["--bridge-json"]:
        print(json.dumps(file_bridge()))
    else:
        unittest.main()
