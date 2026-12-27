# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read released v0.4.33 weight bytes; never infer a storage order."""

import json
import struct

import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(
    not callable(getattr(getattr(st, "nn", None), "load_json", None)),
    reason="native NN weights are required",
)


@pytest.mark.parametrize("ext", ["json", "bin"])
def test_verify_legacy_weight_layout_before_loading(tmp_path, ext):
    path = tmp_path / f"old.{ext}"
    physical = [0.0, 0.0, 1.0, 0.0]
    if ext == "json":
        weights = {"parameters": {"x": {"rows": 2, "cols": 2, "data": physical}}}
        path.write_text(json.dumps(weights), encoding="utf-8")
        read = st.nn.load_json
    else:
        # bincode 1: map length, name length, name, rows, cols, f32 vector
        path.write_bytes(struct.pack("<QQcQQQ4f", 1, 1, b"x", 2, 2, 4, *physical))
        read = st.nn.load_bincode

    with pytest.raises(RuntimeError, match="verified layout"):
        st.nn.load(path)
    with pytest.raises(RuntimeError, match="missing parameter"):
        st.nn.load(path, legacy_layouts={"y": "row_major"})
    with pytest.raises(ValueError, match="expected row_major"):
        st.nn.load(path, legacy_layouts={"x": {"row_major": None}})
    assert dict(read(None, str(path), legacy_layouts={"x": "row_major"}))["x"].tolist() == [
        [0.0, 0.0], [1.0, 0.0]
    ]
    layouts = {"x": "column_major"}
    state = st.nn.load(path, legacy_layouts=layouts)
    logical = [[0.0, 1.0], [0.0, 0.0]]
    assert dict(state)["x"].tolist() == logical
    current = tmp_path / f"new.{ext}"
    st.nn.save(current, state)
    assert dict(st.nn.load(current))["x"].tolist() == logical
    assert not current.with_suffix(".manifest.json").exists()
    with pytest.raises(RuntimeError, match="cannot override"):
        st.nn.load(current, legacy_layouts=layouts)

    class Module:
        def state_dict(self):
            return state

    module_path = tmp_path / f"module.{ext}"
    st.nn.save(module_path, Module())
    manifest = module_path.with_suffix(".manifest.json")
    assert dict(st.nn.load(manifest))["x"].tolist() == logical


@pytest.mark.parametrize("ext", ["json", "bin"])
def test_legacy_invalid_bias_does_not_replace_weights(tmp_path, ext):
    layer = st.nn.Linear(2, 2, name="x")
    before = {k: v.tolist() for k, v in dict(layer.state_dict()).items()}
    assert set(before) == {"x::weight", "x::bias"}
    tensors = {
        "x::weight": {"rows": 2, "cols": 2, "data": [23.0] * 4},
        "x::bias": {"rows": 2, "cols": 1, "data": [0.0] * 2},
    }
    path = tmp_path / f"wrong-bias.{ext}"
    if ext == "json":
        path.write_text(json.dumps({"parameters": tensors}), encoding="utf-8")
    else:
        payload = bytearray(struct.pack("<Q", len(tensors)))
        for name, value in tensors.items():
            payload.extend(struct.pack("<Q", len(name)) + name.encode("ascii"))
            data = value["data"]
            payload.extend(struct.pack(f"<QQQ{len(data)}f", 2, value["cols"], len(data), *data))
        path.write_bytes(payload)
    layouts = {name: "row_major" for name in tensors}
    with pytest.raises(RuntimeError, match="(?i)shape"):
        st.nn.load(path, layer, legacy_layouts=layouts)
    assert {k: v.tolist() for k, v in dict(layer.state_dict()).items()} == before


def test_chimera_and_manifest_respect_parameter_names(tmp_path):
    weights = {"parameters": {"x": {"rows": 1, "cols": 4, "data": [1, 3, 2, 4]}}}
    (tmp_path / "old.json").write_text(json.dumps(weights), encoding="utf-8")
    manifest = tmp_path / "old.manifest.json"
    manifest.write_text('{"weights":{"path":"old.json"}}', encoding="utf-8")

    class Target:
        def __init__(self):
            self.state = None

        def load_state_dict(self, state):
            self.state = dict(state)

    target = Target()
    with pytest.raises(RuntimeError, match="verified layout"):
        st.nn.load(manifest, target)
    assert target.state is None
    layouts = {"x": {"chimera": {"stripes": 2, "tile": 2}}}
    st.nn.load(manifest, target, legacy_layouts=layouts)
    assert target.state["x"].tolist() == [[1.0, 2.0, 3.0, 4.0]]
