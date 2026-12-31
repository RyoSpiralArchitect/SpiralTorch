"""Pipe stdout to wave_attention.cjs, then back here with --check.

Run from the checkout root with the matching native extension on PYTHONPATH.
Only the generated tiny test fixture is used; no model downloads.
"""
import base64
import json
from pathlib import Path
import runpy
import struct
import sys

import spiraltorch as st

fixture = runpy.run_path(str(Path("bindings/st-py/tests/test_native_causal_lm_wave_attention.py")))
IDS = fixture["IDS"]
LABELS = fixture["LABELS"]
Wave = st.NativeCausalLmWaveAttention


def snapshot(model):
    raw, pin = model.checkpoint_with_id()
    return {"bytes": base64.b64encode(raw).decode("ascii"), "id": pin}


def floats(raw):
    return struct.unpack("<%df" % (len(raw) // 4), raw)


def guard_cases():
    demo = runpy.run_path("bindings/st-py/examples/native_wave_head_edit.py")
    config, raw, table = demo["fixture"]()
    edit, control = demo["EDIT"], demo["CONTROL"]
    cases = []
    for heads in ([0, 1], [0], [1]):
        wave = demo["learner"]()
        initial = snapshot(wave)
        step = wave.step_guarded_indexed(*edit, *control, heads=heads, geometry_rate=demo["RATE"])
        assert step["accepted"] == (heads == [0])
        assert (snapshot(wave) == initial) == (not step["accepted"])
        scores = demo["scores"](wave)
        assert [x[0] for x in scores] == ([6, 7] if step["accepted"] else [7, 7])
        cases.append(dict(step=step, scores=scores, weights=wave.coefficients))
    return dict(model=config, weights=base64.b64encode(raw).decode("ascii"),
                config=table, edit=edit, control=control, rate=demo["RATE"], cases=cases)


def make():
    model = st.NativeCausalLm.from_gpt2(*fixture["fixture"]())
    qkv = st.NativeCausalLmQkvAdamW(model, 0)
    qkv.step_windows(IDS, [2, 5], learning_rate=.005)
    config = json.dumps(fixture["wave_config"]())
    coeffs = [.125, -.25, .375, -.25, .125, 0.]
    wave = Wave(qkv, config, coefficients=coeffs)
    initial = snapshot(wave)
    g = wave.gradients(IDS, [2, 5], labels=LABELS, label_smoothing=.05)
    report = wave.step_windows(IDS, [2, 5], labels=LABELS, label_smoothing=.05,
                               geometry_rate=.25, qkv_rate=.001, weight_decay=.01)
    donor = Wave.from_bytes(model, *wave.checkpoint_with_id())
    probe = donor.probe_atlas(IDS[:5], 10, 7)
    indexed = donor.indexed_gradients(IDS[:5], 10, 7)
    paired = donor.step_indexed(IDS[:5], 10, 7, geometry_rate=2., qkv_rate=.001, weight_decay=.01)
    model_json, raw = fixture["fixture"](raw_weights=True)
    pieces = ["A", "\u3042", "\U0001f303", "st"]
    encoding = st.LanguageWaveEncoder(-1., .55).encode_causal_pieces(pieces, 3)
    edges = []
    for gap in (103, 104, 800):
        meta, data = fixture["fixture"](constant_logits=[gap] + [0.] * 10, raw_weights=True)
        edges.append(dict(gap=gap, config=meta, weights=base64.b64encode(data).decode("ascii")))
    prefix = wave.prefill(IDS[:2])
    branch = prefix.with_suffix(IDS[2:5])
    assert branch.logits_f32le() == wave.logits_f32le(IDS[:5], [1, 5])
    probe_suffix = prefix.probe_suffix_atlas(IDS[2:5], 10, 7)
    cache = dict(serving=wave.serving_id, size=prefix.cache_values,
                 suffix=json.loads(probe_suffix.report_json()),
                 suffix_frame=json.loads(probe_suffix.frame_json(3.)),
                 steps=[prefix.geometry_steps, prefix.qkv_steps], last=floats(branch.logits_f32le()))
    return dict(cache=cache, model=model_json, weights=base64.b64encode(raw).decode("ascii"), edges=edges, guarded=guard_cases(),
                ids=IDS, labels=LABELS, config=config, coeffs=coeffs, pieces=pieces,
                encoding=floats(encoding.to_f32le_bytes()), qkv=snapshot(qkv),
                initial=initial, trained=snapshot(wave), report=report,
                logits=floats(wave.logits_f32le(IDS, [2, 5], last_only=False)),
                qkv_gradient=floats(g["qkv_gradient_f32le"]),
                geometry=g["geometry_gradient"],
                atlas=json.loads(probe.report_json()), frame=json.loads(probe.frame_json(3.)),
                binary=paired, binary_geometry=indexed["geometry_gradient"],
                binary_qkv=floats(indexed["qkv_gradient_f32le"]),
                binary_logits=floats(donor.logits_f32le(IDS, [2, 5], last_only=False)))


def check(doc):
    demo = runpy.run_path("bindings/st-py/examples/native_wave_head_edit.py")
    config, raw, _ = demo["fixture"]()
    tiny = st.NativeCausalLm.from_gpt2(config, st.SafeTensorArchive.from_bytes(raw))
    change = doc["guarded"]
    chosen = Wave.from_bytes(tiny, base64.b64decode(change["bytes"], validate=True), change["id"])
    assert snapshot(chosen) == change
    assert (chosen.geometry_steps, chosen.qkv_steps) == (1, 0)
    assert [row[0] for row in demo["scores"](chosen)] == [6, 7]
    model = st.NativeCausalLm.from_gpt2(*fixture["fixture"]())
    state = doc["state"]
    wave = Wave.from_bytes(model, base64.b64decode(state["bytes"], validate=True), state["id"])
    assert snapshot(wave) == state
    assert (wave.geometry_steps, wave.qkv_steps) == (2, 3)
    received = doc["indexed"]
    restored = Wave.from_bytes(model, base64.b64decode(received["bytes"], validate=True), received["id"])
    assert snapshot(restored) == received
    assert (restored.geometry_steps, restored.qkv_steps) == (2, 3)
    again = floats(restored.logits_f32le(IDS[:5], [1, 5]))
    assert len(again) == len(doc["indexed_logits"]) == 11
    assert all(abs(a - b) < 2e-6 for a, b in zip(again, doc["indexed_logits"]))
    logits = floats(wave.logits_f32le(IDS, [2, 5], last_only=False))
    assert len(logits) == len(doc["logits"]) == 110
    errors = [abs(a - b) for a, b in zip(logits, doc["logits"])]
    assert all(x < 2e-6 for x in errors)
    print(json.dumps({"return_max_abs": max(errors), "return_logits": len(logits),
                      "state": state["id"], "wasm": doc["checks"]}))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check(json.load(sys.stdin))
    else:
        print(json.dumps(make(), allow_nan=False))
