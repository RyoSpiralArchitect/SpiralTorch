"""Pipe stdout to wave_attention.cjs, then back here with --check.

Run from the checkout root with the matching native extension on PYTHONPATH.
Only the generated tiny test fixture is used; no model downloads.
"""
import base64
import itertools
import json
from pathlib import Path
import runpy
import struct
import sys

import spiraltorch as st

if not __debug__:
    raise RuntimeError("Run without -O: parity assertions must be active")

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
    wave = demo["learner"]()
    scoped = wave.step_guarded_indexed(*edit, *control, heads=[0], geometry_rate=demo["RATE"],
                                       row_start=2, row_end=3)
    assert scoped["accepted"]
    return dict(model=config, weights=base64.b64encode(raw).decode("ascii"),
                config=table, edit=edit, control=control, rate=demo["RATE"], cases=cases,
                scoped=dict(step=scoped, weights=wave.coefficients))


def row_conditions():
    return itertools.product([3, 4], ["repeat", "other"], [.01, .05, .1, .2], [(0, 2), (2, 3), (0, 3)])


def row_cases():
    demo = runpy.run_path("bindings/st-py/examples/native_wave_history.py")
    shape, raw, config = demo["fixture"]()
    cases = []
    for query, protect, rate, (start, end) in row_conditions():
        wave = demo["learner"]()
        edit = [1, 2, query]
        control = [1, 1] if protect == "repeat" else [1, 2, 7 - query]
        report = wave.step_guarded_indexed(edit, 6, 7, control, 6, 7, heads=[0],
                                           geometry_rate=rate, row_start=start, row_end=end)
        cases.append(dict(edit=edit, control=control, rate=rate, start=start, end=end,
                          accepted=report["accepted"], state=snapshot(wave),
                          control_logits=floats(wave.logits_f32le(control, [1, len(control)])),
                          logits=floats(wave.logits_f32le(edit, [1, 3]))))
    return dict(shape=shape, weights=base64.b64encode(raw).decode("ascii"), config=config, cases=cases)


def check_rows(rows):
    shape, raw, _ = runpy.run_path("bindings/st-py/examples/native_wave_history.py")["fixture"]()
    model = st.NativeCausalLm.from_gpt2(shape, st.SafeTensorArchive.from_bytes(raw))
    assert len(rows) == 48
    errors = []
    accepted = 0
    # Do not rely on the outbound checker having run in the same process.
    # Recreate each proposal so a valid checkpoint from a different rate,
    # control or row span cannot pass just by restoring its own readout.
    expected = row_cases()["cases"]
    assert len(expected) == len(rows)
    for (query, protect, rate, span), row, case in zip(row_conditions(), rows, expected):
        assert row["condition"] == [query, protect, rate, *span]
        assert row["edit"] == case["edit"] and row["control"] == case["control"]
        assert row["accepted"] is case["accepted"]
        state = row["state"]
        wave = Wave.from_bytes(model, base64.b64decode(state["bytes"], validate=True), state["id"])
        assert snapshot(wave) == state
        assert isinstance(row["accepted"], bool)
        accepted += int(row["accepted"])
        assert (wave.geometry_steps, wave.qkv_steps) == (int(row["accepted"]), 0)
        reference = case["state"]
        native = Wave.from_bytes(model, base64.b64decode(reference["bytes"], validate=True), reference["id"])
        assert json.loads(wave.config_json()) == json.loads(native.config_json())
        if not case["accepted"]:
            assert state == reference
        for field, scores in [("edit", "logits"), ("control", "control_logits")]:
            ids = case[field]
            logits = floats(wave.logits_f32le(ids, [1, len(ids)]))
            assert len(logits) == len(row[scores]) == len(case[scores]) > 0
            assert all(abs(a - b) < 2e-6 for a, b in zip(logits, case[scores]))
            errors.extend(abs(a - b) for a, b in zip(logits, row[scores]))
        assert len(native.coefficients) == len(wave.coefficients) > 0
        assert all(abs(a - b) < 2e-6 for a, b in zip(native.coefficients, wave.coefficients))
    assert 0 < accepted < len(rows)
    assert all(value < 2e-6 for value in errors)
    return dict(accepted=accepted, rejected=len(rows) - accepted, n=len(errors), max_abs=max(errors))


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
    credit = [wave.indexed_row_gradients(IDS[:5], 10, 7, i, j)["geometry_gradient"]
              for i, j in [(0, 2), (2, 5)]]
    grouped = wave.indexed_partition_gradients(IDS[:5], 10, 7, [2, 5])
    assert grouped["span_geometry_gradients"] == credit[0] + credit[1]
    return dict(cache=cache, credit=credit, partitions=grouped["span_geometry_gradients"], rows=row_cases(),
                model=model_json, weights=base64.b64encode(raw).decode("ascii"), edges=edges, guarded=guard_cases(),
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
    row_stats = check_rows(doc["rows"])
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
    print(json.dumps({"return_max_abs": max(errors), "return_logits": len(logits), "row_pairs": len(doc["rows"]),
                      "state": state["id"], "row_return": row_stats, "wasm": doc["checks"]}))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check(json.load(sys.stdin))
    else:
        print(json.dumps(make(), allow_nan=False))
