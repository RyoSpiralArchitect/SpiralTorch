"""Compare the two-block WASM instrument with the native Python binding.

Pipe the JSON from wave_memory.mjs to this script from the repository root.
Both languages use in-memory weights. No pre-trained models are loaded.
"""
import hashlib
import itertools
import json
import math
import runpy
import sys

if not __debug__:
    raise RuntimeError("Run without -O: all parity assertions must be active")

example = runpy.run_path("bindings/st-py/examples/native_wave_history.py")
data = json.load(sys.stdin)
shape, weights, config = example["fixture"]()
assert json.loads(shape) == data["shape"] and json.loads(config) == data["config"]
assert hashlib.sha256(weights).hexdigest() == data["sha"]
spans = {"history": (0, 2), "question": (2, 3), "all": (0, 3)}
expected = set(itertools.product([3, 4], ["repeat", "other"], [.01, .05, .1, .2], spans))
errors = []


def compare(x, y):
    if isinstance(x, list):
        assert len(x) == len(y)
        for a, b in zip(x, y):
            compare(a, b)
    elif isinstance(x, dict):
        assert x.keys() == y.keys()
        for key in x:
            compare(x[key], y[key])
    elif isinstance(x, float):
        assert not isinstance(y, bool) and math.isfinite(y) and abs(x - y) < 2e-6
        errors.append(abs(x - y))
    else:
        assert type(x) is type(y) and x == y


for case in data["cases"]:
    query, protect, rate, span = (case[k] for k in ("query", "protect", "rate", "span"))
    expected.remove((query, protect, rate, span))
    wave = example["learner"]()
    saved = wave.checkpoint_with_id()
    edit = [1, 2, query]
    control = [1, 1] if protect == "repeat" else [1, 2, 7 - query]
    for key, rows in spans.items():
        grad = wave.indexed_row_gradients(edit, 6, 7, *rows)
        compare(grad["geometry_gradient"], case["gradients"][key])
    i, j = spans[span]
    decision = wave.step_guarded_indexed(edit, 6, 7, control, 6, 7, heads=[0],
                                         geometry_rate=rate, row_start=i, row_end=j)
    compare(decision, case["decision"])
    compare(wave.coefficients, case["coefficients"])
    assert (saved == wave.checkpoint_with_id()) == case["sameCheckpoint"]
    assert (wave.geometry_steps, wave.qkv_steps) == (case["geometrySteps"], case["qkvSteps"])
    prefix = wave.prefill([1, 2])
    assert len(case["reads"]) == 2
    for q, read in enumerate(case["reads"], 3):
        whole = json.loads(wave.probe_atlas([1, 2, q], 6, 7).report_json())["arms"]
        suffix = json.loads(prefix.probe_suffix_atlas([q], 6, 7).report_json())["arms"]
        for arms in (whole, suffix):
            assert [a["mask"] for a in arms] == list(range(8))
        contrast = whole[-1]["contrast"]
        compare(dict(query=q, greedy=contrast["greedy_id"], gap=contrast["target_minus_alternative"],
                     whole=whole[-1]["margin_from_zero"], suffix=suffix[-1]["margin_from_zero"],
                     maxSuffixDistance=max(a["fisher_rao_from_zero"] for a in suffix),
                     wholeMargins=[a["margin_from_zero"] for a in whole],
                     suffixMargins=[a["margin_from_zero"] for a in suffix]), read)
assert not expected
print(json.dumps(dict(weights=data["sha"], conditions=len(data["cases"]),
                      scalars=len(errors), max_abs=max(errors))))
