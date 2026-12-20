"""Transfer a fitted selector, take a WASM step, then resume on Python."""
import base64
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

from query_geometry_transfer import CASE, NODE, model


def observe(blend, *, update="plain"):
    ids = CASE["windows"]
    if update in ("teaching", "teaching_gram", "log_risk_rms"):
        block = ids + [1,3,2,4,5, 6,3,2,4,7]
        if update == "log_risk_rms":
            loss = blend.expert_log_risk_gradients(
                block, [4, 5], pair_mix=0.5, contrast_mix=0.5, offset=1/256,
            )
        else:
            loss = blend.expert_contrast_gradients(block, [4, 5], pair_mix=0.5, contrast_mix=0.5)
        assert loss.target_tokens == 4 and len(loss.expert_pair_risks) == 6
    else:
        loss = blend.paired_loss_gradients(ids, [2, 5], pair_mix=0.5)
        assert loss.expert_pair_risks is None
    logits, weights = blend.forward(ids[:4], [1, 4], last_only=True)
    cache = blend.prefill(ids[:1], max_cache_values=4096).with_suffix(ids[1:4])
    selected, routes = blend.forward_top1(ids[:4], [1, 4], last_only=True)
    fork = blend.prefill_top1(ids[:1], max_cache_values=4096).with_suffix(ids[1:4])
    guarded, effective = blend.forward_key_margin(ids[:4], [1, 4], last_only=True, retain=0.5)
    retained = blend.prefill_key_margin(ids[:1], max_cache_values=4096, retain=0.5).with_suffix(ids[1:4])
    pairs = [0, 5, 1, 7]
    return loss, {
        "parameters": blend.parameters, "gradient": loss.gradients,
        "moments": loss.feature_mean_squares,
        "gram": loss.feature_gram,
        "teacher": loss.expert_pair_risks,
        "loss": [loss.loss], "weights": weights, "logits": logits,
        "last": cache.last_weights, "cached": cache.next_logits(),
        "scaled": blend.pair_scale_logits(1, logits, pairs, 0.75, 1.25),
        "scaled_cache": blend.pair_scale_logits(1, cache.next_logits(), pairs, 0.75, 1.25),
        "scale_grad": blend.pair_scale_gradients(1, logits, logits[::-1], pairs, 0.75, 1.25),
        "routes": routes, "selected": selected,
        "selected_last": fork.last_weights, "selected_cached": fork.next_logits(),
        "guarded": guarded, "effective": effective,
        "guarded_last": retained.last_weights, "guarded_cached": retained.next_logits(),
    }


def compare(native, other):
    result = {}
    count = len(native["parameters"])
    assert count in (18, 27, 36)
    if native["teacher"] is None:
        assert other["teacher"] is None
    else:
        assert len(native["teacher"]) == len(other["teacher"]) == 6
        errors = [abs(x-y) for x,y in zip(native["teacher"], other["teacher"], strict=True)]
        assert all(v <= 1e-5 for v in errors)
        result["teacher"] = max(errors)
    for k, n in {"parameters": count, "gradient": count, "loss": 1, "weights": 36,
                 "moments": count // 3 - 3,
                 "gram": 3 * (count // 9) ** 2,
                 "logits": 11, "last": 9, "cached": 11,
                 "scaled": 11, "scaled_cache": 11, "scale_grad": 3,
                 "guarded": 11, "effective": 36, "guarded_last": 9, "guarded_cached": 11,
                 "routes": 36, "selected": 11, "selected_last": 9, "selected_cached": 11}.items():
        assert len(native[k]) == len(other[k]) == n
        errors = [abs(x-y) for x, y in zip(native[k], other[k], strict=True)]
        assert all(math.isfinite(x) and x <= 1e-5 for x in errors), (k, errors)
        result[k] = max(errors)
    for d in (native, other):
        assert all(abs(a-b) <= 1e-5 for a,b in zip(d["scaled_cache"], d["scaled"], strict=True))
        assert all(abs(a-b) <= 1e-5 for a,b in zip(d["cached"], d["logits"], strict=True))
        assert all(abs(a-b) <= 1e-5 for a,b in zip(d["selected_cached"], d["selected"], strict=True))
        assert all(abs(a-b) <= 1e-5 for a,b in zip(d["guarded_cached"], d["guarded"], strict=True))
        assert d["guarded_last"] == [x for i in (9, 21, 33) for x in d["effective"][i:i+3]]
        for i in range(0, 36, 3):
            soft = d["weights"][i:i+3]
            peak = max(soft)
            expected = soft if soft.count(peak) > 1 else [float(x == peak) for x in soft]
            assert d["routes"][i:i+3] == expected
            effective = d["effective"][i:i+3]
            assert abs(sum(effective) - 1.) <= 1e-6
            for a, b, v in zip(soft, expected, effective, strict=True):
                assert min(a, b) <= v <= max(a, b)
        assert d["selected_last"] == [x for i in (9, 21, 33) for x in d["routes"][i:i+3]]
    return result


def check_calibration(blend, windows, reply):
    fit = blend.calibrate_pairs(windows, [16, 5], pair_mix=0.5)
    assert fit.choices == reply["choices"] and fit.best_expert == reply["best"]
    stable = fit.block_stability(2)
    assert stable.blocks == reply["blocks"] == 4
    assert stable.agreements == reply["agreements"]
    assert stable.choices == reply["stableChoices"]
    if blend.feature_kind == "radial":
        assert stable.agreements == [4, 0, 4]
        assert stable.choices == [0, 2, 2, 2, 0, 2]
        assert fit.choices == [0, 2, 0, 1, 0, 2]
    errors = {}
    for key in ("features", "risks"):
        errors[key] = max(abs(a - b) for a, b in zip(getattr(fit, key), reply[key], strict=True))
        assert errors[key] <= 1e-5
    for policy, swapped, key in [
        (fit, False, "selected"), (fit, True, "reversed"),
        (stable, False, "stable"), (stable, True, "stableReversed"),
    ]:
        received = reply[key]
        raw = base64.b64decode(received["bytes"], validate=True)
        assert received["pin"] == "sha256:" + hashlib.sha256(raw).hexdigest()
        restored = model().restore_query_blend(raw, received["pin"])
        native = policy.selector(swapped=swapped)
        assert native.uses_key_tilt == restored.uses_key_tilt == blend.uses_key_tilt
        assert native.query_axis == restored.query_axis == blend.query_axis
        if policy is stable:
            expected = fit.selector(swapped=swapped).parameters
            fallback = [-6., 0.] * 3
            fallback[2 * fit.best_expert] = 6.
            for h, count in enumerate(stable.agreements):
                if count != stable.blocks:
                    expected[6*h:6*h+6] = fallback
            assert native.parameters == expected
        errors[key] = compare(observe(native)[1], observe(restored)[1])
    return {"choices": fit.choices, "best": fit.best_expert, "errors": errors,
            "agreements": stable.agreements, "stable_choices": stable.choices}


def main(package):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    base = model()
    controls = {k: CASE[k] for k in ("curvature", "radius", "raw_gain", "decay")}
    gate = base.query_geometry(CASE["layer"], CASE["parameters"], **controls)
    energy = base.query_energy(CASE["layer"], CASE["parameters"], **controls)
    start = gate.with_signed_source_axis(0).blend(
        gate.with_score_basis("signed_tangent"),
        energy.with_score_basis("signed_poincare"), [0.] * 18,
    )
    radial = transfer(package, start)
    radial["key_tilt"] = transfer(package, start.with_key_tilt())
    radial["query_axis"] = transfer(package, start.with_query_axis(0))
    radial["joint"] = transfer(package, start.with_key_residual([0.] * 9))
    radial["magnitude"] = transfer(package, start.with_key_residual([0.] * 9, magnitude_only=True))
    for mode in (start, start.with_key_tilt(), start.with_query_axis(0), start.with_key_residual([0.] * 9),
                 start.with_key_residual([0.] * 9, magnitude_only=True)):
        for update in ("rms", "slope_rms", "teaching", "gram", "teaching_gram", "log_risk_rms"):
            radial[update + "_" + mode.feature_kind] = transfer(package, mode, update=update)
    anchor = start.paired_loss_gradients(CASE["windows"], [2, 5], pair_mix=0.5).step_at_distance(0.125)
    for magnitude in (False, True):
        dual = anchor.with_key_residual([0.] * 9, magnitude_only=magnitude)
        assert dual.without_key_residual().checkpoint_with_id() == anchor.checkpoint_with_id()
        radial["key_only_" + dual.feature_kind] = transfer(package, dual, update="key_only")
    signed = anchor.with_key_residual([0.2, 0.1, -0.3] * 3)
    for square in (False, True):
        branch = signed.with_quadratic_residual([0.] * 9, radius_squared=square)
        for update in ("plain", "rms", "slope_rms", "teaching", "quadratic_only", "gram", "teaching_gram", "log_risk_rms"):
            radial[update + "_" + branch.feature_kind] = transfer(package, branch, update=update)
    print(json.dumps(radial, allow_nan=False))


def transfer(package, start, *, update="plain"):
    def measure(gate):
        return observe(gate, update=update)

    def step(loss):
        if update in ("gram", "teaching_gram"):
            return loss.step_gram_at_distance(0.125, 1/256)
        if update == "quadratic_only":
            result = loss.step_quadratic_residual_at_distance(0.125)
            assert result.without_quadratic_residual().checkpoint_with_id() == anchor
            return result
        if update == "key_only":
            result = loss.step_key_residual_at_distance(0.125)
            assert result.without_key_residual().checkpoint_with_id() == anchor
            return result
        if update == "slope_rms":
            result = loss.step_slope_rms_at_distance(0.125, 1/256)
            raw = loss.step_at_distance(0.125)
            if len(start.parameters) == 18:
                assert result.checkpoint_with_id() == raw.checkpoint_with_id()
            else:
                stride = len(start.parameters) // 9
                assert result.parameters[::stride] == raw.parameters[::stride]
            return result
        if update in ("rms", "log_risk_rms"):
            return loss.step_rms_at_distance(0.125, 1/256)
        assert update in ("plain", "teaching")
        return loss.step_at_distance(0.125)

    if update == "quadratic_only":
        anchor = start.without_quadratic_residual().checkpoint_with_id()
        one = start
    elif update == "key_only":
        anchor = start.without_key_residual().checkpoint_with_id()
        one = start
    else:
        one = start.loss_gradients(CASE["windows"], [2, 5], labels=CASE["labels"]).step_at_distance(0.125)
    assert one.uses_key_tilt == start.uses_key_tilt
    assert one.feature_kind == start.feature_kind
    assert one.query_axis == start.query_axis
    data, pin = one.checkpoint_with_id()
    pairs = [token for i in range(8) for token in (1, 2, 3, i, i, 6, 2, 3, i, i+1)]
    request = {"bytes": base64.b64encode(data).decode("ascii"), "pin": pin, "pairs": pairs,
               "tilt": start.uses_key_tilt, "kind": start.feature_kind,
               "axis": start.query_axis, "update": update}
    reply = json.loads(subprocess.run(
        ["node", str(NODE / "query_blend_transfer.cjs"), str(Path(package).resolve())],
        input=json.dumps(request), text=True, stdout=subprocess.PIPE, timeout=60, check=True,
    ).stdout)
    gradient, before = measure(one)
    two = step(gradient)
    native_grad, after = measure(two)
    raw = base64.b64decode(reply["bytes"], validate=True)
    assert reply["pin"] == "sha256:" + hashlib.sha256(raw).hexdigest() != pin
    returned = model().restore_query_blend(raw, reply["pin"])
    assert returned.uses_key_tilt == two.uses_key_tilt == start.uses_key_tilt
    assert returned.feature_kind == two.feature_kind == start.feature_kind
    assert returned.query_axis == two.query_axis == start.query_axis
    assert returned.checkpoint_with_id() == (raw, reply["pin"])
    if update == "key_only":
        assert returned.without_key_residual().checkpoint_with_id() == anchor
    if update == "quadratic_only":
        assert returned.without_quadratic_residual().checkpoint_with_id() == anchor
    resumed_grad, resumed = measure(returned)
    assert returned.parameters != one.parameters
    if len(start.parameters) == 18:
        calibration = check_calibration(one, pairs, reply["calibration"])
    else:
        assert len(start.parameters) in (27, 36) and reply["calibration"] is None
        calibration = None
    return {
        "calibration": calibration,
        "forward": compare(before, reply["before"]),
        "updated": compare(after, reply["after"]),
        "returned": compare(after, resumed),
        "next": compare(measure(step(native_grad))[1], measure(step(resumed_grad))[1]),
    }


if __name__ == "__main__":
    main(sys.argv[1])
