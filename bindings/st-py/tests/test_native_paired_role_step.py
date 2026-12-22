"""One stored-role proposal per direction and placement on the public fixture."""

import hashlib
import json
import math
import os
import struct
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
CASES = ROOT / "bindings/st-wasm/tests"
CASE = json.loads((CASES / "native_paired_role_step_case.json").read_bytes())
FIXTURE = CASES / "native_causal_lm_cache_fixture.json"


def check_position_axes(t, pairs, expected, shared, role, gain):
    # For this fixture the stored displacement is exactly representable in f32.
    delta = [y - x for x, y in zip(role, expected["trial"])]
    for (a, b, i, j), sign in pairs:
        axis = [sign * x for x in expected["axis"]]
        gradient = list(struct.unpack("<3f", struct.pack("<3f", *axis)))
        for view, first, second, scale in ((a, i, j, sign), (b, j, i, -sign)):
            contrast = view.normalized_role_contrast(delta, first, second)
            t.assertEqual(contrast["route_scale"], scale)
            t.assertEqual(contrast["axis"], axis)
            t.assertEqual(
                contrast["predicted_margin_change"], sign * expected["linear_gain"]
            )
            actual = view.role_cue_margin_gradient_at(
                shared, role, first, second, gain, site="normalized"
            )
            t.assertEqual(actual["role_gradient"], gradient)


def check_residual_tradeoff(t, policies):
    # At the normalized site even a mistaken alias can pass on this fixture.
    common, raw, weakest = (policies[k] for k in ("common", "raw_maximin", "weakest"))
    distances = [p["trial_distance"] for p in (common, raw, weakest)]
    t.assertGreater(min(distances), 0)
    t.assertLessEqual(
        max(distances) - min(distances),
        CASE["max_distance"] * CASE["distance_match_relative"],
    )
    t.assertEqual(common["status"], "accepted")
    t.assertEqual(raw["status"], "accepted")
    t.assertEqual(weakest["status"], "would_regress")
    t.assertGreater(min(raw["margin_gains"]), min(common["margin_gains"]))
    t.assertLess(max(raw["margin_gains"]), max(common["margin_gains"]))


def check_banks(t, a, b, guard_case, prepare, residual):
    from spiraltorch import (
        propose_paired_role_bank_step,
        propose_paired_role_common_step,
    )

    i, j = CASE["tokens"]
    pair, opposite = (a, b, i, j), (a, b, j, i)
    role = guard_case["origin_role"]
    t.assertEqual(struct.pack("<3f", *role), struct.pack("<3f", -0.0, *CASE["role"][1:]))
    args = (CASE["shared"], role, CASE["gain"])
    options = dict(site="normalized", max_distance=CASE["max_distance"])
    same = [pair, pair]
    # Match the single-pair origin here, not the signed-zero veto control.
    for direction, single in residual.items():
        bank = propose_paired_role_bank_step(
            same,
            1,
            CASE["shared"],
            CASE["role"],
            CASE["gain"],
            site="residual",
            max_distance=CASE["max_distance"],
            direction=direction,
        )
        t.assertEqual(bank["primary_status"], single["status"])
        accepted = single["status"] == "accepted"
        t.assertEqual(bank["status"], "accepted" if accepted else "primary_refused")
        t.assertEqual(
            [c["pair_index"] for c in bank["checks"]], [0, 1] if accepted else [1]
        )
        for key in ("direction", "trial_distance", "next_role"):
            t.assertEqual(bank[key], single[key])
        for check in bank["checks"]:
            for key in ("before_logits", "trial_logits", "margin_gains"):
                t.assertEqual(check[key], single[key])
    opposed = [pair, opposite]
    c, d = prepare(guard_case)
    guard = (c, d, *guard_case["tokens"])
    distinct = [pair, guard]
    skew = [pair, pair, pair, guard]
    control = guard_case["position_control"]
    x, y = prepare(control)
    u, v = prepare(control, position=control["position"])
    fixed = [pair, (x, y, i, j)]
    routed = [pair, (u, v, i, j)]
    local = dict(options, route_policy="pair_local")
    for rows, opts in (
        (routed, options),  # Bank-wide by default.
        ([pair, (u, y, i, j)], local),  # Mixed selectors within a pair.
        (same, dict(options, route_policy="lane_local")),
    ):
        with t.assertRaises(ValueError):
            propose_paired_role_bank_step(rows, 0, *args, **opts)
        with t.assertRaises(ValueError):
            propose_paired_role_common_step(rows, *args, **opts)
    reports = {
        "accepted": propose_paired_role_bank_step(same, 1, *args, **options),
        "maximin": propose_paired_role_bank_step(
            same, 1, *args, direction="raw_maximin", **options
        ),
        "veto": propose_paired_role_bank_step(opposed, 0, *args, **options),
        "stationary": propose_paired_role_bank_step(
            same, 1, *args, site="normalized", max_distance=0
        ),
        "joint": propose_paired_role_common_step(same, *args, **options),
        "opposed": propose_paired_role_common_step(opposed, *args, **options),
        "protected": propose_paired_role_bank_step(distinct, 0, *args, **options),
        "balanced": propose_paired_role_common_step(distinct, *args, **options),
        "skew": propose_paired_role_common_step(skew, *args, **options),
        "fixed_guard": propose_paired_role_bank_step(fixed, 0, *args, **options),
        "fixed_joint": propose_paired_role_common_step(fixed, *args, **options),
        "routed_guard": propose_paired_role_bank_step(routed, 0, *args, **local),
        "routed_joint": propose_paired_role_common_step(routed, *args, **local),
    }
    t.assertEqual(reports["accepted"]["status"], "accepted")
    t.assertEqual(reports["maximin"]["direction"], "raw_maximin")
    t.assertEqual(reports["veto"]["primary_status"], "accepted")
    t.assertEqual(reports["veto"]["status"], "bank_would_regress")
    t.assertEqual(reports["stationary"]["status"], "primary_refused")
    t.assertEqual([c["pair_index"] for c in reports["stationary"]["checks"]], [1])
    t.assertEqual(reports["joint"]["status"], "accepted")
    t.assertEqual(reports["opposed"]["status"], "hull_near_origin")
    primary = reports["protected"]
    t.assertEqual(primary["status"], "bank_would_regress")
    t.assertEqual(primary["primary_status"], "accepted")
    t.assertEqual(primary["checks"][0], reports["accepted"]["checks"][0])
    t.assertEqual(primary["trial_distance"], reports["accepted"]["trial_distance"])
    t.assertTrue(all(g < 0 for g in primary["checks"][1]["margin_gains"]))
    t.assertGreater(reports["skew"]["search_steps"], 0)
    t.assertEqual(reports["fixed_guard"]["status"], "bank_would_regress")
    t.assertEqual(reports["fixed_joint"]["status"], "hull_near_origin")
    # Hold the markers fixed and change only admission. It cannot change a vote.
    for name, report in (
        ("fixed_guard", propose_paired_role_bank_step(fixed, 0, *args, **local)),
        ("fixed_joint", propose_paired_role_common_step(fixed, *args, **local)),
    ):
        t.assertEqual(
            json.dumps(reports[name], sort_keys=True, allow_nan=False),
            json.dumps(report, sort_keys=True, allow_nan=False),
        )
    expected = control["normalized"]
    for name in ("accepted", "joint", "routed_guard", "routed_joint"):
        t.assertEqual(reports[name]["next_role"], expected["trial"])
    check_position_axes(t, [(pair, 1), (fixed[1], -1), (routed[1], 1)], expected, *args)

    def score(contrast, vector):
        left, right, first, second = contrast
        x, y = [
            r.role_cue_logits_at(
                CASE["shared"], vector, CASE["gain"], site="normalized"
            )
            for r in (left, right)
        ]
        return [[x[first], x[second]], [y[second], y[first]]]

    # The veto retains the origin. Its trial is the accepted primary-only role.
    for name, rows in (
        ("protected", distinct),
        ("balanced", distinct),
        ("skew", skew),
        ("fixed_guard", fixed),
        ("routed_guard", routed),
        ("routed_joint", routed),
    ):
        report = reports[name]
        vetoed = name in ("protected", "fixed_guard")
        if vetoed:
            trial = reports["accepted"]["next_role"]
        else:
            t.assertEqual(report["status"], "accepted")
            if name != "routed_guard":
                t.assertEqual(report["active_lanes"], 2 * len(rows))
                t.assertGreater(report["min_direction_cosine"], 0.5)
            trial = report["next_role"]
        t.assertTrue(0 < report["trial_distance"] <= CASE["max_distance"])
        t.assertEqual(len(report["checks"]), len(rows))
        for k, (row, check) in enumerate(zip(rows, report["checks"])):
            t.assertEqual(check["pair_index"], k)
            t.assertEqual(check["tokens"], list(row[2:]))
            before, after = score(row, role), score(row, trial)
            t.assertEqual(check["before_logits"], before)
            t.assertEqual(check["trial_logits"], after)
            gains = [math.fsum((v, -w, -x, y)) for (x, y), (v, w) in zip(before, after)]
            t.assertEqual(check["margin_gains"], gains)
            if vetoed and k != 0:
                t.assertLess(max(gains), 0)
            else:
                t.assertGreater(min(gains), 0)
    for report in reports.values():
        if report["status"] != "accepted":
            t.assertEqual(
                struct.pack("<3f", *report["next_role"]), struct.pack("<3f", *role)
            )

    # The primary is the second occurrence, not the first distinct row.
    def replay(rows):
        return (
            propose_paired_role_bank_step(rows, 2, *args, **options),
            propose_paired_role_bank_step(
                rows, 2, *args, site="normalized", max_distance=0
            ),
            propose_paired_role_common_step(rows, *args, **options),
        )

    repeated = replay([pair, guard, pair, pair])
    separate = replay([pair, guard, (*prepare(CASE), i, j), (*prepare(CASE), i, j)])
    # Python numeric equality alone would miss a change from -0.0 to +0.0.
    t.assertEqual(
        json.dumps(repeated, sort_keys=True, allow_nan=False),
        json.dumps(separate, sort_keys=True, allow_nan=False),
    )
    veto, refused, joint = repeated
    t.assertEqual(veto["status"], "bank_would_regress")
    t.assertEqual(refused["status"], "primary_refused")
    t.assertEqual(joint["status"], "accepted")
    t.assertEqual(joint["active_lanes"], 8)
    t.assertEqual(veto["primary_index"], 2)
    t.assertEqual(refused["primary_index"], 2)
    t.assertEqual([row["pair_index"] for row in refused["checks"]], [2])
    for report in (veto, joint):
        t.assertEqual([row["pair_index"] for row in report["checks"]], [0, 1, 2, 3])
        t.assertEqual(
            [row["tokens"] for row in report["checks"]],
            [CASE["tokens"], guard_case["tokens"], CASE["tokens"], CASE["tokens"]],
        )
    reports.update(repeated_veto=veto, repeated_refused=refused, repeated_joint=joint)
    return reports


def check(t, *, banks=False):
    api = runpy.run_path(str(ROOT / "examples/learn_keyed_next_token_cue.py"))
    readout = CASE["readout"]
    m = api["public_model"]().with_forward_readout_storage(readout["storage"])
    t.assertEqual(m.forward_readout_storage, readout["storage"])
    t.assertEqual(m.readout_accumulator, readout["accumulator"])

    def prepare(spec, *, position=CASE["selector"]["position"]):
        selector = dict(CASE["selector"], position=position)
        return [
            m.prepare_token_routed_readout(
                CASE["site"],
                ids,
                max_cache_values=readout["max_cache_values"],
                **selector,
            )
            for ids in spec["prompts"]
        ]

    a, b = prepare(CASE)
    role, shared, gain = (CASE[k] for k in ("role", "shared", "gain"))
    first, second = CASE["tokens"]
    cap = CASE["max_distance"]
    sites = {}

    def logits(v, site):
        x, y = [r.role_cue_logits_at(shared, v, gain, site=site) for r in (a, b)]
        return [[x[first], x[second]], [y[second], y[first]]]

    for site in ("history", "residual", "normalized"):
        before = logits(role, site)
        policies = {}
        for direction in ("common", "weakest", "raw_maximin"):
            p = a.propose_paired_role_step(
                b,
                shared,
                role,
                first,
                second,
                gain,
                site=site,
                max_distance=cap,
                direction=direction,
            )
            t.assertEqual(p["before_logits"], before)
            t.assertEqual(p["tokens"], CASE["tokens"])
            t.assertEqual(
                (p["site"], p["direction"], p["max_distance"]), (site, direction, cap)
            )
            t.assertTrue(0 <= p["trial_distance"] <= cap)
            if site == "normalized":
                t.assertGreater(p["trial_distance"], 0)
                t.assertIsNotNone(p["trial_logits"])
            if p["trial_logits"] is None:
                t.assertIsNone(p["margin_gains"])
                t.assertEqual(p["trial_distance"], 0)
                t.assertIn(p["status"], ("rounded_to_origin", "no_direction"))
            else:
                gains = [
                    math.fsum((c, -d, -x, y))
                    for [x, y], [c, d] in zip(before, p["trial_logits"])
                ]
                t.assertEqual(p["margin_gains"], gains)
                expected = (
                    "would_regress"
                    if min(gains) < 0
                    else "accepted"
                    if max(gains) > 0
                    else "no_measured_gain"
                )
                t.assertEqual(p["status"], expected)
            if p["status"] == "accepted":
                t.assertEqual(logits(p["next_role"], site), p["trial_logits"])
                t.assertLessEqual(math.dist(role, p["next_role"]), cap)
            else:
                t.assertEqual(p["next_role"], role)
            policies[direction] = p
        sites[site] = policies

    # Require distinct behavior on this fixture even without portable kernels
    # or the optional bank comparison. No particular logit bits are required.
    check_residual_tradeoff(t, sites["residual"])
    stored_role = [struct.unpack("<f", struct.pack("<f", 0.1))[0], *role[1:]]
    zero = a.propose_paired_role_step(
        b, shared, stored_role, first, second, gain, site="normalized", max_distance=0
    )
    t.assertEqual(zero["next_role"], stored_role)
    with t.assertRaises((ValueError, TypeError)):
        a.propose_paired_role_step(
            b, shared, role, first, second, gain, site="history", max_distance=True
        )
    result = {
        "schema": "spiraltorch.paired_role_step_fixture.v1",
        "client": "python",
        "profile": {
            "arithmetic": [m.host_attention_exp, m.host_gelu_tanh],
            "base_id": m.base_model_identity,
            "geometry_id": m.geometry_artifact_id,
            "fixture_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        },
        "case": CASE,
        "sites": sites,
    }
    if banks:
        result["schema"] = "spiraltorch.paired_role_step_fixture.v2"
        result["profile"]["storage"] = m.forward_readout_storage
        result["profile"]["accumulator"] = m.readout_accumulator
        guard = json.loads((CASES / "native_paired_role_guard_case.json").read_bytes())
        result["guard_case"] = guard
        result["banks"] = check_banks(t, a, b, guard, prepare, sites["residual"])
    return result


def emit_bridge(output, *, banks):
    if os.path.lexists(output):
        raise FileExistsError(output)
    receipt = check(unittest.TestCase(), banks=banks)
    if banks and receipt["profile"]["arithmetic"] != receipt["guard_case"]["arithmetic"]:
        raise SystemExit("bank comparison requires portable arithmetic")
    # Keep exclusive creation even if the destination appeared during the check.
    with output.open("x") as f:
        json.dump(receipt, f, allow_nan=False, indent=2)


class PairedRoleStepTest(unittest.TestCase):
    def test_existing_receipt_stops_before_model_setup(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "existing.json"
            path.touch()
            with patch.object(runpy, "run_path") as setup:
                for banks in (False, True):
                    with self.assertRaises(FileExistsError):
                        emit_bridge(path, banks=banks)
                setup.assert_not_called()

    def test_fixed_radius_candidates(self):
        check(self, banks=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--emit-bridge"] and len(sys.argv) >= 3:
        if sys.argv[3:] not in ([], ["--banks"]):
            raise SystemExit("expected --emit-bridge NEW-RESULT.json [--banks]")
        emit_bridge(Path(sys.argv[2]), banks=bool(sys.argv[3:]))
    else:
        unittest.main()
