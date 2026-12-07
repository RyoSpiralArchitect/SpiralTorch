"""One stored-role proposal per direction and placement on the public fixture."""

import hashlib
import json
import math
import struct
from pathlib import Path
import runpy
import sys
import unittest


ROOT = Path(__file__).resolve().parents[3]
CASES = ROOT / "bindings/st-wasm/tests"
CASE = json.loads((CASES / "native_paired_role_step_case.json").read_bytes())
FIXTURE = CASES / "native_causal_lm_cache_fixture.json"


def check(t):
    api = runpy.run_path(str(ROOT / "examples/learn_keyed_next_token_cue.py"))
    m = api["public_model"]().with_forward_readout_storage("original_packed")
    a, b = [
        m.prepare_token_routed_readout(CASE["site"], ids, **CASE["selector"])
        for ids in CASE["prompts"]
    ]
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

    stored_role = [struct.unpack("<f", struct.pack("<f", 0.1))[0], *role[1:]]
    zero = a.propose_paired_role_step(
        b, shared, stored_role, first, second, gain, site="normalized", max_distance=0
    )
    t.assertEqual(zero["next_role"], stored_role)
    with t.assertRaises((ValueError, TypeError)):
        a.propose_paired_role_step(
            b, shared, role, first, second, gain, site="history", max_distance=True
        )
    return {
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


class PairedRoleStepTest(unittest.TestCase):
    def test_fixed_radius_candidates(self):
        check(self)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--emit-bridge":
        with Path(sys.argv[2]).open("x") as f:
            json.dump(check(unittest.TestCase()), f, allow_nan=False, indent=2)
    else:
        unittest.main()
