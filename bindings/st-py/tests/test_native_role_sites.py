"""The label-free forward and labeled derivative must use the same frozen prefix."""

import argparse
import json
import math
from pathlib import Path
import runpy
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
CASE = ROOT / "bindings/st-wasm/tests/native_role_site_case.json"


def require_role_site_api():
    from spiraltorch import NativeCausalLmKeyedReadout

    for name in ("role_cue_logits_at", "role_cue_margin_gradient_at"):
        if not callable(getattr(NativeCausalLmKeyedReadout, name, None)):
            raise RuntimeError("wheel has no role-site method: " + name)


def check(t):
    require_role_site_api()
    case = json.loads(CASE.read_bytes())
    api = runpy.run_path(str(ROOT / "examples/learn_keyed_next_token_cue.py"))
    m = api["public_model"]()
    t.assertEqual(
        (m.base_model_identity, m.geometry_artifact_id),
        (case["base_id"], case["geometry_id"]),
    )
    p = m.prepare_token_routed_readout(
        case["site"], case["prompt"], max_cache_values=case["cap"], **case["selector"]
    )
    b, d, gain = case["shared"], case["role"], case["gain"]
    i, j = case["tokens"]
    zero = [0.0] * p.width
    origin = p.role_cue_logits(b, zero, gain)
    t.assertEqual((p.width, len(origin)), (case["width"], case["vocabulary"]))
    selector = case["selector"]
    t.assertEqual(
        p.cue_route,
        dict(
            selector,
            observed_id=case["prompt"][selector["position"]],
            scale=case["expected_route_scale"],
        ),
    )
    sites = {}
    for site in ("history", "residual", "normalized"):
        t.assertEqual(origin, p.role_cue_logits_at(b, zero, gain, site=site))

        def gap(v):
            z = p.role_cue_logits_at(b, v, gain, site=site)
            return z[i] - z[j]

        g = p.role_cue_margin_gradient_at(b, d, i, j, gain, site=site)
        z = p.role_cue_logits_at(b, d, gain, site=site)
        t.assertEqual(
            (g["site"], g["tokens"], g["logits"]), (site, [i, j], [z[i], z[j]])
        )
        t.assertEqual(g["margin"], z[i] - z[j])
        for v in (g["role_gradient"], g["shared_gradient"]):
            t.assertEqual(len(v), p.width)
            t.assertTrue(all(map(math.isfinite, v)))
        h = 1.0 / 512
        for k, gradient in enumerate(g["role_gradient"]):
            plus, minus = d.copy(), d.copy()
            plus[k] += h
            minus[k] -= h
            fd = (gap(plus) - gap(minus)) / (2 * h)
            t.assertTrue(
                math.isclose(fd, gradient, abs_tol=3e-5, rel_tol=0.004),
                (site, k, fd, gradient),
            )
        if site == "history":
            old = p.propose_role_cue_margin(
                b, d, i, j, gain, target_margin=0.0, max_distance=0.0
            )
            t.assertEqual(g["role_gradient"], old["role_gradient"])
        with t.assertRaises((ValueError, TypeError)):
            p.role_cue_logits_at(b, d + [0.0], gain, site=site)
        sites[site] = dict(logits=z, gradient=g)
    with t.assertRaises((ValueError, TypeError)):
        p.role_cue_logits_at(b, d, gain, site="output")
    t.assertEqual(origin, p.role_cue_logits(b, zero, gain))
    return dict(
        schema="spiraltorch.role_site_exchange.v1",
        client="python",
        arithmetic=dict(attention_exp=m.host_attention_exp, gelu_tanh=m.host_gelu_tanh),
        case=case,
        base_id=m.base_model_identity,
        geometry_id=m.geometry_artifact_id,
        route=p.cue_route,
        neutral=origin,
        sites=sites,
    )


class TestRoleSites(unittest.TestCase):
    def test_public_paths_and_pullbacks(self):
        check(self)


if __name__ == "__main__":
    if "--emit-bridge" not in sys.argv:
        unittest.main()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--emit-bridge", type=Path, required=True)
        with parser.parse_args().emit_bridge.open("x") as f:
            json.dump(check(unittest.TestCase()), f, sort_keys=True, allow_nan=False)
