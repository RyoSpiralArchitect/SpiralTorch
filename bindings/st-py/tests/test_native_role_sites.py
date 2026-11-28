"""The label-free forward and labeled derivative must use the same frozen prefix."""

import argparse
import base64
from fractions import Fraction
import json
import math
from pathlib import Path
import runpy
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
CASE = ROOT / "bindings/st-wasm/tests/native_role_site_case.json"
WITNESS = CASE.with_name("native_normalized_role_witness.json")


def public_head_pair(case):
    fixture = json.loads(CASE.with_name("native_causal_lm_cache_fixture.json").read_bytes())
    cfg = json.loads(next(x["config"] for x in fixture["cases"] if x["name"] == "ordinary/plain"))
    data = base64.b64decode(fixture["weights"], validate=True)
    start = 8 + struct.unpack_from("<Q", data)[0]
    header = json.loads(data[8:start])
    name = "wte.weight" if cfg.get("tie_word_embeddings", True) else "lm_head.weight"
    entry, w = header[name], case["width"]
    if entry["dtype"] != "F32" or entry["shape"] != [case["vocabulary"], w]:
        raise ValueError("unexpected public output weight format")
    offset = start + entry["data_offsets"][0]
    return [struct.unpack_from(f"<{w}f", data, offset + 4 * w * i) for i in case["tokens"]]


def require_role_site_api(with_contrast=False):
    from spiraltorch import NativeCausalLmKeyedReadout

    extra = ("normalized_role_contrast",) if with_contrast else ()
    for name in (*extra, "role_cue_logits_at", "role_cue_margin_gradient_at"):
        if not callable(getattr(NativeCausalLmKeyedReadout, name, None)):
            raise RuntimeError("wheel has no role-site method: " + name)


def check(t, *, with_contrast=False):
    require_role_site_api(with_contrast)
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
    # Take the two-row reading before any full projection or vocabulary pullback.
    contrast = p.normalized_role_contrast(d, i, j) if with_contrast else None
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
    receipt = dict(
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
    if not with_contrast:
        return receipt
    return dict(
        schema="spiraltorch.normalized_role_exchange.v1",
        role_sites=receipt,
        normalized_contrast=contrast,
    )


class TestRoleSites(unittest.TestCase):
    def test_public_paths_and_pullbacks(self):
        check(self)

    def test_contrast_witness_from_stored_weights(self):
        """Independent exact arithmetic on the published tied head, without loading a model."""
        case = json.loads(CASE.read_bytes())
        a, b = (list(map(Fraction, row)) for row in public_head_pair(case))
        axis = [case["expected_route_scale"] * (x - y) for x, y in zip(a, b)]
        gain = sum(x * Fraction(d) for x, d in zip(axis, case["role"]))
        gold = json.loads(WITNESS.read_bytes())
        self.assertEqual(axis, list(map(Fraction, gold["axis"])))
        self.assertEqual(gain, Fraction(gold["predicted_margin_change"]))

    def test_analytic_change_is_not_a_guarantee_about_rounded_logits(self):
        """Just CPU tensor projections on two rows of weights; no decoder or new API needed."""
        from spiraltorch import Tensor

        case = json.loads(CASE.read_bytes())
        expected = json.loads(WITNESS.read_bytes())["predicted_margin_change"]
        head = Tensor([list(pair) for pair in zip(*public_head_pair(case))])
        delta = [case["expected_route_scale"] * v for v in case["role"]]
        rows = [[h] * len(delta) for h in (0., 2.**24)]
        lhs = Tensor([row for base in rows for row in (base, [x + dx for x, dx in zip(base, delta)])])
        margins = [a - b for a, b in lhs.matmul(head, backend="cpu-simd").tolist()]
        self.assertAlmostEqual(margins[1] - margins[0], expected, delta=2e-7)
        self.assertGreater(expected, 0.)
        self.assertEqual(margins[3] - margins[2], 0.)

    def test_normalized_role_contrast_on_prepared_prefix(self):
        case = json.loads(CASE.read_bytes())
        gold = json.loads(WITNESS.read_bytes())
        m = runpy.run_path(str(ROOT / "examples/learn_keyed_next_token_cue.py"))["public_model"]()
        p = m.prepare_token_routed_readout(
            case["site"], case["prompt"], max_cache_values=case["cap"], **case["selector"]
        )
        i, j = case["tokens"]
        b, d, gain = case["shared"], case["role"], case["gain"]
        r = p.normalized_role_contrast(d, i, j)
        self.assertEqual((r["tokens"], r["route_scale"]), ([i, j], p.cue_route["scale"]))
        self.assertEqual(r["axis"], gold["axis"])
        self.assertEqual(r["predicted_margin_change"], gold["predicted_margin_change"])
        self.assertTrue(math.isclose(r["axis_l2"], math.hypot(*gold["axis"]), rel_tol=1e-14))
        self.assertTrue(math.isclose(r["displacement_l2"], math.hypot(*d), rel_tol=1e-14))
        self.assertEqual(r["max_gain_at_same_l2"], r["axis_l2"] * r["displacement_l2"])
        zero = [0.] * p.width
        z0, z1 = (p.role_cue_logits_at(b, v, gain, site="normalized") for v in (zero, d))
        self.assertAlmostEqual((z1[i] - z1[j]) - (z0[i] - z0[j]), r["predicted_margin_change"], delta=2e-7)
        for v, ids in [(d[:-1], [i, j]), (d, [j, j]), (zero[:-1] + [math.nan], [i, j]),
                       (d, [True, j]), (d, [i, case["vocabulary"]])]:
            with self.assertRaises((ValueError, TypeError)):
                p.normalized_role_contrast(v, *ids)


if __name__ == "__main__":
    if "--emit-bridge" not in sys.argv:
        unittest.main()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--emit-bridge", type=Path, required=True)
        parser.add_argument("--with-contrast", action="store_true")
        args = parser.parse_args()
        with args.emit_bridge.open("x") as f:
            try:
                result = check(unittest.TestCase(), with_contrast=args.with_contrast)
            except Exception as exc:
                if args.with_contrast:
                    json.dump(dict(status="failed", client="python", error=str(exc)), f)
                raise
            json.dump(result, f, sort_keys=True, allow_nan=False)
