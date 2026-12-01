"""Compare a routed installed readout with an independent embedding-distance oracle."""
import base64
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import runpy
import struct
import sys
import unittest

import spiraltorch as st


example = runpy.run_path(str(Path(__file__).resolve().parents[3] / "examples/learn_keyed_next_token_cue.py"))
SITE = example["SITE"]
IDS = [3, 5, 9, 4, 2]
Q = [.5, -.75, .375]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def oracle():
    blob = base64.b64decode(json.loads(example["FIXTURE"].read_bytes())["weights"])
    end = 8 + struct.unpack_from("<Q", blob)[0]
    entry = json.loads(blob[8:end])["wte.weight"]
    n, width = entry["shape"]
    assert entry["dtype"] == "F32"
    table = [struct.unpack_from("<%df" % width, blob, end+entry["data_offsets"][0]+4*width*i)
             for i in range(n)]
    def dist(x, y):
        return math.fsum((a-b)**2 for a,b in zip(x,y))
    a,b = table[3], table[5]
    return [f32(max(-1., min(1., (dist(x,b)-dist(x,a))/dist(a,b)))) for x in table]


def synthetic_table():
    fixture = json.loads(example["FIXTURE"].read_bytes())
    raw = base64.b64decode(fixture["weights"])
    end = 8 + struct.unpack_from("<Q", raw)[0]
    offset = end + json.loads(raw[8:end])["wte.weight"]["data_offsets"][0]
    config = next(c["config"] for c in fixture["cases"] if c["name"] == "ordinary/plain")
    def model(a, b, x):
        archive = bytearray(raw)
        for token, row in [(3,a),(5,b),(9,x)]:
            struct.pack_into("<3f",archive,offset+12*token,*row)
        return st.NativeCausalLm.from_gpt2(config,st.SafeTensorArchive.from_bytes(bytes(archive))).with_keyed_damped_prefix_transport(SITE)
    return model


def check_midpoints(t):
    model = synthetic_table()
    cases = json.loads(example["FIXTURE"].with_name("native_token_cue_midpoints.json").read_bytes())["cases"]
    number = lambda bits: struct.unpack("<f", struct.pack("<I", bits))[0]
    results = []
    for case in cases:
        a, x, low = case["a"],case["x"],case["lo_bits"]
        exact = sum(Fraction(u)*Fraction(v) for u,v in zip(x,a)) / sum(Fraction(u)**2 for u in a)
        lo, hi = Fraction(number(low)), Fraction(number(low+1))
        t.assertLessEqual(lo, exact)
        t.assertLessEqual(exact, hi)
        midpoint = (lo+hi)/2
        expected = low + int(exact>midpoint or (exact==midpoint and low%2==1))
        t.assertEqual(expected, case["expected_bits"])
        m = model(a,[-v for v in a],x)
        plain = m.prepare_keyed_readout(SITE, [9,0])
        observed = []
        for pos, neg in [(3,5),(5,3)]:
            p = m.prepare_token_routed_readout(SITE,[9,0],position=0,positive_id=pos,negative_id=neg)
            observed.append(struct.unpack("<I",struct.pack("<f",p.cue_route["scale"]))[0])
            k = 0 if not expected else (1 if pos == 3 else -1)
            t.assertEqual(p.logits(Q, 1., polarity_radius=1.), plain.logits([k*v for v in Q], 1.))
            if not expected:
                t.assertEqual(p.token_nll_gradient(Q, 7, 1., polarity_radius=1.)["cue_gradient"], [0.]*3)
        t.assertEqual(observed,[expected,expected | (1<<31)])
        results.append(observed)
    return results


def check(t):
    m = example["public_model"]()
    normal = m.prepare_keyed_readout(SITE, IDS)
    t.assertIsNone(normal.cue_route)
    cap = normal.cache_values + 1
    def prepare(ids, position, positive=3, negative=5, budget=cap):
        return m.prepare_token_routed_readout(SITE, ids, position=position, positive_id=positive,
                                              negative_id=negative, max_cache_values=budget)
    scales = oracle()
    output = []
    for pos in range(4):
        p = prepare(IDS, pos)
        s = scales[IDS[pos]]
        route = p.cue_route
        t.assertEqual(route, dict(position=pos, observed_id=IDS[pos], positive_id=3, negative_id=5, scale=s))
        t.assertEqual(p.cache_values, cap)
        effective = [f32(s*x) for x in Q]
        logits = p.logits(Q, 16.)
        t.assertEqual(logits, normal.logits(effective, 16.))
        polarity_rows = []
        for radius in (0., 0.3125, 1.):
            k = 0. if s == 0. else math.copysign(radius, s)
            v = [f32(x*k) for x in Q]
            y = p.logits(Q, 16., polarity_radius=radius)
            t.assertEqual(y, normal.logits(v, 16.))
            g = p.token_nll_gradient(Q, 7, 16., polarity_radius=radius)
            ref = normal.token_nll_gradient(v, 7, 16.)
            t.assertEqual(g["score"], ref["score"])
            for actual, direct in zip(g["cue_gradient"], ref["cue_gradient"]):
                t.assertTrue(math.isclose(actual, k*direct, rel_tol=2e-6, abs_tol=1e-10))
            polarity_rows.append(dict(radius=radius, logits=y, gradient=g["cue_gradient"], nll=g["score"]["nll"]))
        t.assertEqual(logits, p.logits(Q, 16., polarity_radius=None))
        g = p.token_nll_gradient(Q, 7, 16.)
        direct = normal.token_nll_gradient(effective, 7, 16.)
        t.assertEqual(g["score"], direct["score"])
        for x, y in zip(g["cue_gradient"], direct["cue_gradient"]):
            t.assertTrue(math.isclose(x, s*y, rel_tol=2e-6, abs_tol=1e-10))
        t.assertEqual(p.token_nll_gradient(Q, 7, 0.)["cue_gradient"], [0.]*3)
        root = prepare(IDS[:4], pos)
        base = root.logits(Q, 16.)
        child = root.with_suffix(IDS[4:])
        t.assertEqual(child.cue_route, route)
        t.assertEqual(base, root.logits(Q, 16.))
        for x,y in zip(child.logits(Q, 16.), logits):
            t.assertAlmostEqual(x, y, delta=3e-6)
        output.append({"route":route, "logits":logits, "gradient":g["cue_gradient"], "nll":g["score"]["nll"],
                       "polarity":polarity_rows})
    t.assertTrue(0 < abs(output[2]["route"]["scale"]) < 1)
    class NoItems:
        def __len__(self): return len(IDS)
        def __getitem__(self, index): raise AssertionError("rejected input was copied")
    for bad in (False, "1", math.nan, math.inf, -1e-100, 1.+sys.float_info.epsilon):
        with t.assertRaises((ValueError, TypeError)): p.logits(NoItems(), 16., polarity_radius=bad)
        with t.assertRaises((ValueError, TypeError)): p.token_nll_gradient(NoItems(), 7, 16., polarity_radius=bad)
    with t.assertRaises(ValueError): normal.logits(Q, 16., polarity_radius=0.)
    for fn in (lambda: prepare(NoItems(), len(IDS)), lambda: prepare(NoItems(), 0, 3, 3),
               lambda: prepare(NoItems(), 0, 11), lambda: prepare(NoItems(), False),
               lambda: prepare(NoItems(), 0, budget=cap-1), lambda: prepare([11], 0)):
        with t.assertRaises((ValueError, OverflowError, TypeError)):
            fn()
    return {"rows": output, "cache_values": cap, "midpoint_bits": check_midpoints(t)}


class TestTokenCueRoute(unittest.TestCase):
    def test_input_routing(self):
        check(self)

    def test_seeded_contrasts_match_exact_distance_oracle(self):
        model, rng = synthetic_table(), random.Random(710551)
        number = lambda bits: struct.unpack("<f",struct.pack("<I",bits))[0]
        one = 0x3f800000
        def scalar(lo, hi):
            return math.ldexp(rng.choice((-1,1)) * rng.randint(1,255), rng.randint(lo,hi))
        def distance(x, y):
            return sum((Fraction(u)-Fraction(v))**2 for u,v in zip(x,y))
        for i in range(96):
            a = [scalar(-125,95) for _ in range(3)]
            b = [scalar(-125,95) for _ in range(3)] if i%2 else [-v for v in a]
            x = [scalar(-120,18) for _ in range(3)]
            if i%3==0: b[1:] = a[1:]
            if a==b: b[0]=-a[0]
            ratio = (distance(x,b)-distance(x,a))/distance(a,b)
            magnitude = min(abs(ratio),Fraction(1))
            # Locate adjacent f32 values by exact order, then compare exact distances.
            lo,hi = 0,one
            while hi-lo>1:
                mid=(lo+hi)//2
                if Fraction(number(mid)) <= magnitude: lo=mid
                else: hi=mid
            rounded=min((lo,hi),key=lambda v:(abs(magnitude-Fraction(number(v))),v%2))
            expected=rounded | ((1<<31) if ratio<0 else 0)
            p=model(a,b,x).prepare_token_routed_readout(SITE,[9,0],position=0,positive_id=3,negative_id=5)
            actual=struct.unpack("<I",struct.pack("<f",p.cue_route["scale"]))[0]
            self.assertEqual(actual,expected,(i,a,b,x))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--emit-bridge":
        report = check(unittest.TestCase())
        with Path(sys.argv[2]).open("x", encoding="utf-8") as f:
            json.dump(report, f, sort_keys=True, allow_nan=False)
    else:
        unittest.main()
