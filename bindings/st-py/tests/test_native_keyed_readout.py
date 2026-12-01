"""Black-box tests of the installed, Rust-owned next-token readout."""
import json
import math
from pathlib import Path
import runpy
import sys
import unittest

import spiraltorch as st


example = runpy.run_path(str(Path(__file__).resolve().parents[3] / "examples/learn_keyed_next_token_cue.py"))
SITE, PROMPT = example["SITE"], example["PROMPT"]
GAIN, TARGET = 16., 7


def nll(row):
    top = max(row)
    return top - row[TARGET] + math.log(math.fsum(math.exp(x - top) for x in row))


def check(t):
    m = example["public_model"]()
    ids = list(PROMPT)
    ctx = st.NativeCausalLmContext(m, ids)
    cap = ctx.cache_values + 3
    p = m.prepare_keyed_readout(SITE, ids, max_cache_values=cap)
    t.assertIsInstance(p, st.NativeCausalLmKeyedReadout)
    t.assertEqual((p.width, p.token_count, p.cache_values), (3, len(ids), cap))
    q, zero = [0.5, -0.75, 0.375], [0.] * p.width
    ordinary = ctx.logits().values()
    t.assertEqual(p.logits(zero, GAIN), ordinary)
    t.assertEqual(p.logits(q, 0.), ordinary)
    t.assertEqual(p.token_nll_gradient(q, TARGET, 0.)["cue_gradient"], zero)
    result = []
    for v in (zero, q):
        logits = p.logits(v, GAIN)
        g = p.token_nll_gradient(v, TARGET, GAIN)
        t.assertEqual(logits, p.logits(v, GAIN))
        t.assertAlmostEqual(g["score"]["nll"], nll(logits), places=12)
        t.assertEqual(g["score"]["target_rank"], 1 + sorted(range(len(logits)), key=lambda i: -logits[i]).index(TARGET))
        t.assertEqual(len(g["cue_gradient"]), p.width)
        t.assertGreater(math.hypot(*g["cue_gradient"]), 1e-5)
        for i, dx in enumerate(g["cue_gradient"]):
            lo, hi = list(v), list(v)
            h = 1 / 64
            lo[i] -= h
            hi[i] += h
            reference = (nll(p.logits(hi, GAIN)) - nll(p.logits(lo, GAIN))) / (2 * h)
            t.assertTrue(math.isclose(dx, reference, rel_tol=.006, abs_tol=3e-6), (i, dx, reference))
        result.append({"logits": logits, "gradient": g["cue_gradient"], "nll": g["score"]["nll"]})
    t.assertNotEqual(result[0]["logits"], result[1]["logits"])
    root = m.prepare_keyed_readout(SITE, ids[:3], max_cache_values=cap)
    prior = root.logits(q, GAIN)
    branch = root.with_suffix(ids[3:])
    fork = branch.logits(q, GAIN)
    t.assertEqual(len(fork), len(ordinary))
    for a, b in zip(fork, result[1]["logits"]):
        t.assertAlmostEqual(a, b, delta=3e-6)
    t.assertEqual(root.logits(q, GAIN), prior)
    t.assertEqual(ctx.logits().values(), ordinary)
    single = m.prepare_keyed_readout(SITE, ids[:1])
    t.assertEqual(single.logits(q, GAIN), single.logits(zero, GAIN))
    t.assertEqual(single.token_nll_gradient(q, TARGET, GAIN)["cue_gradient"], zero)
    class UntouchedPrompt:
        def __len__(self):
            raise AssertionError("an over-budget site must be rejected before reading IDs")
    for bad in (lambda: p.with_suffix([1]), lambda: root.with_suffix([]),
                lambda: m.prepare_keyed_readout("x" * 4096, UntouchedPrompt()),
                lambda: m.prepare_keyed_readout(SITE, ids, max_cache_values=cap-1),
                lambda: p.logits([False]*3, 0.), lambda: p.logits([float("nan")]*3, 0.),
                lambda: p.logits(q, True), lambda: p.logits(q, float("inf")),
                lambda: p.token_nll_gradient(q, len(ordinary), GAIN)):
        with t.assertRaises((ValueError, TypeError, OverflowError)):
            bad()
    return {"token_count": p.token_count, "cache_values": cap, "rows": result, "fork": fork}


class TestKeyedReadout(unittest.TestCase):
    def test_next_token_and_gradient(self):
        check(self)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--emit-bridge":
        r = check(unittest.TestCase())
        with Path(sys.argv[2]).open("x", encoding="utf-8") as out:
            json.dump(r, out, sort_keys=True, allow_nan=False)
    else:
        unittest.main()
