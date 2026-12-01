"""Exercise the installed gradient-fitted axis against ungrouped, per-candidate references."""

import base64
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import runpy
import struct
import sys
import unittest


api = runpy.run_path(
    str(Path(__file__).resolve().parents[3] / "examples/learn_keyed_next_token_cue.py")
)
SITE = api["SITE"]
ROWS = [[2, 0, 4, 1], [1, 9, 6], [3, 4, 1, 9, 2], [0, 6, 7], [3, 0, 9, 4], [6, 4]]
TARGETS = [7, 1, 8, 3, 2, 4]


def coordinates():
    blob = base64.b64decode(json.loads(api["FIXTURE"].read_bytes())["weights"])
    end = 8 + struct.unpack_from("<Q", blob)[0]
    entry = json.loads(blob[8:end])["wte.weight"]
    n, d = entry["shape"]
    return [
        list(
            map(
                Fraction,
                struct.unpack_from(
                    "<%df" % d, blob, end + entry["data_offsets"][0] + 4 * i * d
                ),
            )
        )
        for i in range(n)
    ]


def oracle_scale(table, x, a, b):
    def dist(i, j):
        return sum((p - q) ** 2 for p, q in zip(table[i], table[j]))

    scale = max(-1, min(1, (dist(x, b) - dist(x, a)) / dist(a, b)))
    return struct.unpack("<f", struct.pack("<f", float(scale)))[0]


def check(t):
    m = api["public_model"]().with_forward_readout_storage("original_packed")
    flat, lens = sum(ROWS, []), list(map(len, ROWS))
    options = dict(position=1, gain=16.0, max_cache_values=256)
    fit = m.fit_token_cue_axis(SITE, flat, lens, TARGETS, **options)
    zero = [0.0] * 3
    shared = [
        m.prepare_keyed_readout(SITE, r).token_nll_gradient(zero, y, 16.0)[
            "cue_gradient"
        ]
        for r, y in zip(ROWS, TARGETS)
    ]

    def norm(rows):
        return math.hypot(*(math.fsum(col) / len(rows) for col in zip(*rows)))

    def near(a, b, rel):
        t.assertTrue(math.isclose(a, b, rel_tol=rel, abs_tol=1e-13), (a, b))

    near(fit["shared_mean_gradient_l2"], norm(shared), 2e-13)
    ids = sorted({r[1] for r in ROWS})
    t.assertEqual(
        (fit["examples"], fit["observed_ids"], fit["skipped_coincident_pairs"]),
        (len(ROWS), ids, 0),
    )
    t.assertEqual(
        (fit["base_id"], fit["geometry_id"]),
        (m.base_model_identity, m.geometry_artifact_id),
    )
    t.assertEqual(len(fit["candidates"]), 6)
    table, norms = coordinates(), []
    for c, (a, b) in zip(fit["candidates"], itertools.combinations(ids, 2)):
        route = dict(position=1, positive_id=a, negative_id=b)
        t.assertEqual(c["route"], route)
        scaled, direct, prepared = [], [], []
        for r, y, g in zip(ROWS, TARGETS, shared):
            s = oracle_scale(table, r[1], a, b)
            scaled.append([s * v for v in g])
            p = m.prepare_token_routed_readout(SITE, r, **route)
            prepared.append((p, y))
            direct.append(p.token_nll_gradient(zero, y, 16.0)["cue_gradient"])
        expected = norm(scaled)
        near(c["mean_gradient_l2"], expected, 2e-13)
        near(c["mean_gradient_l2"], norm(direct), 2e-6)
        h = 1.0 / 64
        displacement = [
            h * math.fsum(col) / (len(ROWS) * expected) for col in zip(*scaled)
        ]
        upper = api["measure"](prepared, displacement)["mean_nll"]
        lower = api["measure"](prepared, [-x for x in displacement])["mean_nll"]
        slope = (upper - lower) / (2 * h)
        t.assertTrue(
            math.isclose(slope, expected, rel_tol=0.01, abs_tol=3e-6), (slope, expected)
        )
        norms.append(expected)
    t.assertEqual(fit["route"], fit["candidates"][norms.index(max(norms))]["route"])
    t.assertEqual(fit, m.fit_token_cue_axis(SITE, flat, lens, TARGETS, **options))
    t.assertIsNone(
        m.fit_token_cue_axis(SITE, flat, lens, TARGETS, **dict(options, gain=0))[
            "route"
        ]
    )
    p = m.prepare_token_routed_readout(SITE, [1, 8, 4, 6], **fit["route"])
    return dict(fit=fit, logits=p.logits([0.125, -0.375, 0.25], 16.0))


class TestAxis(unittest.TestCase):
    def test_fit(self):
        check(self)

    def test_admission(self):
        m = api["public_model"]()

        class NoItems:
            def __init__(self, n):
                self.n = n

            def __len__(self):
                return self.n

            def __getitem__(self, i):
                raise AssertionError("rejected bank was copied")

        def fit(flat, lens, ys, **opts):
            return m.fit_token_cue_axis(
                SITE,
                flat,
                lens,
                ys,
                **dict(dict(position=0, gain=16.0, max_cache_values=256), **opts),
            )

        for call in (
            lambda: fit(NoItems(4), [2, 2], [7]),
            lambda: fit(NoItems(5), [2, 2], [7, 6]),
            lambda: fit(NoItems(4), [2, 2], [7, 6], position=2),
            lambda: fit(NoItems(4), [2, 2], [7, 6], gain=float("nan")),
            lambda: fit(NoItems(4), [2, 2], [7, 6], gain=True),
            lambda: fit(NoItems(4), [2, 2], [7, 6], max_cache_values=1),
            lambda: fit(NoItems(514), NoItems(257), NoItems(257)),
            lambda: fit([3, 0, 3, 6], [2, 2], [7, 6]),
            lambda: fit([3, 0, 4, 6], [2, 2], [7, 11]),
        ):
            with self.assertRaises((TypeError, ValueError)):
                call()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--emit-bridge":
        report = check(unittest.TestCase())
        with Path(sys.argv[2]).open("x") as out:
            json.dump(report, out, sort_keys=True, allow_nan=False)
    else:
        unittest.main()
