"""Inspect the actual serialized geometry, without a model, Node or a training run."""

import hashlib
import json
import math
from pathlib import Path
import runpy
import struct
import unittest

study = runpy.run_path(str(Path(__file__).with_name("metric_product_overlap.py")))


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


class OverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = study["archive_bytes"]()
        cls.plan = study["plan"](raw)
        n = struct.unpack_from("<Q", raw)[0]
        header = json.loads(raw[8 : 8 + n])
        values = header["wte.weight"]
        count, width = values["shape"]
        a, b = values["data_offsets"]
        data = raw[8 + n + a : 8 + n + b]
        cls.rows = list(struct.iter_unpack(f"<{width}f", data))
        if (count, len(cls.rows), width) != (42, 42, 54):
            raise AssertionError("unexpected embedding table")

    def test_old_archive_bytes_are_unchanged(self):
        views = study["views"]
        old = study["fixture"]["weights"](
            cue_variants=views["AMPLITUDES"], distractors=views["DISTRACTORS"]
        )
        self.assertEqual(
            hashlib.sha256(old).hexdigest(),
            "e7b2aeb2cf46fc7542b0786d44d9bf46c26b5434db0d42e79498a43bea6911e4",
        )

    def test_signed_overlap_and_initial_chart(self):
        chart = list(map(study["f32"], self.plan["shared"]))
        for group, rho in enumerate((0.6, 0.0, -0.6)):
            for offset, role in enumerate((3, 0, 5, 2, 1, 4)):
                token = 24 + 6 * group + offset
                row = self.rows[token]
                self.assertAlmostEqual(dot(row, row) / 2, 1)
                for other in range(6):
                    expected = rho if role == other else 0
                    self.assertAlmostEqual(dot(row, self.rows[other]) / 2, expected)
                x = dot(chart[1:55], row)
                y = dot(chart[56:], row)
                self.assertEqual(study["coordinates"](chart, token), (x, y))
                self.assertAlmostEqual(x, study["AMPLITUDES"][role])
                self.assertAlmostEqual(y, x if role % 2 else -x)

    def test_held_out_ids_and_cue_targets(self):
        p = self.plan
        self.assertEqual({x for rows in p["batches"] for x in rows}, set(range(8)))
        self.assertEqual(len(set(map(tuple, p["prompts"]))), 216)
        self.assertEqual(set(p["answers"]), set(range(24, 42)))
        self.assertEqual(p["masked_tokens"], list(range(6, 24)))
        for (u, v, cue), y in zip(p["prompts"], p["answers"], strict=True):
            self.assertIn(y, (u, v))
            self.assertIn(cue, range(12, 24))
            self.assertEqual((u - 24) // 6, (v - 24) // 6)
            self.assertEqual(dot(self.rows[u], self.rows[v]), 0)
            # Even roles have opposite signs in the two chart coordinates.
            a = dot(p["shared"][1:55], self.rows[y])
            b = dot(p["shared"][56:], self.rows[y])
            self.assertEqual(a * b > 0, self.rows[cue][12] > 0)
            self.assertNotEqual(y % 2, self.rows[cue][12] > 0)

    def test_private_gradients_rejected_even_on_noop(self):
        x = self.plan["shared"]
        g = [0.0] * len(x)
        row = dict(initial=x, final=x, gradients=g)
        study["check_private"](self.plan, row)
        for j in (19, 54, 74, 109):
            with self.subTest(j=j), self.assertRaises(ValueError):
                study["check_private"](
                    self.plan, dict(row, gradients=g[:j] + [1e-8] + g[j + 1 :])
                )

    def test_only_the_shared_component_moves(self):
        start = self.plan["shared"]
        end = start.copy()
        end[1] += 0.125
        end[2] -= 0.125
        for token, rho in ((25, 0.6), (31, 0), (37, -0.6)):
            x, y = study["coordinates"](start, token)
            u, v = study["coordinates"](end, token)
            self.assertAlmostEqual(u - x, rho * 0.25)
            self.assertEqual(v, y)

    def test_malformed_views_rejected(self):
        for rho, roles in (
            (1, range(6)),
            (-1, range(6)),
            (math.nan, range(6)),
            (0, (0,) * 6),
        ):
            with self.subTest(rho=rho), self.assertRaises(ValueError):
                study["fixture"]["weights"](value_views=[(rho, roles)])


if __name__ == "__main__":
    unittest.main()
