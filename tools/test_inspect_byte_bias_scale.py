import json
from fractions import Fraction as F
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_byte_bias_scale as check
from test_inspect_byte_embedding_support import fixture as base

f = check.study.f32


def two_steps(g, h, a=0.5, b=0.75):
    g, h, a, b = map(f, (g, h, a, b))
    m = f(f(a * f((1 - a) * g)) + f((1 - a) * h))
    v = f(f(b * f((1 - b) * f(g * g))) + f((1 - b) * f(h * h)))
    return m, v


def fixture(version=10):
    req, _, left, right = base(version)
    req["config"].update(blocks=[False], hidden=3)
    for edge, rows in [("down", 3), ("output", 2)]:
        for kind, shape, n in [("weight", [rows, 2], 2 * rows), ("bias", [2], 2)]:
            req["cases"][0]["parameters"].append(
                {"name": f"block.0.{edge}.{kind}", "shape": shape, "values": [0.0] * n}
            )
            for arm, divisor in [(left, 1), (right, 16 if edge == "down" else 1)]:
                mv = (
                    [two_steps(0.0004 / k, 0.0006 / k) for k in [1, divisor]]
                    if kind == "bias"
                    else [(0.0, 0.0)] * n
                )
                slot = {
                    "shape": shape,
                    "first": [m for m, v in mv],
                    "second": [v for m, v in mv],
                    "steps": 2,
                }
                arm["cases"][0]["optimizer_state"]["slots"].append(slot)
    sha = check.study.digest(check.study.encoded(req))
    for arm in (left, right):
        arm["request_sha256"] = sha
    return req, sha, left, right


class BiasScaleTests(unittest.TestCase):
    def test_ratio_includes_the_per_run_clip_scale(self):
        req, _, left, right = fixture()
        req["gradient_clip"] = {"kind": check.clip.ACTIVE, "max_norm": 1.0}
        sha = check.study.digest(check.study.encoded(req))
        # Identical channel gradients, but different gradients elsewhere:
        # pre-clip global norms exactly 1 and 16, respectively.
        for arm, other in ((left, [0.5, 0.5]), (right, [15, 5, 2, 1, 0.5, 0.5])):
            arm.update(request_sha256=sha, gradient_clip=check.clip.recipe(req))
            slots = arm["cases"][0]["optimizer_state"]["slots"]
            gradients = {1: other, 2: [0.5, 0.5]}  # down.weight and down.bias
            norm = sum(x * x for values in gradients.values() for x in values) ** 0.5
            scale = min(1.0, req["gradient_clip"]["max_norm"] / norm)
            for idx, slot in enumerate(slots):
                values = gradients.get(idx, [])
                for i in range(len(slot["first"])):
                    h = values[i] if i < len(values) else 0.0
                    slot["first"][i], slot["second"][i] = two_steps(0.0, h * scale)
        out = check.inspect(req, sha, left, right, 0, 0, "block-output", [0, 1])
        self.assertEqual(out["decision"], "not_excluded")
        self.assertEqual(out["ratio_target"], "post_clip_reduced_bias_gradient")
        for ranges in out["positive_scale_left_over_right_by_channel"]:
            self.assertTrue(any(lo <= 16 and (hi is None or 16 <= hi) for lo, hi in ranges))
            self.assertFalse(any(lo <= 1 and (hi is None or 1 <= hi) for lo, hi in ranges))

    def test_equal_exact_sums_can_produce_incompatible_reduced_gradients(self):
        req, sha, left, right = fixture()
        tiny = 2.0**-24
        rows = ([1.0, tiny, -1.0, 0.0], [tiny, 0.0, 0.0, 0.0])
        self.assertEqual(sum(map(F, rows[0])), sum(map(F, rows[1])))
        for arm, values in zip((left, right), rows):
            reduced = 0.0
            for value in values:
                reduced = f(reduced + value)
            slot = arm["cases"][0]["optimizer_state"]["slots"][2]
            for i, g in enumerate((reduced, 1.0)):
                slot["first"][i], slot["second"][i] = two_steps(0.0, g)
        out = check.inspect(req, sha, left, right, 0, 0, "block-output", [0, 1])
        self.assertEqual(out["decision"], "excluded")
        self.assertEqual(out["decision_target"], "reduced_bias_gradient")
        self.assertEqual(out["exact_row_sum_decision"], "unidentified")

    def test_distinct_owners_and_both_wire_versions(self):
        for version in (9, 10):
            args = fixture(version)
            for edge, expected in (
                ("block-output", "excluded"),
                ("after-feed-add", "not_excluded"),
            ):
                result = check.inspect(*args, 0, 0, edge, [0, 1])
                self.assertEqual(result["decision"], expected)

    def test_conservative_cells_include_both_possible_update_orders(self):
        a, b = 0.5, 0.75
        for g, h in (
            (0.0, 0.0),
            (-0.004, 0.002),
            (1e-20, -1e-25),
            (0.004, 0.006),
            (0.004, -0.003),
        ):
            m, v = two_steps(g, h, a, b)
            out = check.possible_sums(m, v, a, b)
            self.assertTrue(any(lo <= f(h) <= hi for lo, hi in out))
        # Exactly representable opposite-sign roots, not a hull and not one guessed root.
        m, v = two_steps(0.5, -0.25, a, b)
        out = check.possible_sums(m, v, a, b)
        self.assertTrue(any(lo <= 0.25 <= hi for lo, hi in out))
        self.assertTrue(any(lo <= -0.25 <= hi for lo, hi in out))
        self.assertFalse(any(lo <= 0 <= hi for lo, hi in out))

    def test_reports_not_excluded_for_common_scale(self):
        req, sha, left, right = fixture()
        slot = left["cases"][0]["optimizer_state"]["slots"][2]
        rhs = right["cases"][0]["optimizer_state"]["slots"][2]
        for i in range(2):
            g, h = (0.001, 0.0005) if i else (-0.0005, -0.00075)
            slot["first"][i], slot["second"][i] = two_steps(g, h)
            rhs["first"][i], rhs["second"][i] = two_steps(4 * g, 4 * h)
        self.assertEqual(
            check.inspect(req, sha, left, right, 0, 0, "block-output", [0, 1])[
                "decision"
            ],
            "not_excluded",
        )

    def test_empty_or_zero_only_ratio(self):
        r = check.ratio_ranges
        self.assertEqual(r([(F(0), F(0))], [(F(1), F(1))]), [])
        self.assertEqual(r([(F(1), F(1))], [(F(0), F(0))]), [])
        self.assertEqual(r([(F(0), F(0))], [(F(0), F(0))]), [(0, None)])
        self.assertTrue(check.permits_common_scale([[(F(0), F(1))], [(F(1), None)]]))
        self.assertFalse(
            check.permits_common_scale([[(F(1), F(1)), (F(3), None)], [(F(2), F(2))]])
        )

    def test_invalid_state_fails_closed(self):
        for first, second, a, b in [
            (1.0, 0.0, 0.5, 0.75),
            (0.0, -1.0, 0.5, 0.75),
            (0.0, 1.0, 0.25, 0.75),
            (0.0, 1.0, 0.5, 1.0),
        ]:
            with self.assertRaises(ValueError):
                check.possible_sums(first, second, a, b)
        for mut in (
            "report",
            "revision",
            "clock",
            "duplicated_owner",
            "weight_shape",
            "wrong_config",
        ):
            req, sha, left, right = fixture()
            if mut == "report":
                right["request_sha256"] = "unrelated"
            elif mut == "revision":
                right["cases"][0]["training"][0]["revision"] = True
            elif mut == "clock":
                right["cases"][0]["optimizer_state"]["slots"][2]["steps"] = 1
            elif mut == "duplicated_owner":
                req["cases"][0]["parameters"][0]["name"] = "block.0.down.bias"
            elif mut == "weight_shape":
                req["cases"][0]["parameters"][1]["shape"] = [2, 3]
            else:
                req["config"]["hidden"] = True
            with self.subTest(mut=mut), self.assertRaises(ValueError):
                check.inspect(req, sha, left, right, 0, 0, "block-output", [0, 1])

    def test_channel_selection(self):
        for block, channels in [(1, [0, 1]), (0, [1, 1]), (0, [False, 1]), (0, [0, 2])]:
            with self.assertRaises(ValueError):
                check.inspect(*fixture(), 0, block, "block-output", channels)

    def test_cli_hashes_no_model_values_and_nonzero_on_error(self):
        req, _, left, right = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for n, v in zip(("req", "left", "right"), (req, left, right), strict=True):
                p = Path(tmp) / n
                p.write_bytes(check.study.encoded(v))
                paths.append(str(p))
            cmd = [
                sys.executable,
                "-ISB",
                check.__file__,
                *paths,
                "--case-index",
                "0",
                "--block",
                "0",
                "--edge",
                "block-output",
                "--channels",
                "0",
                "1",
            ]
            valid = subprocess.run(cmd, check=True, capture_output=True)
            ans = json.loads(valid.stdout)
            self.assertEqual(
                ans["report_sha256"]["left"],
                check.study.digest(check.study.encoded(left)),
            )
            self.assertNotIn(b"private-demo", valid.stdout)
            self.assertNotIn(b'"first"', valid.stdout)
            Path(paths[0]).write_bytes(check.study.encoded(req) + b" ")
            bad = subprocess.run(cmd, capture_output=True)
            self.assertEqual((bad.returncode, bad.stdout), (2, b""))


if __name__ == "__main__":
    unittest.main()
