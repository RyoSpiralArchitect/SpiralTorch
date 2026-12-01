"""A paired-role JSON handoff must preserve Rust precision and candidate order."""

import json
import math
import struct
import unittest

from spiraltorch import decode_paired_role_gradient


def report(kind="rank"):
    precise = 1.0 + 2.0**-40
    score = dict(
        schema="spiraltorch.paired_token_gap.v1",
        objective={"kind": kind},
        tokens=[7, 4],
        logits=[[0.1, 0], [0, 0.1]],
        gaps=[precise, -precise],
        row_derivatives=[-precise, precise],
        half_difference=precise,
        center=0,
        center_drift=None,
        center_penalty=0,
        binary_loss=precise,
        rank_loss=precise,
        loss=precise,
    )
    if kind == "anchored_rank":
        score["objective"].update(reference_center=-0.25, stiffness=0.5)
        score["center_drift"] = precise
    if kind == "weakest_lane":
        score["weakest_lane"] = {"signed_margin": precise, "active": [False, True]}
    return {"shared_gradient": [0.1, -0.0], "role_gradient": [-0.1, 0], "score": score}


def decode(data, tokens=(7, 4), width=2):
    return decode_paired_role_gradient(
        data, expected_tokens=tokens, expected_width=width
    )


class TestPairedRoleWire(unittest.TestCase):
    def test_shortest_wire_decimals_at_f32_extremes(self):
        raw = report()
        raw["shared_gradient"] = [1e-45, -3.4028235e38]
        r = decode(json.dumps(raw))
        self.assertEqual(
            r["shared_gradient"], [2.0**-149, -float.fromhex("0x1.fffffep127")]
        )

    def test_only_narrows_f32_fields_in_all_four_objectives(self):
        rounded = struct.unpack("!f", struct.pack("!f", 0.1))[0]
        self.assertNotEqual(rounded, 0.1)
        for kind in ("rank", "binary", "weakest_lane", "anchored_rank"):
            raw = report(kind)
            actual = decode(json.dumps(raw).encode())
            self.assertEqual(actual["shared_gradient"], [rounded, -0.0])
            self.assertEqual(math.copysign(1, actual["shared_gradient"][1]), -1)
            self.assertEqual(actual["role_gradient"], [-rounded, 0])
            self.assertEqual(actual["score"]["logits"], [[rounded, 0], [0, rounded]])
            for key, value in raw["score"].items():
                if key != "logits":
                    self.assertEqual(actual["score"][key], value)

    def test_requires_the_receivers_width_and_ordered_distinct_token_ids(self):
        raw = json.dumps(report())
        for ids, width in (
            ((4, 7), 2),
            ((7, 7), 2),
            ((True, 4), 2),
            ((7, 4), 1),
            ((7, 4), True),
        ):
            with self.subTest(ids=ids, width=width), self.assertRaises(ValueError):
                decode(raw, ids, width)

    def test_rejects_duplicate_schema_wrong_shapes_and_objective_fields(self):
        raw = json.dumps(report())
        with self.assertRaisesRegex(ValueError, "duplicate field"):
            decode(raw.replace('"kind": "rank"', '"kind": "binary", "kind": "rank"'))
        for key, value in (
            ("schema", "unknown"),
            ("logits", [[1, 2]]),
            ("logits", [[1, 2], [3]]),
            ("gaps", [0]),
            ("tokens", [7.0, 4]),
            ("center_drift", 0),
            ("weakest_lane", None),
            ("objective", {"kind": "rank", "stiffness": 1}),
            ("objective", {"kind": "anchored_rank", "stiffness": 1}),
            ("objective", {"kind": "typo"}),
        ):
            r = report()
            r["score"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                decode(json.dumps(r))

    def test_rejects_nonfinite_or_unrepresentable_numbers_and_invalid_masks(self):
        for value in (True, float("nan"), float("inf"), 1e39, 10**328):
            r = report()
            r["shared_gradient"][0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                decode(json.dumps(r))
        for active in ([False, False], [True, 1], [True]):
            r = report("weakest_lane")
            r["score"]["weakest_lane"]["active"] = active
            with self.assertRaises(ValueError):
                decode(json.dumps(r))

    def test_rejects_missing_buffers_and_does_not_round_f64_to_f32(self):
        r = report()
        r["score"]["row_derivatives"] = [-1e40, 1e40]
        self.assertEqual(
            decode(json.dumps(r))["score"]["row_derivatives"], [-1e40, 1e40]
        )
        del r["role_gradient"]
        with self.assertRaises(ValueError):
            decode(json.dumps(r))


if __name__ == "__main__":
    unittest.main()
