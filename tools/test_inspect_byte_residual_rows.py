import copy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_byte_residual_rows as probe


def bits(x):
    return struct.unpack(">I", struct.pack(">f", x))[0]


def header(schema):
    return {
        "schema": schema,
        "diagnostic_only": True,
        "release_ready": False,
        "value_encoding": "f32_raw_u32_bits",
        "submitted_forward": "18446744073709551615",
        "parameter_revision": "2",
    }


def edge():
    shape = [2, 2, 4]
    frame = {
        **header(probe.EDGES),
        "successor": "next_block_pre",
        "shape": shape,
        "block": 3,
        "captured_bytes": 476,
        "sites": [],
    }
    for name in probe.SITES:
        frame["sites"].append(
            {
                "name": name,
                "value_bits": list(
                    map(
                        bits,
                        [
                            0.0,
                            -0.0,
                            0.0,
                            -0.0,
                            2.0,
                            2.0,
                            2.0,
                            2.0,
                            1.0,
                            2.0,
                            3.0,
                            4.0,
                            -3.0,
                            1.0,
                            2.0,
                            3.0,
                        ],
                    )
                ),
                "guard_bits": 0,
            }
        )
    return frame


def graph():
    src = edge()
    entry = {
        "name": "block.3.feed_forward",
        "diagnostic": {
            "activation_shapes": [src["shape"]],
            "activation_bits": [src["sites"][3]["value_bits"]],
            "forward_flags": [0] * 4,
            "prediction_flags": 0,
        },
    }
    return {**header(probe.GRAPH), "graphs": [entry]}


def feed_channels():
    p = graph()
    p.update(
        counter_encoding="u64_decimal_strings",
        model_parameter_shapes=[[4, 4], [4]],
        direct_model_slots=[0],
    )
    entry = p["graphs"][0]
    entry["model_slots"] = [1]
    g = entry["diagnostic"]
    channels = list(map(bits, [-1.0, 2.0, -0.0, 5.0]))
    g.update(
        parameter_shapes=[[4]],
        parameter_bits=[channels],
        submitted_forward="12",
        parameter_revision="7",
    )
    g["activation_shapes"].append([2, 2, 4])
    g["activation_bits"].append(channels * 4)
    g["forward_flags"].append(0)
    return p


def with_head():
    p = graph()
    p["counter_encoding"] = "u64_decimal_strings"
    g = {
        "submitted_forward": "3",
        "parameter_revision": "7",
        "activation_shapes": [[2, 2, 4], [2, 2, 3]],
        "activation_bits": [
            [bits(-0.0)] * 16,
            list(map(bits, [-2, 9, -0.0, 5, -1, 0.0, 21, 7, 4, 21, 7, 4])),
        ],
        "forward_flags": [0] * 5,
        "prediction_flags": 0,
    }
    p["graphs"].append({"name": "head", "diagnostic": g})
    return p


def coherent_edges():
    p = edge()
    for site, value in zip(p["sites"], (1, 2, 3, 3, 4, 7, 7)):
        site["value_bits"] = [bits(value)] * 16
    return p


def with_attention():
    p = graph()
    p["counter_encoding"] = "u64_decimal_strings"
    # Two batches, two heads of one channel each, residual width four.
    packed = []
    for v in [(1, -0.0), (3, -4), (-8, 4), (-4, 8)]:
        packed.extend(map(bits, [90, 91, 92, 93, *v]))
    bound = list(map(bits, [1, 0, 2, -1, -8, 4, -5, 7]))
    residual = [bits(11)] * 16

    def projection(name, inner, outer, x, y):
        return {
            "name": f"block.3.attention.{name}",
            "diagnostic": {
                "activation_shapes": [[2, 2, inner], [2, 2, outer]],
                "activation_bits": [x, y],
                "submitted_forward": "9",
                "parameter_revision": "5",
                "forward_flags": [0] * 5,
                "prediction_flags": 0,
            },
        }

    p["graphs"][:0] = [
        projection("qkv", 4, 6, residual, packed),
        projection("output", 2, 4, bound, residual),
    ]
    return p


class AttentionValues(unittest.TestCase):
    def inspect(self, data, batch=0):
        return probe.summarize(data, block=3, batch=batch, position=1, check_attention_values=True)[
            "attention_values"
        ]

    def test_merged_input_not_projected_output_compared_per_channel(self):
        p = with_attention()
        self.assertNotIn("attention_values", probe.summarize(p, block=3))
        report = self.inspect(p)
        self.assertEqual(report["qkv_prediction"]["activation_index"], 1)
        self.assertEqual(report["projection_bound_input"]["activation_index"], 0)
        self.assertEqual(report["qkv_prediction"]["graph_parameter_revision"], "5")
        self.assertEqual(
            report["comparison"],
            {
                "channels_checked": 4,
                "first_query_word_differences": 1,
                "first_query_numeric_differences": 0,
                "outside_prefix_range": 0,
                "first_outside": None,
                "max_f32_steps_outside": 0,
            },
        )

    def test_future_and_other_batches_cannot_widen_the_prefix(self):
        p = with_attention()
        bound = p["graphs"][1]["diagnostic"]["activation_bits"][0]
        bound[4] = bits(-4)  # Exactly equal to the next V, illegal at time zero.
        bound[7] = bits(4) - 1  # One step below the selected batch's lower bound.
        self.assertEqual(self.inspect(p)["comparison"]["outside_prefix_range"], 0)
        result = self.inspect(p, 1)["comparison"]
        self.assertEqual(result["first_query_numeric_differences"], 1)
        self.assertEqual(result["outside_prefix_range"], 2)
        self.assertEqual(
            result["first_outside"], {"position": 0, "channel": 0, "f32_steps": 1 << 23}
        )
        self.assertEqual(result["max_f32_steps_outside"], 1 << 23)

    def test_subnormal_step_distance_crosses_zero_once(self):
        p = with_attention()
        p["graphs"][0]["diagnostic"]["activation_bits"][1][4] = 0x80000001
        p["graphs"][1]["diagnostic"]["activation_bits"][0][0] = 1
        self.assertEqual(self.inspect(p)["comparison"]["first_outside"]["f32_steps"], 2)

    def test_guards_apply_to_entire_graph_nonfinite_words_to_selected_batch(self):
        for graph_index in (0, 1):
            p = with_attention()
            g = p["graphs"][graph_index]["diagnostic"]
            g["forward_flags"][2] = 4
            self.assertIsNone(self.inspect(p)["comparison"])
            g["forward_flags"][2] = 0
            g["prediction_flags"] = 1
            self.assertIsNone(self.inspect(p, 1)["comparison"])
            g["prediction_flags"] = 0
            g["activation_bits"][1 - graph_index][-1] = 0x7FC00000
            self.assertIsNone(self.inspect(p, 1)["comparison"])
            self.assertIsNotNone(self.inspect(p)["comparison"])

    def test_invalid_projection_pairs_and_edge_only_inputs_are_refused(self):
        for field, value in [
            ("forward_flags", [0] * 4),
            ("prediction_flags", True),
            ("parameter_revision", "05"),
            ("activation_shapes", [[2, 2, 4], [2, 2, 3]]),
            ("activation_shapes", [[2, 2, 4], [1, 4, 6]]),
            ("activation_bits", [[], [True] * 24]),
        ]:
            p = with_attention()
            p["graphs"][0]["diagnostic"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.inspect(p)
        p = with_attention()
        p["graphs"][0]["diagnostic"]["activation_shapes"][1][-1] = 3
        p["graphs"][0]["diagnostic"]["activation_bits"][1] = [0] * 12
        with self.assertRaisesRegex(ValueError, "widths differ"):
            self.inspect(p)
        p = with_attention()
        p["graphs"].append(p["graphs"][1])
        for invalid in (p, graph(), edge()):
            with self.assertRaises(ValueError):
                self.inspect(invalid)
        with self.assertRaisesRegex(ValueError, "boolean"):
            probe.summarize(with_attention(), block=3, check_attention_values=1)


class ResidualChecks(unittest.TestCase):
    def test_faithful_copy_of_bad_sum_is_not_arithmetic_agreement(self):
        p = coherent_edges()
        frames = p["sites"]
        # Even with a wrong first result, the second add can agree locally.
        for site, value in ((2, 0), (3, 0), (5, 4), (6, 4)):
            frames[site]["value_bits"][14] = bits(value)
        self.assertNotIn("residual_checks", probe.summarize(p))
        self.assertEqual(
            probe.summarize(p, check_residual_adds=True)["residual_checks"]["first_add_output"][
                "counts"
            ]["exact_word_matches"],
            8,
        )
        out = probe.summarize(p, batch=1, check_residual_adds=True)["residual_checks"]
        self.assertEqual(out["words_per_site"], 8)
        self.assertEqual(sum(out["copy_word_differences"].values()), 0)
        first = out["first_add_output"]
        self.assertEqual(first["counts"]["exact_word_matches"], 7)
        self.assertEqual(
            first["first_by_kind"]["other_finite_differences"],
            {
                "position": 1,
                "channel": 2,
                "left_bits": bits(1),
                "right_bits": bits(2),
                "expected_bits": bits(3),
                "actual_bits": 0,
            },
        )
        self.assertEqual(out["second_add_output"]["counts"]["exact_word_matches"], 8)

    def test_skip_uses_the_direct_first_result_not_the_bound_copy(self):
        p = coherent_edges()
        frames = p["sites"]
        frames[3]["value_bits"][7] = bits(9)
        frames[6]["value_bits"][5] = bits(1)
        result = probe.summarize(p, position=0, check_residual_adds=True)
        self.assertEqual(sum(result["copy_word_differences"].values()), 0)
        out = result["residual_checks"]
        self.assertEqual(
            out["copy_word_differences"],
            {
                "first_add_to_feed": 1,
                "second_add_to_successor": 1,
            },
        )
        self.assertEqual(out["second_add_output"]["counts"]["exact_word_matches"], 8)
        frames[5]["value_bits"][5] = bits(1)
        out = probe.summarize(p, check_residual_adds=True)["residual_checks"]
        self.assertEqual(out["copy_word_differences"]["second_add_to_successor"], 0)
        self.assertEqual(out["second_add_output"]["counts"]["other_finite_differences"], 1)

    def test_reference_rounding_extremes_ties_and_cancellation(self):
        for left, right, expected in (
            (0x80000000, 0x80000000, 0x80000000),
            (0x80000000, 0, 0),
            (bits(1), bits(-1), 0),
            (0x00800000, 0x807FFFFF, 1),
            (0x007FFFFF, 1, 0x00800000),
            (bits(1), bits(2**-24), bits(1)),
            (bits(1) + 1, bits(2**-24), bits(1) + 2),
            (bits(2) - 1, bits(2**-24), bits(2)),
            (0xFF7FFFFF, 0xFF7FFFFF, 0xFF800000),
        ):
            with self.subTest(left=left, right=right):
                self.assertEqual(probe._add_rne(left, right), expected)
                self.assertEqual(probe._add_rne(right, left), expected)

    def test_no_general_tolerance_for_subnormals_or_signed_zeros(self):
        p = coherent_edges()
        rows = [
            (0, 0, bits(-0.0)),
            (1, 0x00800000, 0x00800000),  # input flushed
            (0x80800001, 0x00800000, bits(-0.0)),  # result flushed
            (1, 0x00800000, bits(9)),  # cannot be explained by flushing
            (0x7F7FFFFF, 0x7F7FFFFF, bits(1)),
        ]
        for site, values in zip(p["sites"], zip(*rows)):
            site["value_bits"][: len(rows)] = values
        out = probe.summarize(p, check_residual_adds=True)["residual_checks"]
        first = out["first_add_output"]
        self.assertEqual(
            first["counts"],
            {
                "exact_word_matches": 3,
                "signed_zero_only": 1,
                "flush_variant_matches": 2,
                "reference_overflow": 1,
                "other_finite_differences": 1,
            },
        )
        self.assertEqual(first["first_by_kind"]["other_finite_differences"]["channel"], 3)
        json.dumps(out, allow_nan=False)

    def test_guards_and_nonfinite_words_suppress_only_affected_sums(self):
        p = coherent_edges()
        p["sites"][0]["value_bits"][15] = 0x7FC00001
        p["sites"][4]["guard_bits"] = 8
        out = probe.summarize(p, check_residual_adds=True)["residual_checks"]
        self.assertIsNotNone(out["first_add_output"])
        self.assertIsNone(out["second_add_output"])
        self.assertEqual(out["guards"]["feed_output"], 8)
        out = probe.summarize(p, batch=1, check_residual_adds=True)["residual_checks"]
        self.assertEqual(out["nonfinite_words"]["block_input"], 1)
        self.assertIsNone(out["first_add_output"])
        p["sites"][4]["guard_bits"] = 0
        p["sites"][2]["guard_bits"] = 4
        out = probe.summarize(p, check_residual_adds=True)["residual_checks"]
        self.assertIsNone(out["first_add_output"])
        self.assertIsNone(out["second_add_output"])
        with self.assertRaisesRegex(ValueError, "edge capture"):
            probe.summarize(with_head(), block=3, check_residual_adds=True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            probe.summarize(p, check_residual_adds=1)

    def test_terminal_rms_uses_bound_words_and_bound_guard_not_producer(self):
        p = coherent_edges()
        p["successor"] = "head"
        bound = p["sites"][-1]
        bound["value_bits"][12:] = list(map(bits, [-2, 2, -2, 2]))
        bound["value_bits"][0] = 0x7F800000
        p["sites"][-2]["guard_bits"] = 1
        out = probe.summarize(p, batch=1, head_input_rms=True, check_residual_adds=True)
        self.assertIsNone(out["residual_checks"]["second_add_output"])
        head = out["head_input_rms"]
        self.assertEqual(
            (head["site"], head["guard_scope"]), ("successor_bound_input", "bound_input")
        )
        self.assertEqual(head["centered_rms"]["flat_positions"], 1)
        self.assertEqual(head["centered_rms"]["maximum"]["rms"], 2)
        self.assertEqual(head["centered_rms"]["maximum"]["position"], 1)
        self.assertIsNone(probe.summarize(p, head_input_rms=True)["head_input_rms"]["centered_rms"])
        bound["guard_bits"] = 2
        head = probe.summarize(p, batch=1, head_input_rms=True)["head_input_rms"]
        self.assertIsNone(head["centered_rms"])
        self.assertEqual(head["guards"], [2])


def paired_graph():
    p = with_head()
    feed = p["graphs"][0]["diagnostic"]
    feed.update(forward_flags=[0] * 4, submitted_forward="9", parameter_revision="1")
    return p


class PairedScales(unittest.TestCase):
    @staticmethod
    def read(payload, eps=(1e-5, 1e-5), **kwargs):
        result = probe.summarize(payload, block=3, paired_input_scales=eps, **kwargs)
        json.dumps(result, allow_nan=False)
        return result["paired_input_scales"]

    def test_noncoincident_minima_and_both_capture_formats(self):
        p = coherent_edges()
        p["successor"] = "head"
        # The two individual minima are both zero, but on different rows.
        feed = p["sites"][3]["value_bits"]
        head = p["sites"][-1]["value_bits"]
        feed[12:] = list(map(bits, [-2, 2, -2, 2]))
        head[8:12] = list(map(bits, [-3, 3, -3, 3]))
        self.assertNotIn("paired_input_scales", probe.summarize(p))
        a = self.read(p, batch=1, position=0, check_residual_adds=True, head_input_rms=True)
        self.assertEqual(a, self.read(p, batch=1, position=1))
        self.assertEqual(a["feed"]["site"], "feed_bound_input")
        self.assertEqual(a["head"]["site"], "successor_bound_input")
        self.assertEqual(a["head"]["guards"], [0])
        self.assertNotIn("centered_rms", a["head"])
        g = paired_graph()
        g["graphs"][0]["diagnostic"]["activation_bits"][0] = feed
        g["graphs"][1]["diagnostic"]["activation_bits"][0] = head
        b = self.read(g, batch=1)
        self.assertEqual(b["feed"]["graph_submitted_forward"], "9")
        self.assertEqual(b["head"]["graph_submitted_forward"], "3")
        self.assertEqual(b["feed"]["guard_scope"], "whole_feed_graph")
        self.assertEqual(b["head"]["guard_scope"], "whole_head_graph")
        entry = a["minimum"]
        self.assertEqual(entry, b["minimum"])
        self.assertEqual(entry["position"], 1)
        self.assertEqual((entry["feed_centered_rms"], entry["head_centered_rms"]), (2, 0))
        eps = Fraction(probe.f32_from_bits(bits(1e-5)))
        ratio = Fraction(
            int(entry["squared_product_numerator"]), int(entry["squared_product_denominator"])
        )
        self.assertEqual(ratio, (4 + eps) * eps)
        self.assertAlmostEqual(entry["denominator_product"] ** 2, float(ratio))
        self.assertEqual(self.read(p, batch=1, eps=(1e-6, 1e-3))["minimum"]["position"], 0)

    def test_uses_exact_order_even_if_binary64_products_tie(self):
        p = coherent_edges()
        p["successor"] = "head"
        feed = p["sites"][3]["value_bits"]
        feed[:8] = [1, 0, 0, 0, 0, 0, 0, 0]  # one minimum subnormal versus a flat row
        m = self.read(p, (1, 1))["minimum"]
        self.assertEqual((m["position"], m["denominator_product"]), (1, 1))
        feed[0] = bits(-0.0)
        self.assertEqual(self.read(p, (1, 1))["minimum"]["position"], 0)
        feed[:8] = [0x7F7FFFFF, 0xFF7FFFFF] * 4
        p["sites"][-1]["value_bits"][:8] = feed[:8]
        self.assertGreater(self.read(p)["minimum"]["denominator_product"], 1e76)

    def test_only_bound_guards_and_selected_batch_nonfinites_suppress_scale(self):
        p = coherent_edges()
        p["successor"] = "head"
        p["sites"][2]["guard_bits"] = 4
        p["sites"][3]["value_bits"][7] = 0x7FC00000
        result = self.read(p)
        self.assertIsNone(result["minimum"])
        self.assertEqual(result["feed"]["nonfinite_words"], 1)
        self.assertIsNotNone(self.read(p, batch=1)["minimum"])
        p["sites"][-1]["guard_bits"] = 1
        self.assertIsNone(self.read(p, batch=1)["minimum"])
        g = paired_graph()
        for i in (0, 1):
            slot = g["graphs"][i]["diagnostic"]
            slot["prediction_flags"] = 8
            self.assertIsNone(self.read(g)["minimum"])
            slot["prediction_flags"] = 0
            slot["activation_bits"][0][10] = 0x7F800000
            self.assertIsNone(self.read(g, batch=1)["minimum"])
            slot["activation_bits"][0][10] = 0

    def test_pair_requires_terminal_bindings_guards_width_and_counters(self):
        with self.assertRaisesRegex(ValueError, "do not contain"):
            self.read(edge())
        g = paired_graph()
        g["graphs"].insert(-1, {"name": "block.4.feed_forward"})
        with self.assertRaisesRegex(ValueError, "terminal feed"):
            self.read(g)
        g = paired_graph()
        feed = g["graphs"][0]["diagnostic"]
        feed["forward_flags"].pop()
        with self.assertRaisesRegex(ValueError, "feed graph guards"):
            self.read(g)
        feed["forward_flags"].append(0)
        feed["submitted_forward"] = True
        with self.assertRaisesRegex(ValueError, "feed graph counters"):
            self.read(g)
        g = paired_graph()
        head = g["graphs"][-1]["diagnostic"]
        head["activation_shapes"][0] = [2, 2, 3]
        head["activation_bits"][0] = [0] * 12
        with self.assertRaisesRegex(ValueError, "widths differ"):
            self.read(g)
        with self.assertRaisesRegex(ValueError, "widths differ"):
            probe.summarize(g, block=3, head_input_rms=True)

    def test_requires_positive_finite_representable_epsilons(self):
        g = paired_graph()
        for eps in (None, 0, True, -1, 1e-60, 1e40, float("inf"), float("nan"), "1e-5"):
            with self.subTest(eps=eps), self.assertRaisesRegex(ValueError, "epsilon"):
                self.read(g, (1, eps))
        for pair in ((), (1,), [1, 2, 3], True):
            with self.assertRaisesRegex(ValueError, "two epsilons"):
                self.read(g, pair)
        result = self.read(g, (2**-149, 2**-148))
        self.assertEqual((result["feed"]["epsilon_bits"], result["head"]["epsilon_bits"]), (1, 2))


class ResidualRows(unittest.TestCase):
    def test_truncated_feed_guard_cannot_produce_a_clean_row(self):
        p = feed_channels()
        p["graphs"][0]["diagnostic"]["forward_flags"] = [0]
        for selection in (None, (1, 0)):
            with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "feed graph guards"):
                probe.summarize(p, block=3, compare_feed_channels_at=selection)

    def test_head_input_rms_uses_every_position_in_only_one_batch(self):
        p = with_head()
        g = p["graphs"][1]["diagnostic"]
        g["activation_bits"][0] = list(
            map(bits, [9, 11, 9, 11, -3, 3, 3, -3, -0.0, 0, 0, -0.0, 7, 7, 7, 7])
        )
        self.assertNotIn("head_input_rms", probe.summarize(p, block=3))
        summary = probe.summarize(
            p, block=3, position=1, head_position_spans_at=1, head_input_rms=True
        )
        self.assertEqual(summary["head_position_spans"]["span_by_channel"], [7, 10, 0])
        info = summary["head_input_rms"]
        self.assertEqual(info["activation_index"], 0)
        self.assertEqual(info["guard_scope"], "whole_head_graph")
        rms = info["centered_rms"]
        self.assertEqual((rms["minimum"]["rms"], rms["maximum"]["rms"]), (1, 3))
        self.assertEqual((rms["minimum"]["position"], rms["maximum"]["position"]), (0, 1))
        self.assertEqual(rms["flat_positions"], 0)
        flat = probe.summarize(p, block=3, batch=1, head_input_rms=True)["head_input_rms"]
        self.assertEqual(flat["centered_rms"]["flat_positions"], 2)
        self.assertEqual(flat["centered_rms"]["minimum"], flat["centered_rms"]["maximum"])
        self.assertEqual(flat["centered_rms"]["maximum"]["position"], 0)

    def test_head_input_variance_is_exact_for_extreme_f32_words_and_large_shifts(self):
        for row in (
            [0x00000001, 0x80000001, 0, 0x80000000],
            [0x7F7FFFFF, 0xFF7FFFFF, 1, 0x80000000],
            [bits(2**100)] * 3 + [bits(2**100 + 2**77)],
        ):
            p = with_head()
            g = p["graphs"][1]["diagnostic"]
            g["activation_bits"][0] = row * 4
            info = probe.summarize(p, block=3, head_input_rms=True)["head_input_rms"]
            rms = info["centered_rms"]
            json.dumps(info, allow_nan=False)
            values = [Fraction(probe.f32_from_bits(x)) for x in row]
            mean = sum(values) / 4
            variance = sum((v - mean) ** 2 for v in values) / 4
            numerator = int(rms["minimum"]["variance_numerator"])
            self.assertEqual(Fraction(numerator, int(rms["variance_denominator"])), variance)
            self.assertGreater(rms["minimum"]["rms"], 0)
            self.assertEqual(rms["minimum"], rms["maximum"])

    def test_head_input_rms_never_turns_guarded_or_missing_data_into_a_flat_row(self):
        p = with_head()
        g = p["graphs"][1]["diagnostic"]
        g["activation_bits"][0][11] = 0x7F800000
        g["activation_bits"][0][12] = 0x7FC00042

        def read(batch):
            return probe.summarize(p, block=3, batch=batch, head_input_rms=True)["head_input_rms"]

        self.assertEqual(read(0)["centered_rms"]["flat_positions"], 2)
        self.assertEqual(read(1)["nonfinite_words"], 2)
        self.assertIsNone(read(1)["centered_rms"])
        g["forward_flags"][0] = 8
        self.assertIsNone(read(0)["centered_rms"])
        self.assertEqual(read(0)["guards"][0], 8)
        g["activation_bits"][0].pop()
        with self.assertRaisesRegex(ValueError, "activation words"):
            read(0)
        with self.assertRaisesRegex(ValueError, "do not contain"):
            probe.summarize(edge(), head_input_rms=True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            probe.summarize(with_head(), block=3, head_input_rms=1)

    def test_head_channel_spans_are_across_all_positions_only_in_the_selected_batch(self):
        p = with_head()
        self.assertNotIn("head_position_spans", probe.summarize(p, block=3))

        def spans(stage, batch, position):
            return probe.summarize(
                p, block=3, batch=batch, position=position, head_position_spans_at=stage
            )["head_position_spans"]

        a = spans(1, 0, 0)
        self.assertEqual(a, spans(1, 0, 1))
        self.assertEqual(a["span_by_channel"], [7.0, 10.0, 0.0])
        self.assertEqual(spans(1, 1, 0)["span_by_channel"], [0.0] * 3)
        self.assertEqual(spans(0, 0, 0)["span_by_channel"], [0.0] * 4)
        self.assertEqual((a["activation_index"], a["positions"], a["width"]), (1, 2, 3))
        self.assertEqual((a["graph_submitted_forward"], a["graph_parameter_revision"]), ("3", "7"))
        self.assertEqual((a["guard_scope"], a["guards"]), ("whole_head_graph", [0] * 6))

    def test_guarded_or_nonfinite_head_data_cannot_supply_a_numeric_span(self):
        p = with_head()
        g = p["graphs"][1]["diagnostic"]

        def read(batch=0):
            result = probe.summarize(p, block=3, batch=batch, head_position_spans_at=1)[
                "head_position_spans"
            ]
            json.dumps(result, allow_nan=False)
            return result

        g["activation_bits"][1][6] = 0x7FC00042
        g["activation_bits"][1][11] = 0xFF800000
        self.assertEqual(read()["span_by_channel"], [7.0, 10.0, 0.0])
        self.assertEqual(read(1)["nonfinite_words"], 2)
        self.assertIsNone(read(1)["span_by_channel"])
        g["prediction_flags"] = 8
        self.assertIsNone(read()["span_by_channel"])
        self.assertEqual(read()["guards"][-1], 8)
        g["prediction_flags"] = 0
        g["forward_flags"][1] = 4
        self.assertIsNone(read()["span_by_channel"])

    def test_missing_or_malformed_head_data_is_rejected_only_when_requested(self):
        with self.assertRaisesRegex(ValueError, "do not contain"):
            probe.summarize(edge(), head_position_spans_at=0)
        for edit in (
            lambda p, g: p["graphs"].pop(),
            lambda p, g: p["graphs"].append(p["graphs"][1]),
            lambda p, g: g["activation_shapes"].pop(),
            lambda p, g: g["activation_shapes"].__setitem__(0, [1, 4, 4]),
            lambda p, g: g["activation_shapes"].__setitem__(1, [True, 2, 3]),
            lambda p, g: g["activation_bits"][1].pop(),
            lambda p, g: g["activation_bits"][1].__setitem__(11, True),
            lambda p, g: g["forward_flags"].pop(),
            lambda p, g: g.update(prediction_flags=True),
            lambda p, g: g.update(parameter_revision="02"),
            lambda p, g: p.pop("counter_encoding"),
        ):
            p = with_head()
            edit(p, p["graphs"][1]["diagnostic"])
            self.assertNotIn("head_position_spans", probe.summarize(p, block=3))
            with self.assertRaises(ValueError):
                probe.summarize(p, block=3, head_position_spans_at=1)
        for stage in (-1, True, 2):
            with self.assertRaises(ValueError):
                probe.summarize(with_head(), block=3, head_position_spans_at=stage)
        with patch.object(probe, "MAX_SPAN_WIDTH", 2), self.assertRaisesRegex(ValueError, "budget"):
            probe.summarize(with_head(), block=3, head_position_spans_at=1)

    def test_compare_all_selected_batch_positions_to_one_recorded_channel_vector(self):
        p = feed_channels()
        g = p["graphs"][0]["diagnostic"]
        g["activation_bits"][1][7] = bits(6.0)
        g["activation_bits"][1][10] = bits(0.0)
        g["forward_flags"][1] = 8
        self.assertNotIn("feed_channel_comparison", probe.summarize(p, block=3))

        def compare(batch, position):
            return probe.summarize(
                p, block=3, batch=batch, position=position, compare_feed_channels_at=(1, 0)
            )["feed_channel_comparison"]

        a, b = compare(0, 0), compare(1, 1)
        self.assertEqual(a, compare(0, 1))  # The row selector does not limit the across-time check.
        self.assertEqual(
            (a["word_differences"], a["positions_with_word_differences"], a["pairs"]), (1, 1, 8)
        )
        self.assertEqual(a["first_word_difference"], {"position": 1, "channel": 3})
        self.assertEqual((a["unequal_finite_pairs"], a["all_finite_equal"]), (1, False))
        self.assertEqual(
            (b["word_differences"], b["unequal_finite_pairs"], b["all_finite_equal"]), (1, 0, True)
        )
        self.assertEqual((a["guard_scope"], a["guards"]), ("whole_feed_graph", [0, 8, 0, 0, 0, 0]))
        self.assertEqual(
            (a["model_slot"], a["graph_submitted_forward"], a["graph_parameter_revision"]),
            (1, "12", "7"),
        )

    def test_feed_comparison_preserves_nonfinite_words_without_claiming_numeric_equality(self):
        p = feed_channels()
        g = p["graphs"][0]["diagnostic"]
        g["parameter_bits"][0][1] = 0x7FC00042
        g["activation_bits"][1][1] = 0x7FC00042
        g["activation_bits"][1][5] = 0x7F800000
        actual = probe.summarize(p, block=3, compare_feed_channels_at=(1, 0))[
            "feed_channel_comparison"
        ]
        self.assertEqual(
            (actual["word_differences"], actual["nonfinite_pairs"], actual["unequal_finite_pairs"]),
            (1, 2, 0),
        )
        self.assertIsNone(actual["all_finite_equal"])
        json.dumps(actual, allow_nan=False)

    def test_feed_comparison_rejects_missing_or_mismatched_stage_slot_and_owner(self):
        for change in (
            lambda p, e, g: g.pop("parameter_shapes"),
            lambda p, e, g: g["parameter_shapes"].__setitem__(0, [2, 2]),
            lambda p, e, g: g["activation_shapes"].__setitem__(1, [1, 4, 4]),
            lambda p, e, g: g["activation_bits"][1].pop(),
            lambda p, e, g: g["parameter_bits"][0].__setitem__(1, False),
            lambda p, e, g: g.update(parameter_revision="02"),
            lambda p, e, g: e.update(model_slots=[-1]),
            lambda p, e, g: p.update(direct_model_slots=[1]),
            lambda p, e, g: p["model_parameter_shapes"].__setitem__(1, [2, 2]),
            lambda p, e, g: p["graphs"].append(dict(name="other", model_slots=[1])),
        ):
            p = feed_channels()
            entry = p["graphs"][0]
            change(p, entry, entry["diagnostic"])
            with self.assertRaises(ValueError):
                probe.summarize(p, block=3, compare_feed_channels_at=(1, 0))
        for selection in ((1, 1), (-1, 0), (2, 0), (True, 0), (0,)):
            with self.assertRaises(ValueError):
                probe.summarize(feed_channels(), block=3, compare_feed_channels_at=selection)
        with self.assertRaisesRegex(ValueError, "do not contain"):
            probe.summarize(edge(), compare_feed_channels_at=(1, 0))

    def test_selected_row_and_nonzero_flat_vs_signed_zeros(self):
        p = edge()
        z = probe.summarize(p)["sites"]["first_add_output"]
        self.assertEqual(
            (z["pattern"], z["zero_words"], z["negative_zero_words"]), ("all_zero", 4, 2)
        )
        x = probe.summarize(p, position=1)["sites"]["first_add_output"]
        self.assertEqual(
            (x["pattern"], x["first_bits"], x["distance_to_constant_linf"]),
            ("constant_nonzero", bits(2.0), 0.0),
        )
        s = probe.summarize(p, block=3, batch=1, position=1)
        y = s["sites"]["first_add_output"]
        self.assertEqual(
            (y["pattern"], y["first_minus_last"], y["distance_to_constant_linf"]),
            ("varying", -6.0, 3.0),
        )
        self.assertTrue(y["all_guards_clear"])
        self.assertEqual(s["block"], 3)
        self.assertEqual(
            s["copy_word_differences"], {"first_add_to_feed": 0, "second_add_to_successor": 0}
        )

    def test_raw_copy_mismatch_even_for_equal_numeric_zeros(self):
        p = edge()
        p["sites"][3]["value_bits"][0] = bits(-0.0)
        p["sites"][6]["value_bits"][2] = bits(4.0)
        out = probe.summarize(p)
        self.assertEqual(
            out["copy_word_differences"], {"first_add_to_feed": 1, "second_add_to_successor": 1}
        )
        self.assertEqual(out["sites"]["feed_bound_input"]["pattern"], "all_zero")

    def test_guards_and_nonfinite_words_do_not_become_zero(self):
        p = edge()
        p["sites"][2]["value_bits"][0] = 0x7FC000AB
        p["sites"][2]["value_bits"][3] = 0xFF800000
        p["sites"][2]["guard_bits"] = 0x80000001
        out = probe.summarize(p)
        x = out["sites"]["first_add_output"]
        self.assertFalse(x["all_guards_clear"])
        self.assertEqual(x["guards"], [0x80000001])
        self.assertEqual(
            (x["pattern"], x["nonfinite_words"], x["first_bits"]), ("nonfinite", 2, 0x7FC000AB)
        )
        self.assertIsNone(x["distance_to_constant_linf"])
        self.assertIsNone(x["first_minus_last"])
        json.dumps(out, allow_nan=False)

    def test_graph_copy_never_fills_missing_producer_or_inherits_a_per_site_guard(self):
        p = graph()
        p["graphs"][0]["diagnostic"]["forward_flags"][1] = 7
        out = probe.summarize(p, block=3, position=1)
        self.assertIsNone(out["sites"]["first_add_output"])
        self.assertIsNone(out["sites"]["second_add_output"])
        self.assertEqual(sum(site is not None for site in out["sites"].values()), 1)
        self.assertEqual(
            out["copy_word_differences"],
            {"first_add_to_feed": None, "second_add_to_successor": None},
        )
        s = out["sites"]["feed_bound_input"]
        self.assertEqual(
            (s["pattern"], s["guard_scope"], s["guards"]),
            ("constant_nonzero", "whole_feed_graph", [0, 7, 0, 0, 0]),
        )

    def test_absent_duplicate_or_wrong_order_is_not_evidence(self):
        for edit in [
            lambda p: p["sites"].pop(),
            lambda p: p["sites"].reverse(),
            lambda p: p["sites"][2].update(name="feed_bound_input"),
        ]:
            p = edge()
            edit(p)
            with self.assertRaisesRegex(ValueError, "missing or reordered"):
                probe.summarize(p)
        p = graph()
        with self.assertRaisesRegex(ValueError, "one matching"):
            probe.summarize(p)
        p["graphs"].append(copy.deepcopy(p["graphs"][0]))
        with self.assertRaisesRegex(ValueError, "one matching"):
            probe.summarize(p, block=3)

    def test_invalid_word_shape_byte_count_and_index(self):
        for mutate in [
            lambda p: p.update(shape=[2, True, 4]),
            lambda p: p.update(shape=[2, 2, 0]),
            lambda p: p.update(captured_bytes=475),
            lambda p: p["sites"][1].update(guard_bits=False),
            lambda p: p["sites"][4]["value_bits"].pop(),
            lambda p: p["sites"][5]["value_bits"].append(bits(1.0)),
            lambda p: p["sites"][4]["value_bits"].__setitem__(15, -1),
        ]:
            p = edge()
            mutate(p)
            with self.assertRaises(ValueError):
                probe.summarize(p)
        for kw in [{"block": 0}, {"position": -1}, {"batch": 2}, {"position": True}]:
            with self.assertRaises(ValueError):
                probe.summarize(edge(), **kw)

    def test_over_budget_is_rejected_before_examining_frame_words(self):
        p = edge()
        width = probe.MAX_EDGE_BYTES // (4 * len(probe.SITES))
        p.update(shape=[1, 1, width], captured_bytes=4 * len(probe.SITES) * (width + 1))
        with self.assertRaisesRegex(ValueError, "byte budget"):
            probe.summarize(p)

    def test_unqualified_reports_and_bad_counters(self):
        for k, v in [
            ("schema", "spiraltorch.byte_residual_edge_observation.v1"),
            ("diagnostic_only", 1),
            ("release_ready", True),
            ("submitted_forward", "01"),
            ("parameter_revision", "18446744073709551616"),
            ("submitted_forward", 1),
            ("value_encoding", "numeric"),
        ]:
            p = edge()
            p[k] = v
            with self.assertRaises(ValueError):
                probe.summarize(p)

    def test_reader_preserves_input_identity_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.json"
            raw = json.dumps(edge()).encode()
            path.write_bytes(raw)
            pin = hashlib.sha256(raw).hexdigest()
            digest, p = probe.read_payload(path, pin)
            self.assertEqual((digest, p), (pin, edge()))
            with patch.object(probe, "MAX_INPUT", len(raw) - 1):
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    probe.read_payload(path)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                probe.read_payload(path, "a" * 64)
            for bad in [b'{"sites":[],"sites":[]}', b'{"x":NaN}', b""]:
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    probe.read_payload(path)


if __name__ == "__main__":
    unittest.main()
