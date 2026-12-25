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


def copy_graphs(blocks=2, *, geometry=True, queries=True):
    """Synthetic slot coverage, activations and guards, never a model or weights."""
    graphs = []
    shapes = [[256, 4], [3, 4]]
    direct = [0, 1]

    def add(name, *stages):
        slot = len(shapes)
        shapes.extend([[stages[0][0], stages[1][0]], [stages[1][0]]])
        graphs.append(
            {
                "name": name,
                "model_slots": [slot, slot + 1],
                "diagnostic": {
                    "activation_shapes": [[2, 3, width] for width, _ in stages],
                    "activation_bits": [[bits(value)] * (6 * width) for width, value in stages],
                    "forward_flags": [0] * (len(stages) + 3),
                    "prediction_flags": 0,
                    "parameter_revision": str(1 + len(graphs)),
                    "submitted_forward": str(3 + len(graphs)),
                },
            }
        )

    if geometry:
        add("geometry.projection", (4, 1), (2, 9))
        direct.extend(range(len(shapes), len(shapes) + 2 + blocks))
        shapes.extend([[1]] * (2 + blocks))
        if queries:
            router = len(shapes)
            shapes.extend([[2, 2]] * blocks)
            for i in range(blocks):
                add(f"geometry.query.{i}", (2, 7), (4, 3), (4, 5))
                graphs[-1]["model_slots"].append(router + i)
    for i in range(blocks):
        # The QKV input is the terminal prediction, not the pre graph's
        # input or its first stage. The second block sees a different skip.
        add(f"block.{i}.pre", (4, 1 + i), (4, 6), (3, i))
        add(f"block.{i}.attention.qkv", (3, i), (6, 5))
        add(f"block.{i}.attention.output", (2, 3), (4, 8))
        add(f"block.{i}.feed_forward", (4, 9), (4, 10))
    add("head", (4, 19), (256, 1))
    return {
        **header(probe.GRAPH),
        "counter_encoding": "u64_decimal_strings",
        "graphs": graphs,
        "direct_model_slots": direct,
        "model_parameter_shapes": shapes,
    }


class HeadLayerNorm(unittest.TestCase):
    @staticmethod
    def capture():
        p = copy_graphs()
        entry = p["graphs"][-1]
        entry["model_slots"].extend(
            range(len(p["model_parameter_shapes"]), len(p["model_parameter_shapes"]) + 2)
        )
        shapes = [[4], [4], [4, 256], [256]]
        p["model_parameter_shapes"][-2:] = copy.deepcopy(shapes)
        # With epsilon=3 the first two rows of batch 1 normalize to +/-0.5.
        x = [0] * 12 + [-1, 1, -1, 1, 1, -1, 1, -1, 4, 4, 4, 4]
        bias = [1, 0, 0, -1]
        y = bias * 3 + [-0.0, -0.5, 0, -0.75, 2, 0.5, 0, -1.25] + bias
        entry["diagnostic"].update(
            parameter_shapes=shapes,
            parameter_bits=[
                list(map(bits, [2, -1, 0, 0.5])),
                list(map(bits, bias)),
                [0] * 1024,
                [0] * 256,
            ],
            activation_shapes=[[2, 3, 4], [2, 3, 4], [2, 3, 256]],
            activation_bits=[list(map(bits, x)), list(map(bits, y)), [0] * 1536],
            forward_flags=[0] * 6,
        )
        return p

    @staticmethod
    def check(p, position=0, batch=1):
        return probe.summarize(p, batch=batch, position=position, head_layer_norm_epsilon=3)[
            "head_layer_norm"
        ]

    def test_same_row_and_swapped_outputs_with_identical_channel_spans(self):
        p = self.capture()
        self.assertNotIn("head_layer_norm", probe.summarize(p))
        result = self.check(p)
        self.assertEqual(result["epsilon_bits"], bits(3))
        self.assertEqual(result["comparison"]["aligned_numeric_differences"], 0)
        self.assertEqual(result["comparison"]["unique_input_position"], 0)
        self.assertEqual(result["comparison"]["minimum_linf"], 0)

        def spans():
            return probe.summarize(p, batch=1, head_position_spans_at=1)["head_position_spans"]

        before = spans()
        y = p["graphs"][-1]["diagnostic"]["activation_bits"][1]
        y[12:16], y[16:20] = y[16:20], y[12:16]
        self.assertEqual(spans(), before)
        for pos in (0, 1):
            c = self.check(p, pos)["comparison"]
            self.assertEqual(c["aligned_numeric_differences"], 6)
            self.assertEqual(c["first_aligned_difference"]["position"], 0)
            self.assertEqual(c["unique_input_position"], 1 - pos)
            self.assertEqual(c["same_position_linf"], 2)
            self.assertEqual(c["minimum_linf"], 0)
            self.assertTrue(c["strictly_closer_other_input"])
        self.assertFalse(self.check(p, 2)["comparison"]["strictly_closer_other_input"])

    def test_tied_candidates_are_not_evidence_of_row_identity(self):
        p = self.capture()
        x = p["graphs"][-1]["diagnostic"]["activation_bits"][0]
        x[:12] = list(map(bits, [0] * 4 + [1] * 4 + [-1] * 4))
        c = self.check(p, batch=0)["comparison"]
        self.assertEqual(c["minimizer_count"], 3)
        self.assertIsNone(c["unique_input_position"])
        self.assertFalse(c["strictly_closer_other_input"])
        self.assertEqual(c["max_aligned_abs_error"], 0)

    def test_selected_batch_and_whole_head_guards(self):
        p = self.capture()
        g = p["graphs"][-1]["diagnostic"]
        for data in g["activation_bits"][:2]:
            previous, data[0] = data[0], 0x7FC00001
            self.assertIsNone(self.check(p, batch=0)["comparison"])
            self.assertIsNotNone(self.check(p)["comparison"])
            data[0] = previous
        for data in g["parameter_bits"][:2]:
            previous, data[0] = data[0], 0x7F800000
            self.assertIsNone(self.check(p)["comparison"])
            data[0] = previous
        g["forward_flags"][-1] = 1
        self.assertIsNone(self.check(p)["comparison"])
        g["forward_flags"][-1] = 0
        g["prediction_flags"] = 1
        self.assertIsNone(self.check(p)["comparison"])

    def test_reference_overflow_suppresses_the_entire_comparison(self):
        p = self.capture()
        g = p["graphs"][-1]["diagnostic"]
        g["parameter_bits"][0][0] = g["parameter_bits"][1][0] = 0x7F7FFFFF
        result = self.check(p)
        self.assertIsNone(result["comparison"])
        self.assertEqual(result["reference_overflow_at"], 1)
        g["activation_bits"][0][12:16] = [bits(12), 0, 0, 0]
        self.assertEqual(self.check(p)["reference_overflow_at"], 0)

    def test_malformed_evidence_and_unspecified_topology(self):
        with self.assertRaises(ValueError):
            self.check(edge())
        for eps in (True, 0, -1, 1e-80, 1e80, float("nan")):
            with self.assertRaises(ValueError):
                probe.summarize(self.capture(), head_layer_norm_epsilon=eps)
        for mutate in (
            lambda p, e, g: e["model_slots"].reverse(),
            lambda p, e, g: p["model_parameter_shapes"][-4].append(1),
            lambda p, e, g: g["parameter_shapes"][0].__setitem__(0, 4.0),
            lambda p, e, g: g["parameter_bits"][1].pop(),
            lambda p, e, g: g["parameter_bits"][0].__setitem__(1, True),
            lambda p, e, g: g["activation_shapes"][1].__setitem__(2, 3),
            lambda p, e, g: g["activation_shapes"][2].__setitem__(2, 255),
            lambda p, e, g: g["activation_bits"][2].pop(),
            lambda p, e, g: g["forward_flags"].pop(),
        ):
            p = self.capture()
            entry = p["graphs"][-1]
            mutate(p, entry, entry["diagnostic"])
            with self.assertRaises(ValueError):
                self.check(p)

    def test_normalization_rounds_subnormals_and_midpoints_before_affine(self):
        for lower in (0, 1, 0x007FFFFF, bits(0.5), bits(1) - 1, bits(1)):
            midpoint = probe._f32_units(lower) + probe._f32_units(lower + 1)
            for sign in (1, -1):
                expected = (lower + (lower & 1)) | (0x80000000 if sign < 0 else 0)
                self.assertEqual(probe._normalized_rne(sign * midpoint, 1 << 300), expected)
        # Rounding to one subnormal step before multiplication is observable.
        row = list(probe._layer_norm_row([1, 0], [bits(2)] * 2, [0] * 2, bits(0.25)))
        self.assertEqual(row, [2, 0x80000002])


class GraphCopies(unittest.TestCase):
    def check(self, data, batch=1):
        return probe.summarize(data, batch=batch, check_graph_copies=True)["graph_copies"]

    def test_copies_use_terminal_pre_and_peer_wave_inputs_across_all_blocks(self):
        p = copy_graphs()
        self.assertNotIn("graph_copies", probe.summarize(p))
        checked = self.check(p)
        combined = probe.summarize(
            p, block=1, batch=1, position=2, check_graph_copies=True, check_attention_values=True
        )
        self.assertEqual(combined["graph_copies"], checked)
        self.assertIn("attention_values", combined)
        self.assertEqual(checked["blocks"], 2)
        self.assertEqual(checked["sites"]["block.1.pre.prediction"]["activation_index"], 2)
        pairs = checked["comparisons"]
        self.assertEqual(
            [c["kind"] for c in pairs],
            ["embedding_sum_consumers", "wave_consumers", "pre_to_qkv", "pre_to_qkv"],
        )
        self.assertEqual([c["comparison"]["words_checked"] for c in pairs], [12, 6, 9, 9])
        for pair in pairs:
            self.assertEqual(pair["comparison"]["word_differences"], 0)
            self.assertIsNone(pair["comparison"]["first_difference"])

    def test_no_implied_peers_for_ordinary_shared_or_single_query_models(self):
        for p, kinds in (
            (copy_graphs(1, geometry=False), ["pre_to_qkv"]),
            (copy_graphs(1), ["embedding_sum_consumers", "pre_to_qkv"]),
            (
                copy_graphs(2, queries=False),
                ["embedding_sum_consumers", "pre_to_qkv", "pre_to_qkv"],
            ),
        ):
            self.assertEqual([c["kind"] for c in self.check(p)["comparisons"]], kinds)

    def test_missing_geometry_cannot_be_mistaken_for_an_ordinary_model(self):
        for removed in (slice(1, 3), slice(0, 3)):
            p = copy_graphs()
            del p["graphs"][removed]
            with self.assertRaisesRegex(ValueError, "coverage|direct parameter slots"):
                self.check(p)
        for slot in (0, True, -1, 999):
            p = copy_graphs()
            p["graphs"][-1]["model_slots"][0] = slot
            with self.assertRaisesRegex(ValueError, "model slot"):
                self.check(p)
        p = copy_graphs(queries=False)
        for _ in range(2):
            p["direct_model_slots"].append(len(p["model_parameter_shapes"]))
            p["model_parameter_shapes"].append([2, 2])
        self.assertEqual(len(self.check(p)["comparisons"]), 3)

    def test_exact_word_differences_only_at_the_correct_endpoint_and_batch(self):
        for index, name, channel in [
            (0, "geometry.projection", 3),
            (1, "geometry.query.1", 1),
            (2, "block.0.attention.qkv", 2),
            (3, "block.1.attention.qkv", 2),
        ]:
            p = copy_graphs()
            g = next(e["diagnostic"] for e in p["graphs"] if e["name"] == name)
            g["activation_bits"][0][-1] ^= 0x80000000 if index == 2 else 1
            self.assertEqual(
                self.check(p, 0)["comparisons"][index]["comparison"]["word_differences"], 0
            )
            pairs = self.check(p)["comparisons"]
            with self.subTest(name=name):
                self.assertEqual(
                    [i for i, c in enumerate(pairs) if c["comparison"]["word_differences"]], [index]
                )
                self.assertEqual(pairs[index]["comparison"]["signed_zero_only"], int(index == 2))
                self.assertEqual(
                    pairs[index]["comparison"]["first_difference"],
                    {"position": 2, "channel": channel},
                )

    def test_invalid_words_or_whole_graph_guards_suppress_affected_comparisons(self):
        p = copy_graphs()
        pre = p["graphs"][3]["diagnostic"]
        pre["activation_bits"][-1][-1] = 0x7FC01234
        self.assertIsNone(self.check(p)["comparisons"][2]["comparison"])
        self.assertIsNotNone(self.check(p, 0)["comparisons"][2]["comparison"])
        self.assertIsNotNone(self.check(p)["comparisons"][0]["comparison"])
        for key in ("forward_flags", "prediction_flags"):
            pre[key] = [1] + [0] * 5 if key == "forward_flags" else 1
            self.assertEqual(
                [c["comparison"] is None for c in self.check(p, 0)["comparisons"]],
                [True, False, True, False],
            )
            pre[key] = [0] * 6 if key == "forward_flags" else 0

    def test_rejects_unpaired_layouts_missing_copies_and_non_graph_sources(self):
        for change in (
            lambda g: g.pop(2),
            lambda g: g.pop(0),
            lambda g: g.insert(2, g[1]),
            lambda g: g[3]["diagnostic"]["activation_shapes"].__setitem__(-1, [2, 1, 9]),
            lambda g: g[2]["diagnostic"]["activation_shapes"].__setitem__(0, [1, 6, 2]),
            lambda g: g[2]["diagnostic"]["activation_bits"][0].pop(),
            lambda g: g[4]["diagnostic"].update(submitted_forward="05"),
            lambda g: g[4]["diagnostic"]["activation_bits"][0].__setitem__(0, False),
        ):
            p = copy_graphs()
            change(p["graphs"])
            with self.assertRaises(ValueError):
                self.check(p)
        p = copy_graphs()
        qkv = p["graphs"][4]["diagnostic"]
        qkv["activation_shapes"][0][-1] = 2
        qkv["activation_bits"][0] = [0] * 12
        with self.assertRaisesRegex(ValueError, "widths differ"):
            self.check(p)
        with self.assertRaisesRegex(ValueError, "residual edges"):
            self.check(edge())
        with self.assertRaisesRegex(ValueError, "boolean"):
            probe.summarize(p, check_graph_copies=1)


class ResidualContrasts(unittest.TestCase):
    def inspect(self, payload, **kwargs):
        result = probe.summarize(payload, residual_contrasts=True, **kwargs)
        return result["residual_contrasts"]["comparison"]

    def test_graph_distinguishes_which_binding_looks_like_the_unmodified_input(self):
        p = copy_graphs(1, geometry=False)
        self.assertNotIn("residual_contrasts", probe.summarize(p))
        pre, _, attention, feed, head = [g["diagnostic"]["activation_bits"] for g in p["graphs"]]
        # Only batch 1, position 1 has varying P. Keep the recorded F at 10.
        pre[0][16:20] = list(map(bits, [1, 2, 3, 4]))
        attention[-1][16:20] = list(map(bits, [1, 2, -1, -2]))
        for omit_feed in (False, True):
            for omit_skip in (False, True):
                feed[0][16:20] = list(map(bits, [1, 2, 3, 4] if omit_feed else [2, 4, 2, 2]))
                head[0][16:20] = list(
                    map(bits, [11, 12, 13, 14] if omit_skip else [12, 14, 12, 12])
                )
                c = self.inspect(p, batch=1, position=1)
                self.assertNotIn("first_add_output", c)
                self.assertNotIn("second_add_output", c)
                self.assertEqual(c["projected_attention"]["zero"]["linf_mod_shift"], 2)
                for name, omitted in (
                    ("feed_bound_input", omit_feed),
                    ("successor_bound_input", omit_skip),
                ):
                    gap = c[name]
                    self.assertEqual(gap["block_input"]["linf_mod_shift"], 0 if omitted else 2)
                    self.assertEqual(gap["reference"]["linf_mod_shift"], 2 if omitted else 0)
                via_feed = c["successor_bound_input"]["feed_bound_input"]
                self.assertEqual(via_feed["word_differences"], 4 if omit_skip != omit_feed else 0)
        for batch, position in ((0, 1), (1, 0)):
            c = self.inspect(p, batch=batch, position=position)
            self.assertEqual(c["projected_attention"]["zero"]["linf_mod_shift"], 0)

    def test_direct_producer_differs_from_shifted_binding_and_shared_zero(self):
        p = coherent_edges()
        p["sites"][3]["value_bits"][:4] = [bits(1)] * 4
        p["sites"][6]["value_bits"][:4] = [bits(4)] * 4
        c = self.inspect(p)
        self.assertEqual(c["first_add_output"]["reference"]["word_differences"], 0)
        self.assertEqual(c["feed_bound_input"]["block_input"]["word_differences"], 0)
        self.assertEqual(
            c["feed_bound_input"]["first_add_output"],
            dict(linf=2, linf_mod_shift=0, word_differences=4),
        )
        self.assertEqual(c["second_add_output"]["first_add_output"]["linf"], 0)
        self.assertEqual(c["second_add_output"]["feed_bound_input"]["linf"], 2)
        self.assertEqual(c["successor_bound_input"]["zero"]["linf"], 0)
        self.assertEqual(c["successor_bound_input"]["block_input"]["linf"], 1)

    def test_exact_channel_range_signed_zero_and_lost_low_bits(self):
        p = coherent_edges()
        for i in (0, 4):
            p["sites"][i]["value_bits"][:4] = [bits(2**100)] * 4
        p["sites"][3]["value_bits"][:4] = [0, 1, 0, bits(-0.0)]
        p["sites"][6]["value_bits"][:4] = [bits(2**100)] * 4
        c = self.inspect(p)
        self.assertEqual(c["feed_bound_input"]["block_input"]["linf_mod_shift"], 2**-150)
        self.assertEqual(c["feed_bound_input"]["zero"]["word_differences"], 2)
        # The first sum swallows P and the second swallows the bound skip.
        self.assertEqual(c["feed_bound_input"]["reference"], c["feed_bound_input"]["block_input"])
        self.assertEqual(c["successor_bound_input"]["feed_bound_input"]["linf"], 0)
        self.assertEqual(c["successor_bound_input"]["zero"]["linf"], 0)

    def test_reference_overflow_only_suppresses_dependent_candidates(self):
        p = coherent_edges()
        for i in (0, 1):
            p["sites"][i]["value_bits"][0] = 0x7F7FFFFF
        c = self.inspect(p)
        self.assertIsNone(c["feed_bound_input"]["reference"])
        self.assertIsNone(c["successor_bound_input"]["reference"])
        self.assertEqual(c["successor_bound_input"]["first_add_output"]["linf"], 0)
        p["sites"][4]["value_bits"][0] = 0x7F7FFFFF
        c = self.inspect(p)
        self.assertIsNone(c["successor_bound_input"]["block_input"])
        self.assertIsNotNone(c["successor_bound_input"]["zero"])

    def test_guards_and_selected_batch_nonfinites_fail_closed(self):
        for i, name in enumerate(probe.SITES):
            p = coherent_edges()
            p["sites"][i]["value_bits"][-1] = 0x7FC00000
            self.assertIsNone(self.inspect(p, batch=1))
            self.assertIsNotNone(self.inspect(p, batch=0))
            p["sites"][i]["guard_bits"] = 1
            c = probe.summarize(p, residual_contrasts=True)["residual_contrasts"]
            self.assertEqual(c["unavailable_sites"], [name])
            self.assertIsNone(c["comparison"])
        p = copy_graphs(1, geometry=False)
        p["graphs"][2]["diagnostic"]["forward_flags"][-1] = 2
        self.assertIsNone(self.inspect(p))
        with self.assertRaisesRegex(ValueError, "boolean"):
            probe.summarize(p, residual_contrasts=1)
        with self.assertRaisesRegex(ValueError, "reordered"):
            self.inspect(graph(), block=3)


class GraphResiduals(unittest.TestCase):
    def inspect(self, payload, batch=1, block=0):
        return probe.summarize(payload, block=block, batch=batch, check_graph_residuals=True)[
            "graph_residuals"
        ]

    def test_first_sum_is_a_hypothesis_not_a_captured_producer(self):
        p = copy_graphs(1, geometry=False)
        self.assertNotIn("graph_residuals", probe.summarize(p))
        out = probe.summarize(p, check_graph_copies=True, check_graph_residuals=True)
        for name in ("first_add_output", "second_add_output"):
            self.assertIsNone(out["sites"][name])
        self.assertTrue(all(v is None for v in out["copy_word_differences"].values()))
        self.assertNotIn("residual_checks", out)
        r = out["graph_residuals"]
        self.assertEqual(r["successor"], "head")
        self.assertEqual(r["comparison"]["counts"]["same_both_match"], 12)
        self.assertEqual(r["comparison"]["first_by_kind"], {})
        self.assertEqual(r["sites"]["block.0.pre.input"]["activation_index"], 0)
        self.assertEqual(r["sites"]["block.0.attention.output.prediction"]["activation_index"], 1)

    def test_skip_candidates_can_disagree_even_when_the_second_add_hides_it(self):
        p = copy_graphs(1)
        pre, _, attention, feed, head = [
            g["diagnostic"]["activation_bits"] for g in p["graphs"][-5:]
        ]
        # Default: x=1, attention=8, feed input=9, feed prediction=10, head input=19.
        feed[0][12:16] = [0] * 4
        head[0][13] = bits(10)  # Only the feed input explains the successor.
        head[0][14] = bits(15)  # Neither, but a skip of 5 would work.
        feed[-1][15] = head[0][15] = bits(2**30)
        feed[-1][16], head[0][16] = bits(2**30), bits(1)
        pre[0][17] = attention[-1][17] = 0x7F7FFFFF
        self.assertEqual(self.inspect(p, 0)["comparison"]["counts"]["same_both_match"], 12)
        result = self.inspect(p)["comparison"]
        self.assertEqual(result["words_checked"], 12)
        self.assertEqual(result["finite_first_sum_word_differences"], 4)
        self.assertEqual(
            result["counts"],
            dict(
                same_both_match=6,
                reference_only=1,
                feed_input_only=1,
                different_both_match=1,
                neither_other_skip_possible=1,
                no_finite_skip=1,
                first_sum_overflow=1,
            ),
        )
        first = result["first_by_kind"]
        self.assertEqual(first["reference_only"]["via_reference_bits"], bits(19))
        self.assertEqual(first["feed_input_only"]["via_feed_input_bits"], bits(10))
        self.assertEqual(first["different_both_match"]["channel"], 3)
        self.assertEqual(first["no_finite_skip"]["position"], 1)
        self.assertIsNone(first["first_sum_overflow"]["via_reference_bits"])

    def test_next_pre_not_head_and_only_terminal_feed_prediction(self):
        p = copy_graphs()
        feed, next_pre = [g["diagnostic"] for g in p["graphs"][-6:-4]]
        feed["activation_shapes"].insert(1, [2, 3, 1])
        feed["activation_bits"].insert(1, [bits(-25)] * 6)
        feed["forward_flags"].append(0)
        next_pre["activation_bits"][0][-1] = bits(19)
        r = self.inspect(p)
        self.assertEqual(r["successor"], "block.1.pre")
        self.assertEqual(r["sites"]["block.0.feed_forward.prediction"]["activation_index"], 2)
        self.assertEqual(r["comparison"]["counts"]["same_both_match"], 1)
        self.assertEqual(self.inspect(p, block=1)["successor"], "head")

    def test_signed_zero_subnormal_and_first_round_before_second(self):
        p = copy_graphs(1, geometry=False)
        pre, _, attention, feed, head = [g["diagnostic"]["activation_bits"] for g in p["graphs"]]
        pre[0][-3:] = [bits(-0.0), 1, bits(1)]
        attention[-1][-3:] = [bits(-0.0), 1, bits(2**-24)]
        feed[0][-3:] = [0, 2, bits(1)]
        feed[-1][-3:] = [bits(-0.0), 1, bits(-1)]
        head[0][-3:] = [bits(-0.0), 3, 0]
        result = self.inspect(p)["comparison"]
        self.assertEqual(result["counts"]["same_both_match"], 11)
        self.assertEqual(result["counts"]["reference_only"], 1)
        self.assertEqual(result["signed_zero_only"], 1)
        self.assertEqual(
            result["first_by_kind"]["reference_only"]["via_reference_bits"], bits(-0.0)
        )

    def test_shared_zero_is_not_the_same_as_feed_only_or_indistinguishable_rounding(self):
        p = copy_graphs(1, geometry=False)
        pre, _, _, feed, head = [g["diagnostic"]["activation_bits"] for g in p["graphs"]]
        feed[0][:] = [bits(-0.0), 0] * 12
        head[0][:] = feed[-1][:]
        self.assertEqual(
            self.inspect(p)["comparison"]["zero_skip"],
            dict(reference_words=0, feed_input_words=12, shared_matches=12, reference_disagrees=12),
        )
        pre[0][-1] = bits(-8)  # Exact cancellation is a normal zero.
        feed[-1][-2] = head[0][-2] = bits(2**30)  # Both skips explain it.
        head[0][-3] = bits(19)  # Only the ordinary skip explains it.
        feed[-1][-4] = bits(-0.0)
        head[0][-4] = bits(0.0)  # Here the bound -0 would have produced -0.
        self.assertEqual(
            self.inspect(p)["comparison"]["zero_skip"],
            dict(reference_words=1, feed_input_words=12, shared_matches=10, reference_disagrees=8),
        )

    def test_graph_guards_and_selected_nonfinite_suppress_verdict(self):
        for name, stage in ((0, 0), (2, 1), (3, 0), (3, 1), (4, 0)):
            p = copy_graphs(1, geometry=False)
            d = p["graphs"][name]["diagnostic"]
            d["activation_bits"][stage][-1] = 0x7FC01234
            self.assertIsNone(self.inspect(p)["comparison"])
            self.assertIsNotNone(self.inspect(p, 0)["comparison"])
            d["prediction_flags"] = 8
            self.assertIsNone(self.inspect(p, 0)["comparison"])
            self.assertTrue(any(i["nonfinite_words"] for i in self.inspect(p)["sites"].values()))

    def test_no_partial_roster_bad_layout_or_direct_edges(self):
        for mutate in (
            lambda g: g.pop(1),
            lambda g: g[-1]["diagnostic"]["activation_shapes"].__setitem__(0, [1, 6, 4]),
            lambda g: g[-2]["diagnostic"]["activation_shapes"].__setitem__(-1, [2, 3, 2]),
            lambda g: g[-3]["diagnostic"]["activation_bits"][-1].__setitem__(0, True),
            lambda g: g[0]["diagnostic"].update(submitted_forward="01"),
            lambda g: g[0]["model_slots"].append(0),
        ):
            p = copy_graphs(1, geometry=False)
            mutate(p["graphs"])
            with self.assertRaises(ValueError):
                self.inspect(p)
        with self.assertRaisesRegex(ValueError, "residual edges"):
            self.inspect(edge(), block=3)
        with self.assertRaisesRegex(ValueError, "boolean"):
            probe.summarize(copy_graphs(), check_graph_residuals=1)

    def test_inverse_matches_order_search_including_zero_and_overflow(self):
        # Independent binary search over every finite word in IEEE total order.
        def feasible(feed, successor):
            def rank(w):
                return w ^ (0xFFFFFFFF if w >> 31 else 0x80000000)

            lo, hi = rank(0xFF7FFFFF), rank(0x7F7FFFFF)
            while lo <= hi:
                mid = (lo + hi) // 2
                skip = mid ^ (0x80000000 if mid >> 31 else 0xFFFFFFFF)
                got = probe._add_rne(skip, feed)
                if got == successor:
                    return True
                if rank(got) < rank(successor):
                    lo = mid + 1
                else:
                    hi = mid - 1
            return False

        words = [
            0,
            1,
            0x7FFFFF,
            0x800000,
            bits(1) - 1,
            bits(1),
            bits(1) + 1,
            bits(2**30),
            0x7F7FFFFF,
        ]
        words += [w | 0x80000000 for w in words]
        for f in words:
            for y in words:
                self.assertEqual(probe._finite_skip_possible(f, y), feasible(f, y), (f, y))


class SkipConstraints(unittest.TestCase):
    def test_endpoints_signed_zeros_ties_and_overflow(self):
        neg = 0x80000000
        cell = probe._skip_interval
        self.assertEqual(cell(0, 0), (neg, 0))
        self.assertIsNone(cell(0, neg))
        self.assertEqual(cell(neg, neg), (neg, neg))
        self.assertEqual(cell(neg, 0), (0, 0))
        self.assertEqual(cell(1, 0), (neg | 1, neg | 1))
        self.assertIsNone(cell(1, neg))
        # Power-of-two boundary: both halfway values round back to even 1.
        self.assertEqual(cell(bits(1), bits(1)), (bits(-(2**-25)), bits(2**-24)))
        odd = bits(1) + 1
        self.assertEqual(cell(odd, odd), (bits(-(2**-24)) - 1, bits(2**-24) - 1))
        self.assertIsNone(cell(0xFF7FFFFF, 0x7F7FFFFF))
        self.assertEqual(cell(0, 0xFF7FFFFF), (0xFF7FFFFF, 0xFF7FFFFF))

    def test_intervals_agree_with_nearest_and_neighbors(self):
        values = [0, 1, 0x7FFFFF, 0x800000, bits(1), bits(1) + 1, bits(2**30), 0x7F7FFFFF]
        values += [w | 0x80000000 for w in values]
        for feed in values:
            for observed in values:
                interval = probe._skip_interval(feed, observed)
                self.assertEqual(interval is not None, probe._finite_skip_possible(feed, observed))
                if interval:
                    for endpoint in interval:
                        self.assertEqual(probe._add_rne(endpoint, feed), observed)

    def test_required_zero_distinct_from_absorption_and_from_binding(self):
        p = edge()
        self.assertNotIn("skip_constraints", probe.summarize(p))
        feed, direct, bound = [v["value_bits"] for v in p["sites"][-3:]]
        feed[8:12] = direct[8:12] = [0] * 4
        bound[8:12] = list(map(bits, [-1, 1, 1, 2]))
        r = probe.summarize(p, batch=1, skip_constraints=True)["skip_constraints"]
        self.assertTrue(r["second_add_output"]["zero_row_required"])
        self.assertFalse(r["successor_bound_input"]["constant_row_possible"])
        self.assertEqual(r["successor_bound_input"]["min_channel_range"], 3)
        feed[8:12] = direct[8:12] = [bits(2**30)] * 4
        bound[8:12] = [1] * 4
        r = probe.summarize(p, batch=1, skip_constraints=True)["skip_constraints"]
        self.assertTrue(r["second_add_output"]["zero_row_possible"])
        self.assertFalse(r["second_add_output"]["zero_row_required"])
        self.assertEqual(
            r["successor_bound_input"], {"possible": False, "first_impossible_channel": 0}
        )

    def test_flat_may_require_nonzero_and_zero_signs_can_differ(self):
        p = edge()
        feed, direct, bound = [v["value_bits"] for v in p["sites"][-3:]]
        feed[:4] = [bits(-0.0)] * 4
        direct[:4] = [bits(3)] * 4
        bound[:4] = [0, bits(-0.0)] * 2
        r = probe.summarize(p, skip_constraints=True)["skip_constraints"]
        self.assertTrue(r["second_add_output"]["constant_row_possible"])
        self.assertFalse(r["second_add_output"]["zero_row_possible"])
        self.assertTrue(r["successor_bound_input"]["zero_row_required"])
        self.assertEqual(r["successor_bound_input"]["min_channel_range"], 0)

    def test_missing_evidence_never_infers_a_zero(self):
        p = edge()
        p["sites"][-1]["guard_bits"] = 1
        r = probe.summarize(p, skip_constraints=True)["skip_constraints"]
        self.assertIsNone(r["successor_bound_input"])
        self.assertIsNotNone(r["second_add_output"])
        p["sites"][-3]["value_bits"][6] = 0x7F800000
        r = probe.summarize(p, skip_constraints=True)["skip_constraints"]
        self.assertIsNone(r["second_add_output"])
        with self.assertRaisesRegex(ValueError, "boolean"):
            probe.summarize(p, skip_constraints=1)
        with patch.object(probe, "MAX_SPAN_WIDTH", 3), self.assertRaisesRegex(ValueError, "width"):
            probe.summarize(p, skip_constraints=True)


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
    def test_equal_words_do_not_imply_shared_storage(self):
        p = coherent_edges()
        legacy = probe.summarize(p, check_residual_adds=True)
        self.assertNotIn("shared_value_spans", legacy)
        self.assertNotIn("binding_checks", legacy["residual_checks"])
        spans = {"first_add_to_feed": True, "second_add_to_successor": False}
        p["shared_value_spans"] = spans
        self.assertEqual(probe.summarize(p)["shared_value_spans"], spans)
        checks = probe.summarize(p, check_residual_adds=True)["residual_checks"]
        self.assertEqual(
            checks["copy_word_differences"], legacy["residual_checks"]["copy_word_differences"]
        )
        for key, shared in spans.items():
            self.assertEqual(
                checks["binding_checks"][key],
                dict(shared_value_span=shared, first_word_difference=None, guard_bits_differ=False),
            )

    def test_shared_values_do_not_hide_a_bad_read_or_separate_guard(self):
        p = coherent_edges()
        p["shared_value_spans"] = dict(first_add_to_feed=True, second_add_to_successor=True)
        p["sites"][3]["value_bits"][14] = 0x7FC00023
        p["sites"][6]["guard_bits"] = 1
        first = probe.summarize(p, check_residual_adds=True)["residual_checks"]
        second = probe.summarize(p, batch=1, check_residual_adds=True)["residual_checks"]
        self.assertIsNone(first["binding_checks"]["first_add_to_feed"]["first_word_difference"])
        self.assertEqual(
            second["binding_checks"]["first_add_to_feed"]["first_word_difference"],
            dict(position=1, channel=2, source_bits=bits(3), bound_bits=0x7FC00023),
        )
        self.assertEqual(second["copy_word_differences"]["first_add_to_feed"], 1)
        for batch in (first, second):
            successor = batch["binding_checks"]["second_add_to_successor"]
            self.assertIsNone(successor["first_word_difference"])
            self.assertTrue(successor["guard_bits_differ"])
            self.assertEqual(batch["second_add_output"]["counts"]["exact_word_matches"], 8)

    def test_storage_metadata_is_typed_complete_and_edge_only(self):
        spans = dict(first_add_to_feed=False, second_add_to_successor=True)
        for bad in (
            None,
            [],
            {},
            {"first_add_to_feed": True},
            dict(spans, extra=False),
            dict(spans, first_add_to_feed=0),
            dict(spans, second_add_to_successor="true"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "shared value spans"):
                probe.summarize(dict(edge(), shared_value_spans=bad))
        with self.assertRaisesRegex(ValueError, "shared value spans"):
            probe.summarize(dict(graph(), shared_value_spans=spans))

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

    def test_loss_spelling_cannot_erase_sign_or_underflow_to_zero(self):
        for spelling in ("-0", "-0.0", "-0.00e-400"):
            ce = probe.decode_payload('{"ce":' + spelling + '}')["ce"]
            self.assertEqual(bits(ce), 0x80000000)
        for spelling in ("-1e-400", "9.0E-999"):
            with self.assertRaisesRegex(ValueError, "underflows"):
                probe.decode_payload('{"ce":' + spelling + '}')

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
