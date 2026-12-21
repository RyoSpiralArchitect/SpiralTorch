import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_byte_feed_vjp as probe


def bits(x):
    return struct.unpack(">I", struct.pack(">f", x))[0]


def fixture(rows=2, width=2, hidden=2, stages=3):
    x, y = rows * width, rows * hidden
    pre = [x, x, width, width, width * hidden, hidden, y, stages + 4]
    post = [y, y, width * hidden, hidden, stages + 4, 1]

    def make(keys, lengths):
        return {"status": "read", "words": {k: [0] * n for k, n in zip(keys, lengths, strict=True)}}

    return {
        "schema": "spiraltorch.byte_feed_vjp.v1",
        "release_ready": False,
        "diagnostic_only": True,
        "case": "manufactured",
        "update": 2,
        "block": 0,
        "request_sha256": "a" * 64,
        "start_after_update": 0,
        "resume_checkpoint_json_sha256": None,
        "parameter_revision": "1",
        "value_encoding": "f32_raw_u32_bits",
        "graph": {
            "schema": "spiraltorch.graph.normalized_linear_vjp.v1",
            "diagnostic_only": True,
            "release_ready": False,
            "value_encoding": "f32_raw_u32_bits",
            "after_submission": "copies_submitted",
            "submitted_bytes": 4 * (sum(pre) + sum(post)),
            "input_shape": [1, rows, width],
            "hidden": hidden,
            "stages": stages,
            "graph_forward": "3",
            "graph_revision": "2",
            "graph_input_generation": "3",
            "graph_backwards_before": "1",
            "graph_backward": "2",
            "planned_bytes": 4 * (sum(pre) + sum(post)),
            "before": make(probe.BEFORE, pre),
            "after": make(probe.AFTER, post),
        },
    }


class FeedTrace(unittest.TestCase):
    def test_model_and_graph_clocks_are_bound_to_different_origins(self):
        p = fixture()
        p.update(start_after_update=1, resume_checkpoint_json_sha256="b" * 64)
        p["graph"].update(graph_revision="1", graph_forward="1", graph_input_generation="1",
                          graph_backwards_before="0", graph_backward="1")
        self.assertEqual(probe.summarize(p)["status"], "observed")
        for edits in ({"graph_backwards_before": "9", "graph_backward": "10"},
                      {"graph_forward": "9", "graph_input_generation": "9"},
                      {"graph_revision": "2"}, {"graph_input_generation": "2"}):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                probe.summarize({**p, "graph": {**p["graph"], **edits}})
        with self.assertRaises(ValueError):
            probe.summarize({**p, "parameter_revision": "0"})

    def test_later_local_clocks_need_a_possible_fixed_schedule(self):
        p = fixture()
        p.update(start_after_update=1, update=3, parameter_revision="2",
                 resume_checkpoint_json_sha256="b" * 64)
        for n in ("2", "130"):
            p["graph"].update(graph_forward=n, graph_input_generation=n)
            self.assertEqual(probe.summarize(p)["status"], "observed")
        p["graph"].update(graph_forward="131", graph_input_generation="131")
        with self.assertRaisesRegex(ValueError, "graph clocks"):
            probe.summarize(p)
        # Two training forwards and 129 validations cannot fit: neither
        # one 129-batch pass nor two equal-sized passes are legal.
        self.assertFalse(probe.possible_forward(0, 2, False, 131))
        self.assertTrue(probe.possible_forward(0, 2, False, 132))
        self.assertTrue(probe.possible_forward(0, 2, True, 2))

    def test_parameter_vjps_use_delta_not_incoming_or_transposed_weight(self):
        p = fixture()
        f, b = p["graph"]["before"]["words"], p["graph"]["after"]["words"]
        for d, k, vals in [
            (f, "normalized_input", [1, -2, 3, 4]),
            (f, "norm_bias", [1, -2]),
            (b, "incoming_cotangent", [9, 9, 9, 9]),
            (b, "affine_delta", [2, 1, -1, 3]),
            (b, "weight_gradient", [-1, 10, -8, 10]),
            (b, "bias_gradient", [1, 4]),
        ]:
            d[k] = list(map(bits, vals))
        out = probe.summarize(p)
        self.assertEqual(out["status"], "observed")
        self.assertFalse(out["release_ready"])
        self.assertEqual(out["incoming_vs_delta"]["unequal_values"], 4)
        self.assertEqual(out["normalized_vs_bias"]["unequal_values"], 2)
        self.assertEqual(out["arithmetic"]["max_abs_dw_minus_xt_delta"], 0)
        self.assertEqual(out["arithmetic"]["max_abs_db_minus_sum_delta"], 0)
        self.assertEqual(out["arithmetic"]["max_abs_dw_minus_beta_times_db"], 18)
        b["weight_gradient"][2] = bits(-6.0)
        self.assertEqual(probe.summarize(p, [1, 0])["arithmetic"]["max_abs_dw_minus_xt_delta"], 2)
        self.assertEqual(probe.summarize(p, [0, 1])["arithmetic"]["max_abs_dw_minus_xt_delta"], 0)
        b["bias_gradient"][0] = bits(-1)
        self.assertEqual(probe.summarize(p)["arithmetic"]["max_abs_db_minus_sum_delta"], 2)

    def test_constant_fixture_and_signed_zero_are_not_an_error(self):
        p = fixture()
        p["graph"]["before"]["words"]["normalized_input"][0] = bits(-0.0)
        res = probe.summarize(p)
        self.assertEqual(
            res["normalized_vs_bias"], {"words": 4, "unequal_bits": 1, "unequal_values": 0}
        )
        self.assertEqual(res["arithmetic"]["max_abs_dw_minus_beta_times_db"], 0)
        self.assertEqual(res["status"], "observed")

    def test_failed_vjp_keeps_first_phase_and_failed_read_keeps_other_phase(self):
        for before, after in (
            ("read", "not_reached"),
            ("read", "error"),
            ("error", "read"),
            ("error", "error"),
        ):
            p = fixture()
            g = p["graph"]
            for key, status in (("before", before), ("after", after)):
                if status == "error":
                    g[key] = {"status": "error", "error": "map failure retained in original"}
                if status == "not_reached":
                    g[key] = {"status": status}
                    g["graph_backward"] = None
                    g["after_submission"] = "not_reached"
                    g["submitted_bytes"] = 4 * sum(map(len, g["before"]["words"].values()))
            with self.subTest(before=before, after=after):
                out = probe.summarize(p)
                self.assertEqual(out["status"], "partial")
                self.assertIsNone(out["arithmetic"])
                self.assertEqual(out["normalized_vs_bias"] is not None, before == "read")
                self.assertEqual(out["incoming_vs_delta"] is not None, after == "read")

    def test_post_copy_failure_is_distinct_from_later_mapping_failure(self):
        p = fixture()
        g = p["graph"]
        g["after"] = {"status": "error", "error": "post copy rejected"}
        g["after_submission"] = "error"
        g["submitted_bytes"] = 4 * sum(map(len, g["before"]["words"].values()))
        self.assertEqual(probe.summarize(p)["after_submission"], "error")
        g["after_submission"] = "copies_submitted"
        with self.assertRaisesRegex(ValueError, "submitted bytes"):
            probe.summarize(p)
        g["submitted_bytes"] = g["planned_bytes"]
        self.assertEqual(probe.summarize(p)["status"], "partial")

    def test_bad_values_or_joined_guards_never_get_a_numerical_verdict(self):
        for phase, k, v in [
            ("before", "norm_bias", 0x7FC01234),
            ("after", "affine_delta", 0xFF800000),
            ("before", "forward_guards", 4),
            ("after", "backward_guards", 8),
            ("after", "graph_vjp_guard", 1),
        ]:
            p = fixture()
            p["graph"][phase]["words"][k][0] = v
            with self.subTest(k=k):
                out = probe.summarize(p)
                self.assertIsNone(out["arithmetic"])
                self.assertEqual(out["status"], "guard_or_nonfinite")

    def test_malformed_identity_shapes_and_missing_words_rejected(self):
        for path, value in [
            (("graph", "after", "words", "affine_delta"), [0]),
            (("graph", "after", "words", "weight_gradient"), [1, 2, False, 3]),
            (("graph", "before", "words", "norm_bias"), [-1, 2]),
            (("graph", "graph_backward"), "11"),
            (("graph", "graph_backward"), "010"),
            (("graph", "graph_forward"), 1),
            (("graph", "graph_forward"), "0"),
            (("start_after_update",), 1),
            (("update",), False),
            (("graph", "input_shape"), [1, 0, 2]),
            (("graph", "before"), {"status": "not_reached"}),
            (("graph", "planned_bytes"), 1),
            (("graph", "schema"), "other"),
            (("graph", "after_submission"), "not_reached"),
            (("value_encoding",), "floats"),
            (("release_ready",), True),
            (("schema",), "spiraltorch.byte_decoder_graph_diagnostic.v1"),
        ]:
            p = fixture()
            target = p
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                probe.summarize(p)
        for cell in ([-1, 0], [0, 2], [1, 2, 3], [False, 0], 1):
            with self.subTest(cell=cell), self.assertRaises(ValueError):
                probe.summarize(fixture(), cell)

    def test_topos_stage_guards_and_bounded_work(self):
        p = fixture(1, 2, 2, 4)
        self.assertEqual(len(p["graph"]["after"]["words"]["backward_guards"]), 8)
        self.assertEqual(probe.summarize(p)["arithmetic"]["cells"], 4)
        p = fixture(101, 100, 100)
        with self.assertRaisesRegex(ValueError, "--cell"):
            probe.summarize(p)
        self.assertEqual(probe.summarize(p, [99, 99])["arithmetic"]["cells"], 1)

    def test_exact_file_digest_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "vjp.json"
            raw = json.dumps(fixture()).encode()
            p.write_bytes(raw)
            sha = hashlib.sha256(raw).hexdigest()
            self.assertEqual(probe.read_payload(p, sha)[0], sha)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                probe.read_payload(p, "0" * 64)
            p.write_text('{"graph":{},"graph":{}}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                probe.read_payload(p)


if __name__ == "__main__":
    unittest.main()
