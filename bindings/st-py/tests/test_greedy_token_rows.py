"""Direct Rust token decoding from ordinary Python, without a model or array package."""
import json
import struct
import unittest

import spiraltorch as st


class GreedyTokenRows(unittest.TestCase):
    def test_control_and_reports_share_the_public_row(self):
        for name in ("greedy_token_id_f32le", "greedy_token_decision_f32le"):
            self.assertIn(name, st.__all__)
        z = struct.pack("<3f", 4, 3.5, 0)
        self.assertEqual(st.greedy_token_id_f32le(z, []), 0)
        cfg = json.dumps({"distribution": {"kind": "zspace", "config": {
            "curvature": -1, "repression_strength": 0, "last_token_repression": 0, "ngram_size": 3,
            "ngram_window": 5, "ngram_repression_strength": 2, "entropy_target": 1.5}}})
        h = (1, 2, 0, 1, 2)
        d = st.greedy_token_decision_f32le(z, h, cfg)
        self.assertEqual((d["raw_top_token"], d["controlled_top_token"], d["token_id"]), (0, 1, 1))
        self.assertEqual(st.greedy_token_id_f32le(z, h, cfg), 1)
        self.assertGreater(d["probability"], 0)

    def test_bounded_inputs_before_copying_and_exact_errors(self):
        class Oversize:
            def __len__(self): return 16_385
            def __getitem__(self, _): raise AssertionError("read outside budget")

        for run in (st.greedy_token_id_f32le, st.greedy_token_decision_f32le):
            for z, h, cfg in [(b"", [], "{}"), (b"x", [], "{}"),
                              (bytes(8), [2], "{}"), (bytes(4), [True], "{}"),
                              (bytes(4), [-1], "{}"), (bytes(4), Oversize(), "{}"),
                              (bytes(4 * 1_048_577), [], "{}"),
                              (struct.pack("<2f", 1, float("nan")), [], '{"top_k":1}'),
                              (bytes(4), [], '{"selection":"sample"}'), (bytes(4), [], " " * 65_537)]:
                with self.subTest(h=type(h).__name__, cfg=cfg[:50], length=len(z)):
                    with self.assertRaises((ValueError, OverflowError, TypeError)):
                        run(z, h, cfg)


if __name__ == "__main__":
    unittest.main()
