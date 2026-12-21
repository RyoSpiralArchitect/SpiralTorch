"""A sampled row is a deterministic function of the policy, history, and supplied draw."""
import json
import math
import struct
import unittest

import spiraltorch as st


class SampleTokenRows(unittest.TestCase):
    def test_strict_boundaries_and_no_hidden_generator(self):
        z = bytes(16)
        for u, expected in [(0., 0), (math.nextafter(.25, 0), 0), (.25, 1), (.5, 2), (.75, 3)]:
            with self.subTest(uniform=u):
                for _ in range(2):
                    self.assertEqual(st.sample_token_id_f32le(z, [], u), expected)
                    d = st.sample_token_decision_f32le(z, [], u)
                    self.assertEqual((d["token_id"], d["probability"]), (expected, .25))

    def test_repression_cutoff_and_invalid_inputs(self):
        z = struct.pack("<3f", 4, 3.5, 0)
        cfg = json.dumps({"selection": "sample", "top_p": .01, "distribution": {"kind": "zspace",
                    "config": {"ngram_size": 3, "ngram_repression_strength": 2.,
                               "repression_strength": 0., "last_token_repression": 0.}}})
        for fn in (st.sample_token_id_f32le, st.sample_token_decision_f32le):
            for draw in (True, "0.5", None, float("nan"), -1., 1.):
                with self.assertRaises((ValueError, TypeError)):
                    fn(z, [1, 2, 0, 1, 2], draw, cfg)
            with self.assertRaises(ValueError):
                fn(z, [], .5, "{}")
        d = st.sample_token_decision_f32le(z, [1, 2, 0, 1, 2], .99, cfg)
        self.assertEqual((d["raw_top_token"], d["token_id"], d["candidates"]), (0, 1, 1))


if __name__ == "__main__":
    unittest.main()
