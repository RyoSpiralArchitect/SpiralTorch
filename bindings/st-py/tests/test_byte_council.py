"""CPU contract for the optional Rust byte adapter; no network or GPU."""
import math
import unittest

import spiraltorch as st


class ByteCouncilTests(unittest.TestCase):
    def setUp(self):
        self.row = [-16.0] * 256
        self.row[0] = self.row[255] = 0.0
        self.window = b"abc\xffabc"

    def test_vote_and_observation_are_distinct(self):
        model = st.nn.ByteCouncil()
        first = model.predict(self.window, self.row)
        self.assertEqual((first["raw_byte"], first["selected_byte"]), (0, 255))
        self.assertEqual((first["matched_bytes"], first["matches"]), (3, 1))
        self.assertEqual(model.predict(self.window, tuple(self.row)), first)
        self.assertEqual(model.observations, 0)
        update = model.observe(self.window, self.row, 0)
        self.assertEqual(update["observations"], 1)
        self.assertEqual(update["selected_byte"], first["selected_byte"])
        self.assertGreater(update["selected_nll"], update["raw_nll"])
        self.assertGreater(update["gate_step_l2"], 0.0)
        after = model.predict(self.window, self.row)
        self.assertEqual(after["gain"], 0.0)
        self.assertEqual(after["logits"], self.row)
        self.assertEqual(model.observations, 1)
        self.assertEqual(st.nn.ByteCouncil().predict(self.window, self.row), first)

    def test_adapter_round_trip_and_resume(self):
        for enabled in (False, True):
            model = st.nn.ByteCouncil(golden=False, blackcat=enabled)
            for target in (255, 0, 0):
                model.observe(self.window, self.row, target)
            frozen = model.to_bytes()
            self.assertIsInstance(frozen, bytes)
            self.assertEqual(len(frozen), 1429)
            restored = st.nn.ByteCouncil.from_bytes(frozen)
            self.assertEqual(restored.observations, 3)
            self.assertEqual(model.predict(self.window, self.row), restored.predict(self.window, self.row))
            self.assertEqual(restored.to_bytes(), frozen)
            restored.observe(self.window, self.row, 255)
            self.assertEqual(model.to_bytes(), frozen)
            model.observe(self.window, self.row, 255)
            self.assertEqual(model.to_bytes(), restored.to_bytes())
            for bad in (b"", frozen[:-1], frozen + b"!", frozen[:63] + bytes([frozen[63] ^ 1]) + frozen[64:]):
                with self.assertRaises(ValueError):
                    st.nn.ByteCouncil.from_bytes(bad)
            with self.assertRaises(TypeError):
                st.nn.ByteCouncil.from_bytes("not bytes")

    def test_linear_control_can_update_one_suffix_and_keep_another(self):
        linear = st.nn.ByteCouncil(
            roundtable=False, golden=False, desire=False, topos=False, blackcat=False,
        )
        history = b"log#a:0;log#b:0;put#a:1;skip#a:0;"
        update, keep = history + b"ask#a:", history + b"ask#b:"
        logits = [-16.0] * 256
        logits[ord("0")] = 0.0
        logits[ord("1")] = 0.001

        def choices():
            return bytes(linear.predict(w, logits)["selected_byte"] for w in (update, keep))

        self.assertEqual(choices(), b"00")
        self.assertEqual(linear.predict(update, logits)["matches"], 3)
        change = linear.observe(update, logits, ord("1"))
        self.assertGreater(change["gate_step_l2"], 0.0)
        self.assertEqual(choices(), b"10")
        self.assertEqual(linear.observations, 1)

    def test_bad_rows_do_not_train(self):
        model = st.nn.ByteCouncil()
        before = model.predict(self.window, self.row)
        for window, logits, target in [
            (b"", self.row, 1),
            (b"x" * 513, self.row, 1),
            ("abc", self.row, 1),
            (self.window, iter(self.row), 1),
            (self.window, self.row[:-1], 1),
            (self.window, self.row + [0], 1),
            (self.window, [False] * 256, 1),
            (self.window, [math.nan] * 256, 1),
            (self.window, [math.inf] * 256, 1),
            (self.window, self.row, False),
            (self.window, self.row, -1),
            (self.window, self.row, 256),
        ]:
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                model.observe(window, logits, target)
        self.assertEqual(model.observations, 0)
        self.assertEqual(before, model.predict(self.window, self.row))

    def test_controls_keep_a_shared_frozen_baseline(self):
        fixed = st.nn.ByteCouncil(blackcat=False)
        linear = st.nn.ByteCouncil(blackcat=False, topos=False)
        before = fixed.predict(self.window, self.row)
        self.assertNotEqual(before["logits"], linear.predict(self.window, self.row)["logits"])
        fixed.observe(self.window, self.row, 0)
        self.assertEqual(fixed.predict(self.window, self.row)["gain"], 1.0)
        self.assertEqual(linear.observations, 0)
        self.assertEqual(self.row[255], 0.0)


if __name__ == "__main__":
    unittest.main()
