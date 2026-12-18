# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the crossed query-bias comparison on an artificial two-layer model."""
import json
import math
from pathlib import Path
import random
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
try:
    import binding_geometry_ablation as experiment
finally:
    sys.path.pop(0)


def fixture():
    return experiment.prepare(range(8, 32), range(32, 56), range(56, 80), 80, 81, range(8))


def tiny_model():
    import spiraltorch as st

    rng = random.Random(717)
    config = dict(model_type="gpt2", vocab_size=82, n_embd=16, n_head=2, n_layer=2,
                  n_positions=10, n_inner=16, tie_word_embeddings=True)
    header, data = {}, bytearray()

    def tensor(name, *shape):
        start = len(data)
        for _ in range(math.prod(shape)):
            v = rng.uniform(-0.2, 0.2) if len(shape) == 2 else float(name.endswith(".weight"))
            data.extend(struct.pack("<f", v))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])

    tensor("wte.weight", 82, 16)
    tensor("wpe.weight", 10, 16)
    for name in ("ln_f", "h.0.ln_1", "h.0.ln_2", "h.1.ln_1", "h.1.ln_2"):
        tensor(name + ".weight", 16)
        tensor(name + ".bias", 16)
    for layer in (0, 1):
        for name in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
            width = 48 if name == "attn.c_attn" else 16
            tensor(f"h.{layer}.{name}.weight", 16, width)
            tensor(f"h.{layer}.{name}.bias", width)
    meta = json.dumps(header).encode("ascii")
    meta += b" " * (-len(meta) % 8)
    weights = st.SafeTensorArchive.from_bytes(struct.pack("<Q", len(meta)) + meta + data)
    return st.NativeCausalLm.from_gpt2(json.dumps(config), weights)


class GeometryAblation(unittest.TestCase):
    def test_validate_before_fitting(self):
        for key in ("train_ids", "cal_ids", "test_ids", "cal_labels", "labels", "pairs"):
            with self.subTest(key=key):
                packet, _ = fixture()
                packet[key].reverse()
                with self.assertRaises(ValueError):
                    experiment.run(None, 82, packet, None)
        packet, _ = fixture()
        packet["cal_ids"] = packet["test_ids"]
        with self.assertRaises(ValueError):
            experiment.run(None, 82, packet, None)
        with self.assertRaises(ValueError):
            experiment.prepare(range(8, 32), range(31, 55), range(56, 80), 80, 81, range(8))

    def test_crossed_reads_share_maps_and_plain_control(self):
        model = tiny_model()
        gate = model.query_geometry(1, [0.] * 18, curvature=-1., radius=0.75, raw_gain=0., decay=0.5)
        blend = gate.blend(gate, gate, [0.] * 12)
        packet, answers = fixture()
        saved = {}

        def emit(key, data):
            self.assertNotIn(key, saved)
            saved[key] = data

        pins = experiment.run(blend, 82, packet, emit)
        self.assertNotEqual(pins["on"], pins["off"])
        self.assertEqual(len([k for k in saved if k.endswith(".logits")]), 14)
        plain = model.forward(packet["test_ids"], [48, 10], last_only=True).values()
        off = struct.unpack("<3936f", saved["base.read_off.logits"])
        self.assertLess(max(abs(a-b) for a, b in zip(off, plain)), 1e-6)
        self.assertNotEqual(saved["base.read_off.logits"], saved["base.read_on.logits"])
        for fit in ("off", "on"):
            for kind in ("aligned", "exchanged"):
                key = f"{kind}.fit_{fit}"
                self.assertEqual(saved[key + ".read_off.positions"], saved[key + ".read_on.positions"])
            self.assertEqual(saved[f"gain.read_{fit}.positions"], saved[f"prior.read_{fit}.positions"])
            restored = model.restore_query_blend(saved[fit + ".blend"], pins[fit])
            reader = restored.restore_binding_readout(saved[fit + ".readout"], pins[fit + ".readout"])
            z, _ = reader.forward(packet["test_ids"], [48, 10], 8)
            self.assertEqual(saved[f"prior.read_{fit}.logits"], struct.pack("<3936f", *z))
        for key, raw in saved.items():
            if key.endswith(".logits"):
                self.assertTrue(math.isfinite(experiment.score(raw, 82, answers)["assignment_nll"]))

    def test_common_preference_cancels_but_can_break_both(self):
        _, answers = fixture()
        logits = [float(i == target) for target in answers for i in range(82)]
        biased = [x + 4*(i % 82 == 0) for i, x in enumerate(logits)]
        ordinary, shifted = [experiment.score(struct.pack("<3936f", *z), 82, answers)
                             for z in (logits, biased)]
        self.assertEqual(ordinary["both"], 24)
        self.assertEqual(shifted["both"], 12)
        self.assertAlmostEqual(ordinary["assignment_nll"], math.log1p(math.exp(-2)))
        self.assertEqual(ordinary["assignment_nll"], shifted["assignment_nll"])


if __name__ == "__main__":
    unittest.main()
