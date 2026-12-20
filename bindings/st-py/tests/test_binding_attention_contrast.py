"""Artificial GPT-2 layout; no downloads or foreign ML frameworks."""

import importlib.util
import json
import math
from pathlib import Path
import struct
import unittest


PATH = Path(__file__).resolve().parents[1] / "examples" / "binding_attention_contrast.py"
SPEC = importlib.util.spec_from_file_location("binding_attention_contrast", PATH)
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)


def fixture():
    return example.prepare(range(8, 32), range(32, 56), 56, 57, range(8))


def tiny_model():
    import spiraltorch as st

    config = dict(model_type="gpt2", vocab_size=64, n_embd=8, n_head=2, n_layer=1,
                  n_positions=10, n_inner=8, tie_word_embeddings=True)
    header, data = {}, bytearray()

    def tensor(name, *shape):
        start = len(data)
        for i in range(math.prod(shape)):
            v = math.sin((i + len(header)) * 0.19) * 0.2
            if len(shape) == 1:
                v = float(name.endswith(".weight"))
            data.extend(struct.pack("<f", v))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])

    tensor("wte.weight", 64, 8)
    tensor("wpe.weight", 10, 8)
    for name in ("ln_f", "h.0.ln_1", "h.0.ln_2"):
        tensor(name + ".weight", 8)
        tensor(name + ".bias", 8)
    for name in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
        width = 24 if name == "attn.c_attn" else 8
        tensor("h.0." + name + ".weight", 8, width)
        tensor("h.0." + name + ".bias", width)
    meta = json.dumps(header).encode("ascii")
    meta += b" " * (-len(meta) % 8)
    weights = st.SafeTensorArchive.from_bytes(struct.pack("<Q", len(meta)) + meta + data)
    return st.NativeCausalLm.from_gpt2(json.dumps(config), weights), config


class BindingContrast(unittest.TestCase):
    def test_assignment_swap_and_split(self):
        packet, answers = fixture()
        self.assertEqual(len(set(answers)), 4)
        self.assertEqual({answers.count(item) for item in answers}, {12})
        self.assertEqual(set(packet), {"train_ids", "test_ids", "labels", "pairs"})
        for ids, gold in ((packet["train_ids"], packet["labels"]), (packet["test_ids"], answers)):
            rows = [ids[j:j+10] for j in range(0, len(ids), 10)]
            self.assertEqual(len(set(map(tuple, rows))), 48)
            for i, row in enumerate(rows):
                self.assertEqual(row[8], row[4 * (i % 2)])
                self.assertEqual(gold[i], row[2 + 4 * (i % 2)])
                self.assertEqual(rows[i ^ 1][:8], row[:8])
                self.assertEqual(rows[i ^ 2][2:7:4], row[2:7:4][::-1])
        for bad in (range(31, 55), [32] * 24, [False] + list(range(33, 56))):
            with self.assertRaises(ValueError):
                example.prepare(range(8, 32), bad, 56, 57, range(8))

    def test_bad_labels_or_prompts_rejected_before_decoder(self):
        for key in ("labels", "test_ids", "train_ids", "pairs"):
            packet, _ = fixture()
            packet[key][0] = 62 if key != "pairs" else 1
            with self.assertRaises(ValueError):
                example.run(None, dict(n_head=2, n_embd=8, vocab_size=64), packet, 0, None)

    def test_recency_and_ties_cannot_win_both(self):
        packet, answers = fixture()
        rows = [packet["test_ids"][i:i+10] for i in range(0, 480, 10)]
        for selected, counts in (([None] * 48, (0, 0, 0)), ([r[6] for r in rows], (24, 0, 0)),
                                 (answers, (48, 24, 12))):
            values = [float(t == item) for item in selected for t in range(8)]
            raw = struct.pack("<384f", *values)
            result = example.score(raw, 8, answers)
            self.assertEqual((result["correct"], result["both"], result["complete"]), counts)
        with self.assertRaises(ValueError):
            example.score(raw[:-4], 8, answers)
        with self.assertRaises(ValueError):
            example.score(raw, 8, [0] * 48)

    def test_native_train_then_read(self):
        model, config = tiny_model()
        packet, answers = fixture()
        original = model.base_model_identity
        data = {}
        pin = example.run(model, config, packet, 0, data.__setitem__)
        self.assertEqual(original, model.base_model_identity)
        self.assertEqual(list(data)[:3], ["blend", "aligned.head", "exchanged.head"])
        self.assertEqual(model.restore_query_blend(data["blend"], pin).checkpoint_with_id(),
                         (data["blend"], pin))
        for arm in example.ARMS:
            raw = data[arm + ".logits"]
            result = example.score(raw, 64, answers)
            self.assertTrue(math.isfinite(result["nll"]))
            if arm not in ("aligned", "exchanged"):
                continue
            self.assertEqual(len(data[arm + ".head"]), 4 * (2 * 8 * 4 + 1))
            positions = struct.unpack("<480f", data[arm + ".positions"])
            self.assertEqual(set(positions[8::10]), {0.})
            for i in range(0, 480, 10):
                self.assertAlmostEqual(sum(positions[i:i+10]), 1., places=6)
            for i in range(48):
                off = 4 * (64 * i + 8)
                self.assertEqual(raw[off:off+224], data["geometry.logits"][off:off+224])


if __name__ == "__main__":
    unittest.main()
