"""Compositional binding on a deterministic, one-layer decoder (no downloads)."""

import base64
import itertools
import json
import math
import struct
import unittest


def archive(*, wide=False):
    width, positions = (192, 11) if wide else (16, 8)
    key_head, value_head = (64, 128) if wide else (0, 0)
    # Build an untied model. Only V and the output rows carry item identity.
    header, data = {}, bytearray()

    def tensor(name, shape, values):
        assert len(values) == math.prod(shape)
        start = len(data)
        data.extend(struct.pack(f"<{len(values)}f", *values))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])

    def matrix(name, rows):
        tensor(name, [len(rows), len(rows[0])], list(itertools.chain.from_iterable(rows)))

    tokens = [[0.] * width for _ in range(31)]
    output = [[0.] * width for _ in range(31)]
    for role in range(4):
        a, b = 2 * (role // 2) - 1, 2 * (role % 2) - 1
        tokens[8 + role][:4] = [a, -a, b, -b]
        for item in range(4):
            slot = tokens[12 + 4 * role + item]
            slot[4:8] = [a, -a, b, -b]
            slot[8:12] = [float(j == item) - 0.25 for j in range(4)]
    for bank, sign in enumerate([1., -1.]):
        # Break baseline ties in favor of item 0. Bank is independent of item.
        tokens[28 + bank][12:16] = [sign, -sign, 0.05, -0.05]
        for item in range(4):
            row = output[4 * bank + item]
            row[8 + item] = 2.
            row[12:15] = [sign, -sign, float(item == 0)]
    matrix("wte.weight", tokens)
    matrix("lm_head.weight", output)
    tensor("wpe.weight", [positions, width], [0.] * (positions * width))
    for name in ("ln_f", "h.0.ln_1", "h.0.ln_2"):
        tensor(name + ".weight", [width], [1.] * width)
        tensor(name + ".bias", [width], [0.] * width)
    qkv = [[0.] * (3 * width) for _ in range(width)]
    qkv[0][0] = qkv[2][key_head + 1] = 1.  # Both bits of the cue in Q.
    qkv[4][2] = qkv[6][width + key_head + 3] = 1.  # One bit each in slot Q and K.
    for j in range(8, 12):
        qkv[j][2 * width + value_head + j] = 1.
    matrix("h.0.attn.c_attn.weight", qkv)
    tensor("h.0.attn.c_attn.bias", [3 * width], [0.] * (3 * width))
    # In the wide case route the third head back to the output item axes.
    matrix("h.0.attn.c_proj.weight", [
        [float((i - value_head) % width == j) for j in range(width)] for i in range(width)
    ])
    tensor("h.0.attn.c_proj.bias", [width], [0.] * width)
    for name, shape in (("h.0.mlp.c_fc", [width, 16]), ("h.0.mlp.c_proj", [16, width])):
        tensor(name + ".weight", shape, [0.] * math.prod(shape))
        tensor(name + ".bias", [shape[1]], [0.] * shape[1])
    buf = json.dumps(header).encode("ascii")
    buf += b" " * (-len(buf) % 8)
    return struct.pack("<Q", len(buf)) + buf + data


def fixture():
    train, labels, prompts, truth = [], [], [], []
    roles = range(4)
    for shift, cue, bank in itertools.product(roles, roles, range(2)):
        train.extend([8 + cue, *(12 + 4 * r + (r + shift) % 4 for r in roles), 28 + bank])
        labels.append(4 * bank + (cue + shift) % 4)
    # Disjoint assignments, all slot orders, new cue position and a blank.
    for order, shift, cue in itertools.product(itertools.permutations(roles), roles, roles):
        a, b, c, d = [12 + 4 * r + (shift - r) % 4 for r in order]
        for bank in range(2):
            prompts.extend([a, 30, b, 8 + cue, c, d, 28 + bank])
            truth.append((4 * bank + (shift - cue) % 4, (0, 2, 4, 5)[order.index(cue)]))
    config = dict(model_type="gpt2", vocab_size=31, n_positions=8, n_embd=16, n_head=1,
                  n_inner=16, n_layer=1, tie_word_embeddings=False, layer_norm_epsilon=0.125)
    packet = dict(config=config, archive=base64.b64encode(archive()).decode("ascii"),
                  train=train, labels=labels, prompts=prompts, pairs=[0, 4, 1, 5, 2, 6, 3, 7])
    return packet, truth


def read(packet):
    import spiraltorch as st

    weights = st.SafeTensorArchive.from_bytes(base64.b64decode(packet["archive"], validate=True))
    model = st.NativeCausalLm.from_gpt2(json.dumps(packet["config"]), weights)
    gate = model.query_geometry(0, [0.] * 17, curvature=-0.75, radius=0.9, raw_gain=0.25, decay=0.5)
    blend = gate.blend(gate, gate, [0.] * 6)
    pin = blend.checkpoint_with_id()
    pairs = packet["pairs"]
    head = blend.fit_binding_attention(packet["train"], [32, 6], packet["labels"], pairs, 0)
    assert len(head) == blend.binding_attention_parameter_count() == 513
    empty = [0.] * 256
    arms = dict(base=[0.] * 513, qq=head[:256] + empty + head[-1:], qk=empty + head[256:], full=head)
    results = {key: [] for key in arms}
    cached = []
    prompts = packet["prompts"]
    for start in range(0, len(prompts), 64 * 7):
        ids = prompts[start:start + 64 * 7]
        shape = [len(ids) // 7, 7]
        reference, _ = blend.forward(ids, shape, last_only=True)
        for key, params in arms.items():
            z, w = blend.forward_binding_attention(ids, shape, pairs, 3, params)
            if key == "base":
                assert z == reference
            assert len(z) == shape[0] * 31 and len(w) == shape[0] * 7
            for i in range(shape[0]):
                results[key].append((z[i*31:(i+1)*31], w[i*7:(i+1)*7]))
        ctx = blend.prefill_pair(ids[:2], max_cache_values=4096).with_suffix(ids[2:7])
        cached.append(ctx.binding_attention(pairs, 3, head))
    assert blend.checkpoint_with_id() == pin
    return dict(params=head, arms=results, cached=cached)


def wide_fixture():
    # 480 non-cue sites x 192^2 would exceed the 16 * 2^20 work guard.
    # Split the address bits across heads 0/1 and the item into head 2.
    train, labels, prompts, truth = [], [], [], []
    for shift, cue, offset in itertools.product(range(4), range(4), range(3)):
        bank = (cue + shift + offset) % 2
        order = [(j + offset) % 4 for j in range(4)]
        train.extend([8 + cue, 30])
        for r in order:
            train.extend([12 + 4 * r + (r + shift) % 4, 30])
        train.append(28 + bank)
        labels.append(4 * bank + (cue + shift) % 4)
        slots = [12 + 4 * r + (shift - r) % 4 for r in order]
        prompts.extend([slots[0], 30, slots[1], 30, 8 + cue, 30, slots[2], 30, slots[3], 30, 28 + bank])
        truth.append((4 * bank + (shift - cue) % 4, (0, 2, 6, 8)[order.index(cue)]))
    config = dict(model_type="gpt2", vocab_size=31, n_positions=11, n_embd=192, n_head=3,
                  n_inner=16, n_layer=1, tie_word_embeddings=False, layer_norm_epsilon=0.125)
    packet = dict(config=config, archive=base64.b64encode(archive(wide=True)).decode("ascii"),
                  train=train, labels=labels, prompts=prompts, pairs=[0, 4, 1, 5, 2, 6, 3, 7])
    return packet, truth


def wide_read(packet):
    import spiraltorch as st

    weights = st.SafeTensorArchive.from_bytes(base64.b64decode(packet["archive"], validate=True))
    model = st.NativeCausalLm.from_gpt2(json.dumps(packet["config"]), weights)
    gate = model.query_geometry(0, [0.] * 195, curvature=-0.75, radius=0.9, raw_gain=0.25, decay=0.5)
    blend = gate.blend(gate, gate, [0.] * 18)
    pairs = packet["pairs"]
    head = blend.fit_binding_attention(packet["train"], [48, 11], packet["labels"], pairs, 0)
    ids = packet["prompts"]
    z, w = blend.forward_binding_attention(ids, [48, 11], pairs, 4, head)
    ctx = blend.prefill(ids[:3]).with_suffix(ids[3:11])
    return dict(params=head, logits=z, weights=w, cached=ctx.binding_attention(pairs, 4, head))


class TestBindingAttention(unittest.TestCase):
    def test_batch_crosses_old_projection_limit_without_splitting(self):
        packet, truth = wide_fixture()
        scores = wide_read(packet)
        self.assertEqual(len(scores["params"]), 2 * 192 * 64 + 1)
        self.assertEqual(len(scores["weights"]), 48 * 11)
        self.assertEqual(len(scores["logits"]), 48 * 31)
        for i, (answer, slot) in enumerate(truth):
            row = scores["logits"][31*i:31*(i+1)]
            pos = scores["weights"][11*i:11*(i+1)]
            self.assertEqual(pos[4], 0.)
            self.assertGreater(pos[slot], max(pos[:slot] + pos[slot+1:]) + 1e-5)
            self.assertGreater(row[answer], max(row[:answer] + row[answer+1:]) + 1e-5)
        for key, cached in zip(("logits", "weights"), scores["cached"]):
            self.assertLess(math.dist(cached, scores[key][:len(cached)]), 1e-5)

    def test_two_partial_keys_recover_the_item_and_its_position(self):
        packet, truth = fixture()
        scores = read(packet)
        self.assertEqual(len(truth), 768)
        for key, rows in scores["arms"].items():
            self.assertEqual(len(rows), len(truth))
            for (target, position), (z, w) in zip(truth, rows):
                self.assertEqual(w[3], 0.)
                self.assertAlmostEqual(sum(w), 1., places=6)
                gap = w[position] - max(w[:position] + w[position+1:])
                if key == "full":
                    self.assertGreater(gap, 1e-5)
                    self.assertGreater(z[target], max(z[:target] + z[target+1:]) + 1e-5)
                else:
                    self.assertLessEqual(gap, 1e-5)
        for actual, expected in zip(scores["cached"], scores["arms"]["full"][::64]):
            for x, y in zip(actual, expected):
                self.assertLess(math.dist(x, y), 1e-5)


if __name__ == "__main__":
    unittest.main()
