"""Did geometry change the last question, or the memory it reads?

An engineered two-block attention circuit, not a quality benchmark. No
downloads. Run with a source build of SpiralTorch; no external ML modules.
"""
import json
import math
import struct

import spiraltorch as st

PREFIX = [1, 2]
BALANCED, NEAR_LEFT = 3, 4
TARGET, RIVAL = 6, 7
RATE = 0.05


def fixture():
    """Write a signed feature in block 0 and read the earlier writes in block 1."""
    config = dict(model_type="gpt2", vocab_size=8, n_positions=8, n_embd=8,
                  n_head=1, n_layer=2, tie_word_embeddings=False)
    header, data = {}, bytearray()

    def add(name, shape, values=None):
        n = math.prod(shape)
        start = len(data)
        data.extend(struct.pack(f"<{n}f", *([0.] * n if values is None else values)))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])

    def norm(name):
        add(name + ".weight", [8], [1.] * 8)
        add(name + ".bias", [8])

    tokens = [0.] * 64
    tokens[8:10] = [1., -1.]
    tokens[16:18] = [-1., 1.]
    for query in (BALANCED, NEAR_LEFT):
        tokens[8 * query + 6:8 * query + 8] = [1., -1.]
    add("wte.weight", [8, 8], tokens)
    add("wpe.weight", [8, 8])
    for layer in range(2):
        block = f"h.{layer}"
        norm(block + ".ln_1")
        norm(block + ".ln_2")
        # No dot-product scores. Values use disjoint coordinate pairs:
        # input [0:2] -> written [2:4] -> read [4:6].
        qkv = [0.] * (8 * 24)
        for i in (2 * layer, 2 * layer + 1):
            qkv[i * 24 + 16 + i + 2] = 1.
        add(block + ".attn.c_attn.weight", [8, 24], qkv)
        add(block + ".attn.c_attn.bias", [24])
        add(block + ".attn.c_proj.weight", [8, 8], [float(i % 9 == 0) for i in range(64)])
        add(block + ".attn.c_proj.bias", [8])
        for name, a, b in (("c_fc", 8, 32), ("c_proj", 32, 8)):
            add(f"{block}.mlp.{name}.weight", [a, b])
            add(f"{block}.mlp.{name}.bias", [b])
    norm("ln_f")
    # At zero bias the read coordinate is about 0.596. The query coordinate
    # supplies a fixed 0.60 reference; the original preference is narrow.
    axis = [0., 0., 0., 0., 1., -1., -.60, .60]
    add("lm_head.weight", [8, 8], [0.] * 48 + axis + [-x for x in axis])
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    weights = struct.pack("<Q", len(raw)) + raw + data

    # Last two scalars are identical within each pair of pieces. Only the
    # index distinguishes the two questions; no answer token is in the table.
    table = dict(curvature=-1., temperature=.55, window=2, frame=[5, 1, 1],
                 active=[True, True, True],
                 symbols=[dict(id=i, text=piece, index=[band, 0, 0])
                          for i, piece, band in [(1, "left: ", 0), (2, "right: ", 4),
                                                (BALANCED, "ask? ", 2), (NEAR_LEFT, "also? ", 0)]])
    return json.dumps(config), weights, json.dumps(table)


def learner():
    config, raw, table = fixture()
    model = st.NativeCausalLm.from_gpt2(config, st.SafeTensorArchive.from_bytes(raw))
    return st.NativeCausalLmWaveAttention(st.NativeCausalLmQkvAdamW(model, 0), table)


def probe(wave, prefix, query):
    whole = wave.probe_atlas(PREFIX + [query], TARGET, RIVAL)
    local = prefix.probe_suffix_atlas([query], TARGET, RIVAL)
    global_arms, live_arms = [json.loads(v.report_json())["arms"] for v in (whole, local)]
    assert global_arms[-1]["contrast"] == live_arms[-1]["contrast"]
    return dict(token=global_arms[-1]["contrast"]["greedy_id"],
                margin=global_arms[-1]["contrast"]["target_minus_alternative"],
                whole=global_arms[-1]["margin_from_zero"],
                suffix=live_arms[-1]["margin_from_zero"],
                max_suffix_distance=max(a["fisher_rao_from_zero"] for a in live_arms))


def by_hand():
    """Scalar prediction at zero and after one binary loss update, no model calls."""
    def norm(x):
        # Two opposite residuals and two opposite writes, eight coordinates.
        return math.sqrt((1 + x*x) / 4 + 1e-5)

    scale = 1 / norm(0.)
    similarity = math.exp(-.5 * (4 / 2.2)**2)

    def read(beta):
        # The second slot mixes opposite values. The last row is symmetric.
        second = scale * math.tanh(.5 * beta * (similarity - 1))
        return (scale / norm(scale) + second / norm(second)) / 3

    def gap(x):
        return 4 * (x - .60) / norm(x)

    # Prefix waves coincide, so I and W*I have equal derivatives on row 2;
    # W alone is constant there. On the final row the two signed writes
    # cancel by symmetry. At zero the Amega step is ordinary SGD.
    x = read(0.)
    d_gap = 4 / norm(x) - (x - .60) * x / norm(x)**3
    d_read = scale**2 * (similarity - 1) / 6
    gradient = -d_gap * d_read / (1 + math.exp(gap(x)))
    per_column = -RATE * gradient
    return gap(x), per_column, gap(read(2 * per_column))


def row_credit(reference):
    """Split the gradient without masking tokens or changing the forward pass."""
    wave = learner()
    before = wave.checkpoint_with_id()
    credits = {}
    for label, query in (("balanced", BALANCED), ("near_left", NEAR_LEFT)):
        edit = (PREFIX + [query], TARGET, RIVAL)
        joint = wave.indexed_partition_gradients(*edit, [2, 3])
        assert joint["row_ends"] == [2, 3]
        spans = joint["span_geometry_gradients"]
        history, question = spans[:3], spans[3:]
        for a, b, total in zip(history, question, joint["geometry_gradient"]):
            assert abs(a + b - total) < 1e-6
        credits[label] = dict(history=history, question=question)
    assert max(map(abs, credits["balanced"]["question"])) < 1e-7
    assert credits["near_left"]["history"][1] > 0 > credits["near_left"]["question"][1]

    # A duplicate write is invariant by construction, not a held-out task.
    edit = (PREFIX + [BALANCED], TARGET, RIVAL)
    hold = ([1, 1], TARGET, RIVAL)
    opts = dict(heads=[0], geometry_rate=RATE)
    no = wave.step_guarded_indexed(*edit, *hold, row_start=2, row_end=3, **opts)
    assert not no["accepted"] and wave.checkpoint_with_id() == before
    yes = wave.step_guarded_indexed(*edit, *hold, row_start=0, row_end=2, **opts)
    assert yes["accepted"] and wave.checkpoint_with_id() == reference.checkpoint_with_id()
    return credits


def compare():
    wave = learner()
    old = wave.prefill(PREFIX)
    before = probe(wave, old, BALANCED)
    wave.step_indexed(PREFIX + [BALANCED], TARGET, RIVAL, geometry_rate=RATE, qkv_rate=0.)
    assert (wave.geometry_steps, wave.qkv_steps) == (1, 0)
    current = wave.prefill(PREFIX)
    balanced = probe(wave, current, BALANCED)
    near = probe(wave, current, NEAR_LEFT)
    assert old.serving_id != current.serving_id
    assert old.with_suffix([BALANCED]).logits_f32le() != current.with_suffix([BALANCED]).logits_f32le()
    assert before["token"] == RIVAL and balanced["token"] == TARGET
    assert balanced["whole"] > 0 and balanced["max_suffix_distance"] == 0.
    assert near["whole"] > 0 > near["suffix"]
    initial, weight, predicted = by_hand()
    assert abs(before["margin"] - initial) < 2e-6
    assert abs(balanced["margin"] - predicted) < 2e-6
    assert abs(balanced["whole"] - (predicted - initial)) < 2e-6
    assert abs(near["whole"] - (near["margin"] - initial)) < 2e-6
    assert abs(near["suffix"] - (near["margin"] - predicted)) < 2e-6
    assert len(wave.coefficients) == 3
    for actual, expected in zip(wave.coefficients, [0., weight, weight]):
        assert abs(actual - expected) < 2e-6
    return dict(before=before, balanced=balanced, near_left=near, coefficients=wave.coefficients,
                credit_at_zero=row_credit(wave))


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
