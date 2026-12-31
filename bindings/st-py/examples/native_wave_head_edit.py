"""An engineered two-head edit and retention example. No model or data download.

Run with a source build of SpiralTorch. This checks how a proposed edit
propagates, not whether a pretrained language model generalizes.
"""
import json
import math
import struct

import spiraltorch as st


EDIT = ([1, 2, 5], 6, 7)
CONTROL = ([3, 4, 5], 7, 6)
RATE = 0.25


def fixture():
    """Both heads see the edit features. Only head 1 sees the control."""
    config = dict(model_type="gpt2", vocab_size=8, n_positions=8, n_embd=8,
                  n_head=2, n_layer=1, tie_word_embeddings=False)
    header, data = {}, bytearray()

    def add(name, shape, values=None):
        n = math.prod(shape)
        start = len(data)
        data.extend(struct.pack(f"<{n}f", *([0.] * n if values is None else values)))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])

    # Tokens 1 and 2 have private (head 0) and shared (head 1) coordinates.
    # Tokens 3 and 4 have only the shared ones. Token 5 is the common query.
    token = [0.] * 64
    for i, sign in ((1, 1), (2, -1), (3, 1), (4, -1)):
        if i <= 2:
            token[i*8:i*8 + 2] = [sign, -sign]
        token[i*8 + 4:i*8 + 6] = [sign, -sign]
    token[46:48] = [1., -1.]
    add("wte.weight", [8, 8], token)
    add("wpe.weight", [8, 8])
    for name in ("h.0.ln_1", "h.0.ln_2", "ln_f"):
        add(name + ".weight", [8], [1.] * 8)
        add(name + ".bias", [8])
    # Zero dot scores isolate the causal score bias. Values exclude the query.
    qkv = [0.] * (8 * 24)
    for i in (0, 1, 4, 5):
        qkv[i * 24 + 16 + i] = 1.
    add("h.0.attn.c_attn.weight", [8, 24], qkv)
    add("h.0.attn.c_attn.bias", [24])
    add("h.0.attn.c_proj.weight", [8, 8], [float(i % 9 == 0) for i in range(64)])
    add("h.0.attn.c_proj.bias", [8])
    for name, a, b in (("c_fc", 8, 32), ("c_proj", 32, 8)):
        add(f"h.0.mlp.{name}.weight", [a, b])
        add(f"h.0.mlp.{name}.bias", [b])
    # The unmodified decoder slightly favors token 7 in both contexts.
    axis = [1., -1., 0., 0., 1., -1., -.02, .02]
    add("lm_head.weight", [8, 8], [0.] * 48 + axis + [-x for x in axis])
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    weights = struct.pack("<Q", len(raw)) + raw + data
    wave = dict(curvature=-1., temperature=.55, window=2, frame=[5, 5, 10],
                active=[True, True, True],
                symbols=[dict(id=i, text=piece, index=[4, 4, 4] if i in (2, 4) else [0, 0, 0])
                         for i, piece in enumerate("abcd?", 1)])
    return json.dumps(config), weights, json.dumps(wave)


def learner():
    config, raw, table = fixture()
    model = st.NativeCausalLm.from_gpt2(config, st.SafeTensorArchive.from_bytes(raw))
    return st.NativeCausalLmWaveAttention(st.NativeCausalLmQkvAdamW(model, 0), table)


def scores(wave):
    result = []
    for case in (EDIT, CONTROL):
        arm = json.loads(wave.probe_atlas(*case).report_json())["arms"][-1]
        contrast = arm["contrast"]
        result.append((contrast["greedy_id"], contrast["target_minus_alternative"]))
    return result


def compare():
    plain = learner()
    print("before       ", scores(plain))
    assert [i for i, _ in scores(plain)] == [7, 7]
    plain.step_indexed(*EDIT, geometry_rate=RATE, qkv_rate=0.)
    print("without guard", scores(plain))
    assert [i for i, _ in scores(plain)] == [6, 6]

    for heads in ([0, 1], [0], [1]):
        wave = learner()
        initial = wave.checkpoint_with_id()
        control = wave.logits_f32le(CONTROL[0], [1, 3], last_only=True)
        report = wave.step_guarded_indexed(*EDIT, *CONTROL, heads=heads, geometry_rate=RATE)
        assert report["accepted"] == (heads == [0])
        assert wave.logits_f32le(CONTROL[0], [1, 3], last_only=True) == control
        print("heads", heads, "accepted", report["accepted"],
              "proposed control change", report["control_change"], "actual", scores(wave))
        if not report["accepted"]:
            assert initial == wave.checkpoint_with_id()
        else:
            assert report["control_logits_identical"] and report["edit_gain"] > 0.
            assert [i for i, _ in scores(wave)] == [6, 7]
            print("column contributions",
                  json.loads(wave.probe_atlas(*EDIT).report_json())["margin_contributions"])


if __name__ == "__main__":
    compare()
