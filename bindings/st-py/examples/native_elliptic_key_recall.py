"""Key recall with geometry alone on a tiny frozen GPT-2-shaped model.

Run: python native_elliptic_key_recall.py [--epochs 65]
All weights and token sequences are synthetic. Attention is deliberately
zero, so the only path between positions is the causal elliptic adapter.
This is a test of access to history, not a comparison of pretrained LMs.
"""

import argparse
import itertools
import json
import math
import random
import struct

import spiraltorch as st

KEYS = (0, 1, 2, 3)
FILLERS = (4, 5, 6, 7)  # 8..11 are reserved for transfer
QUERY = 12
WIDTH, LAYERS, CONTEXT = 16, 2, 7


def frozen_model():
    """Build a complete, in-memory F32 archive. No attention mixing."""
    rng = random.Random(7)
    header = {}
    body = bytearray()

    def tensor(name, shape, values):
        start = len(body)
        body.extend(struct.pack(f"<{math.prod(shape)}f", *values))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(body)])

    d = WIDTH
    vectors = [float(t == i) + rng.gauss(0, 0.08) for t in range(13) for i in range(d)]
    tensor("wte.weight", [13, d], vectors)
    positions = []
    for pos in range(16):
        for i in range(d // 2):
            angle = pos / 10 ** (2 * i / d)
            positions.extend([0.25 * math.sin(angle), 0.25 * math.cos(angle)])
    tensor("wpe.weight", [16, d], positions)

    def norm(prefix):
        tensor(prefix + ".weight", [d], [1.0] * d)
        tensor(prefix + ".bias", [d], [0.0] * d)

    norm("ln_f")
    for layer in range(LAYERS):
        prefix = f"h.{layer}."
        norm(prefix + "ln_1")
        norm(prefix + "ln_2")
        for path, rows, cols in (
            ("attn.c_attn", d, 3 * d),
            ("attn.c_proj", d, d),
            ("mlp.c_fc", d, 4 * d),
            ("mlp.c_proj", 4 * d, d),
        ):
            scale = 0.0 if path.startswith("attn") else 0.12
            weights = [rng.gauss(0, scale) for _ in range(rows * cols)]
            tensor(prefix + path + ".weight", [rows, cols], weights)
            tensor(prefix + path + ".bias", [cols], [0.0] * cols)

    meta = json.dumps(header, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 8)
    archive = st.SafeTensorArchive.from_bytes(struct.pack("<Q", len(meta)) + meta + body)
    config = dict(
        model_type="gpt2",
        vocab_size=13,
        n_embd=d,
        n_layer=LAYERS,
        n_head=2,
        n_positions=16,
        activation_function="gelu_new",
        layer_norm_epsilon=1e-5,
    )
    return st.NativeCausalLm.from_gpt2(json.dumps(config), archive)


def adapter(model, causal):
    """Match initialization, sites and 2d + 2 + 9d trainable scalars per layer."""
    schema = (
        "spiraltorch.elliptic_causal_residual_adapter.v1"
        if causal
        else "spiraltorch.elliptic_residual_adapter.v1"
    )
    recipe = dict(
        schema=schema,
        features=WIDTH,
        strength=1.0,
        warp=dict(curvature_radius=1.0, sheet_count=2, spin_harmonics=1),
    )

    def parameter(name, shape, values):
        return dict(name=name, shape=shape, values=values, requires_grad=True, role="parameter")

    placements = []
    for layer in range(LAYERS):
        rng = random.Random(7 + 100 * (layer + 1))
        tensors = [
            parameter(
                "orientation.weight", [2, WIDTH], [rng.gauss(0, 0.25) for _ in range(2 * WIDTH)]
            ),
            parameter("orientation.bias", [2], [0.0, 0.0]),
            parameter("readout.weight", [WIDTH, 9], [0.0] * (9 * WIDTH)),
        ]
        placements.append(
            dict(path=f"transformer.h.{layer}", recipe=recipe, training=True, tensors=tensors)
        )
    spec = dict(
        schema="spiraltorch.geometry_adapter_artifact.v1",
        training=True,
        base_model_identity=model.base_model_identity,
        policy="full_prefix_f32_no_cache.v1",
        placements=placements,
    )
    return st.GeometryAdapterArtifact.create_json(json.dumps(spec))


def dataset():
    """Each filler sequence has four siblings differing only in the initial key."""
    rng = random.Random(123)
    training = []
    pools = {n: list(itertools.product(FILLERS, repeat=n)) for n in (2, 3, 4)}
    for pool in pools.values():
        rng.shuffle(pool)
        for bridge in pool[:5]:
            for key in KEYS:
                doc = [key, *bridge, QUERY, key]
                # Score the answer only. Right padding occurs AFTER that answer.
                labels = [-100] * CONTEXT
                labels[len(doc) - 1] = key
                doc.extend([FILLERS[0]] * (CONTEXT - len(doc)))
                training.append((doc, labels))
    rng.shuffle(training)
    docs, labels = zip(*training)
    held = pools[4][5:13]  # unused, four-token bridges
    shifted = [tuple(x + 4 for x in bridge) for bridge in held]
    return list(docs), list(labels), {"new order": held, "new tokens": shifted}


def train(base, causal, docs, labels, epochs):
    artifact = adapter(base, causal)
    trainer = st.NativeCausalLmTrainer(
        base.with_geometry(artifact),
        st.NativeGeometryAdamW(artifact, max_gradient_norm=2.0),
        docs,
        context_length=CONTEXT,
        learning_rate=0.04,
        microbatch_windows=15,
        epochs=epochs,
        labels=labels,
    )
    scored = 0
    while (step := trainer.step()) is not None:
        scored += step.target_tokens
    if scored != len(docs) * epochs:
        raise RuntimeError("expected exactly one answer token per training sequence")
    return trainer.model, scored


def recall(model, bridges):
    """Keep the first key in the prompt but never append the answer after '?'."""
    hits = complete = 0
    swing = 0.0
    for bridge in bridges:
        predictions = []
        margins = []
        for key in KEYS:
            prefix = [key, *bridge, QUERY]
            logits = model.forward(prefix, [1, len(prefix)], last_only=True).values()
            if len(logits) != QUERY + 1 or not all(math.isfinite(x) for x in logits):
                raise ValueError("expected a complete row of finite vocabulary logits")
            predictions.append(max(range(len(logits)), key=logits.__getitem__))
            # Does the first key influence the query even when the winner is unchanged?
            margins.append(logits[0] - logits[1])
        swing = max(swing, max(margins) - min(margins))
        hits += sum(p == key for p, key in zip(predictions, KEYS))
        complete += tuple(predictions) == KEYS
    return hits, complete, swing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=65)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    base = frozen_model()
    docs, labels, tests = dataset()
    print(f"Frozen synthetic LM | {len(docs)} sequences | epochs: {args.epochs}")
    print("Adapter    Test        Answers   All four   Max K0-K1 swing")
    for causal in (False, True):
        name = "causal" if causal else "local"
        model, _ = train(base, causal, docs, labels, args.epochs)
        for split, bridges in tests.items():
            hits, complete, swing = recall(model, bridges)
            n = len(bridges)
            print(f"{name:10} {split:11} {hits:2}/{n*len(KEYS):<6} {complete}/{n}        {swing:.5g}")
    print("Without history, deterministic argmax allows at most one hit per group.")
    print("Swing measures a change in logits, not whether the answer was right.")


if __name__ == "__main__":
    main()
