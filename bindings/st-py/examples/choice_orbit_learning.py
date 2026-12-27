# SPDX-License-Identifier: AGPL-3.0-or-later
"""One controlled CPU study: can a classifier resist a directional shortcut?"""

import json
import math
import random

import spiraltorch as st


SEEDS = (19, 43, 89)
ARMS = (("ce", 0, 0), ("ce+consistency", 1, 0), ("ce+alignment", 0, 1), ("ce+both", 1, 1))
UPDATES, RATE = 32, 0.24


def examples(count, seed):
    """The signal follows the item. The unreliable marker points to its neighbor."""
    rng = random.Random(seed)
    for i in range(count):
        target = i % 3
        signal = [float(k == target) + rng.uniform(-0.9, 0.9) for k in range(3)]
        offset = -1 if i // 3 % 4 == 3 else 1
        marker = [float(k == (target + offset) % 3) for k in range(3)]
        yield signal, marker, target


def displays(items, orders):
    features, labels = [], []
    for signal, marker, target in items:
        for order in orders:
            features.extend(signal[k] for k in order)
            features.extend(marker[k] for k in order)
            features.append(1.0)  # Intercept.
            labels.append(float(order.index(target)))
    return st.Tensor(len(labels), 7, features), st.Tensor(len(labels), 1, labels)


def distance(a, b):
    return math.sqrt(sum(x * x for row in a.sub(b).tolist() for x in row))


def train(initial, inputs, targets, consistency, alignment):
    # The zero arm uses the original CE kernel, not an approximation.
    loss = (
        st.nn.ChoiceOrbitCrossEntropy(3, consistency=consistency, alignment=alignment)
        if consistency or alignment else st.nn.CrossEntropyWithLogits()
    )
    weights = initial
    path = 0.0
    transpose = inputs.transpose()
    for _ in range(UPDATES):
        logits = inputs.matmul(weights, backend="cpu")
        gradient = loss.backward(logits, targets)
        step = transpose.matmul(gradient, backend="cpu").scale(RATE)
        updated = weights.sub(step)
        path += distance(updated, weights)
        weights = updated
    return weights, {"path": path, "distance": distance(weights, initial)}


def evaluate(weights, items, inputs, orders):
    logits = inputs.matmul(weights, backend="cpu").tolist()
    count = len(items)
    stats = dict(count=count, stable_correct=0, stable_wrong=0, abstained=0,
                 forward_correct=0, reverse_correct=0, pooled_correct=0,
                 brier=0.0, dispersion=0.0, within=0.0, between=0.0)
    for i, (_, _, target) in enumerate(items):
        rows = logits[i * len(orders):(i + 1) * len(orders)]
        readout = st.zspace_choice_orbit(rows, orders=orders, input_kind="logits")
        direction = readout["orientation"]
        stable = direction["stable_selected"]
        stats["stable_correct"] += stable == target
        stats["stable_wrong"] += stable is not None and stable != target
        stats["abstained"] += stable is None
        stats["pooled_correct"] += readout["selected"] == target
        stats["forward_correct"] += direction["forward_selected"] == target
        stats["reverse_correct"] += direction["reverse_selected"] == target
        stats["brier"] += sum(
            (p - (k == target)) ** 2 for k, p in enumerate(readout["probabilities"])
        ) / count
        stats["dispersion"] += readout["dispersion"] / count
        for key in ("within", "between"):
            stats[key] += direction[key] / count
    assert stats["stable_correct"] + stats["stable_wrong"] + stats["abstained"] == count
    assert math.isclose(stats["within"] + stats["between"], stats["dispersion"], abs_tol=1e-12)
    return stats


def compare():
    train_x, train_y = displays(examples(36, 131), st.choice_orbit_orders(3))
    orders = st.choice_orbit_orders(3, mirrored=True)
    test = list(examples(72, 797))
    test_x, _ = displays(test, orders)
    for seed in SEEDS:
        rng = random.Random(seed)
        initial = st.Tensor(7, 3, [rng.uniform(-0.55, 0.55) for _ in range(21)])
        yield dict(seed=seed, arm="initial", updates=0, **evaluate(initial, test, test_x, orders))
        for name, consistency, alignment in ARMS:
            model, movement = train(initial, train_x, train_y, consistency, alignment)
            yield dict(
                seed=seed, arm=name, updates=UPDATES, **movement,
                **evaluate(model, test, test_x, orders),
            )


if __name__ == "__main__":
    for row in compare():
        print(json.dumps(row, sort_keys=True, allow_nan=False), flush=True)
