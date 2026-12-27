# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn a small instruction table, then edit a ledger without its teacher.

Each row holds a distribution over IDs. Rows are grouped by field. Events
refer to *values*, not addresses; the three named IDs can occur at different
addresses in every field. The model learns which fields to leave alone.
"""

from __future__ import annotations

from itertools import permutations
import random
from typing import NamedTuple

import spiraltorch as st

A = st.AutogradTensor
FIELDS = ("person", "item", "room")
ALTERNATIVES = tuple(permutations(range(3)))


class Edit(NamedTuple):
    field: int
    symbol: int
    ids: tuple[int, int, int]


class Ledger(NamedTuple):
    initial: tuple[tuple[int, ...], ...]
    edits: tuple[Edit, ...]


def initialize(seed: int, stay: float = 2., noise: float = 0.2) -> st.Tensor:
    """One trainable row per event field x symbol x memory field."""
    rng = random.Random(seed)
    rows = len(FIELDS) ** 2 * 2
    k = len(ALTERNATIVES)
    values = [
        stay * (a == 0) + rng.uniform(-noise, noise)
        for _ in range(rows) for a in range(k)
    ]
    return st.Tensor(rows, k, values)


def observation(initial: tuple[tuple[int, ...], ...]) -> A:
    n = len(initial[0])
    rows = [value for column in initial for value in column]
    return A.constant(st.Tensor(len(rows), n, [
        6. * (value == i) for value in rows for i in range(n)
    ]))


def alternatives(ids: tuple[int, int, int], n: int) -> list[list[int]]:
    """All six local permutations, including no change. No symbol or field."""
    candidates = []
    for order in ALTERNATIVES:
        mapping = list(range(n))
        for i, j in enumerate(order):
            mapping[ids[i]] = ids[j]
        candidates.append(mapping)
    return candidates


def route_rows(event: Edit, n: int) -> list[int]:
    start = (2 * event.field + event.symbol) * len(FIELDS)
    return [start + field for field in range(len(FIELDS)) for _ in range(n)]


def predict(weights: A, ledger: Ledger, geometry: str = "root") -> list[A]:
    n = len(ledger.initial[0])
    frames = [observation(ledger.initial)]
    for event in ledger.edits:
        routes = weights.gather_rows(route_rows(event, n))
        candidates = alternatives(event.ids, n)
        frames.append(st.choice_patch(frames[-1], routes, candidates, geometry=geometry))
    return frames


def labels(ledger: Ledger) -> list[list[int]]:
    """Synthetic teacher: called only for supervision and scoring."""
    n = len(ledger.initial[0])
    path = [[value for column in ledger.initial for value in column]]
    for field, symbol, ids in ledger.edits:
        dest = ids[1:] + ids[:1] if symbol == 0 else ids[-1:] + ids[:-1]
        update = dict(zip(ids, dest))
        path.append([
            update.get(v, v) if r // n == field else v
            for r, v in enumerate(path[-1])
        ])
    return path


def sample(rng: random.Random, n: int = 6, steps: int = 6) -> Ledger:
    initial = tuple(tuple(rng.sample(range(n), n)) for _ in FIELDS)
    edits = tuple(
        Edit(rng.randrange(len(FIELDS)), rng.randrange(2), tuple(rng.sample(range(n), 3)))
        for _ in range(steps)
    )
    return Ledger(initial, edits)


def main() -> None:
    rng = random.Random(37)
    opt = st.AutogradSgd([A.variable(initialize(43))], learning_rate=2.)
    demo = sample(rng, 6, 8)
    for step in range(121):
        if step in (0, 120):
            z = predict(opt.parameter(0).detach(), demo)[-1]
            rows = z.value().tolist()
            # A tie is not evidence that the first relation was preserved.
            guessed = [row.index(max(row)) if row.count(max(row)) == 1 else None for row in rows]
            correct = sum(x == y for x, y in zip(guessed, labels(demo)[-1]))
            print(step, "updates:", correct, "/", len(rows), "final relations")
        if step == 120:
            break
        opt.zero_grad()
        ledger = sample(rng)
        frames = predict(opt.parameter(0), ledger)
        # Full backpropagation through all writes, with only final labels.
        frames[-1].cross_entropy_with_logits(labels(ledger)[-1]).backward()
        opt.step()


if __name__ == "__main__":
    main()
