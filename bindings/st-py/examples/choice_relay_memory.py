# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn a codebook of indirect writes, without teacher forcing.

Each field maps addresses to values (a permutation at the start). A signal
names three values of a *reference* field. A learned instruction moves
payloads at whichever slots currently hold these values, or leaves them
alone. Only the final records supervise the graph.
"""

from __future__ import annotations

from itertools import permutations
import random
from typing import NamedTuple

import spiraltorch as st

A = st.AutogradTensor
FIELDS = ("person", "item", "room")
ORDERS = tuple(permutations(range(3)))


class Signal(NamedTuple):
    key: int
    word: int
    values: tuple[int, int, int]


class Book(NamedTuple):
    initial: tuple[tuple[int, ...], ...]
    signals: tuple[Signal, ...]


def observe(field: tuple[int, ...]) -> A:
    n = len(field)
    return A.constant(st.Tensor(n, n, [float(i == v) for v in field for i in range(n)]))


def relay(initial, signals, routes, *, stale=False):
    """routes = 18 x 6 weights, indexed by word and payload field only."""
    first = tuple(observe(field) for field in initial)
    history = [first]
    for key, word, values in signals:
        old = history[-1]
        lookup = first if stale else old
        # Resolve against our own memory BEFORE any writes at this step.
        refs = lookup[key].transpose().gather_rows(list(values))
        next_fields = []
        for j, field in enumerate(old):
            action = routes.gather_rows([word * len(FIELDS) + j])
            transfer = refs.choice_relay(action)
            next_fields.append(transfer.matmul(field))
        history.append(tuple(next_fields))
    return history


# Synthetic task specification for data generation and scoring only.
# Each signal word encodes a payload column and a direction.
TRUTH = ((2, 3), (0, 4), (1, 3), (2, 4), (1, 4), (0, 3))


def labels(book: Book) -> list:
    history = [book.initial]
    for key, word, ids in book.signals:
        before = history[-1]
        slots = [before[key].index(label) for label in ids]
        field, operation = TRUTH[word]
        column = list(before[field])
        for old, new in enumerate(ORDERS[operation]):
            column[slots[new]] = before[field][slots[old]]
        out = list(before)
        out[field] = tuple(column)
        history.append(tuple(out))
    return history


def objective(book, routes):
    predicted = relay(book.initial, book.signals, routes)[-1]
    expected = labels(book)[-1]
    errors = [p.mean_squared_error(observe(y)) for p, y in zip(predicted, expected)]
    return errors[0].add(errors[1]).add(errors[2]).scale(len(expected[0]) / 3)


def sample(rng, n, steps):
    return Book(
        tuple(tuple(rng.sample(range(n), n)) for _ in FIELDS),
        tuple(
            Signal(rng.randrange(3), rng.randrange(6), tuple(rng.sample(range(n), 3)))
            for _ in range(steps)
        ),
    )


def main():
    rng = random.Random(43)
    raw = A.variable(st.Tensor(18, 6, [0.] * 108))
    # A saturated row gets zero gradient. Start inside the simplex.
    opt = st.AutogradSgd([raw], learning_rate=2.)
    for _ in range(72):
        opt.zero_grad()
        for _ in range(3):
            routes = opt.parameter(0).row_entmax15()
            objective(sample(rng, 6, 4), routes).scale(1. / 3).backward()
        opt.step()
    routes = opt.parameter(0).detach().row_entmax15()
    # Move rooms among people 0,1,2. Then move items among occupants of
    # rooms 0,1,3. Those occupants no longer sit in slots 0,1,3.
    start = (tuple(range(4)),) * 3
    example = Book(start, (Signal(0, 0, (0, 1, 2)), Signal(2, 2, (0, 1, 3))))
    for stale in (True, False):
        item = relay(example.initial, example.signals, routes, stale=stale)[-1][1]
        rows = item.value().tolist()
        print("initial lookup" if stale else "current lookup",
              [row.index(max(row)) if row.count(max(row)) == 1 else None for row in rows])
    print("target items", list(labels(example)[-1][1]))


if __name__ == "__main__":
    main()
