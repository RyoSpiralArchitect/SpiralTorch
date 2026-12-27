# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn which relations move. No torch, NumPy, hosted model or checkpoint.

A query selects a column of a six-ID ledger. Each event names a column,
a symbol and three ordered IDs. The two symbols have different meanings
which the network must learn. The teacher can derive the old-to-new maps;
the predictor receives neither these maps nor intermediate answers.
"""

from __future__ import annotations

import random
from typing import NamedTuple

import spiraltorch as st

N = 6
IDS = tuple(range(N))
A = st.AutogradTensor


class Event(NamedTuple):
    column: int
    symbol: int
    roles: tuple[int, int, int]


class Observation(NamedTuple):
    query: int
    initial: int
    events: tuple[Event, ...]


def initialize(seed: int, diagonal: float = 4.0, noise: float = 0.2) -> st.Tensor:
    """Four initially copy-biased kernels: column match x event symbol."""
    rng = random.Random(seed)
    values = [
        diagonal * (i % N == j) + rng.uniform(-noise, noise)
        for i in range(4 * N) for j in IDS
    ]
    return st.Tensor(4 * N, N, values)


def predict(weights: A, observed: Observation) -> A:
    """One logit row per frame, fed by the previous prediction, not a label."""
    state = A.constant(st.Tensor(1, N, [6.0 * (i == observed.initial) for i in IDS]))
    frames = len(observed.events) + 1
    trajectory = state.scatter_add_rows([0], frames)
    for t, (column, symbol, roles) in enumerate(observed.events, start=1):
        block = 2 * int(column == observed.query) + symbol
        kernel = weights.gather_rows([block * N + i for i in IDS])
        # Move into event-local coordinates, apply a learned kernel, move back.
        # With an identity kernel these relabelings cancel for *every* event.
        order = roles + tuple(i for i in IDS if i not in roles)
        inverse = [order.index(i) for i in IDS]
        local = state.row_softmax().transpose().gather_rows(order).transpose()
        state = local.matmul(kernel).transpose().gather_rows(inverse).transpose()
        trajectory = trajectory.add(state.scatter_add_rows([t], frames))
    return trajectory


def supervise(observed: Observation) -> tuple[list[int], list[list[int]]]:
    """Synthetic teacher. Each symbol rotates the three roles in one direction."""
    state = observed.initial
    labels = [-100]  # the observed initial row is not a prediction
    maps = []
    for column, symbol, roles in observed.events:
        forward = list(IDS)
        if column == observed.query:
            direction = 1 if symbol == 0 else -1
            for index, slot in enumerate(roles):
                forward[slot] = roles[(index + direction) % len(roles)]
        maps.append(forward)
        state = forward[state]
        labels.append(state)
    return labels, maps


def objective(weights: A, observed: Observation, strength: float = 2.0) -> A:
    z = predict(weights, observed)
    labels, maps = supervise(observed)
    ce = z.cross_entropy_with_logits(labels)
    return ce.add(st.choice_transport_loss(z, maps).scale(strength))


def main() -> None:
    rng = random.Random(23)
    opt = st.AutogradSgd([A.variable(initialize(7))], learning_rate=1.0)
    # Both queries start with 0. Only the first operation of "move" touches it.
    tail = (Event(1, 0, (0, 4, 1)), Event(0, 1, (2, 4, 3)))
    move = Observation(0, 0, (Event(0, 0, (0, 1, 3)), *tail))
    keep = Observation(0, 0, (Event(0, 0, (5, 1, 3)), *tail))

    def show(label: str) -> None:
        for query in (move, keep):
            logits = predict(opt.parameter(0).detach(), query)
            ids = [
                row.index(max(row)) if row.count(max(row)) == 1 else None
                for row in logits.value().tolist()
            ]
            print(label, "predicted", ids, "expected", [query.initial, *supervise(query)[0][1:]])

    show("before")
    for _ in range(64):
        opt.zero_grad()
        # Each sequence gets its own chain, even in a minibatch.
        for _ in range(4):
            events = tuple(
                Event(rng.randrange(2), rng.randrange(2), tuple(rng.sample(IDS, 3)))
                for _ in range(4)
            )
            observed = Observation(0, rng.randrange(N), events)
            objective(opt.parameter(0), observed).scale(0.25).backward()
        opt.step()
    show("after")


if __name__ == "__main__":
    main()
