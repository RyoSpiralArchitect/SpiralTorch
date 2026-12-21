# SPDX-License-Identifier: AGPL-3.0-or-later
"""Matched presence vs. rejection with exactly the same person in the prompt.

Each record lists two different roles and one item. The last token doubles
as the rejection ID. No fitting, routing or prediction happens here.
"""
from itertools import combinations
import math

CUE = 9
STEPS = 11
GROUPS = 48
ROWS = 4 * GROUPS


def prepare(names, cues, markers, reject, period, pairs, *, exchange=False, alternate=False):
    """Return flat IDs and separate targets for a balanced 2 x 2 intervention.

    Each set of four people has four aligned query aliases. Each group i
    occupies rows i + (2 * role + invert) * GROUPS. Invert exchanges the
    two fields within each record, not the queried person or their item.
    """
    names, cues, markers, pairs = map(list, (names, cues, markers, pairs))
    tokens = names + cues + markers + [reject, period] + pairs
    if (type(exchange) is not bool or type(alternate) is not bool
            or list(map(len, (names, cues, markers, pairs))) != [24, 24, 2, 8]
            or any(type(t) is not int or not 0 <= t < 2**32 for t in tokens)
            or len(set(tokens)) != len(tokens)):
        raise ValueError("expected disjoint uint32 IDs and boolean flags")

    ids, targets = [], []
    for role, marker in enumerate(markers):
        for invert in (0, 1):
            for group, (x, y) in enumerate(combinations(pairs[int(alternate)::2], 2)):
                start = group * 4
                a, b, c, d = names[start:start+4]
                if invert:
                    a, b, c, d = b, a, d, c
                for first, second in ((x, y), (y, x)):
                    left, right = [a, b, first, period], [c, d, second, period]
                    if exchange:
                        left, right = right, left
                    for owner in range(4):
                        ids.extend([marker, *left, *right, cues[start+owner], reject])
                        item = first if owner < 2 else second
                        targets.append(item if (owner % 2 ^ invert) == role else reject)
    return ids, targets


def score(logits, targets, vocab, reject):
    """Count unique full-vocabulary winners; ties fail even on rejection."""
    targets = list(targets)
    if (type(vocab) is not int or vocab < 2 or type(reject) is not int
            or not 0 <= reject < vocab or len(targets) != ROWS
            or len(logits) != ROWS * vocab
            or any(type(t) is not int or not 0 <= t < vocab for t in targets)):
        raise ValueError("expected 192 targets and complete vocabulary rows")
    for i in range(GROUPS):
        a, b, c, d = targets[i::GROUPS]
        if a != d or b != c or (a == reject) == (b == reject):
            raise ValueError("expected one item and rejection on opposite diagonals")

    hits, losses = [], []
    for i, t in enumerate(targets):
        row = logits[i*vocab:(i+1)*vocab]
        if not all(map(math.isfinite, row)):
            raise ValueError("nonfinite logit")
        high = max(row)
        hits.append(row[t] == high and sum(v == high for v in row) == 1)
        losses.append(high - row[t] + math.log(math.fsum(math.exp(v - high) for v in row)))
    return dict(present=sum(hit for hit, t in zip(hits, targets) if t != reject),
                absent=sum(hit for hit, t in zip(hits, targets) if t == reject),
                paired=sum(a and b for a, b in zip(hits, hits[2*GROUPS:])),
                complete=sum(all(hits[i::GROUPS]) for i in range(GROUPS)),
                nll=math.fsum(losses) / ROWS)
