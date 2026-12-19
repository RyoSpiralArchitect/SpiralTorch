# SPDX-License-Identifier: AGPL-3.0-or-later
"""Counterfactual role queries for the native binding reader.

Both people have both roles, but for different items. Changing just the
instruction must switch the answer. Template assembly and saved-output
scoring only: the Rust reader owns learning, routing and prediction.
"""
import math

import binding_attention_contrast as panel

START = 1
SPAN = 4
CUE = START + 2 * SPAN
STEPS = CUE + 2
PER_ROLE = 48


def prepare(names, markers, verb, period, pairs, *, exchange=False):
    """Return 96 flat prompts and separate targets, grouped by role.

    Rows i and i+48 differ only at index 0. Adjacent pairs within a
    role differ only at CUE, as required by fit_matched_binding_attention.
    Exchange the records without changing query order or answer IDs.
    """
    names, markers, pairs = list(names), list(markers), list(pairs)
    if (type(exchange) is not bool or len(markers) != 2
            or any(type(t) is not int or t < 0 for t in markers)
            or markers[0] == markers[1]):
        raise ValueError("expected two distinct role IDs and a boolean exchange flag")
    original = panel._prompts(names, verb, period, pairs)
    if set(markers).intersection(original + pairs):
        raise ValueError("role IDs must be reserved")
    ids, targets = [], []
    for role, marker in enumerate(markers):
        for i in range(0, len(original), panel.STEPS):
            a, _, x, _, b, _, y, _, cue, _ = original[i:i+panel.STEPS]
            left, right = [a, b, x, period], [b, a, y, period]
            if exchange:
                left, right = right, left
            ids.extend([marker, *left, *right, cue, verb])
            targets.append(left[2] if left[role] == cue else right[2])
    return ids, targets


def score(logits, targets, vocab):
    """Require the correct unique full-vocabulary winner under *each* marker.

    The two targets must be reciprocal within each adjacent question pair.
    An arbitrary change of prediction is not a successful role switch.
    """
    targets = list(targets)
    if (type(vocab) is not int or vocab < 2 or len(targets) != 2 * PER_ROLE
            or len(logits) != len(targets) * vocab
            or any(type(t) is not int or not 0 <= t < vocab for t in targets)):
        raise ValueError("expected two blocks of 48 targets and complete vocabulary rows")
    for i, t in enumerate(targets[:PER_ROLE]):
        if t == targets[i ^ 1] or t != targets[PER_ROLE + (i ^ 1)]:
            raise ValueError("role change must exchange the two answers")

    winners, losses = [], []
    for i, target in enumerate(targets):
        row = logits[i*vocab:(i+1)*vocab]
        if not all(map(math.isfinite, row)):
            raise ValueError("nonfinite logit")
        high = max(row)
        top = [j for j, v in enumerate(row) if v == high]
        winners.append(top[0] if len(top) == 1 else None)
        losses.append(high - row[target] + math.log(math.fsum(math.exp(v - high) for v in row)))
    hits = [a == b for a, b in zip(winners, targets)]
    paired = [a and b for a, b in zip(hits, hits[PER_ROLE:])]
    return dict(first=sum(hits[:PER_ROLE]), second=sum(hits[PER_ROLE:]),
                switched=sum(paired), complete=sum(all(paired[i:i+4]) for i in range(0, PER_ROLE, 4)),
                reversed=sum(winners[i] == targets[i+PER_ROLE] and winners[i+PER_ROLE] == targets[i]
                             for i in range(PER_ROLE)),
                nll=math.fsum(losses) / len(losses))
