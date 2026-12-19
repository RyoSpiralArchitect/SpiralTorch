# SPDX-License-Identifier: AGPL-3.0-or-later
"""Matched alias interventions and rejection error analysis on saved logits.

Change only the cue token across panels. Distances and alias ownership are
properties of the caller's embedding table, not inferred from token IDs.
"""
import math

import binding_role_presence as roles


def panels(names, aliases, markers, reject, period, pairs, *, rotate=0):
    """Cross alias banks with one cyclic reassignment of the six item pairs.

    Supply a mapping of condition to 24 aligned query IDs. Each yielded
    (condition, ids, targets) is in the row order of binding_role_presence.
    A rotation changes the item pair without moving people or their aliases.
    """
    if type(rotate) is not int or not 0 <= rotate < 6:
        raise ValueError("expected an item rotation in 0..5")
    banks = [(key, list(bank)) for key, bank in aliases.items()]
    if not banks or len({t for _, bank in banks for t in bank}) != 24 * len(banks):
        raise ValueError("expected one or more disjoint banks of 24 alias IDs")
    names, markers, pairs = list(names), list(markers), list(pairs)
    for key, bank in banks:
        ids, targets = roles.prepare(names, bank, markers, reject, period, pairs)
        if rotate:
            # Eight rows per item pair: two assignments times four questions.
            original = ids.copy()
            for i, t in enumerate(targets):
                j = i // roles.GROUPS * roles.GROUPS + (i + 8 * rotate) % roles.GROUPS
                for field in (3, 7):
                    k = i * roles.STEPS + field
                    ids[k] = original[j * roles.STEPS + field]
                    if original[k] == t:
                        targets[i] = ids[k]
        yield key, ids, targets


def errors(logits, targets, vocab, reject):
    """Separate over-rejection from errors that moving rejection cannot fix.

    A recoverable miss needs the target to beat *every* non-rejection rival.
    A tie with rejection is also a miss. Report its zero margin separately
    from a strictly higher rejection. Controls may contain only negatives.
    """
    targets = list(targets)
    if (type(vocab) is not int or vocab < 2 or type(reject) is not int
            or not 0 <= reject < vocab or not targets or len(logits) != len(targets)*vocab
            or any(type(t) is not int or not 0 <= t < vocab for t in targets)):
        raise ValueError("expected complete vocabulary rows, targets and a rejection ID")
    out = {k: [] for k in ("answer", "over_reject", "reject_tie", "rank_miss",
                           "reject", "false_accept", "absent_tie")}
    for i, t in enumerate(targets):
        row = logits[i*vocab:(i+1)*vocab]
        if not all(map(math.isfinite, row)):
            raise ValueError("nonfinite logit")
        threshold = row[reject]
        if t == reject:
            rival = max(v for j, v in enumerate(row) if j != reject)
            key = "reject" if threshold > rival else "false_accept" if threshold < rival else "absent_tie"
        elif any(v >= row[t] for j, v in enumerate(row) if j != reject and j != t):
            key = "rank_miss"
        elif row[t] == threshold:
            key = "reject_tie"
        else:
            key = "answer" if row[t] > threshold else "over_reject"
        out[key].append(i)
    return out
