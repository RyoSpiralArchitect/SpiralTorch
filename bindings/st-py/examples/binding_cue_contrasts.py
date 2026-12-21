# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross alias supervision with the choice of absent cues.

The caller supplies the semantics of each token. Rust re-encodes each
counterfactual and owns all support checks and calibration. This example
never reads a probe answer while fitting. See docs/query_binding_attention.md.
"""
import math
from collections import Counter
from collections.abc import Mapping


def _token(x, vocab):
    return type(x) is int and 0 <= x < vocab


def _checked(ids, shape, cue, variants, vocab, item_ids, arity):
    rows, steps = shape
    if (type(vocab) is not int or vocab <= 0 or type(rows) is not int
            or not 1 <= rows <= 4096 or type(steps) is not int
            or type(cue) is not int or not 0 < cue < steps or len(ids) != rows * steps):
        raise ValueError("expected 1..4096 complete prompts with a nonempty prefix")
    source = list(ids)
    if any(not _token(t, vocab) for t in source):
        raise ValueError("invalid input token")
    names = source[cue::steps]
    if any(t not in source[i:i+cue] for i, t in zip(range(0, len(source), steps), names)):
        raise ValueError("each query must name a literal member of its prefix")
    items = tuple(item_ids)
    if (any(not _token(t, vocab) for t in items) or set(items).intersection(names)
            or not isinstance(variants, Mapping) or set(variants) != set(names)
            or any(not _token(t, vocab) for t in variants)):
        raise ValueError("provide one variant group per canonical cue, distinct from items")
    used = set(source).union(items)
    table = {}
    for name, tokens in variants.items():
        if (not isinstance(tokens, (list, tuple)) or len(tokens) != arity
                or any(not _token(t, vocab) for t in tokens)
                or len(set(tokens)) != arity or used.intersection(tokens)):
            raise ValueError("variants must be distinct, reserved in-vocabulary IDs")
        used.update(tokens)
        table[name] = tuple(tokens)
    return source, names, table, rows, steps


def panels(ids, shape, cue, variants, vocab, item_ids=()):
    """Yield (name, flat IDs, doubled shape, labels) for four matched fits.

    variants maps each canonical cue to (alias, far nonmember, near nonmember).
    Use dedicated single-token substitutes, disjoint from the entire original
    corpus and item vocabulary. Each canonical cue must occur before the query.
    """
    source, names, table, rows, steps = _checked(ids, shape, cue, variants, vocab, item_ids, 3)

    for positive, pos in (("literal", None), ("alias", 0)):
        for negative, neg in (("far", 1), ("near", 2)):
            x = source * 2
            if pos is not None:
                x[cue:len(source):steps] = [table[t][pos] for t in names]
            x[len(source)+cue::steps] = [table[t][neg] for t in names]
            yield f"{positive}_{negative}", x, [2 * rows, steps], [1] * rows + [0] * rows


def direction_panels(ids, shape, cue, variants, vocab, within, away_names, item_ids=()):
    """Cross the directions of aliases and hard negatives at a fixed row count.

    Supply two contexts per name with the same partner. Each variant tuple
    is (alias toward, alias away, nonmember toward, nonmember away).
    The caller verifies these relations, including matched displacement.
    'within' chooses the away variant on exactly one row per name. For
    the between-name control, 'away_names' chooses half the names instead.
    """
    source, names, table, rows, steps = _checked(ids, shape, cue, variants, vocab, item_ids, 4)
    within = list(within)
    away_names = list(away_names)
    if (set(Counter(names).values()) != {2} or len(within) != rows
            or any(type(i) is not int or i not in (0, 1) for i in within)
            or {name for name, flag in zip(names, within) if flag} != set(table)
            or sum(within) != len(table)):
        raise ValueError("select exactly one of two rows per name for the away direction")
    if (2 * len(away_names) != len(table)
            or any(not _token(t, vocab) or t not in table for t in away_names)
            or len(set(away_names)) != len(away_names)):
        raise ValueError("select half the distinct canonical names for the between-name control")

    selected = set(away_names)
    between = [int(name in selected) for name in names]
    toward, away = [0] * rows, [1] * rows
    reverse = [1 - flag for flag in within]
    complement = [1 - flag for flag in between]
    for tag, pos, neg in (
        ("toward", toward, toward),
        ("alias_only", within, toward),
        ("negative_only", toward, within),
        ("both", within, within),
        ("reversed", reverse, reverse),
        ("between", between, between),
        ("complement", complement, complement),
        ("away", away, away),
    ):
        x = source * 2
        x[cue:len(source):steps] = [table[t][i] for t, i in zip(names, pos)]
        x[len(source)+cue::steps] = [table[t][2 + i] for t, i in zip(names, neg)]
        yield tag, x, [2 * rows, steps], [1] * rows + [0] * rows


def calibrate(reader, ids, shape, cue, variants, vocab):
    """Yield support and two unlifted readers, always from the same base.

    An ineligible pool has an empty fit dictionary. Keep this failure in
    the comparison rather than silently switching recipes or dropping rows.
    """
    for name, x, dims, labels in panels(ids, shape, cue, variants, vocab, reader.pairs):
        args = (x, dims, labels, cue)
        support = reader.cue_match_support(*args)
        fits = {}
        if support["pooled"] == "eligible":
            fits["pooled"] = reader.calibrate_cue_match(*args)
            fits["shared"] = reader.calibrate_shared_cue_match(*args)
        yield name, support, fits


def _paired_hits(alias_logits, absent_logits, targets, absent_id, vocab):
    n = len(targets)
    if (type(vocab) is not int or vocab < 2 or not n or not _token(absent_id, vocab)
            or any(not _token(t, vocab) or t == absent_id for t in targets)
            or len(alias_logits) != n * vocab or len(absent_logits) != n * vocab):
        raise ValueError("expected paired full-vocabulary rows and distinct targets")

    def hits(values, expected):
        for i, target in enumerate(expected):
            row = values[i*vocab:(i+1)*vocab]
            if not all(map(math.isfinite, row)):
                raise ValueError("nonfinite logit")
            yield all(row[target] > v for j, v in enumerate(row) if j != target)

    alias = list(hits(alias_logits, targets))
    absent = list(hits(absent_logits, [absent_id] * n))
    both = [a and b for a, b in zip(alias, absent)]
    return dict(rows=n, alias=sum(alias), absent=sum(absent), both=sum(both)), both


def paired_score(alias_logits, absent_logits, targets, absent_id, vocab):
    """Compare corresponding rows over the entire vocabulary; ties fail.

    Both sides must select their exact targets. The caller must keep
    corresponding prompts identical except for the query token.
    """
    return _paired_hits(alias_logits, absent_logits, targets, absent_id, vocab)[0]


def paired_order_score(primary, swapped, targets, absent_id, vocab):
    """Count the same pairs winning before and after a fact swap.

    Each view is (alias_logits, absent_logits), in the same question order.
    Ties fail. Keep the targets fixed and exchange only the facts.
    """
    first, a = _paired_hits(*primary, targets, absent_id, vocab)
    second, b = _paired_hits(*swapped, targets, absent_id, vocab)
    stable = sum(x and y for x, y in zip(a, b))
    lost = first["both"] - stable
    gained = second["both"] - stable
    return dict(primary=first, swapped=second, stable=stable, lost=lost, gained=gained,
                neither=len(targets) - stable - lost - gained)
