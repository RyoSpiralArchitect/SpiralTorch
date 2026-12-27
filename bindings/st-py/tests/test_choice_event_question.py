# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check all compatible integer tables, not just the two extrema."""

import itertools

import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(st._rs is None, reason="requires native event solver")


def _range(hits, threshold):
    if not hits:
        return None
    outcome = {v >= threshold for v in hits}
    return dict(minimum=min(hits), maximum=max(hits),
                decision=outcome.pop() if len(outcome) == 1 else None)


def test_all_masks_against_independently_enumerated_pairings():
    # Match the five left occurrences to every permutation of the five
    # right occurrences. Multiplicity cannot affect a guaranteed answer.
    tables = set()
    for right in set(itertools.permutations([0, 1, 1, 2, 2])):
        pairs = list(zip([0, 0, 1, 1, 2], right))
        tables.add(tuple(pairs.count((i, j)) for i in range(3) for j in range(3)))
    questions = [dict(row=i, column=j, at_least=t)
                 for i in range(3) for j in range(3) for t in (1, 2)]
    reasons = set()
    for k in range(512):
        mask = [bool(k & 1 << i) for i in range(9)]
        threshold = k % 5 + 1
        a, b = k % 9, (k + 4) % 9
        need = 1 + (k // 9) % 2
        limits = [dict(row=a // 3, column=a % 3, lower=need),
                  dict(row=b // 3, column=b % 3, upper=0)] if k % 3 else None
        candidates = [(t, sum(v for v, hit in zip(t, mask) if hit))
                      for t in tables if not limits or (t[a] >= need and not t[b])]
        report = st.choice_event_question(
            [2, 2, 1], (1, 2, 2), [mask[:3], mask[3:6], mask[6:]],
            limits=limits, threshold=threshold, questions=questions,
        )
        assert report["contract_version"] == "spiraltorch.choice_event_question.v1"
        assert report["threshold"] == threshold
        before = _range([hits for _, hits in candidates], threshold)
        assert report["before"] == before
        expected, resolving = [], []
        for i, q in enumerate(questions):
            cell = q["row"] * 3 + q["column"]
            no = _range([s for t, s in candidates if t[cell] < q["at_least"]], threshold)
            yes = _range([s for t, s in candidates if t[cell] >= q["at_least"]], threshold)
            expected.append(dict(no=no, yes=yes))
            if no and yes and {no["decision"], yes["decision"]} == {True, False}:
                resolving.append(i)
        assert report["branches"] == expected
        assert report["resolving"] == resolving
        assert report["selected"] == (resolving[0] if resolving else None)
        reason = ("infeasible" if not before else
                  "already_decided" if before["decision"] is not None else
                  "ask" if resolving else "no_resolving_question")
        assert report["reason"] == reason
        reasons.add(reason)
    assert reasons == {"infeasible", "already_decided", "ask", "no_resolving_question"}


def test_cross_inventory_shape_and_splits_into_already_limited_cell():
    q = [dict(row=1, column=1, at_least=i) for i in (1, 2, 3)]
    result = st.choice_event_question(
        [2, 3], [1, 3, 1], [[False]*3, [False, True, False]],
        questions=q, threshold=2, limits=[dict(row=1, column=1, lower=1, upper=2)],
    )
    assert result["resolving"] == [1]
    assert result["branches"][0]["no"] is result["branches"][2]["yes"] is None
    assert result["branches"][1]["no"]["decision"] is False
    assert result["branches"][1]["yes"]["decision"] is True


_Q = dict(row=0, column=1, at_least=1)


@pytest.mark.parametrize("override", [
    dict(threshold=0), dict(threshold=3), dict(threshold=True), dict(threshold=1.5),
    dict(questions=[]), dict(questions=[_Q]*2), dict(questions=[[0, 1, 1]]),
    dict(questions=[dict(_Q, at_least=i) for i in range(1, 66)]),
    dict(questions=[dict(_Q, at_least=0)]), dict(questions=[dict(_Q, row=2)]),
    dict(questions=[dict(_Q, column=-1)]), dict(questions=[dict(_Q, at_least=None)]),
    dict(questions=[dict(_Q, at_least=True)]), dict(questions=[dict(_Q, at_least=2**32)]),
    dict(questions=[dict(_Q, atmost=1)]), dict(questions=[dict(row=1, column=1)]),
    dict(limits=[dict(row=0, column=0, upper=0)]*2), dict(limits=[_Q]),
])
def test_bad_questions_rejected_even_when_already_decided(override):
    options = dict(questions=[_Q], threshold=2)
    options.update(override)
    with pytest.raises((TypeError, ValueError, OverflowError)):
        st.choice_event_question([1, 1], [1, 1], [[True, True]]*2, **options)
