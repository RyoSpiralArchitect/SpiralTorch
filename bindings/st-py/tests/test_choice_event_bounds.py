# SPDX-License-Identifier: AGPL-3.0-or-later
"""Witnesses must reconstruct an inventory, not merely a restricted weave."""
import itertools

import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(st._rs is None, reason="needs the native choice solver")


def verify(left, right, event):
    bounds = st.choice_event_bounds(left, right, event)
    assert bounds["total"] == sum(left)
    assert bounds["contract_version"] == "spiraltorch.choice_event_bounds.v1"
    for side, wanted in (("minimum", False), ("maximum", True)):
        w = bounds[side]
        assert list(map(sum, w["table"])) == list(left)
        assert list(map(sum, zip(*w["table"]))) == list(right)
        assert sum(w["table"][i][j] for i, row in enumerate(event)
                   for j, hit in enumerate(row) if hit) == w["count"]
        for i, row in enumerate(event):
            for j, hit in enumerate(row):
                if hit == wanted:
                    assert i in w["cover_left"] or j in w["cover_right"]
        upper = sum(left[i] for i in w["cover_left"]) + sum(right[j] for j in w["cover_right"])
        assert upper == (w["count"] if wanted else sum(left) - w["count"])
    return bounds


def test_the_default_weave_can_exclude_a_real_counterexample():
    assert "choice_event_bounds" in st.__all__
    left, right = (1, 2, 1), (2, 2)
    event = ((False, True), (True, False), (False, False))
    b = verify(left, right, event)
    assert b["minimum"]["table"] == [[1, 0], [0, 2], [1, 0]]
    assert (b["minimum"]["count"], b["maximum"]["count"]) == (0, 3)
    basis = st.choice_weave_plan(left, right)["basis"]
    assert all(row[1] + row[2] > 0 for row in basis)


def test_trace_defines_events_without_observing_the_true_paths():
    moves = ([0, 1, 2], [1, 2, 0], [2, 0, 1])
    paths = list(itertools.product(range(3), range(2)))
    t = st.choice_trace([0], width=3, paths=6, watch=1)
    t = t.advance(maps=[moves[a] for a, _ in paths])
    t = t.advance(maps=[moves[b] for _, b in paths])
    f = t.frame()
    # Ambiguous labels on two strips of paper. Take worst case over completions.
    for slots, guarantee in [({0}, 0), ({1}, 0), ({2}, 0), ({0, 1}, 1), ({0, 2}, 1), ({1, 2}, 2)]:
        event = [[f["positions"][2*i+j][0] in slots for j in range(2)] for i in range(3)]
        counts = [verify(a, b, event)["minimum"]["count"]
                  for a in ([1, 2, 1], [0, 3, 1]) for b in ([2, 2], [3, 1])]
        assert min(counts) == guarantee


def test_large_counts_stay_integers():
    high = 2**32-1
    event = [[i == j for j in range(64)] for i in range(64)]
    bounds = verify([high]*64, [high]*64, event)
    assert bounds["maximum"]["count"] == 64*high
    assert bounds["minimum"]["count"] == 0


@pytest.mark.parametrize("left,right,event", [
    ([1, 1], [1, 2], [[True, False], [False, True]]),
    ([1, 1], [1, 1], [[0, 1], [1, 0]]),
    ([1, 1], [1, 1], [[True], [False, True]]),
    ([True, 1], [1, 1], [[True]*2]*2),
    ([2**32, 0], [2**32, 0], [[True]*2]*2),
])
def test_bad_event_request_is_not_a_zero_probability(left, right, event):
    with pytest.raises((TypeError, ValueError, OverflowError)):
        st.choice_event_bounds(left, right, event)
