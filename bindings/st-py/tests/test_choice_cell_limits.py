# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent primal and dual checks for a capped count matrix."""
import itertools

import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(st._rs is None, reason="requires native event solver")
HIGH = 2**32-1


def verify(left, right, event, limits):
    report = st.choice_event_bounds(left, right, event, limits=limits)
    assert report["contract_version"] == "spiraltorch.choice_limited_event_bounds.v1"
    assert report["total"] == sum(left)
    lo = [[0] * len(right) for _ in left]
    hi = [[HIGH] * len(right) for _ in left]
    for cell in limits:
        i, j = cell["row"], cell["column"]
        lo[i][j], hi[i][j] = cell.get("lower", 0), cell.get("upper", HIGH)
    obstruction = report["obstruction"]
    if not report["feasible"]:
        assert report["minimum"] is report["maximum"] is None
        rows = [s - sum(r) for s, r in zip(left, lo)]
        cols = [s - sum(c) for s, c in zip(right, zip(*lo))]
        if obstruction["reason"] == "lower":
            deficit = {"left":rows, "right":cols}[obstruction["axis"]][obstruction["index"]]
            assert deficit == obstruction["available"] - obstruction["required"] < 0
        else:
            assert obstruction["reason"] == "cut"
            a, b = obstruction["rows"], obstruction["columns"]
            cap = sum(v for i, v in enumerate(rows) if i not in a)
            cap += sum(cols[j] for j in b)
            cap += sum(hi[i][j] - lo[i][j] for i in a for j in range(len(cols)) if j not in b)
            assert cap == obstruction["available"] < obstruction["required"] == sum(rows)
        return None

    assert obstruction is None
    for side in ("minimum", "maximum"):
        end = report[side]
        t = end["table"]
        assert list(map(sum, t)) == list(left)
        assert list(map(sum, zip(*t))) == list(right)
        hits = 0
        for i, row in enumerate(t):
            for j, k in enumerate(row):
                assert lo[i][j] <= k <= hi[i][j]
                hits += event[i][j]*k
                c = int(event[i][j] != (side == "maximum"))
                reduced = c + end["left_potential"][i] - end["right_potential"][j]
                if k > lo[i][j]:
                    assert reduced <= 0
                if k < hi[i][j]:
                    assert reduced >= 0
        assert hits == end["count"]
    return report["minimum"]["count"], report["maximum"]["count"]


def test_limits_are_observations_not_an_event_mask():
    # Two groups of two; count all items that change label.
    e = [[False, True], [True, False]]
    for lo, hi in [(0, 0), (1, 2), (1, 1), (2, 2)]:
        assert verify([2, 2], [2, 2], e, [dict(row=0, column=1, lower=lo, upper=hi)]) == (2*lo, 2*hi)
    assert verify([1, 0], [1, 0], e, [dict(row=0, column=1, lower=1)]) is None
    assert verify([1, 0], [1, 0], e, [dict(row=0, column=1, upper=0)]) == (0, 0)


def test_collision_after_json_key_conversion_is_an_error():
    class Label(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            return self is other

    record = {"row": 0, "column": 0, Label("upper"): 0, Label("upper"): 1}
    assert len(record) == 4
    with pytest.raises(ValueError, match="duplicate key"):
        st.choice_event_bounds([1, 0], [1, 0], [[True, False]]*2, limits=[record])


def test_dual_proof_and_all_small_three_by_three_matchings():
    # Every integer table with these margins can be made by matching
    # individual copies. Use the permutations only as a tiny oracle.
    ids = [0, 0, 1, 2]
    all_tables = []
    for order in set(itertools.permutations(ids)):
        pairs = list(zip(ids, order))
        all_tables.append([pairs.count((i, j)) for i in range(3) for j in range(3)])
    for k in range(512):
        mask = [bool(k & 1 << i) for i in range(9)]
        event = [mask[:3], mask[3:6], mask[6:]]
        i, j = k % 9, (k + 2 + k//9 % 6) % 9
        limits = [dict(row=i//3, column=i%3, lower=1), dict(row=j//3, column=j%3, upper=0)]
        result = verify([2, 1, 1], [2, 1, 1], event, limits)
        scores = [sum(a*b for a, b in zip(mask, t)) for t in all_tables if t[i] and not t[j]]
        assert result == ((min(scores), max(scores)) if scores else None)


def test_wide_residual_flow_and_cut():
    values = [HIGH] * 64
    e = [[i == j for i in range(64)] for j in range(64)]
    assert verify(values, values, e, [dict(row=0, column=0, lower=1)]) == (1, 64*HIGH)
    assert verify(values, values, e, [dict(row=0, column=j, upper=0) for j in range(64)]) is None
    assert verify(values, values, e, [dict(row=0, column=j, lower=HIGH) for j in range(64)]) is None


@pytest.mark.parametrize("limits", [
    [], [[0, 0, 1]], [dict(row=0, column=1)], [dict(row=0, column=1, lower=None)],
    [dict(row=0, column=1, lower=1)]*2, [dict(row=0, column=1, lower=-1)],
    [dict(row=0, column=1, lower=2, upper=1)], [dict(row=0, column=2, upper=1)],
    [dict(row=0, column=0, lower=True)], [dict(row=0, column=0, upper=2**32)],
    [dict(row=0, column=0, lower=1, uper=1)],
])
def test_bad_limit_is_not_an_observation(limits):
    with pytest.raises((TypeError, ValueError, OverflowError)):
        st.choice_event_bounds([1,1], [1,1], [[True,False]]*2, limits=limits)
