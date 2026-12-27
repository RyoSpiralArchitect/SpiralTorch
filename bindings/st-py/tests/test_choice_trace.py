# SPDX-License-Identifier: AGPL-3.0-or-later
"""Executable inventory, joint delivery and differentiable readout checks."""
from itertools import permutations

import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(
    getattr(st, "_rs", None) is None,
    reason="choice traces require the native extension",
)


def test_grouped_labels_always_travel_with_their_own_probabilities():
    c = st.choice_trace([0], width=2, paths=3, watch=1)
    c = c.advance(maps=[[1, 0], [1, 0], [0, 1]])
    law = st.AutogradTensor.variable(st.tensor([[.5, .375, .125], [1., 0., 0.]]))
    data = c.weighted(law, [0], include_hits=True)
    assert data == [
        {"outcome": {"positions": [0], "first_hits": [None]}, "paths": [2],
         "probabilities": [.125, 0.]},
        {"outcome": {"positions": [1], "first_hits": [1]}, "paths": [0, 1],
         "probabilities": [.875, 1.]},
    ]
    assert law.grad() is None
    c.readout(law, [0]).backward(st.tensor([[1., 0.], [1., 0.]]))
    assert law.grad().tolist()[1] == [0., 0., 1.]
    with pytest.raises((ValueError, RuntimeError)):
        c.weighted(st.AutogradTensor(st.tensor([[1., 0., 0.]] * 65)), [0])


def test_same_location_is_not_the_same_history():
    a, b = [1, 0, 2], [2, 1, 0]
    t = st.choice_trace([0], width=3, paths=4, watch=1)
    first = t.advance(maps=[a, a, b, b])
    end = first.advance(maps=[a, b, a, b])
    assert end.frame()["positions"] == [[0], [1], [2], [0]]
    assert end.frame()["first_hits"] == [[1], [1], [None], [None]]
    assert end.outcomes([0])["path_to_outcome"] == [0, 1, 2, 0]
    assert end.outcomes([0], include_hits=True)["path_to_outcome"] == [1, 2, 3, 0]
    w = st.AutogradTensor(st.tensor([[.4375, .3125, .0625, .1875]]))
    p = end.readout(w, [0])
    assert p.value().tolist() == [[.625, .3125, .0625]]
    p.backward(st.tensor([[1., 0., 0.]]))
    assert w.grad().tolist() == [[.375, -.625, -.625, .375]]
    assert end.readout(w, [0], include_hits=True).value().tolist() == [
        [.1875, .4375, .3125, .0625]
    ]
    assert first.advance(shared=a).frame()["positions"] != end.frame()["positions"]
    snapshot = end.frame()
    snapshot["positions"][0][0] = 2
    assert end.frame()["positions"][0][0] == 0


def test_projected_trace_outlives_full_ledger_and_validates_the_whole_map():
    cursor = st.choice_trace([0], width=64, paths=4, watch=1)
    right = list(range(1, 64)) + [0]
    for _ in range(65):
        cursor = cursor.advance(shared=right)
    assert cursor.frame()["first_hits"] == [[1]] * 4
    invalid = right.copy()
    invalid[24] = invalid[25]
    with pytest.raises(ValueError, match="map 0"):
        cursor.advance(shared=invalid)
    assert cursor.frame()["step"] == 65


def test_dynamic_handoffs_keep_pairs_joint_and_match_hard_relays():
    routes = list(permutations(range(3)))
    t = st.choice_trace([0, 1, 2, 3, 4], width=5, paths=6)
    t = t.advance(holders=[0, 1, 2], maps=routes)
    t = t.advance(holders=[2, 0, 4], shared=[2, 0, 1])
    t = t.advance(holders=[4, 1, 3], shared=[1, 0, 2])
    table = t.outcomes([0, 1])
    pairs = [table["outcomes"][k]["positions"] for k in table["path_to_outcome"]]
    assert pairs == [[2, 0], [1, 0], [2, 1], [0, 1], [1, 2], [0, 2]]
    for i, order in enumerate(t.gather_orders()):
        assert [order.index(0), order.index(1)] == pairs[i]
    # Two populations with the same single-bag marginals and disjoint joint support.
    law = st.AutogradTensor(st.tensor([[1/3, 0, 0, 1/3, 1/3, 0],
                                      [0, 1/3, 1/3, 0, 0, 1/3]]))
    p, q = t.readout(law, [0, 1]).value().tolist()
    assert sum(p) == pytest.approx(1.)
    assert sum(q) == pytest.approx(1.)
    assert all(a * b == 0 for a, b in zip(p, q))
    for k in (0, 1):
        a, b = t.readout(law, [k]).value().tolist()
        assert a == b
    with pytest.raises((ValueError, RuntimeError)):
        t.readout(st.AutogradTensor(st.tensor([[1., 1., 1., 1., 1., 1.]])), [0])


def test_trace_rejects_bad_ids_missing_data_and_ambiguous_edits():
    t = st.choice_trace([2, 0], width=3, paths=2)
    for starts in ([], [3], [0, 0], [-1], [False]):
        with pytest.raises((TypeError, ValueError)):
            st.choice_trace(starts, width=3)
    for edit in ({}, {"maps": [[0, 1, 2]]}, {"shared": [0, 1, 2], "maps": [[0, 1, 2]] * 2},
                 {"holders": [0, 1], "shared": [1, 0]}, {"shared": [0, 0, 2]}):
        with pytest.raises(ValueError):
            t.advance(**edit)
    with pytest.raises(ValueError):
        t.outcomes([0], include_hits=True)
    with pytest.raises(ValueError):
        t.outcomes([1])
    with pytest.raises(ValueError):
        t.gather_orders()
    assert t.frame()["positions"] == [[2, 0], [2, 0]]


def test_unit_mass_boundary_is_not_rounded_away():
    t = st.choice_trace((0,), width=2, paths=3)
    allowed = st.AutogradTensor(st.tensor([[1., 2**-20, 0.]]))
    assert t.readout(allowed, (0,)).item() == 1.
    outside = st.AutogradTensor(st.tensor([[1., 2**-20, 2**-54]]))
    with pytest.raises(ValueError, match="unit mass"):
        t.readout(outside, (0,))
