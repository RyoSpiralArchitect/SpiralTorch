# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pick binary observations, not the most plausible outcome."""
import itertools
import math

import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(st._rs is None, reason="native-only")


def test_probe_planning_uses_no_actual_answers():
    # A and B make the same split; C cuts across them. D is inert.
    rows = [[1., 1., 0., 0.], [1., 1., 0., 0.], [1., 0., 1., 0.], [.5]*4]
    plan = st.choice_probe_plan(rows, 4)
    assert plan["contract_version"] == "spiraltorch.choice_probe_plan.v1"
    assert plan["selected"] == [0, 2, 1]
    assert [[v["id"] for v in group] for group in plan["near_best"]] == [[0, 1, 2], [2], [1]]
    for a, gain, group in zip(plan["selected"], plan["log_gains"], plan["near_best"]):
        assert {"id": a, "gain": gain} in group
    assert plan["inert"] == [3]
    assert plan["log_gains"] == pytest.approx([math.log(41), math.log(41), math.log(81/41)])
    assert len(set(zip(*(rows[i] for i in plan["selected"][:2])))) == 4
    assert st.choice_probe_plan([[0., 0.]], 1)["selected"] == []


@pytest.mark.parametrize("geometry", ["probability", "root"])
def test_greedy_gains_match_independent_principal_minors(geometry):
    # For 4 questions an explicit determinant expansion avoids depending on
    # the Rust factorization or external numerical libraries.
    rows = [[0., .2, .8, 1.], [1., .4, .5, .99], [.2, .7, .5, .8], [.5, .1, .2, .3]]
    ridge = .23

    def feature(p):
        return p if geometry == "probability" else (math.sqrt(p)-math.sqrt(1-p))/math.sqrt(2.)

    centered = []
    for row in rows:
        phi = [feature(p) for p in row]
        centered.append([x-sum(phi)/len(phi) for x in phi])

    def log_det(ids):
        mat = [[(i == j) + sum(a*b for a, b in zip(centered[i], centered[j]))/ridge
                for j in ids] for i in ids]
        total = 0.
        for perm in itertools.permutations(range(len(ids))):
            sign = (-1)**sum(a > b for a, b in itertools.combinations(perm, 2))
            total += sign * math.prod(mat[i][j] for i, j in enumerate(perm))
        return math.log(total)

    plan = st.choice_probe_plan(rows, 4, geometry=geometry, ridge=ridge)
    selected = []
    for i, value in zip(plan["selected"], plan["log_gains"]):
        expected = max((log_det(selected+[j])-log_det(selected), j)
                       for j in range(len(rows)) if j not in selected)
        assert i == expected[1] and value == pytest.approx(expected[0], abs=1e-12)
        selected.append(i)
    assert sorted(selected) == [0, 1, 2, 3]


def test_changing_geometry_can_change_the_next_question():
    rows = ((.4, .6), (0., .15))
    assert st.choice_probe_plan(rows, 1, geometry="probability")["selected"] == [0]
    assert st.choice_probe_plan(rows, 1, geometry="root")["selected"] == [1]
    assert st.choice_probe_plan([[1e-130, 0]], 1)["log_gains"][0] > 0


@pytest.mark.parametrize("bad", [
    {"budget": True}, {"budget": -1}, {"budget": 3}, {"geometry": "unknown"},
    {"geometry": {"root": None}},
    {"ridge": 0.}, {"ridge": float("inf")}, {"likelihoods": [[1., .5], [1.01, .5]]},
    {"likelihoods": [[0., 1.], [0.]]}, {"likelihoods": [[0., float("nan")]]},
    {"likelihoods": [[1., False]]}, {"likelihoods": [[0., 1.]]*65},
])
def test_probe_contract_is_bounded(bad):
    config = dict(likelihoods=[[0., 1.], [1., 0.]], budget=1)
    config.update(bad)
    with pytest.raises((TypeError, ValueError, OverflowError)):
        st.choice_probe_plan(**config)
