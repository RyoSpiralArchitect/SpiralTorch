# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independently recompute greedy design from dense inverse matrices."""
import itertools
import math
from collections import UserList

import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(st._rs is None, reason="native-only")


def test_repeated_probe_stops_at_exact_target_cutoff():
    d = 3 * 2.0**-26
    b = 0.5 - 2.0**-50
    probes = [[1, 1, 0, 0]] * 3
    targets = [[d, d, 0, 0]] * 2 + [[b, 0, b, 0]] * 3
    assert st.choice_target_plan(probes, targets, 3, ridge=1.)["selected"] == [0, 1]


@pytest.mark.parametrize("scale", [1., 1e-130])
def test_report_near_ties_but_keep_the_original_greedy_order(scale):
    probes = [[0., 0., 1.-1e-14, 1.], [0., 0., 1., 1.], [0., 1., 1., 0.]]
    p = st.choice_target_plan(probes, [[0., 0., scale, scale]], 1, ridge=1.)
    assert p["selected"] == [1]  # 0 is almost as good, not exactly tied.
    assert [[q["id"] for q in group] for group in p["near_best"]] == [[0, 1]]
    assert p["near_best"][0][1]["gain"] == p["risk_gains"][0]
    assert 0 < p["near_best"][0][0]["gain"] < p["risk_gains"][0]
    assert st.choice_target_plan(probes, [[0]*4], 1)["near_best"] == []


def test_question_order_does_not_change_which_check_resolves_the_decision():
    dock = [0, 0, 1, 1]
    arrival = [0, 1, 0, 1]
    cold = [0, 1, 1, 0]
    for qs in itertools.permutations([dock, arrival, cold]):
        result = st.choice_target_plan(qs, [cold], budget=3)
        assert result["selected"] == [qs.index(cold)]
        assert result["contract_version"] == "spiraltorch.choice_target_plan.v1"
        assert result["geometry"] == "probability"
        assert result["inert"] == []
    # Their XOR can answer it, but neither check is linearly informative.
    plan = st.choice_target_plan([dock, arrival, [.2]*4], [cold], 3)
    assert plan["selected"] == [] and plan["inert"] == [2]
    assert plan["risk_after"] == plan["risk_before"] > 0
    assert st.choice_target_plan([cold], [[1]*4], 1)["risk_before"] == 0


@pytest.mark.parametrize("geometry", ["root", "probability"])
@pytest.mark.parametrize("ridge", [1e-6, .05, 100.])
def test_orthogonal_residual_never_spends_a_probe(geometry, ridge):
    rows = UserList([(0, 0, 1, 1), [0, 1, 0, 1], UserList([0, 1, 1, 0])])
    assert st.choice_probe_plan(rows, 1)["selected"] == [0]
    for scale in [1., 1e-130]:
        goal = [scale*x for x in rows[2]]
        result = st.choice_target_plan(rows, [goal], 3, geometry=geometry, ridge=ridge)
        assert result["selected"] == [2]
        assert 0 < result["risk_after"] < result["risk_before"]


def inverse(a):
    n = len(a)
    rows = [r + [float(i == j) for j in range(n)] for i, r in enumerate(a)]
    for k in range(n):
        pivot = rows[k][k]
        assert pivot > 0  # positive definite
        rows[k] = [v / pivot for v in rows[k]]
        for i, r in enumerate(rows):
            if k != i:
                rows[i] = [x - r[k]*v for x, v in zip(r, rows[k])]
    return [r[n:] for r in rows]


@pytest.mark.parametrize("geometry", ["probability", "root"])
@pytest.mark.parametrize("ridge", [.05, 2.0])
def test_prediction_scores_match_an_independent_target_inverse(geometry, ridge):
    rows = [[0., .2, .8, 1.], [1., .4, .5, .99], [.2, .7, .5, .8], [.5, .1, .2, .3]]
    targets = [[0., .3, .5, .2], [1., .6, .7, 0.]]
    k = len(rows[0])

    def center(row):
        return [v - sum(row)/k for v in row]

    probes = [center(r if geometry == "probability" else [
        (math.sqrt(p)-math.sqrt(1-p))/math.sqrt(2.) for p in r
    ]) for r in rows]

    def risk(ids):
        mat = [[ridge*(i == j) + sum(probes[p][i]*probes[p][j] for p in ids)
                for j in range(k)] for i in range(k)]
        inv = inverse(mat)
        return sum(t[i]*t[j]*inv[i][j] for t in map(center, targets)
                   for i in range(k) for j in range(k))/len(targets)

    plan = st.choice_target_plan(rows, targets, len(rows), geometry=geometry, ridge=ridge)
    assert plan["risk_before"] == pytest.approx(risk([]), abs=1e-12)
    taken = []
    for i, delta in zip(plan["selected"], plan["risk_gains"]):
        best, expected = min((risk(taken+[j]), j) for j in range(len(rows)) if j not in taken)
        assert i == expected and delta == pytest.approx(risk(taken)-best, abs=1e-12)
        taken.append(i)
    assert sorted(taken) == [0, 1, 2, 3]
    assert plan["risk_after"] == pytest.approx(risk(taken), abs=1e-12)


def test_largest_target_design_and_near_duplicate_rows():
    basis = [[float(i == j) for j in range(64)] for i in range(64)]
    p = st.choice_target_plan(basis, basis, 64, ridge=1e-6)
    assert sorted(p["selected"]) == list(range(64))
    assert p["risk_after"] == pytest.approx(63/64 / (1 + 1e-6))
    assert p["risk_before"] == pytest.approx(p["risk_after"]+sum(p["risk_gains"]))
    p = st.choice_target_plan([[.2, .8]]*10, [[.2, .8]], 10)
    assert p["selected"] == list(range(10))
    assert all(0 < b < a for a, b in zip(p["risk_gains"], p["risk_gains"][1:]))


@pytest.mark.parametrize("bad", [
    {"budget": True}, {"budget": 3}, {"geometry": "unknown"}, {"ridge": float("nan")},
    {"targets": [[0., True]]}, {"targets": [[0., -.1]]}, {"targets": [[1., float("inf")]]},
    {"targets": [[0., 1.]]*65}, {"targets": []}, {"targets": [[1., 0.], [1.]]},
    {"likelihoods": [[1., False]]}, {"answers": [1.]},
])
def test_missing_or_unusable_targets_fail_closed(bad):
    config = dict(likelihoods=[[0., 1.]], targets=[[.5, 1.]], budget=1)
    config.update(bad)
    with pytest.raises((TypeError, ValueError, OverflowError)):
        st.choice_target_plan(**config)
