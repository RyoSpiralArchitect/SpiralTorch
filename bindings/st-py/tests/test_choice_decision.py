# SPDX-License-Identifier: AGPL-3.0-or-later
"""A check design is not an answer, and a hold is not a negative."""
from collections import UserList
from itertools import permutations, product

import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(st._rs is None, reason="native-only")


def test_decide_after_planning_with_one_target():
    outcome = [0, 1, 1, 0]
    rows = UserList([(0, 0, 1, 1), outcome, (0, 1, 0, 1)])
    with pytest.raises(TypeError, match=r"targets=\[event_row\]"):
        st.choice_target_plan(rows, outcome, 1)
    plan = st.choice_target_plan(rows, [outcome], 1)
    assert plan["selected"] == [1]
    result = st.choice_decision(rows, outcome, plan["selected"], [0])
    assert result == {
        "contract_version": "spiraltorch.choice_decision.v1",
        "decision": 0, "reason": "consensus", "matching": [0, 3],
        "counts": [2, 0], "missing": [], "costs": None,
    }
    assert st.choice_decision(rows, outcome, [1, 0], [1, None])["missing"] == [0]
    assert st.choice_decision(rows, outcome, [], [])["reason"] == "no_observations"


def test_exhaustive_small_catalogue_against_enumerated_losses():
    rows = [[0, 0, 1, 1, 0], [1, 0, 1, 1, 1], [1, 1, 0, 0, 1]]
    outcome = [1, 0, 0, 1, 1]
    for ids in permutations(range(len(rows)), 2):
        for answers in product((0, 1, None), repeat=2):
            matches = [i for i in range(len(outcome))
                       if all(a is None or rows[q][i] == a for q, a in zip(ids, answers))]
            labels = [outcome[i] for i in matches]
            expected = labels[0] if None not in answers and len(set(labels)) == 1 else None
            strict = st.choice_decision(rows, outcome, ids, answers)
            assert strict["matching"] == matches
            assert strict["decision"] == expected
            for m, h in ((1, 1), (3, 1), (2, 3), (2**32-1, 2**31)):
                result = st.choice_decision(rows, outcome, ids, answers, mistake_cost=m, hold_cost=h)
                assert result["counts"] == [labels.count(0), labels.count(1)]
                if None in answers or not matches:
                    assert result["decision"] is result["costs"] is None
                    assert result["reason"] == ("missing" if matches else "contradiction")
                    continue
                actions = (0, 1, None)
                loss = [sum(h if v is None else m * (v != x) for x in labels) for v in actions]
                assert result["costs"] == dict(zip(("zero", "one", "hold"), loss))
                best = [a for a, cost in zip(actions, loss) if cost == min(loss)]
                assert result["decision"] == (best[0] if len(best) == 1 else None)


def test_mixed_costs_are_explicit_and_never_tiebreak():
    args = ([[0, 0, 0, 1]], [0, 0, 1, 1], [0], [0])
    assert st.choice_decision(*args)["reason"] == "ambiguous"
    assert st.choice_decision(*args, mistake_cost=2, hold_cost=1)["decision"] == 0
    assert st.choice_decision(*args, mistake_cost=3, hold_cost=1)["reason"] == "tie"
    assert st.choice_decision(*args, mistake_cost=4, hold_cost=1)["reason"] == "review"
    tie = st.choice_decision([[0, 0]], [1, 0], [0], [0], mistake_cost=1, hold_cost=3)
    assert tie["decision"] is None and tie["reason"] == "tie"


@pytest.mark.parametrize("bad", [
    {"checks": [[0, 1, 0], [0, 1]]}, {"checks": [[0, .5, 0]]},
    {"checks": [[0, 1, 0]] * 65}, {"outcome": [1]}, {"outcome": [0, 1, 2]},
    {"answers": [True]}, {"answers": []}, {"answers": [2]}, {"answers": "0"},
    {"selected": [0, 0], "answers": [1, 1]}, {"selected": [1]}, {"selected": [-1]},
    {"hold_cost": 2}, {"mistake_cost": 0, "hold_cost": 1},
    {"mistake_cost": 2**32, "hold_cost": 1}, {"mistake_cost": False, "hold_cost": 1},
])
def test_bad_inputs_do_not_authorize_an_action(bad):
    spec = dict(checks=[[0, 1, 1]], outcome=[1, 0, 0], selected=[0], answers=[0])
    with pytest.raises((TypeError, ValueError, RuntimeError, OverflowError)):
        st.choice_decision(**{**spec, **bad})
