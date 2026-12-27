# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write permissions are part of the edit chain, not a call-site convention."""
import math
import json

import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(st._rs is None, reason="requires native choice ledger")


@pytest.mark.parametrize("geometry", ["root", "probability"])
def test_presence_is_temporary_but_late_credit_needs_live_history(geometry):
    a = st.AutogradTensor
    inputs = a.constant(st.tensor([[4., -0.]] * 3))
    menu = [[0, 1], [1, 0]]
    scores = a.variable(st.tensor([[.25, 0.]]))
    late = a.variable(st.tensor([[.125, 0.]]))
    start = st.choice_ledger(inputs, write_mask=[False, True, True])
    mask = [True, True, False]
    edited = start.advance(scores, menu, event_mask=mask, geometry=geometry)
    mask.reverse()
    before = edited.state().tolist()
    assert edited.write_mask() == start.write_mask() == (False, True, True)
    assert start.route_history() == (False, False, False)
    assert edited.route_history() == (False, True, False)
    assert before[0] == before[2] == [4., 0.] and before[1] != before[2]
    assert math.copysign(1., before[2][1]) == -1.
    locked = edited.restrict(write_mask=[False, False, True])
    assert locked.route_history() == edited.route_history()
    axes = dict(row_ids=("receipt", "corrected", "next"), column_ids=["a", "b"])
    snapshot = locked.snapshot(**axes)
    restored = st.ChoiceLedger.from_snapshot(snapshot, **axes, write_mask=locked.write_mask())
    assert locked.detach().route_history() == restored.route_history() == (False,)*3
    assert "route_history" not in snapshot
    live = locked.advance(late, menu, geometry=geometry)
    cold = restored.advance(late, menu, event_mask=(True,)*3, geometry=geometry)
    assert live.snapshot(**axes) == cold.snapshot(**axes)
    assert live.state().tolist()[:2] == before[:2] and live.state().tolist()[2] != before[2]
    assert live.route_history() == (False, True, True)
    assert cold.route_history() == (False, False, True)
    assert cold.state().requires_grad()
    seed = st.tensor([[0., 0.], [1., 0.], [0., 0.]])
    cold.state().backward(seed)
    assert late.grad().tolist() == [[0., 0.]]
    live.state().backward(seed)
    assert late.grad().tolist() == [[0., 0.]]
    assert scores.grad().tolist()[0][0] != 0


@pytest.mark.parametrize("permitted", [True, False])
def test_fully_skipped_ledger_does_not_capture_shared_gradients(permitted):
    a = st.AutogradTensor
    inputs = a.constant(st.tensor([[4., 0.]]))
    menu = [[0, 1], [1, 0]]
    scores = a.variable(st.tensor([[.25, 0.]]))
    live = st.choice_ledger(inputs, write_mask=[True]).advance(scores, menu)
    live.state().backward(st.tensor([[1., 0.]]))
    saved = scores.grad().tolist()
    assert saved[0][0] != 0
    book = st.choice_ledger(inputs, write_mask=[permitted])
    for _ in range(3):
        book = book.advance(scores, menu, event_mask=[not permitted])
    book.state().zero_grad_graph()
    assert scores.grad() is not None and scores.grad().tolist() == saved
    assert book.state().id() == inputs.id()
    assert not book.state().requires_grad()
    with pytest.raises((ValueError, RuntimeError)):
        book.advance(scores, [[0, 1]], event_mask=[False])


@pytest.mark.parametrize("geometry", ["root", "probability"])
def test_tensor_eligibility_does_not_imply_dependency_on_one_leaf(geometry):
    a = st.AutogradTensor
    state = a.constant(st.tensor([[4., 0.], [1., 0.]]))
    menu = [[0, 1], [1, 0]]
    leaf = a.variable(st.tensor([[.25, 0.]]))
    book = st.choice_ledger(state, write_mask=[True, True])
    scores = book.advance(leaf, menu, event_mask=[True, False], geometry=geometry).state()
    other = book.advance(scores, menu, event_mask=[False, True], geometry=geometry)
    assert other.route_history() == (False, True)
    seed = st.tensor([[0., 0.], [1., 0.]])
    assert other.state().vector_jacobian_product(scores, seed).tolist()[1][0] != 0
    assert other.state().vector_jacobian_product(leaf, seed).tolist() == [[0., 0.]]
    assert leaf.grad() is None


def test_ledger_mask_validation_is_fail_closed_and_does_not_replace_permission():
    scores = st.AutogradTensor.variable(st.tensor([[1., 0.]]))
    start = st.choice_ledger(scores, write_mask=[True])
    spec = dict(candidates=[[0, 1], [1, 0]], geometry="root")
    for bad in ([], [True, False], [None], [1], True):
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            start.advance(scores, **spec, event_mask=bad)
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        start._ledger.advance(scores, dict(**spec, event_mask=None))
    assert start.write_mask() == (True,)
    assert start.advance(scores, **spec, event_mask=[False]).route_history() == (False,)
    assert start.advance(scores, [[1, 0]]*2).route_history() == (False,)
    assert start.advance(scores.detach(), **spec).route_history() == (False,)
    assert start.advance(scores, **spec).route_history() == (True,)


def test_handoff_has_ordered_ids_exact_bits_and_no_graph():
    axes = dict(row_ids=["sealed", "draft"], column_ids=["left", "right"])
    policy = [False, True]
    state = st.AutogradTensor.variable(st.tensor([[-0., 2.**-149], [1., -2.]]))
    a = st.choice_ledger(state, write_mask=policy)
    bits = a.snapshot(**axes)
    assert bits["logit_bits"] == [2147483648, 1, 1065353216, 3221225472]
    b = st.ChoiceLedger.from_snapshot(json.loads(json.dumps(bits)), **axes, write_mask=policy)
    assert b.snapshot(**axes) == bits and not b.state().requires_grad()
    assert a.restrict(write_mask=[False, False]).state().id() == state.id()
    assert a.write_mask() == (False, True)
    scores = st.AutogradTensor.variable(st.tensor([[1., 0.]]))
    menu = [[0, 1], [1, 0]]
    for mode in ("root", "probability"):
        a = a.advance(scores, menu, geometry=mode)
        b = b.advance(scores, menu, geometry=mode)
        assert a.snapshot(**axes) == b.snapshot(**axes)
        assert b.state().requires_grad()
    b.state().backward(st.tensor([[0., 0.], [1., 0.]]))
    assert scores.grad().tolist()[0][0] != 0
    assert state.grad() is None


def test_handoff_rejects_relabelled_permissions_and_bad_frames():
    axes = dict(row_ids=["sealed", "draft"], column_ids=["left", "right"])
    policy = [False, True]
    ledger = st.choice_ledger(st.AutogradTensor.constant(st.tensor([[0., 1.], [2., 3.]])), write_mask=policy)
    snap = ledger.snapshot(**axes)
    for bad in (dict(write_mask=[True, True]), dict(write_mask=[0, 1]),
                dict(axes=[axes["row_ids"], axes["column_ids"]]),
                dict(axes={**axes, "row_ids": ["draft", "sealed"]}),
                dict(axes={**axes, "column_ids": ["right", "left"]}),
                dict(logit_bits=[0, 0, 0, 0x7f800000]), dict(logit_bits=[0] * 5),
                dict(logit_bits=[-1] * 4), dict(logit_bits=[2**32] * 4),
                dict(contract_version="v2"), dict(extra=None)):
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            st.ChoiceLedger.from_snapshot({**snap, **bad}, **axes, write_mask=policy)
    for ids in (["x", "x"], ["x", "  "], ["x"], ["x", "a" * 65]):
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            ledger.snapshot(**{**axes, "row_ids": ids})
    for mask in ([True, True], [1, 0], [False]):
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            ledger.restrict(write_mask=mask)
    assert ledger.snapshot(**axes) == snap


def test_handoff_covers_full_square_without_widening_transport_limits():
    names = [str(i) for i in range(64)]
    axes = dict(row_ids=names, column_ids=names)
    policy = [i % 3 == 0 for i in range(64)]
    weights = st.AutogradTensor.constant(st.tensor([[-.1] * 64] * 64))
    snap = st.choice_ledger(weights, write_mask=policy).snapshot(**axes)
    assert st.ChoiceLedger.from_snapshot(snap, **axes, write_mask=policy).snapshot(**axes) == snap


def test_branching_preserves_the_original_bit_pattern_and_backward_identity():
    assert {"choice_ledger", "ChoiceLedger"} <= set(st.__all__)
    state = st.AutogradTensor.variable(st.tensor([[4, -0.0, 3.875], [4, 0, 3.875]]))
    scores = st.AutogradTensor.variable(st.tensor([[1., 0.]]))
    allow = [False, True]
    original = st.choice_ledger(state, write_mask=allow)
    allow.reverse()
    candidates = [[0, 1, 2], [1, 0, 2]]
    branch = original
    for mode in ("root", "probability", "root"):
        branch = branch.advance(scores, candidates, geometry=mode)
        assert branch.write_mask() == (False, True)
        held, changed = branch.state().tolist()
        assert held == [4., 0., 3.875] and math.copysign(1., held[1]) < 0
        assert changed != held
    assert original.state().id() == state.id()
    assert original.state().tolist()[1] == [4., 0., 3.875]
    assert branch.state().requires_grad()
    branch.state().backward(st.tensor([[2., -1., 3.], [0., 0., 0.]]))
    assert state.grad().tolist() == [[2., -1., 3.], [0., 0., 0.]]
    assert scores.grad().tolist() == [[0., 0.]]
    cut = branch.detach()
    assert cut.write_mask() == (False, True)
    assert not cut.state().requires_grad()
    assert cut.advance(scores, candidates).state().tolist()[0] == held


def test_a_sealed_ledger_is_not_a_global_freeze_of_shared_parameters():
    state = st.AutogradTensor.variable(st.tensor([[1., 2.], [1., 2.]]))
    scores = st.AutogradTensor.variable(st.tensor([[0., 0.]]))
    menu = [[0, 1], [1, 0]]
    locked = st.choice_ledger(state, write_mask=(False, False))
    opened = st.choice_ledger(state, write_mask=(False, True))
    assert locked.advance(scores, menu).state().tolist() == state.tolist()
    opened.advance(scores, menu).state().backward(st.tensor([[0., 0.], [1., 0.]]))
    assert scores.grad().tolist()[0][0] != 0
    assert locked.state().id() == state.id()


def test_masks_are_mandatory_strict_and_cannot_be_overridden():
    state = st.AutogradTensor(st.tensor([[1., 2.], [1., 2.]]))
    scores = st.AutogradTensor(st.tensor([[0., 0.]]))
    with pytest.raises(TypeError):
        st.choice_ledger(state)
    for mask in (None, [], [True], [False]*3, [0, 1], [True, None]):
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            st.choice_ledger(state, write_mask=mask)
    with pytest.raises((ValueError, RuntimeError)):
        st.choice_ledger(scores, write_mask=[False]).advance(
            scores, [[0, 0], [1, 0]])
    ledger = st.choice_ledger(state, write_mask=[False, True])
    with pytest.raises(TypeError):
        ledger.advance(scores, [[0, 1], [1, 0]], write_mask=[True, True])
    with pytest.raises((ValueError, RuntimeError)):
        ledger._ledger.advance(scores, {"geometry": "root", "candidates": [[0, 1], [1, 0]],
                                       "write_mask": [True, True]})
