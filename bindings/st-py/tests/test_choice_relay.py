# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two commands. The second refers to keys altered by the first."""

from math import sqrt

import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(
    getattr(st, "_rs", None) is None,
    reason="native training requires the compiled Rust extension",
)


def node(rows, data, grad=False):
    return st.AutogradTensor(st.Tensor(rows, len(data) // rows, data), grad)


def flat(tensor):
    return [v for row in tensor.tolist() for v in row]


def second_step(logits):
    identity = node(4, [int(i == j) for i in range(4) for j in range(4)])
    first = identity.gather_rows([0, 1, 2]).choice_relay(logits.row_entmax15())
    rooms = first.matmul(identity)
    current = rooms.transpose().gather_rows([0, 1, 3])
    move = node(1, [0, 0, 0, 1, 0, 0])
    return current.choice_relay(move).matmul(node(4, [7, 9, 11, 13]))


def test_references_follow_the_current_memory():
    stay = node(1, [2, 0, 0, 0, 0, 0])
    move = node(1, [0, 0, 0, 2, 0, 0])
    assert flat(second_step(stay).value()) == [13, 7, 11, 9]
    assert flat(second_step(move).value()) == [7, 13, 9, 11]


def test_later_readout_reaches_the_earlier_operation():
    logits = node(1, [0, -3, -3, 0, -3, -3], True)
    y = second_step(logits)
    # Of four possible slot triples, one collides. The three left are
    # (0,1,3), (0,2,3), (1,2,3), with equal conditional probability.
    assert flat(y.value()) == pytest.approx([11, 29 / 3, 9, 31 / 3])
    y.backward(st.Tensor(4, 1, [1, 0, 0, 0]))
    # With p the first move's weight: y[0] = 13 - 6 p^2 / (1 - p + p^2).
    slope = 2 * sqrt(2)
    assert flat(logits.grad()) == pytest.approx([slope, 0, 0, -slope, 0, 0])


def test_relay_does_not_invent_slots_or_accept_logits():
    routes = node(1, [0, 0, 0, 1, 0, 0])
    with pytest.raises(ValueError, match="distinct"):
        node(3, [1, 0, 0] * 3).choice_relay(routes)
    with pytest.raises(ValueError, match="nonnegative"):
        node(3, [1] * 9).choice_relay(node(1, [-1, 2, 0, 0, 0, 0]))
    with pytest.raises(ValueError, match="six"):
        node(3, [1] * 9).choice_relay(node(1, [1, 0, 0]))


def test_tiny_live_key_and_shared_source():
    s = 2.0 ** -60
    logits = node(3, [2, 0, 0, 2, s, 0, 0, 0, 2])
    keys = logits.row_entmax15()
    assert flat(keys.value())[4] == s * s / 4
    action = node(1, [0, 0, 0, 1, 0, 0], True)
    y = keys.choice_relay(action)
    assert flat(y.value()) == [0, 0, 1, 1, 0, 0, 0, 1, 0]
    seed = st.Tensor(3, 3, [0, 0, 0, 1, 0, 0, 0, 0, 0])
    y.backward(seed)
    assert flat(action.grad()) == [-1, -1, 0, 0, -1, -1]

    x = node(1, [1e-10, .25, .75], True)
    tied = x.gather_rows([0, 0, 0])
    tied.choice_relay(node(1, [1, 2, 0, 0, 0, 3])).backward(seed)
    assert any(flat(tied.grad()))
    assert flat(x.grad()) == [0, 0, 0]


def test_nearly_colliding_keys_do_not_drop_a_live_derivative():
    s = 2.0 ** -60
    k = node(3, [s, 1, 0, 0, s*s, 1, 0, 0, 0, 0, .5, .5], True)
    p = k.choice_relay(node(1, [0, 0, 0, 0, 0, 1]))
    p.backward(st.Tensor(4, 4, [int(i == 8) for i in range(16)]))
    assert flat(k.grad())[0] == .5


def test_tied_addresses_commute_with_logit_normalization():
    x = node(1, [0, 1.2, 1.5999999], True)
    tied = x.gather_rows([0, 0, 0])
    k = tied.row_entmax15()
    y = k.choice_relay(node(1, [1, 2, 0, 0, 0, 3]))
    seed = st.Tensor(3, 3, [0, 0, 0, 1, 0, 0, 0, 0, 0])
    assert flat(y.vector_jacobian_product(x, seed)) == [0, 0, 0]
    roles = flat(y.vector_jacobian_product(tied, seed))
    assert any(roles)
    y.backward(seed)
    assert flat(tied.grad()) == roles
    assert flat(x.grad()) == [0, 0, 0]


@pytest.mark.parametrize("geometry", ["root", "euclidean"])
def test_choice_mirror_step_recovers_an_excluded_route(geometry):
    p = node(2, [1, 0, .75, .25], True)
    with pytest.raises(ValueError):
        p.choice_mirror_step(.5)
    joint = st.choice_weave(p, [1, 1], [1, 1])
    joint.backward(st.Tensor(2, 4, [1, 0, 0, 1, 2, 2, 2, 2]))
    q = p.choice_mirror_step(.5, geometry=geometry)
    assert flat(p.grad()) == [0, -1, 0, 0]
    assert flat(p.value()) == [1, 0, .75, .25]
    assert q.grad() is None
    before, held = q.value().tolist()
    assert held == [.75, .25]
    assert before[1] > 0
    assert sum(before) == pytest.approx(1)
    if geometry == "euclidean":
        assert before == [.75, .25]
    else:
        assert before[1] < .1
        assert flat(q.value()) == flat(p.choice_mirror_step(.5).value())
    with pytest.raises(ValueError):
        p.choice_mirror_step(.5, geometry="other")
    with pytest.raises(TypeError):
        p.choice_mirror_step(True)
    with pytest.raises(ValueError):
        joint.choice_mirror_step(.5)
