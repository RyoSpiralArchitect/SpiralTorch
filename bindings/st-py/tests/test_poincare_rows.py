# SPDX-License-Identifier: AGPL-3.0-or-later
"""The attention metric is not the legacy flattened distance estimate."""
import math
import struct

import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(st._rs is None, reason="native-only")


def bits(tensor):
    return [struct.pack("!f", v) for row in tensor.tolist() for v in row]


def test_clips_only_rows_requiring_repair():
    u = 2.**-24
    points = [[-0., 0., 0., -0.], [1. - u, (1. - u)*2.**-12, 2.**-12, u*(1. - u)],
              [1., 0., 0., 0.], [3., 4., 0., 0.]]
    table = st.tensor(points)
    clipped = table.clip_to_poincare(-1)
    assert bits(table)[:8] == bits(clipped)[:8]
    assert bits(clipped) == bits(clipped.clip_to_poincare(-1))
    assert table.tolist()[2:] == points[2:]
    assert all(0.999999 < math.hypot(*row) < 1 for row in clipped.tolist()[2:])
    assert clipped.poincare_distances(clipped, -1) == [0.] * 4
    with pytest.raises(ValueError, match="open curvature ball"):
        table.poincare_distances(table, -1)


@pytest.mark.parametrize("k", [-.25, -1., -4.])
def test_radial_distances_are_paired_or_broadcast_and_invariant_to_zero_padding(k):
    x = .25 / math.sqrt(-k)
    rows = st.tensor([[x], [-x], [0.]])
    origin = st.tensor([[0.]])
    d = 2*math.atanh(.25)/math.sqrt(-k)
    assert rows.poincare_distances(origin, k) == pytest.approx([d, d, 0.])
    padded = st.tensor([[x, 0.], [-x, 0.], [0., 0.]])
    query = st.tensor([[x, 0.]])
    assert padded.poincare_distances(query, k) == pytest.approx([0., 2*d, d])
    assert padded.poincare_distances(st.tensor([[x, 0.]] * 3), k) == rows.poincare_distances(st.tensor([[x]]), k)
    with pytest.raises((ValueError, RuntimeError)):
        query.poincare_distances(padded, k)


def test_projected_tape_preserves_rows_and_commits_only_on_success():
    tape = st.Hypergrad(-1., .1, 2, 1)
    w = st.tensor([[.75], [.5]])
    for _ in range(8):
        tape.apply_projected(w)
    assert w.tolist() == [[.75], [.5]]
    tape.accumulate_wave(st.tensor([[1.], [0.]]))
    before = tape.gradient()
    assert before == [.5, 0.]
    bad = st.tensor([[.75]])
    with pytest.raises((ValueError, RuntimeError)):
        tape.apply_projected(bad)
    assert tape.gradient() == before and bad.tolist() == [[.75]]
    tape.apply_projected(w)
    assert tape.gradient() == [0., 0.]
    assert w.tolist()[0][0] == pytest.approx(.75 - .05/(1+.75**2))
    assert w.tolist()[1] == [.5]
    tape.apply(w)
    assert w.tolist()[1][0] == pytest.approx(math.tanh(.5))


def test_finite_wave_survives_an_overflowing_square():
    tape = st.Hypergrad(-1., 2.**63, 1, 1)
    tape.accumulate_wave(st.tensor([[2.**64]]))
    assert tape.gradient() == [2.**-64]
    w = st.tensor([[0.]])
    tape.apply_projected(w)
    assert w.tolist() == [[-.5]]


def test_close_but_distinct_words_do_not_round_to_zero():
    m = st.z.encode_many(["\u821f\u5f71", "\u821f\u5370"], width=4).tensor
    q = m.gather_rows([0], backend="cpu")
    d = m.poincare_distances(q, -1.)
    a, b = m.tolist()
    margin = (1-math.fsum(x*x for x in a)) * (1-math.fsum(x*x for x in b))
    expected = 2*math.asinh(math.dist(a, b)/math.sqrt(margin))
    assert 0. < d[1] == pytest.approx(expected, rel=1e-12)
    assert d[0] == 0.


def test_lifted_table_and_single_query_use_the_same_chart():
    names = ["\u661f", "\u821f", "\u661f\u3092\u8fd4\u3059"]
    table = st.z.encode_many(names, width=8, encoding="lifted").tensor
    query = st.z.encode_many(names[:1], width=8, encoding="lifted").tensor
    d = table.poincare_distances(query, -1.)
    assert d[0] == 0. < d[1] < d[2]
    with pytest.raises(ValueError):
        table.clip_to_poincare(float("nan"))
    with pytest.raises(ValueError):
        table.poincare_distances(query, 0.)
