# SPDX-License-Identifier: AGPL-3.0-or-later
"""One supervised example contains every display view. No API credentials."""

from math import sqrt

import pytest

import spiraltorch as st


pytestmark = pytest.mark.skipif(
    getattr(st, "_rs", None) is None,
    reason="native training requires the compiled Rust extension",
)


def tensor(rows):
    return st.Tensor(len(rows), len(rows[0]), [x for row in rows for x in row])


def flat(value):
    return [x for row in value.tolist() for x in row]


def test_choice_weave_learns_dependence_not_single_event_frequencies():
    assert {"choice_weave", "choice_weave_plan"}.issubset(st.__all__)
    counts = [1, 1]
    plan = st.choice_weave_plan(counts, tuple(counts))
    assert plan["contract_version"] == "spiraltorch.choice_weave.v1"
    assert plan["basis"] == [[.5, 0, 0, .5], [0, .5, .5, 0]]
    a, b = [1, 2, 0], [2, 0, 1]
    possible = st.choice_paths([[x, y] for x in (a, b) for y in (a, b)])
    terminal = possible["frames"][-1]["candidates"]
    table = st.AutogradTensor.constant(tensor([[int(i == p[0]) for i in range(3)] for p in terminal]))
    logits = st.AutogradTensor.variable(tensor([[0, 0], [-1, 1]]))
    joint = st.choice_weave(logits.row_entmax15(), counts, counts)
    assert joint.value().tolist() == [[.25, .25, .25, .25], [0, .5, .5, 0]]
    y = joint.matmul(table)
    assert y.value().tolist() == [[.5, .25, .25], [1, 0, 0]]
    y.backward(tensor([[1, 0, 0], [1, 0, 0]]))
    h = 2 ** -.5 / 2
    assert flat(logits.grad()) == pytest.approx([-h, h, 0, 0])


def test_choice_weave_validates_orders_probabilities_and_counts():
    w = st.AutogradTensor.constant(tensor([[.2, .5, .3]]))
    result = st.choice_weave(w, [1, 0, 3], [3, 5, 1])
    v = flat(result.value())
    assert [sum(v[i:i + 3]) for i in range(0, 9, 3)] == pytest.approx([.25, 0, .75])
    assert [sum(v[i::3]) for i in range(3)] == pytest.approx([3/9, 5/9, 1/9])
    orders = [[2, 0, 1], [1, 2, 0]]
    assert st.choice_weave_plan([1, 1], [1, 1, 1], orders=orders)["orders"] == orders
    for bad in ([1], [0, 0], [-1, 2], [1.5, 0], [True, 1], [2**32, 1]):
        with pytest.raises(ValueError):
            st.choice_weave_plan(bad, [1, 1])
    with pytest.raises(ValueError):
        st.choice_weave(w, [1, 1], [1, 1])
    with pytest.raises(ValueError):
        st.choice_weave(st.AutogradTensor.constant(tensor([[1, 1]])), [1, 1], [1, 1])
    with pytest.raises(ValueError):
        st.choice_weave_plan([1, 1], [1, 1], orders=[[0, 0], [1, 0]])


def test_choice_weave_marginal_pullback_cancels_for_nonuniform_counts():
    z = st.AutogradTensor.variable(tensor([[0] + [-17] * 31]))
    joint = st.choice_weave(z.row_softmax(), [1, 2], [1] * 32)
    joint.backward(tensor([[3e38] * 32 + [0] * 32]))
    assert flat(z.grad()) == [0] * 32


def test_choice_paths_preserve_edit_correlations_and_do_not_commit_on_majority():
    assert "choice_paths" in st.__all__
    identity, a, b = [0, 1, 2, 3], [1, 2, 0, 3], [2, 0, 1, 3]
    paths = [[a, b], [b, a]]
    linked = st.choice_paths(paths)
    assert linked["contract_version"] == "spiraltorch.choice_paths.v1"
    first, mid, last = linked["frames"]
    assert first["candidates"] == [identity, identity]
    assert mid["unanimous"] == [None, None, None, 3]
    assert last["unanimous"] == identity
    dissent = st.choice_paths(paths + [[a, a]])["frames"][-1]
    assert dissent["candidates"] == [identity, identity, b]
    assert dissent["unanimous"] == [None, None, None, 3]
    initial = st.AutogradTensor.constant(tensor([[4, 1, 0, -1]]))
    routes = st.AutogradTensor.constant(tensor([[0, 0]]))
    reset = st.choice_patch(initial, routes, last["candidates"])
    assert flat(reset.value()) == flat(initial.value())
    # Re-averaging step marginals irreversibly loses the common cause.
    blurred = st.choice_patch(st.choice_patch(initial, routes, [a, b]), routes, [b, a])
    assert flat(blurred.value()) != flat(initial.value())


@pytest.mark.parametrize("geometry", ["root", "probability"])
def test_choice_paths_can_exclude_the_most_likely_local_readout(geometry):
    a, b = [1, 2, 0, 3], [2, 0, 1, 3]
    initial = st.AutogradTensor.constant(tensor([[6, 0, 0, 0]]))
    routes = st.AutogradTensor.constant(tensor([[0, 0]]))

    def apply(state, candidates):
        return st.choice_patch(state, routes, candidates, geometry=geometry)

    lost = flat(apply(apply(initial, [a, b]), [a, b]).value())
    assert lost[0] > max(lost[1:])
    repeated = st.choice_paths([[a, a], [b, b]])["frames"][-1]
    assert repeated["unanimous"] == [None, None, None, 3]
    assert {p[0] for p in repeated["candidates"]} == {1, 2}
    kept = flat(apply(initial, repeated["candidates"]).value())
    assert kept[0] < min(kept[1:3])
    assert kept[3] == lost[3] == 0


def test_choice_path_envelope_and_incomplete_steps():
    assert len(st.choice_paths([[[0, 1]] * 63] * 32)["frames"]) == 64
    assert st.choice_paths(([(1, 0)],)) == st.choice_paths([[[1, 0]]])
    with pytest.raises(ValueError, match="JSON-like"):
        st.choice_paths([[range(2)]])
    for bad in ([], [[]], [[[1, 1]]], [[[0, 1]], []], [[[0, 1]] * 63] * 33):
        with pytest.raises(ValueError):
            st.choice_paths(bad)


@pytest.mark.parametrize("geometry", ["root", "probability"])
def test_choice_patch_preserves_disconnected_mass_and_both_graph_paths(geometry):
    from math import exp

    assert "choice_patch" in st.__all__
    candidates = [[0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 3, 5]]
    rows = [[0, 3, 1, 0, -1, 1.25], [2, 1, -2, 2, 0, 0.25]]
    state = st.AutogradTensor.variable(tensor(rows))
    routes = st.AutogradTensor.variable(tensor([[0, 0]]))
    out = st.choice_patch(state, routes, candidates, geometry=geometry)
    assert out.operation_name() == "choice_patch"
    for old, new in zip(rows, out.value().tolist()):
        assert old[5] == new[5]
        for g in ([0, 1, 2], [3, 4]):
            assert sum(exp(old[i]) for i in g) == pytest.approx(sum(exp(new[i]) for i in g))
        power = 0.5 if geometry == "root" else 1.0
        # Forward cycle: the source of 0 under candidate 1 is 2, not 1.
        joint = [(exp(power * old[j]) + exp(power * old[j-1 if j else 2])) ** (1 / power)
                 for j in range(3)]
        assert exp(new[0] - new[1]) == pytest.approx(joint[0] / joint[1])
    candidates[1][0] = 2
    result = out.cross_entropy_with_logits([2, 1]).backward()
    assert result["leaf_gradient_count"] == 2
    a, b = flat(routes.grad())
    assert a == pytest.approx(-b) and a > 0
    assert any(flat(state.grad()))


@pytest.mark.parametrize("geometry", ["root", "probability"])
def test_choice_patch_permissions_are_not_soft_preferences(geometry):
    rows = [[4., 0., 0.], [4., 0., 3.875]]
    state = st.AutogradTensor.variable(tensor(rows))
    routes = st.AutogradTensor.variable(tensor([[0, 1], [1, 0]]))
    plan = [[0, 1, 2], [1, 0, 2]]
    # Merely preferring the identity on the second row lets slot 2 win.
    soft = st.choice_patch(state, routes, plan, geometry=geometry).value().tolist()
    assert soft[1][2] > max(soft[1][:2])
    mask = [True, False]
    out = st.choice_patch(state, routes, plan, geometry=geometry, write_mask=mask)
    mask.reverse()
    assert out.value().tolist() == [soft[0], rows[1]]
    out.backward(tensor([[1., 0., -1.], [2., 4., -3.]]))
    assert state.grad().tolist()[1] == [2., 4., -3.]
    assert routes.grad().tolist()[1] == [0., 0.]
    assert any(routes.grad().tolist()[0])
    for bad in ([], [True], [False] * 3, [0, 1], [None, False]):
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            st.choice_patch(state, routes, plan, write_mask=bad)


def test_choice_patch_rejects_masks_disguised_as_permutations_and_bad_geometry():
    z = st.AutogradTensor.variable(tensor([[0., 1.]]))
    for bad in ([], [[0, 1]], [[0, 1], [1, 1]], [[0, 1], [0, False]]):
        with pytest.raises(ValueError):
            st.choice_patch(z, z, bad)
    with pytest.raises(ValueError):
        st.choice_patch(z, z, [[0, 1], [1, 0]], geometry="bad")


def test_transport_graph_adds_to_ce_with_a_shared_branch_and_a_frozen_plan():
    assert "choice_transport_loss" in st.__all__
    steps = [[1, 2, 0, 3], [0, 1, 2, 3]]
    inputs = tensor([[3, 0, 1, 2], [1, 0, 0, 3], [0, 2, 1, 1]])
    settings = dict(move_weight=2, keep_weight=0.25)
    weights = st.AutogradTensor.variable(inputs)
    z = weights.scale(0.5)
    extra = st.choice_transport_loss(z, steps, **settings)
    report = st.choice_transport_penalty(z.value().tolist(), steps, **settings)
    assert flat(extra.value()) == pytest.approx([report["penalty"]])
    steps[0][0] = 3  # Mutating a Python container cannot change an existing graph.
    labels = [-100, 1, 1]
    loss = z.cross_entropy_with_logits(labels).add(extra)
    assert loss.backward(tensor([[-2]]))["trainable_leaf_count"] == 1
    ce = z.value().cross_entropy_with_logits_backward(labels, tensor([[1]]))
    expected = [-a - b for a, b in zip(flat(ce), flat(tensor(report["logit_gradient"])))]
    assert flat(weights.grad()) == pytest.approx(expected, abs=1e-7)
    with pytest.raises(ValueError):
        st.choice_transport_loss(z, steps)


def test_transport_graph_requires_a_chain_and_an_actual_graph_node():
    x = tensor([[1, 0], [0, 1]])
    z = st.AutogradTensor.constant(x)
    assert not st.choice_transport_loss(z, ((1, 0),)).requires_grad()
    with pytest.raises(TypeError):
        st.choice_transport_loss(x, [[1, 0]])
    with pytest.raises(RuntimeError):
        st.choice_transport_loss(z, [[1, 0], [0, 1]])
    for bad in (-1, float("nan"), True):
        with pytest.raises(ValueError):
            st.choice_transport_loss(z, [[1, 0]], keep_weight=bad)


def test_transport_does_not_lose_tiny_differences_in_a_high_weight_peak():
    from math import exp

    z = [[0, -40, -40], [0, -80, -80]]
    steps = [[0, 2, 1]]
    weights = dict(move_weight=0, keep_weight=1e36)
    graph = st.AutogradTensor.variable(tensor(z))
    expected = 0.25e36 * exp(-80)
    assert st.choice_transport_penalty(z, steps, **weights)["penalty"] == pytest.approx(expected)
    loss = st.choice_transport_loss(graph, steps, **weights)
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert graph.grad().tolist()[0] == pytest.approx([-2 * expected, expected, expected])


def test_transport_does_not_merge_two_distinct_integer_logits():
    for sign in (-1, 1):
        x = sign * 2**53
        with pytest.raises(ValueError, match="exactly"):
            st.choice_transport_penalty([[x + sign, x], [0, 0]], [[0, 1]])
        assert st.choice_transport_penalty([[x + 2 * sign, x], [0, 0]], [[0, 1]])["penalty"] > 0


def test_transport_maps_local_ids_into_the_initial_frame_not_the_reverse():
    assert "choice_transport_penalty" in st.__all__
    steps = ((1, 2, 0, 3), (0, 2, 3, 1))
    rows = [[3, 1, 0, 2], [0, 3, 1, 2], [0, 2, 3, 1]]
    out = st.choice_transport_penalty(rows, steps)
    assert out["contract_version"] == "spiraltorch.choice_transport.v1"
    assert out["orders"] == [[0, 1, 2, 3], [2, 0, 1, 3], [2, 3, 0, 1]]
    assert out["penalty"] == 0
    assert out["logit_gradient"] == [[0.] * 4] * 3
    assert [edge["moved_ids"] for edge in out["edges"]] == [3, 3]
    stale = st.choice_transport_penalty([rows[0], rows[0]], steps[:1])
    assert stale["penalty"] > 0
    assert stale["edges"][0]["fixed_dispersion"] == 0


def test_transport_is_an_edge_mean_and_its_gradient_updates_local_slots():
    steps = [[1, 2, 0, 3], [0, 1, 2, 3]]
    rows = [[2., -0.5, 0., 1.], [1., -0.25, 1., 0.], [0., 1., 2., 1.]]
    options = dict(move_weight=2., keep_weight=0.25)
    result = st.choice_transport_penalty(rows, steps, **options)
    assert result["penalty"] == pytest.approx(sum(
        2 * e["moved_dispersion"] + 0.25 * e["fixed_dispersion"] for e in result["edges"]
    ) / 2)
    for t, row in enumerate(result["logit_gradient"]):
        assert sum(row) == pytest.approx(0, abs=1e-14)
        for j, g in enumerate(row):
            def at(epsilon):
                perturbed = [list(v) for v in rows]
                perturbed[t][j] += epsilon
                return st.choice_transport_penalty(perturbed, steps, **options)["penalty"]
            assert g == pytest.approx((at(1e-5) - at(-1e-5)) / 2e-5, abs=1e-10)


def test_transport_validates_even_zero_weight_edges_and_bounded_input():
    rows = [[0., 1., 2.]] * 2
    for steps in ([], [[0, 1, 1]], [[0, 2]], [[0, 1, 3]], [[0, True, 2]], [[0, 1, 2]] * 2):
        with pytest.raises((TypeError, ValueError)):
            st.choice_transport_penalty(rows, steps, move_weight=0., keep_weight=0.)
    for bad in (-1, float("inf"), float("nan"), True, 1e40):
        with pytest.raises((TypeError, ValueError)):
            st.choice_transport_penalty(rows, [[0, 1, 2]], keep_weight=bad)
    orders = [list(range(64))] * 63
    largest = st.choice_transport_penalty([[0.] * 64] * 64, orders)
    assert largest["penalty"] == 0
    assert len(largest["edges"]) == 63
    with pytest.raises((TypeError, ValueError)):
        st.choice_transport_penalty([[1., 2.]] * 65, [[1, 0]] * 64)


def test_weighted_gradient_survives_underflow_of_target_root():
    result = st.choice_orbit_penalty([[1500, 0], [1500, 0]], 0, consistency=0, alignment=1e30)
    expected = 3.361735833384173e-297
    for view, row in enumerate(result["logit_gradient"]):
        assert row[view] / expected == pytest.approx(-1, abs=1e-12)
        assert row[1 - view] / expected == pytest.approx(1, abs=1e-12)


def test_constant_wrong_readout_needs_supervision_not_only_agreement():
    logits = [[3, -1], [-1, 3]]
    assert "choice_orbit_penalty" in st.__all__
    consistent = st.choice_orbit_penalty(logits, 1, consistency=1, alignment=0)
    assert consistent["penalty"] == 0
    assert consistent["logit_gradient"] == [[0, 0], [0, 0]]
    guided = st.choice_orbit_penalty(logits, 1, consistency=1, alignment=1)
    assert guided["target_hellinger"] == guided["penalty"] > 0
    assert guided["logit_gradient"][0][1] == guided["logit_gradient"][1][0] < 0
    updated = [[x - g for x, g in zip(row, grad)]
               for row, grad in zip(logits, guided["logit_gradient"])]
    result = st.choice_orbit_penalty(updated, 1, consistency=1, alignment=1)
    assert result["penalty"] < guided["penalty"] and result["dispersion"] == 0


def test_arbitrary_order_gradient_is_the_derivative_in_display_slots():
    orders = [[0, 2, 1], [1, 0, 2]]
    rows = [[2.3, -0.8, 0.2], [0.1, 2.0, -0.7]]
    options = dict(orders=orders, target=2, consistency=0.5, alignment=0.75)
    result = st.choice_orbit_penalty(rows, **options)
    assert result["semantic_owner"] == "st-core::inference::choice_orbit"
    inference = st.zspace_choice_orbit(rows, orders=orders, input_kind="logits")
    assert result["dispersion"] == inference["dispersion"]
    distance = 1 - sqrt(inference["probabilities"][2])
    assert result["target_hellinger"] == pytest.approx(distance)
    assert result["penalty"] == pytest.approx(0.5 * inference["dispersion"] + 0.75 * distance)
    for v, grad in enumerate(result["logit_gradient"]):
        assert sum(grad) == pytest.approx(0, abs=1e-14)
        for col, value in enumerate(grad):
            scores = []
            for sign in (-1, 1):
                changed = [list(row) for row in rows]
                changed[v][col] += sign * 1e-5
                scores.append(st.choice_orbit_penalty(changed, **options)["penalty"])
            assert (scores[1] - scores[0]) / 2e-5 == pytest.approx(value, abs=1e-9)


@pytest.mark.parametrize("overrides", [
    {"target": -1}, {"target": 2}, {"target": True}, {"target": 0.5},
    {"consistency": -0.1}, {"alignment": float("inf")}, {"consistency": 1e39},
    {"orders": [[0, 1], [0, 0]]}, {"logits": [[2, 1], [float("nan"), 3]]},
])
def test_bad_training_request(overrides):
    options = dict(logits=[[2, 1], [1, 2]], target=0, consistency=1, alignment=1)
    with pytest.raises(ValueError):
        st.choice_orbit_penalty(**{**options, **overrides})


@pytest.mark.parametrize("mirrored", [False, True])
def test_two_example_loss_mean_includes_each_orbit_once(mirrored):
    assert st.ChoiceOrbitCrossEntropy is st.nn.ChoiceOrbitCrossEntropy
    loss = st.nn.ChoiceOrbitCrossEntropy(3, mirrored=mirrored, consistency=0.4, alignment=1.2)
    assert loss.orders == st.choice_orbit_orders(3, mirrored=mirrored)
    assert (loss.consistency, loss.alignment) == (0.4, 1.2)
    ids = [2, 0]
    rows = [[0.25 * i, 0.5 - target, 0.75 - i] for target in ids for i in range(len(loss.orders))]
    x = tensor(rows)
    y = tensor([[order.index(target)] for target in ids for order in loss.orders])
    ce = st.nn.CrossEntropyWithLogits()
    baseline = st.nn.ChoiceOrbitCrossEntropy(3, mirrored=mirrored)
    assert flat(ce(x, y)) == flat(baseline(x, y))
    assert flat(ce.backward(x, y)) == flat(baseline.backward(x, y))
    expected = flat(ce(x, y))[0]
    gradient = flat(ce.backward(x, y))
    count = len(loss.orders)
    for i, target in enumerate(ids):
        penalty = st.choice_orbit_penalty(
            rows[i * count:(i + 1) * count], target, consistency=0.4, alignment=1.2, orders=loss.orders,
        )
        expected += penalty["penalty"] / len(ids)
        for v, row in enumerate(penalty["logit_gradient"]):
            for slot, extra in enumerate(row):
                gradient[(i * count + v) * 3 + slot] += extra / len(ids)
    assert flat(loss(x, y)) == flat(loss.forward(x, y))
    assert flat(loss(x, y))[0] == pytest.approx(expected, abs=2e-6)
    assert flat(loss.backward(x, y)) == pytest.approx(gradient, abs=2e-7)


@pytest.mark.parametrize("slots", [[0, 2], [0, 1, 2], [0, -100, 1], [0, 2, 1.5]])
def test_bad_group_is_rejected_even_with_zero_penalty(slots):
    loss = st.nn.ChoiceOrbitCrossEntropy(3)
    x = tensor([[0.5, 1, 2] for _ in slots])
    y = tensor([[i] for i in slots])
    for method in (loss.forward, loss.backward):
        with pytest.raises(ValueError):
            method(x, y)


def test_native_trainer_routes_grouped_loss_and_updates_weights():
    trainer = st.nn.ModuleTrainer(backend="cpu", curvature=-1.0,
                                  hyper_learning_rate=0.01, fallback_learning_rate=0.01)
    model = st.nn.Sequential()
    model.add(st.nn.Linear("items", 2, 3))
    model.load_state_dict([
        ("items::bias", tensor([[0.5, 0, -0.5]])),
        ("items::weight", tensor([[1, 0.25, 0], [0, -0.25, 1]])),
    ])
    trainer.prepare(model)
    before = {name: flat(value) for name, value in model.state_dict()}
    schedule = trainer.roundtable(3, 3, st.nn.RoundtableConfig(top_k=1, mid_k=1, bottom_k=1))
    inputs = tensor([[1, 0], [0, 1], [-1, -1]])
    targets = tensor([[0], [2], [1]])
    loss = st.nn.ChoiceOrbitCrossEntropy(3, consistency=0.5, alignment=1)
    logits = model.forward(inputs)
    expected = flat(loss(logits, targets))[0]
    assert expected > flat(st.nn.CrossEntropyWithLogits()(logits, targets))[0]
    # Training reports the Roundtable-weighted loss; evaluation reports raw CE + penalty.
    evaluated = trainer.evaluate_epoch(model, loss, [(inputs, targets)])
    assert evaluated.average_loss == pytest.approx(expected)
    stats = trainer.train_epoch(model, loss, [(inputs, targets)], schedule)
    assert stats.batches == 1 and stats.average_loss > 0
    assert any(flat(value) != before[name] for name, value in model.state_dict())
    # Tuple training propagates module errors through the trainer's runtime wrapper.
    with pytest.raises(RuntimeError, match="choice targets disagree"):
        trainer.train_epoch(model, loss, [(inputs, tensor([[0], [1], [2]]))], schedule)
