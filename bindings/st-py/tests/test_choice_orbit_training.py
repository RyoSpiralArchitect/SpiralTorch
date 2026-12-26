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
