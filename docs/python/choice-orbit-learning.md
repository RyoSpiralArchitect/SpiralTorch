# Learn from complete choice groups

The [choice readout](choice-orbit.md) can be confident, consistent, and wrong.
When local training labels are available, separate two questions: **Do views
agree?** and **Does their pooled answer point to the target?** This host loss
uses local logits only. It does not backpropagate through an API response.

If the underlying answer can **change over time**, use
[choice transport](choice-transport.md) instead of asking all views to agree.

## Two label frames

Use a source build with the Python native extension and NN support.

```python
import spiraltorch as st

# Every row favors the same wrong answer after unrotating.
rows = [[3.0, -1.0], [-1.0, 3.0]]
target_id = 1
extra = st.choice_orbit_penalty(rows, target_id, consistency=1, alignment=1)
assert extra["dispersion"] == 0
assert extra["target_hellinger"] > 0
assert extra["logit_gradient"][0][1] < 0

loss = st.nn.ChoiceOrbitCrossEntropy(2, consistency=1, alignment=1)
slots = [order.index(target_id) for order in loss.orders]
assert slots == [1, 0]
x = st.Tensor(2, 2, [v for row in rows for v in row])
y = st.Tensor(2, 1, slots)
assert loss(x, y).shape() == (1, 1)
assert loss.backward(x, y).shape() == x.shape()
```

- **Penalty only**: `st.choice_orbit_penalty` takes one canonical target index
  for one example. It returns an additive scalar and a display-slot gradient,
  **not** cross entropy (CE). Supply explicit `orders` for custom plans.
- **Complete loss**: stack logits as `(B*V, C)` and labels as `(B*V, 1)`.
  Each label is the correct **display slot**. Each block contains V rows for
  one example in `loss.orders` order. V=C for rotations, 2C for
  `mirrored=True`. The latter requires 3–32 choices.
- The loss supports `ModuleTrainer.train_epoch` with host tensors. Batch and
  shuffle **whole examples**, never individual rows. Incomplete groups,
  inconsistent mapped targets, ignored labels and partial masks are not
  supported. A matching label does not prove that rows share an example ID.
  Do not shuffle them in a row-based loader. A strict accelerator-only policy
  does not silently transfer this loss to a resident backend.

`evaluate_epoch` reports the unweighted loss. During training, the Roundtable
step can reweight the objective reported by `train_epoch`; do not compare that
number directly to the scalar returned by `loss(x, y)`.

## Objective

Let r be each view's square-root softmax probabilities in canonical order, m
their mean, and u = m / ||m||. The inference probabilities are u squared.
For one example with correct canonical index y, add

```text
consistency * mean_views(||r - m||²) + alignment * (1 - u[y])
```

to the mean per-view CE. Average over examples. The second term is squared
Hellinger distance to the correct point mass. The two coefficients default
to zero in the full loss, recovering the existing mean CE for valid groups.
Do not add the extra gradient again when using the full loss.

Rust exposes `st_core::inference::choice_orbit::ChoiceOrbitSupervision` for a
single-group penalty and `st_nn::ChoiceOrbitCrossEntropy` for a batched loss.
WASM exposes just the penalty via `choiceOrbitPenaltyObject` and
`choiceOrbitPenaltyJson`, accepting `{logits, target, consistency, alignment}`
and optional `orders`. Use the separate inference request without label fields.

The standalone penalty and its gradient use `f64`. The host loss returns
`f32` tensors: a tiny gradient visible in the penalty can round to zero
when combined with CE or converted to `f32`. The two weights must be
finite and in `[0, f32::MAX]`; a non-finite composite loss is rejected.

## Try a directional shortcut

```bash
python bindings/st-py/examples/choice_orbit_learning.py
```

[The CPU example](../../bindings/st-py/examples/choice_orbit_learning.py) trains a
linear classifier using only SpiralTorch and the Python standard library.
Each choice carries a noisy signal. A second feature usually marks the neighbor
after the correct item. A rotation keeps that shortcut; a mirror reverses it.
Training uses rotations of 36 examples. Evaluation uses both directions of
72 separate examples. The four arms share each of three initial weight matrices
and use 32 full-batch SGD steps at the same rate. No checkpoint is selected.

Read `stable_correct` first: both directions and the pooled readout must agree
on the truth, abstentions included in the denominator. Compare `pooled_correct`,
`stable_wrong`, `abstained`, `within` and `between` separately. Lower pooled
Brier (sum over classes, average over examples) is better. Inspect `path` and
`distance`: equal updates and rates do **not** equate gradient scales,
movement or compute. Seeds repeat the same test cases, not independent samples.
This is a synthetic stress test, not a claim about a foundation model.
