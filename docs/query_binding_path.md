# Calibrating a path between two routing rules

A [single fitted transition width](query_binding_width.md) can miss in
opposite directions near the midpoint and near an edge. Instead, choose two
label-free routing rules for the **same** pair of curves. For each row
they yield two scalar mixture weights `start[i]` and `end[i]` in [0, 1].
Learn a shared fraction along the segment between them:

```text
u[i] = (1 - fraction) * start[i] + fraction * end[i]
```

Rows can move in opposite directions. A row where both rules agree is
unchanged. This mixes the curve gains **before** the pair union is normalized,
not the output probabilities of two models. No extra decoder run is needed.
The fraction is a calibration parameter, not part of the decoder checkpoint.

## Python

For example, move partway from the full inner ramp toward the hard step.
Use the same frozen experts, routers, knots and retention for both.
The effect is largest near the midpoint and zero on the outer ramps.

```python
def endpoints(n, route, t):
    args = n, route, pooled, conditional, t, knots, keep
    return (blend.anchored_binding_mix_weights(*args),
            blend.anchored_binding_mix_weights(*args, center_width=0.))

start, end = endpoints(n, route, t)
fraction, gain = blend.fit_soft_pair_binding_path(
    n, logits, targets, alternatives, probabilities, pairs, features,
    weights, first, second, start, end, second_coordinates=t,
)

# On new rows, recompute both routes without any answer tokens.
a, b = endpoints(m, new_route, new_t)
u = blend.binding_path_mix_weights(m, a, b, fraction)
out = blend.routed_binding_mix_logits(
    m, new_logits, pairs, new_features, weights, first, second, u,
    [0., 1.], second_coordinates=new_t,
)
```

Here `t` is the pre-binding source affinity. The second curve uses the
same coordinate, but that is not required. `probabilities` contains the
alternate target's probability per calibration row. Use a separate split
to check the fit.

## Rust and WASM

```rust
let [fraction, gain] = blend.fit_soft_pair_binding_path(
    n, logits, targets, alternatives, probabilities, pairs, features,
    weights, [first, second], [None, Some(t)], start, end,
)?;
let u = blend.binding_path_mix_weights(m, a, b, fraction)?;
```

```js
const [fraction, gain] = blend.fitSoftPairBindingPath(
    n, logits, targets, alternatives, probabilities, pairs, features,
    weights, first, second, start, end, undefined, t,
);
const u = blend.bindingPathMixWeights(m, a, b, fraction);
```

All three clients share the Rust optimizer. Each row contributes a
log-sum-exp of affine functions of the fraction, up to a constant.
Its curvature is the variance of the slopes. The bounded line search
uses the summed derivative and checks both endpoints. Gain is the mean
soft token CE saved over the start on calibration rows, in nats. Gains
of at most 1e-12 keep the start and return `[0, 0]`.

**Midpoint sensitivity:** if the end rule is a hard step and the two
sides differ, any nonzero fraction retains a jump at the midpoint. The
upper side wins a tie. Use two continuous routes if a jump is undesirable.

## A limit of using one fraction

The [path comparison](../bindings/st-py/tests/query_pair_path.py) consumes
the six previous synthetic inputs and the pre-check width-fit snapshot.
Its first run stopped at the calibration panel equality check: Python
tuples and their JSON array round trips compared unequal. The corrected
guard compares serialized fields before fitting. There is **no** completed
comparison of the learned path against the fitted width here.

There is a separate, post-hoc check using just the previous full and step
controls. Let L(x) be mean soft token CE in one panel as a function of the
path fraction x. For an outer panel with L'(0) = A > 0, convexity gives
a loss above its full-ramp endpoint of at least A x. For a central panel
with L'(1) = -B < 0, the loss above its step endpoint is at least B (1-x).
Thus every shared x has worst-panel excess at least A B / (A+B) relative
to the better endpoint for each panel. These are bounds in f64 before
output rounding. They do not require solving for or testing a fraction.

For the previously seen strong regime in context 1 at d = 0.375, compare
0.425/0.575 against 0.49375/0.50625. The bounds were 0.000180, 0.000184
and 0.000179 nats per token in orders 17, 41 and 97 respectively. The
direction of the tradeoff is consistent: the outer panel prefers the
full ramp, the central panel the step. This applies within one context,
not to the two-context average. It motivates testing a fraction that
depends on distance, rather than tuning the shared scalar more precisely.
See [radial path calibration](query_binding_radial.md) for that extension.
