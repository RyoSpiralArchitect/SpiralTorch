# Calibrating the center width

Use this when the two [inner retention fractions](query_binding_transition.md)
disagree and you have a separate labeled calibration batch. A narrow
transition trusts which side of the midpoint a read falls on. A wide one
softens that decision. The default remains full width: no fit runs implicitly.

Freeze both curves, the pooled and conditional routers, the four knots and
the two retention fractions. For one population of calibration rows, supply
the primary and alternate token IDs and the probability of the **alternate**
token on each row. This is a soft label, not a feature at inference.

```python
width, gain = blend.fit_soft_pair_binding_width(
    n, logits, targets, alternatives, probabilities, pairs, features, weights,
    first, second, route, pooled, conditional, t, knots, keep,
    second_coordinates=t,
)
```

```rust
let [width, gain] = blend.fit_soft_pair_binding_width(
    n, logits, targets, alternatives, probabilities, pairs, features, weights,
    [first, second], [None, Some(t)], route, [pooled, conditional], t, knots, keep,
)?;
```

```js
const [width, gain] = blend.fitSoftPairBindingWidth(
    n, logits, targets, alternatives, probabilities, pairs, features, weights,
    first, second, route, pooled, conditional, t, knots, keep, undefined, t,
);
```

Here the second curve also uses the pre-binding source affinity `t`.
That optional axis is independent of the required transition coordinate.
At deployment pass only the saved width to the [existing mixer](query_binding_transition.md#one-optional-control),
using the new rows' own route and coordinates:

```python
u = blend.anchored_binding_mix_weights(
    m, new_route, pooled, conditional, new_t, knots, keep, center_width=width,
)
out = blend.routed_binding_mix_logits(
    m, new_logits, pairs, new_features, weights, first, second, u, [0., 1.],
    second_coordinates=new_t,
)
```

Rust chooses the widest of 33 grid points (0, 1/32, ..., 1) within
1e-12 nats per row of the lowest mean expected token cross-entropy.
The second return value is the mean **calibration** loss at width 1 minus
the selected loss, not an estimate of test gain. A flat objective returns
`[1, 0]`. For example, rows outside the inner transition contribute zero
gain but still count in the denominator. The implementation scores the
active pair terms in f64 once per candidate, not 33 full vocabulary
projections. Saving the width does not mutate the policy checkpoint.

## Does a width transfer to another symbol?

[query_pair_width.py](../bindings/st-py/tests/query_pair_width.py) uses the
[six frozen synthetic inputs](query_binding_anchored.md#controlled-check).
It changes the alternate-token probability from p to
`0.125 + (p - 0.125) * (1 - 2*d)`. This represents mixing the two sides'
label laws, **not** observing or estimating noise in a language model.

Fit on left symbol 2 at four pairs of source affinities (0.407, 0.448,
0.478 and 0.496 paired with their complements). Save every width before
checking on left symbol 3 at six different pairs. There are 72 fits:
three original training orders, three context regimes, two observed
contexts and four separately calibrated confusion levels. Each fit sees
2,048 rows. Only four distinct feature vectors occur per symbol per order;
the two sets do not overlap. The original decoder has seen the fixtures,
and the expert curves used symbol 2. Only the width split is separate.

For each informative regime and training order, average the two contexts
equally, then average the panels in each family. Compare the matched fit
to the best of three single fixed widths (0, 0.5, 1) chosen in hindsight
for that cell. Positive excess means the fit was worse.

| Check family (lower affinities) | Excess <= 0.0001 nats and no lost switches | Gain > 0.0001 vs width 1 | Worst single-panel excess |
| --- | ---: | ---: | ---: |
| 0.425, 0.453125, 0.46875, 0.49375 | 24/24 | 12/24 | 0.000321 |
| 0.432, 0.486 | 24/24 | 12/24 | 0.000237 |

All gains above that threshold were at d = 0 or 0.25. At the two
extremes (0 and 0.5), using the matching calibration instead of the
opposite one saved at least 0.00005 nats in every cell in both families.
The balanced control returned width 1 and zero gain throughout.
All clean switch pairs were already correct (256/256 per context).
This is a loss comparison, not improved accuracy.

**The aggregate hides a failure mode.** At d = 0.375 the strong regime
in context 1 picked 1/32 in orders 17 and 97, but 1 in order 41.
With the two contexts averaged, 11 of the 144 individual panel comparisons
were worse than the panel's best fixed width by more than 0.0001 nats,
all at that same d. There is no universal fitted width: check the
distribution of distances from the midpoint, not just mean loss.
An alternative is to [calibrate a path between two routes](query_binding_path.md)
without picking one width for every distance.
