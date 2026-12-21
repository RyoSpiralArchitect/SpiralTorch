# Moving along a binding path by distance

A [common fraction](query_binding_path.md) cannot always satisfy both the
center and the edge. For two frozen, row-specific routing weights `a` and
`b`, let the fraction depend on the distance of a pre-binding position
`t` from the midpoint of a fixed span:

```text
radius = min(1, abs(t - midpoint) / half_span)
fraction = (1 - radius) * center + radius * edge
u = (1 - fraction) * a + fraction * b
```

The two halves share one slope in distance, not in signed position.
A position at or beyond either edge uses the edge fraction. The span must
have two increasing bounds in [0,1] and a representable interior midpoint.
No batch statistics, labels or model calls are needed to apply the fit.
This is a one-dimensional distance in a chosen control coordinate, not a
claim that the underlying embedding space is Euclidean.

## Calibrate and apply

Use the [same two routes](query_binding_path.md#python) and the same two
expert curves for calibration and deployment. Here `t` is source affinity,
the span is the inner knot interval and the second curve also takes
affinity. That last axis is optional and independent of the path position.

```python
span = knots[1:3]
start, end = endpoints(n, route, t)
center, edge, gain = blend.fit_soft_pair_binding_radial_path(
    n, logits, targets, alternatives, probabilities, pairs, features,
    weights, first, second, start, end, t, span, second_coordinates=t,
)

# New rows: pass only the fitted fractions, not the calibration gain.
a, b = endpoints(m, new_route, new_t)
u = blend.radial_binding_path_mix_weights(m, a, b, new_t, span, [center, edge])
out = blend.routed_binding_mix_logits(
    m, new_logits, pairs, new_features, weights, first, second, u,
    [0., 1.], second_coordinates=new_t,
)
```

```rust
let [center, edge, gain] = blend.fit_soft_pair_binding_radial_path(
    n, logits, targets, alternatives, probabilities, pairs, features,
    weights, [first, second], [None, Some(t)], start, end, t, span,
)?;
let u = blend.radial_binding_path_mix_weights(m, a, b, new_t, span, [center, edge])?;
```

```js
const fit = blend.fitSoftPairBindingRadialPath(
    n, logits, targets, alternatives, probabilities, pairs, features,
    weights, first, second, start, end, t, span, undefined, t,
);
const u = blend.radialBindingPathMixWeights(m, a, b, newT, span, fit.slice(0, 2));
```

The two coefficients are bounded to [0,1] and optimized jointly on the
soft target distribution. The third number is mean token CE saved over
the **start** rule on calibration rows, in nats. Compare separately on
other rows. If informative radii span at most 1e-6 or fitting the second
coefficient saves at most 1e-12 more nats per row, Rust repeats the common
fraction. Identical route endpoints are unchanged. Moving toward a hard
step can still introduce a jump at the midpoint if the center fraction
is nonzero; choose continuous endpoints if that is unacceptable.

## Synthetic comparison

[query_pair_radial.py](../bindings/st-py/tests/query_pair_radial.py) uses
the [six synthetic inputs](query_binding_anchored.md#controlled-check)
plus the pre-check width-fit snapshot. It first compares every calibration
panel to that snapshot. Fit on left symbol 2 and save all coefficients
before checking left symbol 3. There are four distinct feature tuples per
symbol, disjoint for this split. The decoder already saw these fixtures.
The confusion level d is a parameter of the label law, not inferred.

Use the full ramp as the start and a hard step as the end. The constant
control fits on the same labels at a single position. The misplaced
control swaps the positions used **only for radius** between panels;
the original affinity still drives the routes and the second curve.
No model weights are updated.

### Primary result: smaller errors, target missed

For the strong law, context 1, d = 0.375, compare the outer and central
panels separately. Take the worse excess over the better of the two
endpoints at each panel. Ranges across the three training orders are in
millionths of a nat per token, rounded to the nearest unit.

| Outer / central lower position | Constant | Radial | Misplaced |
| --- | ---: | ---: | ---: |
| 0.425 / 0.49375 | 274-296 | 155-158 | 412-437 |
| 0.414 / 0.490 | 231-236 | 122-124 | 399-424 |

The radial rule reduced the worst excess in all six comparisons, but
none was below the preselected threshold of 100. In the first family
the fitted rule did better than the lower bound for any shared fraction
on this pair of panels. This is a soft-loss effect: all clean switch
pairs were already correct (256/256 per context).

### Direction matters

Averaging both contexts and comparing to the best single fixed width
(0, 0.5 or 1) per order, panel and regime gives a different test.
At d = 0.375, radial exceeded the same threshold in 0/36 prior and
6/36 extension cells, versus 7/36 and 12/36 for the constant control.
All six radial misses in the extension were at 0.487/0.587. The worst
excess there was 0.000522 nats, **larger** than the constant rule's
0.000290. In the mirror panel (0.413/0.513) there were no radial misses.
At d = 0.25 both rules missed three extension cells.

Post-hoc, the derivative of loss with respect to the local path fraction
had opposite signs on the two sides. In the strong regime, context 1,
d = 0.375, all 48 low-side panel means were positive and all 48 high-side
means negative (four calibration and twelve check panels, three orders).
Context 0 reversed both signs. The radial model ties those sides together.
The [signed-coordinate comparison](query_binding_signed.md) tests whether
keeping the side helps at the same parameter count.
