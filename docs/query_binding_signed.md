# Which side of the midpoint?

A [radial path](query_binding_radial.md) gives the same movement fraction
to positions equally far from the midpoint. This is useful if both sides
want the same correction. If one side should stay near the start while
the other should move toward the end, use a signed path instead.

For a fixed span [lo, hi] and a pre-binding position t, use

```text
q = clamp((t - lo) / (hi - lo), 0, 1)
fraction = (1 - q) * low + q * high
u = (1 - fraction) * start + fraction * end
```

For example, given span [0.25, 0.75] and fractions [0.1, 0.9], positions
0.375 and 0.625 move 30% and 70% of the way along their respective paths.
The fit can also learn the opposite ordering. "Signed" means the side is
retained, not that weights can be negative. Both methods have two bounded
parameters and share the Rust optimizer. The radial path can turn at the
midpoint; the signed path cannot. Neither contains the other.

## Calibrate and apply

Use the [same endpoints](query_binding_path.md#python) and frozen expert
curves in both stages. Here the second curve also takes source affinity t,
but its coordinate is independent of the path position. The probability
in each calibration row belongs to the alternative token.

```python
span = knots[1:3]
start, end = endpoints(n, route, t)
low, high, gain = blend.fit_soft_pair_binding_signed_path(
    n, logits, targets, alternatives, probabilities, pairs, features,
    weights, first, second, start, end, t, span, second_coordinates=t,
)

# New rows: pass only the fitted fractions, not the calibration gain.
a, b = endpoints(m, new_route, new_t)
u = blend.signed_binding_path_mix_weights(m, a, b, new_t, span, [low, high])
out = blend.routed_binding_mix_logits(
    m, new_logits, pairs, new_features, weights, first, second, u,
    [0., 1.], second_coordinates=new_t,
)
```

```rust
let [low, high, gain] = blend.fit_soft_pair_binding_signed_path(
    n, logits, targets, alternatives, probabilities, pairs, features,
    weights, [first, second], [None, Some(t)], start, end, t, span,
)?;
let u = blend.signed_binding_path_mix_weights(m, a, b, new_t, span, [low, high])?;
```

```js
const fit = blend.fitSoftPairBindingSignedPath(
    n, logits, targets, alternatives, probabilities, pairs, features,
    weights, first, second, start, end, t, span, undefined, t,
);
const u = blend.signedBindingPathMixWeights(m, a, b, newT, span, fit.slice(0, 2));
```

Rust validates finite positions, bounds and fractions in [0,1]. It
maps each half of the span to half of the unit interval to preserve the
representable midpoint, which must be strictly inside the span. Only
informative calibration rows count toward the range of q. If that range
is at most 1e-6 or the two coefficients save at most 1e-12 nats per row
beyond a common fraction, the returned low and high are identical.
Gain is relative to the **start** on calibration rows, not a held-out
improvement. Store the two coefficients and span alongside the routers.
Applying the fit needs no labels or batch statistics. Interpolation does
not remove discontinuities in an endpoint such as the hard step.

## Controlled comparison

[query_pair_signed.py](../bindings/st-py/tests/query_pair_signed.py) takes
the [radial fixture inputs](query_binding_radial.md#synthetic-comparison)
and the radial fit snapshot (not its check outputs). It checks the four
calibration panels on left symbol 2 against the saved inputs, fits 72
profiles, then checks left symbol 3. Each law, context, confusion level
and order has its own coefficients. These conditions are supplied, not
estimated. The endpoint routes go from a full ramp to a hard step.

The reversed control swaps low and high. The context control substitutes
the other context's coefficient pair, but does not change the actual
context, the routes, the curve coordinates or the labels. The first 12
panels informed the design. Six more positions test the same hypothesis
on the same synthetic features. Only four distinct feature tuples occur
on either side of the split and the decoder has seen these fixtures.
No decoder training or language-quality evaluation is involved.

### Result: lower mean loss, not a uniform win

For the strong law, context 1, d = 0.375, all three fits gave [0, 1].
Context 0 learned the opposite slope (low 0.853 to 0.945, high 0).
On each six-panel family the signed mean soft CE was lower than the
constant, radial, reversed and context controls in all three orders.

Worst excess over the better endpoint per panel for each selected pair,
in millionths of a nat per token (range across orders):

| Lower positions | Constant | Radial | Signed | Orders passing |
| --- | ---: | ---: | ---: | ---: |
| 0.425 / 0.49375 | 274 to 296 | 155 to 158 | 201 to 214 | 0/3 |
| 0.414 / 0.490 | 231 to 236 | 122 to 124 | 97 to 108 | 2/3 |
| 0.419 / 0.482 | 231 to 236 | 139 to 142 | -101 to -93 | 3/3 |

Passing requires a worst excess below 100 and lower than both controls,
using unrounded losses. A negative value beats both endpoints. On the
first pair, the signed path helps at 0.425 but hurts at 0.49375.
The latter and its reflection have fractions 0.475 and 0.525: a linear
profile with bounded endpoints cannot separate them by more than 0.05.
The [focus coordinate](query_binding_focus.md) keeps the same endpoints
and lets a separate calibration adjust the slope near the midpoint.

Across contexts, average losses before comparing to the best single
fixed width (0, 0.5 or 1) per order, panel, non-null law and d. At
d = 0.375, excesses above 0.0001 nats fell from 18/108 (radial) to
6/108 (signed). They occurred only in the strong law at the high-skew
panels 0.487/0.587 and 0.491/0.592. At d = 0.25 both had six misses;
at d = 0 and 0.5 neither had any. Every arm got all 256 clean switches
right per context and panel. This measures a change in calibration
under a particular soft label law, not higher clean accuracy.
