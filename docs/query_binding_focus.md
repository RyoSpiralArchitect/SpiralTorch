# Learning the slope near a binding boundary

A [signed path](query_binding_signed.md) can tell the two sides apart.
Its endpoint fractions cannot always separate positions close to the
midpoint: even [0, 1] only gives 0.475 and 0.525 at 0.49375 and 0.50625
on the span [0.375, 0.625]. Use a focused position to increase separation
without moving the midpoint. With slope 32 those two coordinates become
about 0.186 and 0.814.

## Coordinates

`QueryGeometryBlend.binding_focus_coordinates` normalizes positions to
the [signed coordinate](query_binding_signed.md), then transforms it in Rust:

```text
d = 2 * q - 1
focused = (1 + slope * d / (1 + (slope - 1) * abs(d))) / 2
```

The position and bounds must be finite in [0, 1]. The span needs a
representable interior midpoint. Positions outside the span clamp to
the nearer bound. The slope is finite and at least one; one returns the
original normalized coordinate. The map is increasing, fixes 0, 0.5
and 1, and commutes with reflection. It is continuous, but does not
remove jumps from a hard step used as a route. It needs no labels.

```rust
let q = blend.binding_focus_coordinates(n, positions, [0.375, 0.625], 32.)?;
let u = blend.signed_binding_path_mix_weights(n, a, b, &q, [0., 1.], [low, high])?;
```

```js
const q = blend.bindingFocusCoordinates(n, positions, Float64Array.of(.375, .625), 32);
const u = blend.signedBindingPathMixWeights(
    n, a, b, q, Float64Array.of(0, 1), Float64Array.of(low, high),
);
```

## Learning the amount

Start from [two routes](query_binding_path.md#python) and a frozen
[low/high fit](query_binding_signed.md#calibrate-and-apply). Use the same
two expert curves for both endpoints. Only the path position changes;
do not change the actual source affinity used by the second expert.

```python
cap = 32.0
profile = [low, high]

def views(n, cue, t):
    a, b = endpoints(n, cue, t)
    q = blend.binding_focus_coordinates(n, t, span, cap)
    mix = blend.signed_binding_path_mix_weights
    # q is already normalized. Do not apply span a second time.
    return mix(n, a, b, t, span, profile), mix(n, a, b, q, [0., 1.], profile)

plain, sharp = views(n, route, t)
amount, gain = blend.fit_soft_pair_binding_path(
    n, logits, targets, alternatives, probabilities, pairs, features,
    weights, first, second, plain, sharp, second_coordinates=t,
)

# Recompute the two views for new rows, without labels.
plain, sharp = views(m, new_route, new_t)
u = blend.binding_path_mix_weights(m, plain, sharp, amount)
out = blend.routed_binding_mix_logits(
    m, new_logits, pairs, new_features, weights, first, second, u,
    [0., 1.], second_coordinates=new_t,
)
```

The existing scalar solver fits a convex combination of **routes**, not
output probabilities. Since the profile is affine in q, this is equivalent
to interpolating the two axes. The effective coordinate slope at the
midpoint is `1 + amount * (cap - 1)`. The rest of the curve is not the
same as calling the transform at that intermediate slope. Gain is mean
calibration token CE saved over the plain signed route, not a held-out
improvement. Store the cap, span, signed coefficients and amount. If the
routes coincide the solver returns zero amount and zero gain.

## What changed on synthetic inputs

[query_pair_focus.py](../bindings/st-py/tests/query_pair_focus.py) uses the
[signed comparison inputs](query_binding_signed.md#controlled-comparison)
plus its pre-check signed fit snapshot. Only the path position changes.
The cap of 32 was fixed before comparison, near the reciprocal of the
smallest calibration displacement (0.032). Fit 72 scalar amounts on left
symbol 2, then check symbol 3 on 18 previous and six additional panels.
The same decoder fixtures are reused; there are four distinct feature
tuples per symbol. No new decoder forward pass or model update is needed.

After averaging the two contexts, count non-null cases more than 0.0001
nats per token worse than the best fixed width (0, 0.5 or 1) in hindsight.
Each row covers 24 panels, three orders and two label laws. Confusion d
is supplied, not estimated.

| d | Plain | Half | Full | Fitted |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 |
| 0.25 | 12 | 12 | 12 | 12 |
| 0.375 | 16 | 9 | 3 | 3 |
| 0.5 | 3 | 3 | 3 | 3 |

At d = 0.375, full focus lowered soft CE versus plain in all 144 cases
by a mean of 0.000210 nats per token. All three remaining misses were at
0.497/0.59375 under the strong law. All methods already got 256/256 clean
switch pairs right per panel and context. This is not a language test.

**The transform helped; fitting the amount did not beat full focus.**
Of 72 profiles, 50 had equal low and high fractions (including 24 null
controls), so the two routes coincided and the solver returned zero.
All 22 remaining profiles chose one. This is a property of the fixture,
not a binary optimizer: the Rust, Python and WASM tests recover a planted
interior amount of 0.4.

## When to recalibrate the endpoints

After changing the position, the old low and high fractions may no longer
minimize calibration CE. An exploratory derivative check at full focus
found a projected gradient above 1e-6 for 30 of 48 non-null profiles,
including 17 of 26 with identical fractions. With equal fractions even
a large coordinate change cannot affect the route. To test a different
policy, fix the cap in advance and fit the endpoints **on the new axis**:

```python
start, end = endpoints(n, route, t)
q = blend.binding_focus_coordinates(n, t, span, cap)
left, right, saved = blend.fit_soft_pair_binding_signed_path(
    n, logits, targets, alternatives, probabilities, pairs, features,
    weights, first, second, start, end, q, [0., 1.], second_coordinates=t,
)
```

At inference pass the focused coordinate of the new row, unit span and
`[left, right]` to the signed path. This is an alternative to the frozen
profile above, not a result included in the table. The derivative check
does not establish a benefit on separate inputs.

### Isolate the effect of refitting

Use `query_pair_focus.py --refit` with the same nine file/digest pairs
as the original run. Use a fresh output directory for each run. The
default still writes `focus-fits.json` with an amount and gain. This mode
writes `refit-fits.json` with low, high and gain **over the full ramp**.
It does not reuse the previous amounts or fit between the two views.
The comparison report goes to stdout.

| Calibration position | Apply plain | Apply focused |
| --- | --- | --- |
| Plain (archived) | signed | sharp |
| Focused (refit) | transplant | refit |

Compare `sharp - refit` in soft CE to isolate changing the coefficients
at the same inference position. Compare that saving with
`signed - transplant` to check whether the advantage is specific to the
new coordinate. Compute both on separate rows, not from the calibration
gain. The curve coordinates and route endpoints never change. The two
views of a flat profile return identical logits, but a refit on the
original ramp and step can still give different low and high fractions.

### Refit result at cap 32

The previous calibration gradients identified 17 flat profiles whose
endpoints were no longer optimal on the focused axis. All 17 split and
lowered mean soft CE on the six additional panels. All landed at exactly
`[0, 1]`, so using that fixed pair would give the same result **on this
subset**. Each of these profiles also had a larger saving when applied
on the focused rather than the plain axis. Individual positions were not
uniformly better (83 improvements and 19 regressions in 102 comparisons).

Savings below are `sharp - refit` in millionths of a nat per token, with
each profile averaged over its panels. A negative value is a regression.
Groups were defined using calibration only. The comparison uses the same
synthetic features as before, not fresh language examples.

| Earlier endpoint state | Profiles | Previous 24 | Additional 6 | Improved on additional 6 |
| --- | ---: | ---: | ---: | ---: |
| Equal, residual above 1e-6 | 17 | 195.3 | 164.4 | 17 |
| Unequal, residual above 1e-6 | 13 | -3.0 | -3.7 | 1 |
| Residual at most 1e-6, non-null | 18 | 0 | 0 | 0 |
| Balanced null | 24 | 0 | 0 | 0 |

All 12 regressions in the second row were strong context 0. Its target
law is invariant to d, so these are three orders repeated at four d
values, not twelve independent failures. At d = 0.25, averaging both
contexts, misses against the fixed-width control fell from 12 to 5 in
144 previous cases but rose from 3 to 6 in 36 additional cases. All
clean switches remained correct. Refitting is opt-in: compare both
the average and the most asymmetric positions before adopting it.

For a small self-contained example, see
[test_refitting_focused_coordinates_separates_a_flat_signed_profile](../bindings/st-py/tests/test_nn_query_mixture.py).
It uses six artificial rows whose inner and outer preferences cancel
on the plain axis but not after focusing.

[Changing the strength of the item evidence](query_binding_strength.md)
compares this continuous fit with choosing among four fixed profiles.
It also tests whether the two routes leave enough room to correct mistakes.
