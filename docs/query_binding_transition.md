# How much should the two inner regions mix?

[Anchored retention](query_binding_anchored.md) leaves the outer source
modes unchanged. Between the two inner calibration points, the default
interpolates between the low and high retention fractions over the entire
available interval. This can move a row away from its own calibrated
fraction even if its side is unambiguous.

## One optional control

Set the center width in [0,1] at inference. Keep the two routers, both
curves, their reference, the four knots and the fitted fractions fixed.
This adds no trained parameters. It changes neither outer ramp and does
not change which curve coordinate the experts receive.

| Width | Behavior inside the inner knots |
| --- | --- |
| 1 (default) | Interpolate across the full interval between the inner plateaus. |
| 0.5 | Hold the two fractions longer and blend in the central half. |
| 0 | Choose the lower fraction below the midpoint, the higher fraction at or above it. |

For inner knots l and h let m = (l+h)/2 and r = (h-l)/2 - 0.000001.
At positive width w the transition runs from m-wr to m+wr. Below and
above this ramp, keep the low and high fractions respectively until the
outer ramps take over. The midpoint need not be 0.5. A positive width
that rounds away at this scale is rejected, not silently turned into a
hard switch. At zero width a tiny perturbation near m can change the
decision. This is a discontinuity, not a confidence estimate.

With knots [0.25, 0.375, 0.625, 0.75] and fractions [1,0], the following
are **fractions of the conditional displacement**, not token probabilities:

| Measured affinity | Full width | Half width | Step |
| --- | ---: | ---: | ---: |
| 0.425 | ~0.8 | 1 | 1 |
| 0.46875 | ~0.625 | ~0.75 | 1 |
| 0.5 | 0.5 | 0.5 | 0 |
| 0.575 | ~0.2 | 0 | 0 |
| 0.75 | 1 | 1 | 1 |

Use the [same pre-binding reads and identity-endpoint mixer](query_binding_anchored.md#using-a-frozen-fit).
Only the call computing the per-row weights changes:

```python
u = blend.anchored_binding_mix_weights(
    n, route, pooled, conditional, t, knots, keep, center_width=0.5,
)
```

```rust
let u = blend.anchored_binding_mix_weights_with_width(
    n, route, [pooled, conditional], &t, knots, keep, 0.5,
)?;
```

```js
const u = blend.anchoredBindingMixWeights(n, route, pooled, conditional, t, knots, keep, 0.5);
```

Omit the last argument in Python or JS for the old behavior. Rust's
original `anchored_binding_mix_weights` still takes the original arguments.

## Synthetic stress test

Use the [same six pinned inputs](query_binding_anchored.md#controlled-check)
as for anchored retention, including the snapshot from before checking.
The 16 panels include the previous 12 plus 0.453125/0.546875,
0.49375/0.50625, 0.46875/0.75 and 0.25/0.53125. No new fits are made.

```bash
python "$repo/bindings/st-py/tests/query_pair_transition.py" \
    cross.json "$cross_sha256" binding.json "$binding_sha256" \
    exposure.json "$exposure_sha256" crossed.json "$crossed_sha256" \
    factorial.json "$factorial_sha256" retention-fits.json "$fits_sha256" > transition.json
```

The original alternative-token probabilities differ by side. Keep the
logits fixed and mix each probability with that of the corresponding
opposite-side row at d = 0, 0.25 or 0.5. At d = 0.5 both probabilities
are 1/8. This probes dependence on an assumed label law, **not** observed
noise in the source measurement. Expected cross-entropy is affine in
these probabilities, so the 0.25 loss must lie exactly halfway between
the other two up to rounding. These are not three independent samples.

### What the comparison can tell us

Under the original side assignment, reducing the width to 0.5 removed
the regression on the low side at 0.425 in the strong R=1 context:
expected NLL on those rows fell from 0.379829 to 0.378928, matching
the full conditional router. At 0.575 on high, loss fell from 1.253314
to 1.251301. Both moved-side tests passed for all three training orders.
At 0.46875 on low, the regression was smaller but not eliminated
(0.394151 versus 0.393033 for full conditional). Do not average it away.

For the four symmetric inner panels, two label strengths and three orders,
count each comparison separately. A win means at least 0.00005 nats per
row lower expected loss. Within tolerance means no more than 0.0001 nats
worse than width 1. Ties and smaller differences are not wins.

| Side confusion d | Step wins vs half | Half wins vs step | Step within tolerance | Half within tolerance |
| --- | ---: | ---: | ---: | ---: |
| 0 | 18/24 | 0/24 | 24/24 | 24/24 |
| 0.25 | 15/24 | 0/24 | 24/24 | 24/24 |
| 0.5 | 0/24 | 18/24 | 3/24 | 9/24 |

For example, at 0.46875/0.53125 with a strong context effect, the mean
expected token NLL across orders was:

| d | Original (1) | Half (0.5) | Step (0) |
| --- | ---: | ---: | ---: |
| 0 | 0.819944 | 0.819297 | 0.818140 |
| 0.25 | 0.821181 | 0.820938 | 0.820589 |
| 0.5 | 0.822417 | 0.822579 | 0.823039 |

As a descriptive check, the step and half losses cross at d between
0.3574 and 0.3584 in these three orders. This follows from the linear
loss mixture, not from observing an actual error rate. The crossing moves
with the panel. At 0.425/0.575 the step and half are identical.

With the original labels the half-width rule beat both the original and
a shared-fraction control by 0.00005 without worsening either side by
more than 0.0001 in 12/12 previous and 9/12 additional symmetric checks.
It missed all three mild checks at 0.49375/0.50625. Every arm retained
256/256 clean switches per context. This is a probability assignment
effect, not an increase in correct answers. Use an independent calibration
set representative of deployment to choose a width. These synthetic
results do not establish an optimum for a language model.
See [calibrating the center width](query_binding_width.md) for a shared
Rust, Python and WASM fit with a separate check split.
