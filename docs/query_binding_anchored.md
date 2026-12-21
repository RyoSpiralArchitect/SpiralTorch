# Anchored retention for inward shifts

Use this opt-in control when a conditional router was calibrated at two
outer source affinities, but the measured affinity can move inward.
[Ordinary retention](query_binding_retention.md) can also change the
untouched side. Anchored retention leaves it alone, row by row. No batch
statistics, targets or new decoder pass are needed at application time.

## Definition

Choose four ordered knots in [0,1] **before** checking:

- L,H are the low and high affinities at the original router calibration.
- l,h are inner affinities used to learn the two retention fractions a,b.
- Pass the knots in increasing order `[L, l, h, H]`, not grouped by fit.

At these knots the fractions of the conditional displacement are
`[1, a, b, 1]`. Each knot has a flat region of radius 0.000001 to absorb
small changes from f32 source logits. Overlapping or touching plateaus are
invalid. By default, between adjacent plateaus interpolate linearly from the right
edge of one to the left edge of the next. Outside the outer knots keep
the full conditional router. This avoids extrapolation of the correction;
it does **not** make the original router reliable outside its support.
To keep the two inner regions separate for longer, set the optional
[center width](query_binding_transition.md). The two outer ramps stay fixed.

The route x and the measured pre-binding coordinate t are different inputs.
For each row, let B and F be the pooled and conditional router weights at x.
Return (1-s)B + sF, where s is the fraction at t. Feed this to the existing
mixer as a route with identity endpoints. Do not mix the resulting logits
a second time. Missing context is not a shift: use the pooled router instead.

## Using a frozen fit

Use the same expert curves, cue rule, pair map and affinity definition
throughout. Save the four knots alongside the two router fits and the
per-context fractions returned by `fit_soft_pair_binding_retention`.
In this example the second curve also uses t. Do not threshold t to
the binary level used when fitting the fractions.

```python
knots = [.25, .375, .625, .75]
t = blend.binding_source_affinities(n, z, pairs)
u = blend.anchored_binding_mix_weights(n, route, pooled, conditional, t, knots, keep)
scores = blend.routed_binding_mix_logits(
    n, z, pairs, features, weights, A, B, u, [0., 1.], second_coordinates=t,
)
```

```rust
let t = blend.binding_source_affinities(n, z, pairs)?;
let u = blend.anchored_binding_mix_weights(
    n, route, [pooled, conditional], &t, [0.25, 0.375, 0.625, 0.75], keep,
)?;
let scores = blend.routed_binding_mix_logits(
    n, z, pairs, features, weights, [a, b], [None, Some(&t)], &u, [0., 1.],
)?;
```

```js
// All array inputs to anchoredBindingMixWeights are Float64Array.
const t = blend.bindingSourceAffinities(n, z, pairs);
const knots = Float64Array.of(.25, .375, .625, .75);
const u = blend.anchoredBindingMixWeights(n, route, pooled, conditional, t, knots, keep);
const scores = blend.routedBindingMixLogits(
    n, z, pairs, features, weights, A, B, u, Float64Array.of(0, 1), undefined, t
);
```

## Controlled check

Use the five [retention inputs](query_binding_retention.md#synthetic-check)
plus the snapshot made **before** checking, not the retention output report.
The script checks their hashes and lineage. No new fractions are fitted.

```bash
python "$repo/bindings/st-py/tests/query_pair_anchored.py" \
    cross.json "$cross_sha256" binding.json "$binding_sha256" \
    exposure.json "$exposure_sha256" crossed.json "$crossed_sha256" \
    factorial.json "$factorial_sha256" retention-fits.json "$fits_sha256" > anchored.json
```

This reuses 256 synthetic rows and the same three training orders across
all panels. Each panel presents each row twice with controlled source odds.
The two contexts are supplied externally; no language prompts are used.

### What changed

Expected token NLL (nats per row, lower is better) for the mild context
effect, averaged over orders. Full uses the conditional Q+R router. Hard
split uses the earlier binary low/high rule. Common uses one fitted
fraction per context inside the same anchored envelope. Compare methods
within each row only.

| Low / high | Q only | Full | Hard split | Common | Anchored |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.25 / 0.75 | 0.846804 | 0.846301 | 0.846602 | 0.846301 | 0.846301 |
| 0.35 / 0.65 | 0.827384 | 0.827295 | 0.827078 | 0.827217 | 0.827113 |
| 0.375 / 0.625 | 0.824579 | 0.824589 | 0.824204 | 0.824423 | 0.824204 |
| 0.425 / 0.75 | 0.863567 | 0.863258 | 0.863387 | 0.863433 | 0.863215 |
| 0.25 / 0.575 | 0.804344 | 0.804350 | 0.803770 | 0.803764 | 0.803834 |
| 0.46875 / 0.53125 | 0.820280 | 0.820635 | 0.819539 | 0.819969 | 0.820086 |

At the original anchors all 9 checks retained the full router, up from
3/9 for hard split. All 432 protected half-panels (including controls)
matched full logits byte for byte. At the two inner knots all 36 half-panels
matched hard split. At 0.35/0.65 all three orders still improved on both Q
and full by at least 0.0001, with both cue groups better than Q. This
**did not beat hard split** there. The balanced null preserved Q in 36/36.
Every arm already scored 256/256 clean switches per context and panel.

On the four additional inward shifts (0.3125/0.6875, 0.46875/0.53125,
0.35/0.75, 0.25/0.65), only 3/12 mild checks beat both anchored common
and reversed by 0.00005. The one-sided test required a gain of 0.00005
over hard split and at most 0.0001 regression versus full. It passed
3/12 old and 9/12 new comparisons, counting both noise strengths.

**Inspect each side.** With strong context and R=1 at 0.425/0.575,
gain over full was -0.000901 on low and +0.009056 on high. Their mean
(+0.004078) hides the low-side regression. In this context the frozen
fractions were [1,0]. Linear interpolation retains about 0.8 on low and
0.2 on high, not the original 1 and 0. Preserving untouched rows does
not guarantee better scores on moved rows. This control is not a default
or evidence of higher language-model accuracy.
