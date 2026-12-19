# Going beyond the two binding experts

[Routing by item spread](query_binding_spread.md) can move a row from
one expert to the other, but not past them. If both assign a higher
score to the same wrong token, the log-odds gap stays negative throughout
that segment. A lift extends the segment **in gain space**, before the
pair union is normalized. It does not modify the features or the decoder.

## What changes

Let `route[i]` be the final weight of the second expert, not a feature
that still needs to pass through a router. The frozen gain is
`g = (1-route[i])*first_gain + route[i]*second_gain`. For an exposure
`e` and a shared fraction `u`, Rust applies

```text
new_gain = (1 - u*e)*g + u*e
```

Both controls are in [0,1]. This moves toward **positive** unit gain,
not necessarily toward a larger absolute gain. It may cross zero on a
negatively oriented map. Use only if that direction makes sense. A row
with zero exposure stays on the frozen route. This is not a guard
against changing a correct winner on other rows.

The unnormalized pair scores change by the new gain times the original
map score and each pair's support. Both members receive the same shift.
One normalization preserves the mass of the pair union; the within-pair
odds and tokens outside the union are unchanged up to float rounding.
No amount of lift can help with a zero map score, identical support
across items, or a mistake *within* a pair.

## Calibration and inference

On separate calibration rows, `fit_soft_pair_binding_lift` minimizes the
soft token cross-entropy over one scalar in [0,1]. The row logits are
affine in that scalar before normalization, so the second derivative is
a sum of nonnegative slope variances. The API returns the fraction and
the mean calibration loss saved in nats/token relative to the frozen
route. If the saving is at most 1e-12 it returns two zeros. A positive
calibration saving does not guarantee improvement on other rows.

In this example, a small observed spread allows more correction. Set
`span` from calibration spreads only, and reuse it unchanged. The two
bounds must be distinct with a representable midpoint. For a constant
spread, use a fixed exposure instead of fitting a scale on test inputs.
Here the first expert uses opposition, the second source affinity.

```python
def controls(n, logits, features, route, span):
    s = blend.binding_item_spreads(n, pairs, features)
    e = blend.signed_binding_path_mix_weights(
        n, [0.] * n, [1.] * n, s, span, [1., 0.],
    )
    t = blend.binding_source_affinities(n, logits, pairs)
    return (pairs, features, weights, first, second, route, e), t

args, t = controls(n, z, features, route, span)
u, saved = blend.fit_soft_pair_binding_lift(
    n, z, targets, alternatives, probabilities, *args, second_coordinates=t,
)

# Recompute only label-free controls for the new batch.
args, t = controls(m, fresh_z, fresh_features, fresh_route, span)
out = blend.lifted_binding_mix_logits(
    m, fresh_z, *args, u, second_coordinates=t,
)
```

The same methods on Rust's `QueryGeometryBlend` take `[first, second]`
and `[None, Some(&t)]` before the route and exposure slices. In WASM use
`fitSoftPairBindingLift` and `liftedBindingMixLogits`, with the same
argument order as Python and trailing `undefined, t` for the two axes.
Use Uint32Array for IDs, Float32Array for logits, features and the map,
Float64Array for curves, probabilities, route, exposure and axes, and
a number for the fitted fraction.

## Synthetic comparison

The [comparison harness](../bindings/st-py/tests/query_pair_lift.py)
uses saved features from a one-layer, width-24 synthetic decoder.
It fits two fractions per profile on 4,096 rows: one for a descending
exposure based on observed spread, one for uniform exposure. It tests
both, the original route, and the original fitted fraction with reversed
exposure. There are three orders, two supplied label laws, two supplied
contexts and four supplied confusion levels (48 profiles). Each check
multiplier reuses the same 128 switches at eight affinity levels per
profile. The interventions are on projected values, not on model weights.

Mean **control minus lift**, in nats/token. Positive favors lift.

| Multiplier | Original route | Uniform lift | Reversed exposure |
| --- | ---: | ---: | ---: |
| 0.625 | -0.030698 | -0.024118 | -0.031951 |
| 0.78125 | -0.031865 | 0.011747 | 0.036041 |
| 0.96875 | 0.000000 | 0.082914 | 0.209116 |
| Three new multipliers | -0.020854 | 0.023514 | 0.071069 |
| 0.609375 (previously observed) | -0.027337 | -0.024623 | -0.029889 |

**The primary test failed.** At 0.625 the lift recovered 384 repeated
switch decisions (48,768 to 49,152 correct, none lost), but worsened
soft token loss in all 48 profiles. At 0.96875 all 98,304 output rows
matched the original exactly. The separate comparison against uniform
and reversed exposure passed on average over the new multipliers.
Uniform lift also recovered all 384 decisions; the spread gate's
advantage over it came from avoiding excess correction on stronger
inputs. Compared with doing nothing, neither is a default upgrade.

At the previously observed multiplier the original reads matched the
old archive and lift recovered all 388 misses, including the 384 beyond
both curves. Both weak panels concentrate the recoveries on the same
four underlying switches. These counts are not independent samples.

**Post hoc only:** on the new weak panel, the 768 rows whose winning
token changed saved 0.273469 nats/token on average. The other 97,536
rows cost 0.033093 extra each. Keeping the original distribution whenever
the winner did not change would have saved 0.002136 nats/token overall.
That rule was identified after seeing the results, not validated on a
new panel. In particular, it does not prevent a correct-to-wrong flip.
No language evaluation or decoder training is implied.

The [switch gate](query_switch_gate.md) tests that post hoc rule against
a calibrated threshold, including cases with misleading item evidence.
