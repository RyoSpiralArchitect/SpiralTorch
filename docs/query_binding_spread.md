# Routing by observed item spread

The [strength test](query_binding_strength.md) found cases where neither
end of a narrow routing interval could change the winning item. Instead
of adjusting the slope inside that interval, learn how far to move from
the current route to a single expert. Use **observed** item support,
not the intervention multiplier or the answer.

## What the coordinate measures

Each feature row contains two query vectors followed by one signed
projected value per answer pair. For those final values only, Rust
computes `s = (max(v) - min(v)) / 2` in double precision. This is the
largest difference the projected values can contribute to an item
log-odds gap, before the binding score and gain, divided by two.
It is in [0, 1], independent of batch neighbors, pair order and which
slot is called left. A single pair, or constant support, gives zero.
This measures separation, not confidence: one outlier can dominate it.

Use the same disjoint token pairs and row layout as the binding read.
The method validates pair IDs, shape, finite values and query norms.
It needs no logits, labels, decoder replay or learned binding map.

```rust
let s = blend.binding_item_spreads(rows, pairs, features)?;
let s_cached = blend.binding_item_spreads(1, pairs, &ctx.pair_binding_features(pairs, slots)?)?;
```

```js
const s = blend.bindingItemSpreads(batch, pairs, bindingFeatures);
// Uint32Array IDs, Float32Array features, Float64Array result.
```

## Fit and reuse

In Python, assume `first` is the opposition curve and `second` the
source-affinity curve. `start` is one frozen mixture weight per row,
as in the [focused path](query_binding_focus.md). For each row the far
endpoint is 1, i.e. pure second expert. Keep the actual source affinity
`t` as the second curve's coordinate. Item spread only selects the
amount of movement between these two routes.

```python
def calibrate(blend, n, z, features, start, targets, alternatives, probabilities):
    s = blend.binding_item_spreads(n, pairs, features)
    t = blend.binding_source_affinities(n, z, pairs)
    span = [min(s), max(s)]
    if not span[0] < sum(span) / 2 < span[1]:
        # A constant coordinate cannot identify two separate fractions.
        span = [0., 1.]
    weak, strong, gain = blend.fit_soft_pair_binding_signed_path(
        n, z, targets, alternatives, probabilities, pairs, features, weights,
        first, second, start, [1.] * n, s, span, second_coordinates=t,
    )
    return span, [weak, strong], gain


def apply(blend, n, z, features, start, span, fractions):
    s = blend.binding_item_spreads(n, pairs, features)
    t = blend.binding_source_affinities(n, z, pairs)
    route = blend.signed_binding_path_mix_weights(
        n, start, [1.] * n, s, span, fractions,
    )
    return blend.routed_binding_mix_logits(
        n, z, pairs, features, weights, first, second, route, [0., 1.],
        second_coordinates=t,
    )
```

Persist the calibration bounds and fractions with the frozen curves and
starting policy. For fresh rows recompute `start` without labels. Do
not recompute the bounds on the inference batch. The signed path clips
out-of-range positions to the nearest endpoint, so a one-row cached
read uses the same rule as a batch. For a cached read, supply
`ctx.next_logits()` and `ctx.pair_binding_features(pairs, slots)`.

The gain is the mean calibration loss saved over the starting route,
not a guarantee about new inputs. If the spread does not vary on
informative rows the signed solver retains a single fitted fraction.
All routing is opt-in. No defaults or checkpoint formats change.

## Synthetic comparison

[query_pair_spread.py](../bindings/st-py/tests/query_pair_spread.py)
takes the first six file/digest pairs from the strength comparison, then
its `strength-fits.json` and SHA-256, not its check outputs. Run in an
empty output directory. It writes `spread-fits.json` before checking
any rows, then prints the report on stdout. The previous continuous
profile defines the starting route. This experiment fits only readout
fractions, not decoder weights.

* Calibrate on left symbol 1, four affinity panels and two item-support
  multipliers, 0.6875 and 0.984375. The measured bounds were about
  0.667 and 0.955. A constant fraction and two endpoint fractions use
  the same 4,096 rows per profile.
* Check symbol 0 on four different affinity panels, two intermediate
  multipliers and one below the calibration range. The reversed control
  swaps the learned fractions, not the labels or the order of the rows.
* Average the panels within each of 48 profiles (three training orders,
  two label laws, two supplied contexts and four supplied confusion
  levels). The 128 underlying switches repeat. Only the interventions
  are new; previously trained parts have seen the symbols.

Mean **control minus spread** in nats per token. Positive favors spread.

| Multiplier | Starting route | Always source | Constant fit | Reversed |
| --- | ---: | ---: | ---: | ---: |
| 0.796875 | 0.004560 | -0.000100 | 0.000134 | 0.001118 |
| 0.953125 | -0.000479 | 0.010450 | 0.003697 | 0.008768 |
| Both intermediate | 0.002040 | 0.005175 | 0.001915 | 0.004943 |
| 0.609375 | 0.017962 | -0.000018 | 0.007082 | 0.017962 |

The intermediate mean beat the constant and reversed controls by more
than 1e-6 in aggregate and improved in all three orders. All methods
got all 98,304 intermediate clean switch decisions right. Against the
constant fit, 42 profiles improved and six regressed. At 0.953125 the
original starting route was better on average in **all 48 profiles**.

At 0.609375 the starting route got 47,272/49,152 correct. Spread regained
1,492 decisions without losing any, reaching 48,764. Always taking the
source curve got four more right. These are counts of repeated decisions,
not independent examples.

### What was actually learned?

All 48 fits assigned more of the source expert to weaker item support.
But 45 learned exactly `[1, 0]`. In a post hoc F64 comparison with this
fixed descending line using the same bounds, learning the two fractions
saved only about 0.0000094 nats per token in the intermediate range and
lost four decisions below it. The evidence favors conditioning on spread,
not a general need to learn the endpoints.

Of the remaining 388 misses, 384 were impossible even with an arbitrary
mixture of the two frozen curves: the same competing token won at both
ends (see the [affine gap test](query_binding_strength.md#why-changing-the-direction-cannot-fix-every-error)).
They involved just four underlying switches. This is a reason to study
the experts themselves rather than further tuning the mixing slope.
The synthetic spread here is proportional to the imposed attenuation;
it has not been validated as a reliability signal on language data.

The [bounded gain lift](query_binding_lift.md) tests whether the frozen
mixture can be extended without changing rows with high item spread.
