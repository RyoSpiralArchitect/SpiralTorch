# Two-target supervision for the binding router

Use this when training supervision is a distribution over **two tokens per
row**. Instead of making repeated copies of a logit matrix, provide the primary
token, an alternative token and its probability p. The objective assigns
probability 1-p to the primary token. These probabilities are supervision,
**not** the feature used to choose an expert at inference time.

This fits the same two endpoints as the [hard-label router](query_binding_router.md).
Keep the same ordered pairs, two frozen curves with the same reference gain,
unscaled matrix and feature extractor. Use a separate calibration split.
A fixed coordinate for every row produces a scalar fit repeated twice.

## API

In each example, `route` is available without reading any target. The optional
second coordinate controls expert B and is computed from the pre-binding logits.

```python
t = blend.binding_source_affinities(n, z, pairs)
ends = blend.fit_soft_pair_binding_router(
    n, z, targets, alternatives, probabilities,
    pairs, features, weights, A, B, route, second_coordinates=t,
)
# No labels or probabilities are needed for a new batch.
s = blend.binding_source_affinities(m, next_z, pairs)
out = blend.routed_binding_mix_logits(
    m, next_z, pairs, next_features, weights, A, B, next_route, ends,
    second_coordinates=s,
)
```

```rust
let t = blend.binding_source_affinities(n, z, pairs)?;
let ends = blend.fit_soft_pair_binding_router(
    n, z, targets, alternatives, probabilities, pairs, features, weights,
    [a, b], [None, Some(&t)], route,
)?;
```

```js
// targets, alternatives, pairs: Uint32Array
// probabilities, A, B, route, t, ends: Float64Array
// z, features, weights: Float32Array
const t = blend.bindingSourceAffinities(n, z, pairs);
const ends = blend.fitSoftPairBindingRouter(
    n, z, targets, alternatives, probabilities, pairs, features, weights,
    A, B, route, undefined, t
);
```

Supply one target, alternative and finite probability in [0,1] per row.
Both tokens must belong to the pair union, even if one has zero probability.
If both name the same item, changing their relative weight cannot affect the
fit: the correction preserves source odds within an item. Use
`fit_pair_binding_router` for one target per row.

## Why this works

For a fixed row, let u denote the weight of the second curve. After absorbing
the first curve into masses m, let d be the slope of each item's score with
respect to u, relative to the primary item. Up to constants independent of u,
the expected token loss is

```text
log sum_j m_j exp(u d_j) - p u d_alt
= log sum_j m_j exp(u (d_j - p d_alt)).
```

Rust subtracts one offset per row and uses the existing convex solver. There
is no label sampling or replication. With a binary route, each row depends
on exactly one endpoint, so two independent bounded searches suffice. For
intermediate route values the solver still minimizes the two coordinates
jointly. This shortcut does not discretize continuous inputs.

## Paired check

The earlier [cue-only comparison](query_binding_router.md#offline-synthetic-control)
found that the two Q groups needed different corrections even when the error
law was the same. To separate this effect from adaptation, cross **each stored
row** with both values of an extra context bit R. The bit is supplied, not
inferred from Q. No decoder or QKV weights are updated.

```bash
python bindings/st-py/tests/query_pair_factorial.py \
    cross.json "$cross_sha256" binding.json "$binding_sha256" \
    exposure.json "$exposure_sha256" crossed.json "$crossed_sha256" > factorial.json
```

Use the same pinned arrays and splits as the earlier comparison. Within the
correct source, the alternative item has probability (1-q)/8 at low source
affinity and (1+q)/8 at high affinity. In the strong setting, q is 0 or 1
by R; in the mild setting, 1/3 or 2/3. In the balanced control invert the
strong assignment on half of the switch groups using a separate input bit.
Averaging over R yields q=1/2 for **each** row in all three settings.

Fit a global scalar, Q-only endpoints, a scalar per R, and Q endpoints per R.
For the last two, the caller chooses the saved parameters for the observed R.
The swapped control uses the opposite R at application only. No checking
labels are used to choose parameters. The following numbers are mean expected
token NLL in nats across three orders at the calibration affinities 0.25/0.75
on a different item combination. Lower is better.

| Condition | Global | Q only | R only | Q and R | R swapped |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strong | 0.847989 | 0.846804 | 0.841898 | 0.841811 | 0.858396 |
| Mild | 0.847989 | 0.846804 | 0.847066 | 0.846301 | 0.848483 |
| Balanced | 0.847989 | 0.846804 | 0.847989 | 0.846804 | 0.846804 |

All nine matched checks passed. In both signal conditions the joint router
beat Q-only and the swapped control by at least 0.0001 nats per order, improved
both Q groups and lost no clean switch. In the balanced control the fitted
Q endpoints and risk were identical for both values of R. The strong result
mostly comes from R: the extra mean gain of Q over R-only was just 0.000087.

**Changing the affinities to 0.35/0.65 broke all three mild checks.**
The mean joint improvement over Q-only was only 0.000090 and the first Q
group regressed in every order. Strong and balanced passed (six of nine).
Every method already solved all clean switches. This is a calibration test
using previously exposed synthetic examples, not evidence that a model can
discover R or improve language accuracy.

An [experimental two-anchor support rule](query_binding_support.md) tests
whether attenuating just the contextual displacement repairs this failure.
It missed the predeclared margin and is not enabled by default.

On these inputs the pooled soft and 16-copy hard fits returned identical
endpoints for all three orders. On one CPU core the Python calls took
57.8-58.5 ms versus 913.8-921.4 ms respectively (one invocation per method
and order, unoptimized native build, prepared Python lists, conversion
included). This measures avoiding 16-fold input duplication, not decoder
speed or a comparison to other frameworks.
