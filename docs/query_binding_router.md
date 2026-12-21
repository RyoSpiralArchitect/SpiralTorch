# Routing between two frozen binding curves

Use a [single mixture weight](query_binding_mixture.md) if the calibration
population is homogeneous. If a **label-free** signal available at prediction
time distinguishes two regimes, try a two-parameter router instead. It uses
the same frozen reference gain, unscaled binding map and pre-binding logits.
Neither expert nor the decoder is updated.

For supervision split between two candidate tokens, use the
[soft-target fit](query_binding_soft_targets.md) instead of copying rows.
The [paired check](query_binding_soft_targets.md#paired-check) separates
Q-specific calibration from the effect of an external context bit.

## What changes

At route value v, the weight of the second expert is
`u = (1-v) * u0 + v * u1`. Its two endpoints are learned jointly on calibration
labels. Mix the two gains, then normalize the pair union once. This preserves
its total probability and the source odds within each item, not necessarily
the top token. It is not a mixture of two output distributions.

There are **three different inputs** per row:

- The optional first coordinate controls the first expert (default: opposition).
- The optional second coordinate controls the second expert (here: source affinity).
- The required route selects the mixture weight. It need not equal either coordinate.

All supplied coordinates and both endpoints must be finite and in [0,1].
The fit minimizes token CE over the unit square. Relative to the target, a
pair term with mass m and score difference d contributes
`m * exp(A*d) * exp(u*(B-A)*d)` to the normalizer, with row gains A and B.
The log sum is convex in the two endpoints. The Rust solver minimizes one
coordinate for each value of the other using bounded derivative searches.
If the route spans at most 1e-6 on rows with nonzero tilted score differences,
the fit returns the scalar solution twice. A flat objective returns (0,0).

## Calibrate and apply

Keep expert training, router calibration and final checks separate, including
entire groups of prompt variants. Here `v` and `next_v` come from the same
fixed feature rule. Recompute that rule and the expert coordinates on each
new batch, including cached reads. Store the rule and any prototypes with
the endpoints, ordered curves, coordinate definitions and model/map identity.
An inverted route or a label-derived feature can pass all shape checks.

```python
t = blend.binding_source_affinities(n, z, pairs)
ends = blend.fit_pair_binding_router(
    n, z, labels, pairs, f, weights, A, B, v, second_coordinates=t,
)
s = blend.binding_source_affinities(m, next_z, pairs)
out = blend.routed_binding_mix_logits(
    m, next_z, pairs, next_f, weights, A, B, next_v, ends, second_coordinates=s,
)
```

```rust
let t = blend.binding_source_affinities(n, z, pairs)?;
let ends = blend.fit_pair_binding_router(
    n, z, labels, pairs, f, weights, [a, b], [None, Some(&t)], v,
)?;
let s = blend.binding_source_affinities(m, next_z, pairs)?;
let out = blend.routed_binding_mix_logits(
    m, next_z, pairs, next_f, weights, [a, b], [None, Some(&s)], next_v, ends,
)?;
```

```js
// A, B, v, nextV and ends are Float64Array; pairs and labels are Uint32Array.
const t = blend.bindingSourceAffinities(n, z, pairs);
const ends = blend.fitPairBindingRouter(
    n, z, labels, pairs, f, weights, A, B, v, undefined, t
);
const s = blend.bindingSourceAffinities(m, nextZ, pairs);
const out = blend.routedBindingMixLogits(
    m, nextZ, pairs, nextF, weights, A, B, nextV, ends, undefined, s
);
```

## Offline synthetic control

Use the four pinned inputs from the [scalar comparison](query_binding_mixture.md#synthetic-comparison).

```bash
python bindings/st-py/tests/query_pair_router.py \
    cross.json "$cross_sha256" binding.json "$binding_sha256" \
    exposure.json "$exposure_sha256" crossed.json "$crossed_sha256" > router.json
```

The two cue Q prototypes come from left symbols 0 and 2. Route by squared
distance to the first prototype divided by the sum of squared distances to
both. Only two distinct Q vectors occur here: this is a **binary** test.
Symbol 1 calibrates; symbol 3 checks. The parents already saw this artificial
training series. No new decoder forward or backward calls are required.

Cross each row with low and high source affinity. Within the correct source
the label changes item with probabilities (1-q)/8 and (1+q)/8 respectively.
In the linked condition q is 0 for the first cue and 1 for the second; in
the reversed condition the assignment is inverted. The null has q=0.5 for
both. All three have identical marginal corruption, including within each
affinity level. Sixteen label copies represent these probabilities exactly.
Compare the scalar fit, an equal-capacity router fitted using a balanced
unrelated input bit, the Q router and the same Q router applied backwards.

Expected token NLL (nats per row, lower is better), mean over three orders
on the matched panel with affinities 0.25 and 0.75:

| Assignment | Scalar | Balanced bit | Q route | Q swapped |
| --- | ---: | ---: | ---: | ---: |
| Linked | 0.843897 | 0.843897 | 0.841303 | 0.850602 |
| Reversed | 0.850065 | 0.850065 | 0.842320 | 0.865189 |
| Null | 0.847989 | 0.847989 | 0.846804 | 0.851609 |

**Six of nine checks passed.** For linked and reversed assignments the
weight contrast had the predicted sign and magnitude at least 0.25. The Q
router beat all three comparators by at least 0.0001 nats per order without
losing a clean switch. All three null checks **failed**: the absolute
difference from scalar exceeded the 0.0001 tolerance. At shifted affinities
0.35 and 0.65 the same six checks passed and the same three failed. Every
method got all 256 clean switches per panel right.

Post hoc, even under the null the mean calibration loss derivative at the
scalar optimum was -0.00635 for cue 0 and +0.00635 for cue 1. They cancel
when pooled. Both had nonidentical gains on 37.5% of rows, but mean absolute
gain gaps were 0.01183 and 0.02444. Equal label noise is not equal readout
sensitivity. The router can correct a pre-existing cue asymmetry; this
comparison does **not** isolate noise detection or establish a language
quality improvement. Keep a scalar baseline and check both cue groups before
deploying an input-dependent rule.
