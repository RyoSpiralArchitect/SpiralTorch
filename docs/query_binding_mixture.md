# Calibrating a mixture of two frozen binding curves

Use this when two [binding curves](query_binding_coordinates.md) are
available but you do not know which to trust on a new distribution.
Fit **one scalar for the calibration set**, not a separate selector per
token. The curves can still respond differently to each row. Neither the
decoder nor the curves are updated.

If a label-free input feature distinguishes regimes within the same
population, compare this baseline with a [two-endpoint router](query_binding_router.md).

## Python

Use the same frozen, **unscaled** binding matrix, reference scalar,
pair convention, feature extractor and pre-binding logits for both
curves. Use calibration labels separate from the examples used to fit
the curves. Reserve another split to evaluate the mixture.

```python
# A uses opposition, B uses source affinity. Both gains start with r.
# z and f are flat logits and features from the same pre-binding read.
t = blend.binding_source_affinities(n, z, pairs)
u = blend.fit_pair_binding_mix(
    n, z, labels, pairs, f, weights, A, B, second_coordinates=t,
)

# Recompute the coordinates on the current rows, including cached reads.
v = blend.binding_source_affinities(m, next_z, pairs)
out = blend.mixed_binding_logits(
    m, next_z, pairs, next_f, weights, A, B, u, second_coordinates=v,
)
```

Either curve may take its own optional coordinate array. The omitted
coordinate is opposition. Pass `first_coordinates=` or
`second_coordinates=` as appropriate, with one finite [0,1] value per
row. Use label-free coordinates available before applying the correction.
Store both gains, **both coordinate rules in order**, u, the pair layout
and model/map identity together. Shape and range checks do not prove
that two curves were trained on the same features.

## Rust and WASM

```rust
let t = blend.binding_source_affinities(n, z, pairs)?;
let u = blend.fit_pair_binding_mix(
    n, z, labels, pairs, f, weights, [a, b], [None, Some(&t)],
)?;
let v = blend.binding_source_affinities(m, next_z, pairs)?;
let out = blend.mixed_binding_logits(
    m, next_z, pairs, next_f, weights, [a, b], [None, Some(&v)], u,
)?;
```

```js
const t = blend.bindingSourceAffinities(n, z, pairs);
const u = blend.fitPairBindingMix(n, z, labels, pairs, f, weights, A, B, undefined, t);
const v = blend.bindingSourceAffinities(m, nextZ, pairs);
const out = blend.mixedBindingLogits(m, nextZ, pairs, nextF, weights, A, B, u, undefined, v);
```

A and B are three f64 gains each (Float64Array in JS). Their reference
values must match exactly. Coordinates are also Float64Array, labels and
pair IDs are Uint32Array, and logits, features and weights are Float32Array.
The weight u is a number. Both curves are validated even at the endpoints.

## Objective

Let gA and gB be the two row gains and d the per-item score shift
relative to the labeled item. Up to constants independent of u, the row
loss for pre-binding pair masses m is

```text
g(u) = (1-u) gA + u gB
L(u) = log sum_i m_i exp(gA d_i) exp(u (gB-gA) d_i)
```

The second derivative is the tilted variance of (gB-gA)d. Rust uses the
bounded convex line search on [0,1], with a limit of 131,072 row-pairs
for fitting. A flat objective returns zero. Inference computes one
binding score per row and normalizes the union once. This is a geometric
interpolation of the conditional item distributions, not an arithmetic
mean of probabilities. It preserves the within-item source odds and
total pair-union mass up to output rounding; it does not guarantee
unchanged top tokens.

## Synthetic comparison

Use the pinned inputs and report from the
[crossed comparison](query_binding_crossed.md#controlled-comparison).
The previous report provides the two sets of gains, not target predictions.

```bash
python bindings/st-py/tests/query_pair_mixture.py \
    cross.json "$cross_sha256" binding.json "$binding_sha256" \
    exposure.json "$exposure_sha256" crossed.json "$crossed_sha256" > mixture.json
```

A is the opposition curve fitted under uniform flips. B is the
affinity curve fitted under source-dependent flips. Both used left
symbols 0 and 2. Symbol 1 calibrates u and selects the lower-loss
single expert (hard choice); symbol 3 checks the frozen choices. They
are distinct switch pairs from earlier synthetic training records, not
unseen language data. The old map and reference used all families.

Each switch appears at affinities 0.25 and 0.75. Flip the item label
within the correct source with probability (1-q)/8 and (1+q)/8
respectively. The marginal flip probability stays 1/8. Only the labels
change between calibration conditions. The algorithms do not receive q.
Three parent orders, 32 copies to integrate the label law exactly,
18 fitted weights, no decoder passes. Means below are full-vocabulary
expected token NLL in nats on the check split.

| q | Mean weight of B | Hard choice | Fixed half | Fitted |
| ---: | ---: | ---: | ---: | ---: |
| -0.50 | 0.0000 | 0.851372 | 0.865595 | 0.851372 |
| 0.00 | 0.0133 | 0.851372 | 0.856798 | 0.851366 |
| 0.25 | 0.1705 | 0.851372 | 0.852400 | 0.850610 |
| 0.50 | 0.4640 | 0.850024 | 0.848002 | 0.847989 |
| 0.75 | 1.0000 | 0.841228 | 0.843604 | 0.841228 |
| 1.00 | 1.0000 | 0.832431 | 0.839205 | 0.832431 |

Averaged over the three preselected interior q values, the fitted
mixture beat both hard choice and fixed half by at least 1e-4 nats in
each order. This does not mean every cell improved. With affinities
changed to 0.35 and 0.65 on the same check examples, the interior mean
was 0.828058 versus 0.828896 for hard choice and 0.828697 for half.
All methods solved all clean switches. Compare methods within a panel:
the intervention itself changes the source contribution to token NLL.

This tests a single learned mixture between specialists trained with
different supervision. It neither isolates the value of geometry alone
nor demonstrates per-example expert selection or natural-language gains.
