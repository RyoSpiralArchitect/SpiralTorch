# Separating opposition from control direction

The [binding curve](query_binding_curve.md) used the same number twice:
opposition **a** determines both the size of the correction and which
control to trust. Fixing a fixes the direction of the two training
derivatives. Scaling the binding map can change their magnitude without
revealing a new direction.

The opt-in coordinate **t** breaks that coupling:

```text
a = max(0, -sign(r) c)
g = (1-a) r + a ((1-t) low + t high)
u = a sd_p(d) [1-t, t]
```

The [information factors](query_binding_design.md) u use the same
coordinate as the fit. For fixed per-row t, the logit displacement is
still affine in the two free gains. The existing convex fit, pair-mass
normalization and invariance of the odds inside each pair still apply.
The scalar r still governs every agreement row. Omit t to use a in all
three operations. If informative opposing rows have a t span of at most
1e-6 the fit ties the two controls to a single endpoint.

## A coordinate from the two sources

Given the logits after source adjustment but before binding, normalize
the probabilities **only over the union of the disjoint token pairs**.
For probabilities p and q within each pair (not separately normalized),
use the Bhattacharyya affinity to the source-swapped distribution:

```text
t = sum_pairs 2 sqrt(p q)
```

The score is 1 when the two sources tie within every pair. It tends
toward zero when one source dominates within each pair, even if a
different source wins for each item. Pair order and source orientation
do not matter. Unlike opposition, this coordinate can change while
each item's total mass stays fixed. It is not a probability that the
model is correct.

To vary this coordinate while keeping item masses fixed, see the
[controlled source intervention](query_binding_crossed.md). Ordinary
training and inference need only the measurement, not the intervention.

## Python

```python
# Frozen unscaled map B and scalar r, training logits before binding.
t = blend.binding_source_affinities(n, train_z, pairs)
gains = blend.fit_pair_binding_curve(
    n, train_z, labels, pairs, train_f, B, reference_gain=r, coordinates=t,
)
# Compute fresh coordinates on each request, including cached suffixes.
u = blend.binding_source_affinities(m, next_z, pairs)
out = blend.curved_binding_logits(
    m, next_z, pairs, next_f, B, gains, coordinates=u,
)
```

For grouped selection, pass `coordinates=t` to `binding_curve_factors`
on the known rows, then do the same for the candidate pool using its
own coordinates. Select complete groups as usual. A custom geometry
can supply any **frozen, label-free** real t per row in [0,1]. It must
be available before the correction, not calculated from the output
or by looking at which candidate was right. The fit does not
differentiate through t.

## Rust and WASM

```rust
let t = blend.binding_source_affinities(n, train_z, pairs)?;
let factors = blend.binding_curve_factors_on(
    n, train_z, pairs, train_f, weights, r, Some(&t),
)?;
let gains = blend.fit_pair_binding_curve_on(
    n, train_z, labels, pairs, train_f, weights, Some(r), Some(&t),
)?;
let u = blend.binding_source_affinities(m, next_z, pairs)?;
let out = blend.curved_binding_logits_on(
    m, next_z, pairs, next_f, weights, gains, Some(&u),
)?;
```

```js
const t = blend.bindingSourceAffinities(n, trainZ, pairs);
const factors = blend.bindingCurveFactors(n, trainZ, pairs, trainF, weights, r, t);
const gains = blend.fitPairBindingCurve(n, trainZ, labels, pairs, trainF, weights, r, t);
const u = blend.bindingSourceAffinities(m, nextZ, pairs);
const out = blend.curvedBindingLogits(m, nextZ, pairs, nextF, weights, gains, u);
```

Use Float64Array for coordinates and gains in JS. To estimate the
scalar during fitting, use `None` in Rust, omit `reference_gain` in
Python, or pass `undefined` for r in JS. A fixed reference is needed
for comparing information across pools.

**Save the coordinate rule with the gains**, as well as the map, pair
order and decoder identity. Three gain values alone do not identify
the routing rule. Omitting coordinates at inference after fitting with
affinity silently changes the readout back to opposition.

## What the artificial control shows

At a fixed item ratio of 1:3, score shifts (+2,-2) and r = ln(3)/4,
opposition is 1/2. With near-zero and unit affinity, prescribe the
first item as the label on respectively 1/4 and 3/4 of training rows.
The default ties both controls at r. Affinity recovers low = -r and
high = 3r to within 1e-6. When both fractions are 1/2 the extra
coordinate gives no improvement.

At two intermediate affinities (0.2 and 0.8), set the target item
probability to sigmoid((2t-1) ln(3)). The Python test checks the
ordering for learned gains. A separate replay with the analytic gains
gives mean **item** cross-entropy 0.641648 nats with the correct axis,
0.693147 with the default fit, and 0.851360 with the coordinates
reversed. This is an identification test: the relationship was imposed,
not discovered in natural text. It is not a full-vocabulary benchmark.
