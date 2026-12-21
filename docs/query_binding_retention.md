# Learning how much context to keep

Suppose a [pooled router and a context-specific router](query_binding_support.md)
were fitted with the same pair map, feature convention and two frozen curves.
They may disagree after the source distribution moves. Instead of assuming
that two equally distant rows need equal attenuation, use a small labeled
calibration batch to learn the fraction of that disagreement to retain.

## Two inputs, one correction

At the original route x, let b and f be the pooled and conditional weights
for the second curve. The new input y is a label-free **retention level**.
Each row has its own x and y in [0,1]. Fit just two fractions in [0,1]:

```text
s = (1 - y) s0 + y s1
u = (1 - s) b + s f
```

Zero keeps the pooled correction, not the unmodified model. One uses the
full conditional correction. On a row where b = f no retention value can
change the answer. The rule cannot extrapolate beyond either router.

For each mass term m exp(u d) in the [soft-label loss](query_binding_soft_targets.md),
Rust passes (m exp(b d), (f - b) d) to the same bounded convex solver.
The target probabilities are unchanged. A constant level fits one common
fraction and returns it twice. With binary levels this is a split fit;
intermediate levels couple the endpoints. This is not a second forward pass
or a second normalization. It does not update the decoder or refit the curves.

## Calibration and use

Example: use the continuous pre-binding source affinity t for the second
curve, but only its side of 0.5 for y. Use one fit per known context. Do not
derive a context from the answer. If context is missing, use the pooled
router directly. Freeze the curves, both routers, fractions, and functions
producing x and y before checking. In production, reserve separate inputs
for training, router calibration, retention calibration and evaluation.

```python
# Calibration rows only. p is the probability of the alternative token.
t = blend.binding_source_affinities(n, z, pairs)
levels = [float(v >= .5) for v in t]
keep = blend.fit_soft_pair_binding_retention(
    n, z, targets, alternatives, p, pairs, features, weights, A, B,
    route, pooled, conditional, levels, second_coordinates=t,
)

# New batch, no labels.
def predict(n, z, features, route):
    t = blend.binding_source_affinities(n, z, pairs)
    levels = [float(v >= .5) for v in t]
    u = blend.retained_binding_mix_weights(n, route, pooled, conditional, levels, keep)
    return blend.routed_binding_mix_logits(
        n, z, pairs, features, weights, A, B, u, [0., 1.], second_coordinates=t,
    )
```

Rust and WASM have the same two operations. As in Python, use the new
batch's count, route and levels in the second call. Pass u as a route with
identity endpoints [0,1] to [the mixer](query_binding_router.md).

```rust
let routers = [pooled, conditional];
let keep = blend.fit_soft_pair_binding_retention(
    n, z, targets, alternatives, p, pairs, features, weights,
    [a, b], [None, Some(t)], route, routers, levels,
)?;
let u = blend.retained_binding_mix_weights(next_n, next_route, routers, next_levels, keep)?;
```

```js
// Uint32Array IDs, Float32Array logits/features/weights, Float64Array controls.
const keep = blend.fitSoftPairBindingRetention(
    n, z, targets, alternatives, p, pairs, features, weights,
    A, B, route, pooled, conditional, levels, undefined, t
);
const u = blend.retainedBindingMixWeights(
    nextN, nextRoute, pooled, conditional, nextLevels, keep
);
```

## Synthetic check

Use the [factorial report](query_binding_soft_targets.md#paired-check)
and its four inputs. Run in an empty directory: the script creates
`retention-fits.json` exclusively before constructing any check panel.

```bash
python "$repo/bindings/st-py/tests/query_pair_retention.py" \
    cross.json "$cross_sha256" binding.json "$binding_sha256" \
    exposure.json "$exposure_sha256" crossed.json "$crossed_sha256" \
    factorial.json "$factorial_sha256" > retention.json
```

The check reuses a synthetic task, not a held-out language benchmark.
External context R is supplied. For each of three training orders, contexts
and noise laws are calibrated separately. Each fit uses 256 rows at both
0.375 and 0.625. The left symbol is 1, previously used to calibrate the
routers. Checking uses left symbol 3 and the same 256 underlying rows
across all panels. Only the pre-binding source odds vary across panels.
Compare within panels, not across them. Different orders are not new data.

**Opt-in only.** Expected token NLL (nats per row, lower is better)
under a mild context effect, averaged over orders. Common learns one
fraction per context, split learns two, and reversed exchanges the two
fractions at application time without changing the experts.

| Low / high | Q only | Full Q+R | Common | Split | Reversed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.25 / 0.75 | 0.846804 | 0.846301 | 0.846475 | 0.846602 | 0.846290 |
| 0.35 / 0.65 | 0.827384 | 0.827295 | 0.827231 | 0.827078 | 0.827484 |
| 0.325 / 0.675 | 0.830952 | 0.830760 | 0.830783 | 0.830698 | 0.830892 |
| 0.425 / 0.575 | 0.821107 | 0.821307 | 0.820896 | 0.820556 | 0.821692 |
| 0.25 / 0.575 | 0.804344 | 0.804350 | 0.803757 | 0.803770 | 0.804516 |
| 0.425 / 0.75 | 0.863567 | 0.863258 | 0.863615 | 0.863387 | 0.863467 |

At 0.35/0.65 split cleared the 0.0001 margin over both Q and full Q+R
in all three orders. Both Q groups improved over Q. It also beat common
and reversed by at least 0.00005 in all three orders there and 9 of 12
new comparisons. It lost to common at 0.25/0.575. At 0.425/0.75 it beat
both attribution controls but **lost to full Q+R**. The checks answer
different questions. In mild R=1 all three fits retained the entire
conditional displacement on the low side and none on the high side.

Do not apply these fractions indiscriminately. At the original anchors
only 3/9 checks preserved full Q+R loss within 0.000001 (balanced only).
For strong context off the anchors, 12/15 passed; at 0.425/0.75 the loss
increased by 0.000974 on average versus full. The balanced null preserved Q
in 18/18. Every arm retained all 256 clean switches per context and panel,
so this comparison shows a change in assigned probabilities, **not** more
correct answers, or improved GPT-2 performance.

To leave the original anchors unchanged while reusing these fractions,
see [anchored retention](query_binding_anchored.md).
