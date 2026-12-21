# Attenuating the conditional part of a binding router

Start with two [binding routers](query_binding_router.md) trained with the
same pre-binding reads, matrix, curves, route rule and pair convention:

- `pooled` is fitted across contexts, not across the two route endpoints.
- `conditional` is fitted for the context supplied with this request.

Each has two weights for the second curve. Neither is a probability over
contexts. A context that is not available at inference should not be used
to choose parameters. Use the pooled router alone in that case.

## Rule and limitations

Use this **only for two distinct calibration modes** on a scalar coordinate
in [0,1]. For example, the two modes can be source affinities observed with
a fixed probe. The ordered anchors L,H must be more than 1e-6 apart. They
are not a minimum and maximum describing a continuously covered interval.
For each row with route x and observed coordinate t, form:

```text
s = max(0, 1 - 2 min(|t - L|, |t - H|) / (H - L))
base = (1 - x) pooled[0] + x pooled[1]
full = (1 - x) conditional[0] + x conditional[1]
u = (1 - s) base + s full
```

At an anchor, keep the full conditional adjustment. Halfway between anchors
or more than half a gap beyond either one, keep only the pooled adjustment.
This does not turn off binding. It is a compact-support heuristic, **not**
a confidence estimate or a guarantee of lower loss. It cannot detect drift
in the mapping from context to labels. The rule uses no batch statistics.

## Use

Compute the affinity before binding. Store the two anchors and both fits
with the rest of the [calibration state](query_binding_soft_targets.md).
Use the returned per-row weights as a route with identity endpoints [0,1].
This applies a single correction, not two successive normalizations. In this
example t also drives the second expert, which is not required in general.

```python
t = blend.binding_source_affinities(n, z, pairs)
u = blend.supported_binding_mix_weights(n, route, pooled, conditional, t, anchors)
scores = blend.routed_binding_mix_logits(
    n, z, pairs, features, weights, A, B, u, [0., 1.], second_coordinates=t,
)
```

```rust
let t = blend.binding_source_affinities(n, z, pairs)?;
let u = blend.supported_binding_mix_weights(n, route, pooled, conditional, &t, anchors)?;
let scores = blend.routed_binding_mix_logits(
    n, z, pairs, features, weights, [a, b], [None, Some(&t)], &u, [0., 1.],
)?;
```

```js
// All five array arguments to supportedBindingMixWeights are Float64Array.
const t = blend.bindingSourceAffinities(n, z, pairs);
const u = blend.supportedBindingMixWeights(n, route, pooled, conditional, t, anchors);
const scores = blend.routedBindingMixLogits(
    n, z, pairs, features, weights, A, B, u, Float64Array.of(0, 1), undefined, t
);
```

## Frozen comparison

Use the [paired check](query_binding_soft_targets.md#paired-check) report and
its four original inputs. This does not refit either router.

```bash
python bindings/st-py/tests/query_pair_support.py \
    cross.json "$cross_sha256" binding.json "$binding_sha256" \
    exposure.json "$exposure_sha256" crossed.json "$crossed_sha256" \
    factorial.json "$factorial_sha256" > support.json
```

**Experimental only: the proposed repair failed in all three orders.**
This artificial check uses the same rows at different source affinities.
The external context bit is supplied, not inferred. The two anchors are 0.25
and 0.75. The mild condition means a small change in the item error law
between contexts. Lower expected token NLL (nats per row) is better.

| Low / high | Q only | Full joint | Fixed half | Mean retention | Row support |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.25 / 0.75 | 0.846804 | 0.846301 | 0.846425 | 0.846301 | 0.846301 |
| 0.35 / 0.65 | 0.827384 | 0.827295 | 0.827244 | 0.827240 | 0.827240 |
| 0.30 / 0.70 | 0.835331 | 0.835037 | 0.835078 | 0.835028 | 0.835028 |
| 0.40 / 0.60 | 0.822497 | 0.822603 | 0.822461 | 0.822453 | 0.822453 |
| 0.45 / 0.55 | 0.820388 | 0.820679 | 0.820446 | 0.820390 | 0.820390 |
| 0.25 / 0.60 | 0.808833 | 0.808767 | 0.808668 | 0.808677 | 0.808597 |
| 0.40 / 0.75 | 0.860468 | 0.860137 | 0.860217 | 0.860165 | 0.860158 |
| 0.10 / 0.90 | 0.913746 | 0.912660 | 0.912906 | 0.913027 | 0.913027 |

Compare methods **within** a row. At 0.35/0.65 both Q groups improved over
Q-only, but the gain versus full joint was only 0.000052 to 0.000061, below
the required 0.0001. In the strong condition at these levels, attenuation
actually increased NLL by 0.000347 on average. In the balanced control all
24 checks preserved the pooled answer. In the separate expansion probe,
attenuation restored four missed clean switch pairs per order in the strong
condition but increased expected NLL. Accuracy and calibration can disagree.

The extra symmetric compressions passed six of nine checks. Neither
asymmetric placement passed the required margin over uniform mean and
misplaced support in any order (0/6). At symmetric levels the rule is
effectively uniform: equal distance to the two anchors implies equal
retention. A post hoc convex bound on the archived logits found no shared
retention could meet the repair margin. Do not select retention from these
check labels. The results motivate distinguishing the two sides of the
affinity coordinate, not making symmetric attenuation a default.
The [calibrated retention experiment](query_binding_retention.md) compares
separate fractions on these two sides with a common fitted fraction.
