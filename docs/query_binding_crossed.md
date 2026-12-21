# Crossing item opposition with source ambiguity

A [separate coordinate](query_binding_coordinates.md) is not necessarily
an independent source of information. Ordinary logits can make the two
coordinates nearly collinear. To ask whether source ambiguity helps
calibration, start from the **same item evidence** twice, varying only
the split between the two sources for each item.

## Intervene on the logits, then measure the coordinate

```python
# One pre-binding logit row. Each pair is the same item from two sources.
pairs = [0, 4, 1, 5, 2, 6, 3, 7]
crossed = blend.binding_source_affinity_logits(
    2, list(row) * 2, pairs, [0.2, 0.8],
)
t = blend.binding_source_affinities(2, crossed, pairs)
out = blend.curved_binding_logits(
    2, crossed, pairs, list(features) * 2, weights, gains, coordinates=t,
)
```

In Rust, call
`blend.binding_source_affinity_logits(rows, logits, pairs, &targets)?`.
In WASM use
`blend.bindingSourceAffinityLogits(rows, logits, pairs, targets)`
with Float32Array logits, Uint32Array pairs and Float64Array targets.
Inputs are flat. The new function is a **controlled intervention**, not
a default inference step and not needed to use an affinity-trained head.

The target t must be in (0,1], one value per row. Within **every** pair,
replace the absolute log odds by 2 acosh(1/t), keeping the old winning
source. This gives a top fraction of (1 + sqrt(1 - t²))/2. Each pair's
log mass is preserved to 1e-5, the absolute log-odds error is at most
1e-5 and unpaired logits are copied. The same t on all pairs makes
their weighted row affinity t up to rounding. Prefer the measured value
to the requested one when comparing calibration rules.

A target of 1 ties both sources. A smaller target cannot break an input
tie. The call rejects zero, nonfinite values, overlapping token pairs,
and f32 outputs that would violate the guarantees. Setting a row's old
affinity is **not** generally an identity: per-pair affinities can differ
despite having the same average. Holding the item masses fixed does not
guarantee that the top token stays the same.

## Controlled comparison

Use the [exposure fit](query_binding_exposure.md#reproducing-the-synthetic-comparison)
and its matching upstream inputs. No evaluation file is required.

```bash
python bindings/st-py/tests/query_pair_crossed.py \
    cross.json "$cross_sha256" binding.json "$binding_sha256" \
    exposure.json "$exposure_sha256" > crossed.json
```

The harness restores the frozen synthetic parents but uses **stored training
reads**, not new decoder passes. Each parent supplies 1,024 rows. Train the
controls on the 512 rows with left item 0 or 2, check on the 512 with left
item 1 or 3. Keep both switches together. Cross each row with two affinities:
0.2 and 0.8 for fitting, 0.3 and 0.7 for checking. All items occur in
both halves but the ordered item combinations differ. The old map and
reference were exposed to these training families.

Change the label to the other item in the same source with probability
1/4 at the higher affinity (source), 1/4 at pressure levels 3 and 4
(pressure), or 1/8 everywhere (uniform). Otherwise keep the clean label.
All three laws have the same marginal flip rate, integrated exactly using
eight copies. Pressure is an input attribute, not the measured opposition.
Fit a single endpoint, an opposition curve, and an affinity curve per order
and law, all with fixed reference. For the reversal control, swap the two
affinity coordinates **only at inference**, without changing logits or gains.

Mean expected full-vocabulary token NLL (178 tokens, three training orders,
lower is better):

| Flip law | One endpoint | Opposition | Affinity | Reversed |
| --- | ---: | ---: | ---: | ---: |
| Source | 0.839529 | 0.839405 | 0.824128 | 0.880426 |
| Pressure | 0.850425 | 0.850447 | 0.850425 | 0.850425 |
| Uniform | 0.839529 | 0.839405 | 0.839529 | 0.839529 |

In the source condition, affinity reduced expected NLL by at least 1e-4
nats against both opposition and reversal in every order without losing
a clean switch pair. Its low-coordinate control reached the upper bound
of 1 in every order. The clean NLL for affinity and reversal was nearly
identical (both 0.428574). Their expected NLL difference measures sensitivity
to the imposed label law, not better clean accuracy. Every method got
both clean switches right on all 1,536 pair instances per law. These
are correlated observations, not independent trials.

The prediction that opposition would beat affinity by at least 1e-5 under
pressure failed in all three orders. Against a single endpoint, opposition
reduced training loss but slightly increased check loss. The two affinity
controls were nearly equal under both pressure and uniform flips. Reversal
changed uniform expected NLL by less than 1e-6 in every order, as predicted.
These results do not establish which coordinate to use on real text.

To let a separate calibration split choose between two trained curves,
see [learning a mixture weight](query_binding_mixture.md).
