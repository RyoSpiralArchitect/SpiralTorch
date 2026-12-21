# Adapting a binding head without moving its reference

Changing the calibration inputs usually changes the global gain as
well as the response to opposition. To isolate the latter, keep the
**unscaled** binding matrix and its signed scalar together. Use a
separate adaptation set, not evaluation labels. Fit only the
[opposition endpoint](query_binding_opposition.md) or the
[two controls](query_binding_curve.md) on that set.

```python
# Use the original map B, NOT the scaled .weights in the calibration result.
r = blend.calibrate_pair_binding(n, z, y, pairs, f, B).gain
adapt = (m, new_z, new_y, pairs, new_f, B)
single = blend.fit_pair_binding_opposition(*adapt, reference_gain=r)
curve = blend.fit_pair_binding_curve(*adapt, reference_gain=r)
assert single[0] == curve[0] == r
out = blend.curved_binding_logits(batch, logits, pairs, features, B, curve)
```

Rust takes the reference as the last argument to the `_at` methods:

```rust
let single = blend.fit_pair_binding_opposition_at(m, z, y, pairs, f, weights, r)?;
let curve = blend.fit_pair_binding_curve_at(m, z, y, pairs, f, weights, r)?;
```

WASM accepts an optional final number (not a typed array or a flag):

```js
const single = blend.fitPairBindingOpposition(m, z, y, pairs, f, weights, r);
const curve = blend.fitPairBindingCurve(m, z, y, pairs, f, weights, r);
```

The reference must be finite and in [-1, 1]. Omit it to estimate it
from the current training batch as before. Passing **zero** is different:
there is no orientation, so the fitted gains are zero. A negative
reference reverses the side on which adaptation is allowed. The
existing inference methods accept both fits without a new flag. For
the same input, all non-opposing rows retain the scalar readout. A
fixed scalar does not imply a fixed output when the input changes.

If only part of the adaptation pool can be labeled, see
[grouped calibration design](query_binding_design.md) for a selection
rule that does not take candidate targets.

## Reproducing the synthetic comparison

Use the [curve training artifact](query_binding_curve.md#reproduction),
not the saved predictions. Keep the same three other inputs and their
SHA-256 digests. Both phases check parent identities. Only the score
phase evaluates the new panels.

```bash
tool=bindings/st-py/tests/query_pair_exposure.py
inputs=(cross.json "$cross_sha256" binding.json "$binding_sha256" curve.json "$curve_sha256" temper.json "$temper_sha256")
python "$tool" "${inputs[@]}" --fit > exposure.json
sha256sum exposure.json
python "$tool" "${inputs[@]}" --score exposure.json "$exposure_sha256" > exposure_reads.json
```

The three training orders have different scalar references. Within
an order, every fit uses the same reference. Original uses the
previous 1024 calibration prompts twice. Mixed substitutes a larger
final query magnitude (index 4 instead of 0) in just the second half.
Each half uses eight copies of each prompt so both query magnitudes
receive exactly the intended label distribution. All three channels
flip the item, never the source: 25% of labels at pressure levels
3-4 only (high), 1-2 only (low), or 12.5% on every row (uniform).
The number of calibration rows is held fixed, not the number of
distinct prompts.

Each test panel has 2048 five-token prompts. The anchor nuisance bit
now matches the final query's nuisance bit. The other factors are
matched query magnitudes (0.8 or 1.2), pressure signs (opposed or
parallel), and bank cues (agreeing or conflicting). Both switches
must return the correct unique top token for a pair to count. The
same prompts are reused across the three orders. This is a shift
in query exposure, not a pure intervention on the opposition statistic
and not a language benchmark.

## What changed in the synthetic run

The maximum positive opposition grew from about 0.649 to 0.872 in
every order. Of 9216 opposing evaluation rows, 1344 exceeded the
original maximum and 96 exceeded the new one. The frozen scalar and
the cue, key and value features did not change across calibration
variants. The larger final Q still changes the decoder distribution;
this is not evidence that increasing the maximum alone causes a gain.

Expected token NLL (nats) under the matching label distribution:

|Noise|Original endpoint|Mixed endpoint|Original curve|Mixed curve|
|---|---:|---:|---:|---:|
|High|0.787744|0.785590|0.786188|0.785410|
|Low|0.760773|0.760519|0.760765|0.760529|
|Uniform|0.780295|0.780033|0.781062|0.779974|

Both curves solved all 24576 pair instances per channel (8192
distinct pairs across three orders). The original endpoint missed
224 high-channel instances; the mixed endpoint recovered all of them.
Thus, on this panel, broader exposure alone closed the gap in paired
accuracy. Neither this recovery nor the lower average NLL proves a
general advantage of two controls over one.

Relative to the original curve, the mixed curve lost no complete pair
and reduced expected NLL in each order for uniform and high noise,
meeting the prespecified decision rule. But the uniform improvement
was concentrated at Q=1.2 (-0.002246); Q=0.8 was slightly worse
(+0.000069). Keeping the training noise uniform but scoring under
high-pressure flips **reversed** the aggregate change to +0.002199.
Even the lower matching risk for low noise came with worse clean
NLL (0.344538 to 0.349515). Recheck the intended deployment mix
before choosing a calibration strategy. No default was changed.
