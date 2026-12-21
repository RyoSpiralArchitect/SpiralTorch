# Learning how strongly to trust an opposing binding map

[Python example](projected_query_mixture.md#change-only-opposing-rows)

The [one-sided readout](query_binding_opposition.md) fits one endpoint
for all conflicts. If the training gradients for weak and strong
conflicts point in opposite directions, a single endpoint can hide
both. This alternative adds one free parameter, not another decoder
pass. It has no effect on a row where the calibrated binding map and
the pre-binding decoder agree, relative to scalar calibration.

## Rust contract

Use the original, **unscaled** binding matrix B and pair features from
the same frozen model. Supply logits after any source adjustments,
before binding. Keep row order, slot convention and answer pairs fixed.
Do not pass evaluation labels to the fit.

```rust
let gains = blend.fit_pair_binding_curve(
    n, &train_logits, &targets, &pairs, &train_features, &weights,
)?;
let adjusted = blend.curved_binding_logits(
    batch, &logits, &pairs, &features, &weights, gains,
)?;
```

Python uses the same names, returning a tuple of three floats. In WASM:

```js
const gains = blend.fitPairBindingCurve(
    n, trainLogits, targets, pairs, trainFeatures, weights
);
const adjusted = blend.curvedBindingLogits(
    batch, logits, pairs, features, weights, gains
);
```

Gains are a Float64Array, not a Float32Array. Keep them in order
**[reference, weak, strong]**, all in [-1, 1]. Use the same readout
for a cached suffix and for full recomputation. The input and output
logits are flat f32 rows. No target, channel or pressure level is
supplied at inference.

## What is learned

First fit the same signed scalar r as before; freeze it. From signed
[concordance](query_binding_concordance.md#signed-coordinate) c compute

```text
a = max(0, -sign(r) c)                sign(0) = 0
h = (1-a) weak + a strong
g = (1-a) r + a h
```

The row gain g is quadratic in opposition a, but affine in the two free
controls. In particular **weak is not the gain at zero**. At zero the
gain is r. The curve need not be monotone. If r is zero the fit returns
three zeros. When the span of positive opposition on informative rows
is at most 1e-6, the two controls are tied to the old endpoint. Passing
[r, h, h] reproduces the one-sided readout even away from training rows.

For a pair with mass m and score shift d relative to the labeled pair,
the token loss depends on m exp(g d). Fold exp((1-a) r d) into m and
scale d by a, then solve the existing bounded two-control convex
problem on a. The cap remains 131072 row-pairs. The calibration does
not change B or the decoder. A fit at the bounds or a narrow observed
range of a warrants particular care: an input can lie well beyond the
observed range even though a is bounded by one. This is not a guard
against changes of winner.

To keep the scalar fixed when the calibration distribution changes,
use the [fixed-reference adapters](query_binding_exposure.md) instead
of estimating all the gains again.

To keep opposition as the gate but route the two controls by another
measurement, see [separate control coordinates](query_binding_coordinates.md).

## Reproduction

Use the [opposition fit](query_binding_opposition.md#reproduction),
not its score file. Keep the same pinned training inputs.

```bash
tool=bindings/st-py/tests/query_pair_concordance.py
inputs=(cross.json "$cross_sha256" binding.json "$binding_sha256" opposition.json "$opposition_sha256")
python "$tool" --curve "${inputs[@]}" --fit > curve.json
sha256sum curve.json
python "$tool" --curve "${inputs[@]}" --score temper.json "$temper_sha256" \
    curve.json "$curve_sha256" > curve_reads.json
```

The same rows are read through scalar, signed, opposition, curve, and
reversed controls. Reversed swaps weak and strong without refitting.
The harness checks the tied-control identity and emits high-channel
cached probes. The decoder only receives the five input tokens.

## Synthetic results

Furnace CPU, one-layer 24-wide synthetic decoder, three frozen parent
orders (17, 41, 97), 1024 calibration rows replicated eight times to
integrate the item-label flips. No source flips. High and low flip 25%
of labels only at pressure levels 3-4 or 1-2, respectively. Uniform
flips 12.5% at every level. The total rate is the same in all three.

Eight panels crossed instruction magnitudes (1, 1.2) or (1.2, 1) with
pressure direction and bank cues. Each of the 16384 new five-token
inputs was scored under all three orders. Each pair requires both
switches to be unique top-1 over all 178 tokens. The denominator per
channel is **8192 distinct pairs, 24576 pair instances**. NLL is in
nats per token. Expected NLL integrates the specified label noise;
it is not a measured frequency of mistakes in language.

|Label noise|Complete instances, old to curve|Clean NLL, old to curve|Expected NLL, old to curve|
|---|---:|---:|---:|
|High|24416 to 24576|0.347539 to 0.344032|0.757446 to 0.756020|
|Low|24576 to 24576|0.294117 to 0.294145|0.729545 to 0.729521|
|Uniform|24576 to 24576|0.320989 to 0.322484|0.748816 to 0.749731|

Old denotes the one-sided readout. High met the recovery criterion:
no lost complete pair and 160 recovered instances (64 distinct pairs).
Both losses fell by at least 1e-6 in all 12 high panels with opposition.
The low and uniform channels did not meet these criteria. All remaining
panels without opposition matched scalar calibration. All 96 cache
probes agreed exactly with full reads.

For high, swapping the controls without refitting lost 416 instances
relative to the old readout. The signed profile also solved all pairs
and had lower expected NLL (0.695801), but higher clean NLL (0.370824).
The curve is not a universal improvement.

**Post-hoc support check.** All 256 corrected high-channel tokens had
opposition above the largest training value for their order (about
0.649). On the 7872 opposing reads within the training span, expected
NLL actually rose by 0.004288; on the 1344 beyond it, it fell by
0.077261. Uniform flipped the direction of both effects. This is a
reason to test support shifts before choosing a rule, not evidence for
an inference threshold. No language model quality claim follows.
