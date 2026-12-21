# Binding only when the calibrated map opposes the decoder

[Python example](projected_query_mixture.md#change-only-opposing-rows)

The [signed profile](query_binding_concordance.md) changes the gain on
both sides of zero. It can correct the top token on some rows but lower
the probability of a correct answer on others. Here the reference is
the **scalar-corrected** distribution, not the original decoder. Only
rows that oppose the reference map can move away from this baseline.

For different responses to weak and strong opposition, see the
[two-control calibration](query_binding_curve.md). Tying its two
controls recovers this method.
Both methods also support [reusing a reference](query_binding_exposure.md)
when learning from a second training set.

## Computation

Use the pre-binding logits after any source adjustments. Let c be the
[concordance](query_binding_concordance.md#signed-coordinate) against
the original frozen matrix B. First fit the scalar r on all calibration
rows, exactly as in [signed calibration](query_binding_orientation.md).
Hold r fixed and fit a second endpoint h in [-1, 1]:

```text
a = max(0, -sign(r) c)           with sign(0) = 0
g = (1 - a) r + a h
```

If r is negative, the corrected map points the other way. Negating B
negates both fitted gains and c, preserving a and the output. If r is
zero, there is no reference orientation and the API returns two zeros.
If the second objective is flat, h stays at r. The fit can strengthen
or weaken the reference: it does not assume the map must be right.

For token CE, each pair has an unnormalized mass m and a score shift d
relative to the labeled pair. Its contribution inside the log-sum-exp is

```text
m exp(g d) = [m exp(r d)] exp((h - r) a d).
```

Rust absorbs the fixed tilt once and reuses the bounded scalar solver
on the interval [-1-r, 1-r] for the displacement h-r. This is a
sequential fit, not a simultaneous optimum for both parameters. The
fit is capped at 131,072 row-pairs. The contraction is shared between
the orientation test and logit shifts. No extra decoder pass or label
is needed at inference.

## Calling the readout

|Rust / Python|WASM|Output|
|---|---|---|
|`fit_pair_binding_opposition`|`fitPairBindingOpposition`|Two f64 gains [reference, opposition]|
|`opposition_binding_logits`|`oppositionBindingLogits`|Flat f32 vocabulary rows|

```rust
let gains = blend.fit_pair_binding_opposition(
    n, &train_logits, &targets, &pairs, &train_features, &map,
)?;
let adjusted = blend.opposition_binding_logits(
    batch, &logits, &pairs, &features, &map, gains,
)?;
```

```js
const gains = blend.fitPairBindingOpposition(
    n, trainLogits, targets, pairs, trainFeatures, map
);
const adjusted = blend.oppositionBindingLogits(
    batch, logits, pairs, features, map, gains
);
```

WASM uses Uint32Array IDs, Float32Array logits, features and weights,
and Float64Array gains. For a cached read, supply batch size one, the
same pre-binding corrections, and the current prefix's binding features.
Use the original B, not the scaled weights from a separate calibration.
Do not pass the two endpoints from a different profile.

On neutral or agreeing rows the whole f32 output equals the constant
profile [r, r]. This does **not** freeze the top token on opposing rows,
guarantee probability quality there, or preserve a generated sequence.

## Synthetic comparison

The inputs and labels for fitting are unchanged from the signed study:
three frozen parents, 1,024 training prompts per parent, eight copies
per prompt to integrate a label flip within the correct source. High
and low concentrate flips on pressure levels 3-4 or 1-2, respectively.
Uniform spreads them evenly. All three have overall flip rate 1/8.

For testing, switch from crossed instruction magnitudes to matched
(0.8, 0.8) and (1.2, 1.2). The 16,384 prompts are disjoint from the
114,688 earlier prompts but vary the same synthetic mechanism. Each
parent reads the same prompts; a complete pair requires strict top-1
over 178 tokens at both switch settings. No winner guard is used.

**Primary comparison against the scalar:** in each channel, 12 of
24 parent/panel cells had opposing rows. All 12 reduced both clean
and expected NLL by at least 1e-6 nats without losing any complete
pair. The other 12 cells matched the scalar exactly; they are not
wins. Of 49,152 rows per channel, all 9,216 opposing rows gained
clean target probability, and 39,936 non-opposing rows were unchanged.

|Label channel|Scalar clean / expected NLL|One-sided clean / expected NLL|Previous signed clean / expected NLL|One-sided complete pairs / 24,576|
|---|---:|---:|---:|---:|
|High|0.33291 / 0.73450|0.32742 / 0.73289|0.35504 / 0.67591|24,448|
|Low|0.33291 / 0.74336|0.27862 / 0.70550|0.35684 / 0.64864|24,576|
|Uniform|0.33291 / 0.73893|0.30386 / 0.72561|0.35672 / 0.66346|24,576|

The scalar solved 24,320 pairs in every channel. The previous signed
profile solved all 24,576 and had **lower expected NLL** than the
one-sided readout in all three channels. Expected NLL here assumes the
training noise distribution; it is not an observed language error rate.

**Controls:** using h globally gave still lower clean NLL, but expected
NLL was 0.74053, 2.18328 and 0.88559, respectively. Using the previous
signed profile only on opposing rows, computed offline from the same
reads, solved all pairs but gave expected NLL of 0.73682, 0.70816 and
0.72587. These controls distinguish the effect of routing from simply
increasing the gain.

**Post-hoc:** all 128 remaining high-channel pair failures (224 wrong
rows) occurred at (1.2, 1.2) with opposite pressure signs and level 4.
The other item in the correct source won every time. Applying h
everywhere still missed 192 of those rows. This finding is specific
to the synthetic decoder, not a threshold for real inputs.

## Reproduction

Use the [signed fit](query_binding_concordance.md#reproduction), not
its score file, and the same three pinned training artifacts. Both
invocations require the new flag; omitting it selects the prior study.

```bash
tool=bindings/st-py/tests/query_pair_concordance.py
inputs=(cross.json "$cross_sha256" binding.json "$binding_sha256" signed.json "$signed_sha256")
python "$tool" --opposition "${inputs[@]}" --fit > opposition.json
sha256sum opposition.json
python "$tool" --opposition "${inputs[@]}" --score temper.json "$temper_sha256" \
    opposition.json "$opposition_sha256" > opposition_reads.json
```

Arm names are `scalar`, `signed`, `opposition` and `always`. Use the
stored concordance and sign of r to select between scalar and signed
rows for the offline control. The 96 cached high-channel probes agreed
exactly with full one-sided reads.
