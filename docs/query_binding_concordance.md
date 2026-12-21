# When the decoder and binding map disagree

[Python example](projected_query_mixture.md#distinguish-opposition-from-agreement)

The [absolute profile](query_binding_commitment.md) uses the strength of
the current preference, regardless of which item the binding map supports.
Here we test whether it helps to keep the direction, without learning
another map or adding a third fit parameter.

## What changed the winner?

For tokens i and j inside the answer union, the normalization offset
cancels. At gain g their new margin is exactly (before rounding):

```text
gap(g) = z_i - z_j + g s (v_i - v_j)
```

Here s is the head-summed bilinear score of the cue Q and slot Q
difference, and v is the signed support of each token's pair. On the
previous saved outputs we compared the correct token to the strongest
competitor **under the proposed profile**, holding that competitor
fixed for the scalar and unadjusted margins too.

Across 73,728 row/channel combinations the largest reconstruction
error was below 9.32e-7. All 2,080 lost rows had the same pattern:
the other item in the correct bank led before binding, the constant
gain reversed the deficit, and the absolute profile weakened the
correction too much. In 1,984 cases the gain was still positive.
For example, the median gap among the 928 high-channel losses went
from -1.635 before binding to +0.692 with the scalar but -0.674 with
the absolute profile. These are row counts, not counts of switch
pairs, unique prompts or independent examples.

## Signed coordinate

Use the unscaled frozen map B and the same pre-binding logits as
the original fit. Let m be the exponentiated logit mass of each
pair, normalized over the union of pairs.

```text
c = sign(s) sum_k m_k v_k                  in [-1, 1]
x = (1 + c) / 2
g = (1 - x) opposition + x agreement
```

Zero contraction gives c = 0 and no correction. Swapping the two
slots reverses both s and v, leaving c and the output unchanged.
Reversing B alone negates c: to keep the same output, swap the
endpoints **and negate both**. A row outside the fitted support can
extrapolate up to the endpoint bounds. This is a label-free signal at
inference time, not an estimate of whether the map is correct.

The coordinate is fixed during calibration. Rust uses the same
bounded convex CE solver, informative-row fallback, row-pair limit
and optional winner guard as the absolute profile. In particular,
it does not fit the endpoints through the discontinuous guard.

|Rust / Python|WASM|Result|
|---|---|---|
|`binding_pair_concordances`|`bindingPairConcordances`|One signed f64 per row|
|`fit_pair_binding_concordance`|`fitPairBindingConcordance`|Opposition and agreement gains in [-1, 1]|
|`concordant_binding_logits`|`concordantBindingLogits`|Flat f32 vocabulary rows|

Pass the same original map at fit and read time. For the last method
Rust takes a final `Option<f64>`, Python a keyword-only `reference_gain`
and WASM an optional final number. Omit the reference (Rust: `None`)
to allow the winner to change. Otherwise the entire row reverts to
the scalar readout if the set of maximizing f32 token IDs changes.
The map and gains are float32 and float64 arrays respectively in WASM.

## Test on new synthetic prompts

The three frozen parents, binding maps, 1,024 calibration rows and
three exact label channels come from the absolute-profile comparison.
Reuse its scalar and absolute endpoints. Fit only the two signed
endpoints on those same labels. In all nine fits, the opposition gain
was higher than the agreement gain.

Keep opposed symbols at equal pressure levels. Change the anchor and
final Q magnitudes from (1, 1) to (0.8, 1.2) or (1.2, 0.8). Cross
these settings with both pressure sign patterns and source agreement
or conflict. The 16,384 five-token prompts were checked against 98,304
prior prompts. They are related synthetic cases, not independent
samples. Each of three parents sees the same prompts; one complete
pair requires the correct token to win strictly over all 178 tokens
at **both** switch settings.

Primary criterion: without a guard, reduce expected token NLL by at
least 1e-6 nats versus the scalar **and** lose no clean complete pair
in every one of the 24 parent/condition cells per channel. Each label
channel changes the item, never the source, with overall probability
1/8. This assumed probability is not an observed model error rate.

|Label channel|Scalar NLL|Absolute NLL|Signed NLL|Signed passes vs scalar|Signed passes vs absolute|
|---|---:|---:|---:|---:|---:|
|High pressure only|0.73959|0.68537|0.68025|24/24|13/24|
|Low pressure only|0.74889|0.73791|0.65174|24/24|24/24|
|Uniform|0.74424|0.71348|0.66728|24/24|18/24|

In each channel the unguarded signed readout solved 24,576/24,576
complete pairs vs 24,352 for the scalar. It recovered 224 pairs and
lost none. The absolute readout lost 864, 544 and 864 respectively,
with no gains. Guarding either profile preserved the scalar's errors
as well as its successes. Guarded signed passed against the scalar in
24/24 cells per channel; guarded absolute passed in 24, 21 and 24.
The latter had lower average high-channel expected NLL (0.66751 vs
0.68172). Direction is not a universal improvement over magnitude.

**Clean probability cost.** With no item flips, the scalar's mean NLL
was 0.33654. Signed NLL rose to 0.35837, 0.36079 and 0.36031. In a
post-hoc split, all 9,216 rows with negative concordance gained clean
target probability in every channel. In the uniform fit their mean
clean NLL fell by 0.22045, but it rose by 0.08013 on the other 39,936
rows. At fixed uniform-fit weights the overall signed-minus-scalar
expected NLL difference is approximately 0.02377 - 0.80587 p for
uniform flip probability p. Its crossing near 2.95% is descriptive,
not a threshold for real language.

The [one-sided follow-up](query_binding_opposition.md) tests whether the
clean loss on agreeing rows can be avoided by anchoring the gain to
the scalar readout.

Independent checks reconstructed the adjusted logits to within 4.77e-7.
All 96 cached high-channel probes matched exactly. The decoder was not
retrained and these data say nothing about real GPT-2 accuracy.

## Reproduction

Use the same pinned training artifacts and the original **fit** from
the [absolute profile](query_binding_commitment.md#reproduction), not
its evaluation scores. The fit and scoring commands are separate.

```bash
tool=bindings/st-py/tests/query_pair_concordance.py
inputs=(cross.json "$cross_sha256" binding.json "$binding_sha256" profile.json "$profile_sha256")
python "$tool" "${inputs[@]}" --fit > signed.json
sha256sum signed.json
python "$tool" "${inputs[@]}" --score temper.json "$temper_sha256" \
    signed.json "$signed_sha256" > signed_reads.json
```

In each score panel the base and arm logits are base64-encoded
little-endian f32 rows of the eight active words (170 trailing zeros
are checked before packing). The stored features have 52 f32 entries
per row. Compare masks, not just totals, when counting lost pairs.
