# Input-dependent binding gains

[Example and API overview](projected_query_mixture.md#vary-the-gain-per-input)

An answer pair groups the same item from two different sources. The
binding readout reallocates probability between items, keeping the
conditional source odds and the total answer mass fixed up to f32
rounding. The [constant-gain calibration](query_binding_orientation.md)
uses the same correction strength for every input. Here we condition
that strength on the decoder's existing preference.

## Input and objective

Use logits **after** any source/temperature adjustments, but **before**
applying the binding map. Use the same order of disjoint token pairs,
feature positions, corrections and original frozen map in training and
inference. For each row, let m_k be the sum of the exponentiated logits
for pair k, and v_k its signed support from the two V slots.

```text
x = abs(sum_k m_k v_k / sum_k m_k)
g(x) = (1 - x) low + x high
```

The implementation subtracts the maximum logit within the union before
exponentiation. The support values lie in [-1, 1], so x lies in [0, 1].
Swapping both slots negates all supports and the Q difference but
leaves x and the readout unchanged. A dominant unpaired token has no
effect on x. No labels or statistics of other rows enter inference.

Both gains lie in [-1, 1]; either can be negative. Rust fits them by
minimizing the same full-token CE as the scalar fit, with the bilinear
score multiplied by g(x). The objective is jointly convex: each row's
log-sum-exp has affine arguments. For each high endpoint, minimize over
low, then bisect the partial derivative in high at that constrained
minimizer. Both searches check the endpoints and zero and use up to 32
bisections in f64. Training is bounded at 131,072 row-pairs. When the
range of x over informative rows is at most 1e-6, return the original
scalar fit at both endpoints instead of inventing a slope.

|Rust / Python method on the blend|WASM method|Result|
|---|---|---|
|`binding_pair_commitments`|`bindingPairCommitments`|One f64 per row|
|`fit_pair_binding_profile`|`fitPairBindingProfile`|Two f64 gains, low then high|
|`profiled_binding_logits`|`profiledBindingLogits`|Flat f32 vocabulary rows|
|`guarded_binding_logits`|`guardedBindingLogits`|Flat f32 vocabulary rows|

WASM expects Uint32Array token IDs, Float32Array logits, features and
weights, a Float64Array of two gains, and a number for the optional
policy's reference gain. For cached reads, use the same pre-binding
logit pipeline, `ctx.pair_binding_features(pairs, positions)`, and
batch size one. Start from the original map B every time.

## Keeping the winner

The guard compares the proposed row against the row from a **constant
reference gain** on the same B. It keeps the proposed row only if the
entire set of maximizing f32 token IDs agrees, including ties and
unpaired tokens. Otherwise it returns the exact reference row. This
uses one contraction and one scratch vocabulary row, not a second
decoder forward pass. An invalid or unrepresentable result is an error,
not a reason to silently substitute a reference.

The reference is exactly the `[reference_gain, reference_gain]` profile.
Multiplying f32 weights by the scalar ahead of time can round differently.
The guard preserves greedy choices at this boundary, **not** downstream
sampling, logit processors, beam search, or correctness. It also keeps
wrong choices made by the reference.

## Synthetic comparison

Use the [binding training artifacts](query_geometry_cue.md#binding-items-after-source-correction),
not previous evaluation results. The fit keeps 1,024 training prompts
from the 4,096 used for the original map. No new decoder training.
Repeat each row eight times to integrate three label channels exactly:

- High: change the target item on two copies at pressure levels 3 and 4.
- Low: change it on two copies at levels 1 and 2 instead.
- Uniform: change one copy of every prompt.

The source is unchanged. Each condition has exactly 1,024 flips per
8,192 copies. The pressure code defines the channel but is not a feature
argument to the gain estimators. On 8,192 disjoint new prompts, use
opposed symbols at equal pressure levels, held-out instruction magnitudes,
both pressure sign patterns and both source conditions. Both switch
settings must win strict full-vocabulary top-1 for a clean complete pair.
The same prompts occur for all three parents; the 12,288 pairs per
channel are not independent samples.

For a channel with item-flip probability p per prompt, expected NLL is
clean NLL plus p times the correct minus alternate item logit. This is
a sensitivity analysis, not a measured real-world error rate.

|Training and test channel|Scalar risk|Profile risk|Risk wins / 12|Clean pairs lost / gained|Joint passes / 12|
|---|---:|---:|---:|---:|---:|
|High|0.70927|0.65231|12|576 / 0|6|
|Low|0.71893|0.70703|9|160 / 0|7|
|Uniform|0.71410|0.68141|12|480 / 0|6|

**The prospective gate failed.** It required a risk reduction of at
least 1e-6 nats with no lost clean complete pair in every parent/panel
cell. All 18 parallel-sign cells passed, versus only one of 18 opposite-
sign cells. Contrary to the prediction, the fitted slope was negative
even for low-pressure noise. Only 32 of the 576 high-channel losses
had a negative gain on either row. Merely clamping gains to zero would
not address most losses. The uniform control also improved risk, so
this is not evidence that the gate identifies a noise source.

**Post-hoc guard:** On these same saved outputs, reverting 928, 416
and 736 rows respectively (of 24,576 per channel) preserved all 12,160
clean reference completions. Risks were 0.63123, 0.70082 and 0.66401.
All 36 cells had lower risk than their scalar control. This policy was
chosen after looking at the failures. It has not been validated on
a new panel and does not establish a language-model quality gain.

The [signed follow-up](query_binding_concordance.md) isolates the margin
losses and keeps the sign of the decoder's preference relative to the map.

## Reproduction

```bash
tool=bindings/st-py/tests/query_pair_commitment.py
inputs=(cross.json "$cross_sha256" binding.json "$binding_sha256")
python "$tool" "${inputs[@]}" --fit > profile.json
sha256sum profile.json
python "$tool" "${inputs[@]}" --score temper.json "$temper_sha256" \
    profile.json "$profile_sha256" > reads.json
sha256sum reads.json
python bindings/st-py/tests/query_pair_guard.py "${inputs[@]}" \
    profile.json "$profile_sha256" reads.json "$reads_sha256"
```

The last step uses stored logits and features only. It checks all 178
logits per row against the saved alternative chosen by an independent
winner-set comparison; it does not rerun or rescore the decoder.
