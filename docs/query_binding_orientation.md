# Calibrating a transported binding

[Paired query alignment](projected_query_mixture.md#align-a-readout-from-paired-queries)
learns geometry from matched, unlabeled Q coordinates. Swapping every
cue correspondence can change the sign of the readout without changing
the reconstruction residual. If the ambiguity is global, a few labels
can resolve it without fitting another matrix.

## One scalar

Given a fixed transported matrix B, fit a single multiplier g in
[-1, 1] using labeled training rows in the **target** frame. See the
[API example](projected_query_mixture.md#calibrate-a-transferred-binding).
No decoder or checkpoint is modified. For a cached read, use the same
returned weights with the current prefix's logits and features.

For each row, let s be the sum of the head-local contractions x^T B y,
v the signed support for each answer pair, t the pair containing the
label, and m the unnormalized pair masses before binding. Define
d_k = s (v_k - v_t). The change in token cross-entropy is

```text
log(sum_k m_k exp(g d_k)) - log(sum_k m_k).
```

This works for the full vocabulary because the update preserves both
the total probability mass assigned to the answer pairs and the odds
within each pair. The first derivative is a weighted mean of d, the
second its nonnegative variance. Rust uses endpoint checks and 36
bisections in f64, then returns the scaled f32 weights. A flat objective
or a derivative at zero indistinguishable from cancellation (within
32 f64 epsilons of the summed absolute contributions) gives zero.
`informative_rows` counts rows with nonzero label-relative shifts,
not reliable examples. Opposing examples can all be informative.

A gain of -1 reverses **every** head. The Rust two-head test shows
why this can carry a correction to an unlabeled head and why the same
operation is harmful if only the labeled head was reversed. Use a fresh
`fit_pair_binding` when the required adjustment is not a single scalar.
Neither fit validates unknown token semantics.

## Reproduction

Use the training-only artifacts from the [paired Q experiment](query_geometry_cue.md#recovering-only-the-observed-directions).
The inputs named `frames` and `alignment` are the **fit** files, not
the score files. Keep their exact bytes. For each phase, record the
SHA-256 of the output before proceeding.

```bash
tool=bindings/st-py/tests/query_pair_orientation.py
parents=(cross.json "$cross_sha256" binding.json "$binding_sha256"
         frames.json "$frames_sha256" alignment.json "$alignment_sha256")
python "$tool" --prepare "${parents[@]}" > sample.json
sha256sum sample.json
python "$tool" --fit sample.json "$sample_sha256" > orientation.json
sha256sum orientation.json
python "$tool" --score sample.json "$sample_sha256" "${parents[@]}" \
    temper.json "$temper_sha256" orientation.json "$orientation_sha256" > scores.json
```

The sample contains one example per answer token. Indices 128, 130,
208, 210, 2176, 2178, 2256, 2258 are disjoint from the 128 alignment
rows but **not** from the original 4,096-row source training set.
Calibration uses recorded target logits and features. No scoring
outputs are needed. The untrained owner supplies shape and limits.

Use each of the three frozen synthetic parents in two target frames.
Score 8,192 new five-token prompts per decoder: opposed symbols, right
pressure offset +3 modulo four, with both cue roles and both source
settings. The 81,920 earlier prompts used different offsets or adjacent
symbols. Each condition reuses the same decoder forward pass. A complete
pair requires both source-switch settings to win strict top-1 over
all 178 tokens. The six repetitions are not independent samples.

## Findings

|Condition|Gain|Complete pairs / 24,576|Clean NLL|Expected NLL at 1/8 flip|
|---|---:|---:|---:|---:|
|No binding|0|19,968|0.80781|0.92797|
|Swapped, uncorrected|1|0|14.65575|12.83562|
|Matched, uncorrected or calibrated|1|24,576|0.09454|2.15497|
|Swapped, clean calibration|-1|24,576|0.09454|2.15497|
|Fresh fit on the same eight rows|N/A|24,576|0.09454|2.15497|
|Swapped, first calibration label flipped|-0.0922 to -0.0914|24,000|0.43159|0.73000|
|Swapped, counterbalanced cues|0|19,968|0.80781|0.92797|

In all 24 parent / frame / panel cells, both clean calibrations reproduced
the matched logits exactly (limit 2e-4) and its complete-pair hit mask.
The corrected map beat the swapped one on NLL without losing any pair.
The fresh fit matched the hit count too, with a maximum logit gap below
1.91e-6. This is evidence for recovering orientation, not a quality
advantage over fitting a new map. Duplicating each example with opposite
cue coordinates and identical logits, label and support disabled the
binding exactly, despite 16 informative rows.

The last column is an **analytical sensitivity check**, not another
evaluation set. Hold the source fixed and exchange the item label with
probability p. The expected NLL is clean NLL plus p times the mean
difference between the correct and alternate item logits. With p = 1/8,
the single-error calibration beat the clean calibration in 24/24 cells
but lost 576 complete pairs on the clean task. The two risk lines
crossed at p = 2.39% overall (1.17% to 3.39% per cell, post hoc).
This is specific to these two maps and this synthetic label channel;
it is not a threshold for real language or a reason to corrupt training labels.

The [input-dependent follow-up](query_binding_commitment.md) compares
these scalar gains with a two-endpoint profile at fixed total noise.
