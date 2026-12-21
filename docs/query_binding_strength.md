# Does learning a continuous binding profile help?

On the [focused axis](query_binding_focus.md), selecting a profile from
four corners was just as effective as fitting two continuous parameters
on this synthetic test. **Choosing different profiles for different
conditions mattered.** Using one corner everywhere was worse on average.

## What is fixed

The endpoints of a path are the full ramp and the hard step between
frozen routers. The profile `01` uses fractions `[0, 1]` across the
focused axis. `10` reverses direction, `00` always uses the ramp and
`11` always uses the step. None of these means "use only the first or
second expert". Each endpoint is already a mixture.

The [comparison](../bindings/st-py/tests/query_pair_strength.py) changes
only the final four projected support values of each 52-value binding
feature, rounding once to F32. Cue, key difference, logits before binding,
target law, label-free source affinity, curves and two routers stay fixed.
The opposition coordinate is recomputed from the altered features.
This tests the readout, not changes to the decoder's V weights.

Use the first six file/digest pairs from the focus run (cross, binding,
exposure, crossed, factorial, retention) followed by `refit-fits.json`
and its SHA-256 from the cap-32 refit. These are synthetic experiment
artifacts, not distributed model weights. Run from a fresh directory:

```bash
python "$tests/query_pair_strength.py" \
  "$cross" "$cross_sha256" "$binding" "$binding_sha256" \
  "$exposure" "$exposure_sha256" "$crossed" "$crossed_sha256" \
  "$factorial" "$factorial_sha256" "$retention" "$retention_sha256" \
  "$refit" "$refit_sha256" > strength.json
```

For each of three training orders, three laws, two supplied contexts and
four supplied confusion levels, calibrate on left symbol 2. Cross four
affinity panels with multipliers 0.75, 0.875 and 0.96875, 6,144 rows in
all. Compare these on the **same** rows:

* Select a corner with the lowest expected token CE from the returned
  F32 logits. Exact ties prefer 00, then 01, 10 and 11.
* Fit one fraction with `fit_soft_pair_binding_path`.
* Fit left and right fractions with `fit_soft_pair_binding_signed_path`
  on the focused position, unit span and cap 32.

Save all 72 choices in `strength-fits.json` before checking symbol 3.
Cross the inset, central, edge_low and edge_high panels with two
intermediate multipliers (0.8125 and 0.9375) and a separate extrapolation
(0.625). The altered feature tuples are disjoint across the two symbols
and from the originals, but there are only 12 per symbol. Each panel
reuses the same 128 source-switch pairs at two affinities.

## Primary comparison

All 24 balanced controls had identical outputs. Of the 48 other fits,
47 returned exactly the selected corner. The exception returned
`[0, 0.99045335]` instead of `[0, 1]`. The average improvement over
calibration-selected corners did not meet the pre-set threshold of
one millionth of a nat per token with positive savings in every order.

Mean **control minus continuous** soft CE, in millionths of a nat per
token (positive favors continuous). Average within profile first. The
best single corner is selected in hindsight across the whole column,
not per example or profile.

| Control | Intermediate | Intermediate asymmetric only | Extrapolation |
| --- | ---: | ---: | ---: |
| Always 01 | 176.056 | 132.251 | 456.490 |
| Best single corner | 163.746 (11) | 104.570 (11) | 30.851 (10) |
| Previous undiluted fit | 198.735 | 114.287 | 603.813 |
| Refit one common fraction | 62.228 | 30.585 | 122.235 |
| Pick corner on calibration rows | -0.023 | -0.028 | 0.171 |

All methods kept all 98,304 intermediate clean pair decisions correct.
At 0.625 the continuous and selected-corner methods got the same
48,444/49,152 correct. These are repeated decisions, not independent
examples or evidence about natural language.

## Why changing the direction cannot fix every error

In a post hoc check of the stored arrays, all 708 failed decisions
involved just four of the 128 underlying switches, at maximum pressure.
Among active tokens the normalizing offset cancels. The gap between a
target and a rival is affine in the mixture weight:

```text
gap(u) = z_target - z_rival + ((1-u) g_first + u g_second) (d_target - d_rival)
```

If the same rival wins at both ends by more than the rounding allowance,
it wins everywhere between them. Test this separately for each side of
each failed switch. A failure on either side rules out the pair.

| Allowed interval | Decisions still impossible |
| --- | ---: |
| Between full ramp and hard step | 656 |
| Between both fitted retention fractions | 368 |
| Between pooled and context-specific router | 144 |
| Between both unmixed expert curves | 0 |

The smallest endpoint deficit among the first 656 was 0.0000696 logits,
above the 0.000021 allowance. In a separate F64 reconstruction of the
same rows, using only the source-affinity expert recovered all 708
without losing a clean switch. But the loss trade-off changed sign:

| Multiplier | Affinity-only minus continuous CE (nats/token) | Worse cells |
| --- | ---: | ---: |
| 0.625 | -0.008130 | 0/192 |
| 0.8125 | -0.001730 | 39/192 |
| 0.9375 | +0.004007 | 192/192 |

This last comparison is exploratory, not a deployed policy. The
multiplier is a test intervention, not an available inference input.
An adaptive route would need to use observable features, choose its
parameters only on calibration data and face a new check set.
See [routing by observed item spread](query_binding_spread.md) for a
test of that approach.
