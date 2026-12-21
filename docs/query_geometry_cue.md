# Can a gate switch geometry using an earlier query?

This CPU example builds a **synthetic positive control**. It exercises the
native decoder's shifted cross entropy and [query gate](projected_query_mixture.md)
without pretrained weights, external data or a tokenizer. It is not a
language quality benchmark.

```sh
cargo test --locked -p st-nn --example query_geometry_cue
cargo run --locked -p st-nn --example query_geometry_cue -- --plan
cargo run --locked -p st-nn --example query_geometry_cue -- --run
```

Both commands with flags emit JSON on stdout. The plan includes the
generated safetensors digest, config, all rows and shuffle indices; it does
not train or score. The run includes the same plan plus losses, final
parameters, per-row logits, read-position Poincare probabilities and scores.
Check `result.passed` rather than the exit code for the mechanism criterion.
An execution error is distinct from missing that criterion.

## Paired objective under a change in read radius

```sh
cargo run --locked -p st-nn --features portable-host-lm --example query_geometry_cue -- --paired-plan
cargo run --locked -p st-nn --features portable-host-lm --example query_geometry_cue -- --paired-run
```

The [paired gate objective](projected_query_mixture.md#learn-to-switch-between-two-answers)
keeps both cue variants together. Compare ordinary last-token CE to a
50% mixture with weakest-lane binary CE. Each fit starts at zero and takes
24 steps of length 0.125 (two intact pairs per step), using the same three
pair permutations for each basis and loss. Each of the 18 final gates
is transferred without refitting to three synthetic decoders. They differ
only in one Q projection coefficient for the read token. This is a
**decoder perturbation**, not a new text distribution. The test pairs
are the constructed held-out combinations described below.

The training read query is 0.9. For each of axis 0, signed tangent and
signed Poincare, calibrate the gain so that the absolute difference of
the two candidate scores in channel zero is 1 there. Do not recalibrate
at 0.65 or 1.2. The two candidate keys are identical. In ball coordinates
the tangent preference changes sign at the arithmetic midpoint of the
two candidate coordinates. Poincare changes sign at their midpoint in
atanh coordinates, mapped back with tanh. The signed axis always orders
the candidate coordinates the same way. Expected signs of the channel-zero
inner-minus-outer gap:

|Basis|0.65|0.9|1.2|
|:--|:--:|:--:|:--:|
|axis:0|+|+|+|
|signed_tangent|+|-|-|
|signed_poincare|+|+|-|

Score signs are not prediction labels: the trained gate can also reverse
an ordering. Inspect `trials[].reads[]` in the order of `plan.read_q`.
`both_pair` counts assignments where both answers strictly beat their
mutual rival. `both_top1` requires both to be unique maxima over the full
vocabulary. `worst_mean` averages the smaller signed margin in each pair.
Per-row logits allow recomputing all three and NLL. No arm is selected by
these scores. Matching the two candidates' gap at one point does **not**
match their absolute attention mass, competing tokens, gate innovations
or realized score scale elsewhere. This one-dimensional construction
does not establish an advantage on pretrained models.

## Does the selector learn when to switch?

```sh
cargo build --locked -p st-nn --features portable-host-lm --example query_geometry_cue
exe=target/debug/examples/query_geometry_cue
"$exe" --blend-plan
"$exe" --blend-run > blend.json
blend_sha256=$(sha256sum blend.json | cut -d' ' -f1)
"$exe" --switch-plan
"$exe" --switch-run "$blend_sha256" < blend.json > switch.json
```

Record the digest when producing the trusted blend report. For a later
replay, use that saved digest, not one computed from an unverified input.
Only reports of at most 4 MiB are accepted. Use fresh output paths;
adjust `target` if using a separate Cargo target
directory. Both plans run without fitting or scoring. Each run emits the
plan plus three trials, one per **order of the same data**. Read
`trials[].reads[probe_index][arm_index]` using `plan.probe_q` and
`plan.arms`. NLL uses all 21 tokens. Each probe has 12 assignments with
two opposed questions each; a pair counts only if both targets are the
unique top token.

**Matched training.** Fit the three single gates above at read Q = 0.9,
24 steps each with pair mix 0.5. Freeze them. Train two
[selectors](projected_query_mixture.md#blend-three-frozen-query-policies)
from zero on the same 96 training rows. Each batch visits Q = 0.6, 0.9,
1.3, rotating which comes first. The static selector learns intercepts;
the dynamic one also learns slopes. Each takes 72 steps of length 0.125.
Evaluate at 0.68, 0.93, 1.15 with ordinary attention, the three singles,
equal mixing, both fits and the dynamic fit with slopes negated. Total:
648 updates, 1,728 predictions. Compare pooled NLL and strict pairs within
each order, not the best order. In the reference run the dynamic fit beat
static in only one order, and the axis in none. The axis took over 98%
of the dynamic mixture at every probe, even where tangent alone did better.

**Exploratory calibration.** Reuse the fitted parameters from `blend.json`.
No gradient updates. Measure each single expert's mean **training** NLL
at the three training Q values (2,592 extra predictions). Compare one
expert everywhere with one change of expert between adjacent groups.
Choose the lowest sum of group losses, preferring no split in a tie.
For a split, place the crossing halfway between the adjacent groups in
the bounded selector feature x, with opposing 9:1 odds at the two groups
and logit -6 for the unused expert. With no split, give the selected expert
logit +6 and the others -6. Remove common offsets. The swapped control
exchanges the two selected experts. The matched control rescales the
switch to the dynamic fit's centered parameter norm, **not** its training
cost, path length or logit distribution. The five rows in
`selector_parameters` correspond to `plan.arms[1:]`.

All three orders chose axis below the crossing and tangent above. Reference
mean NLL on the same assignments at three other read projections (1,296
predictions; lower is better):

|Policy|Q = 0.70|Q = 1.00|Q = 1.18|Pooled|Strict pairs|
|:--|--:|--:|--:|--:|--:|
|Best training single (axis)|0.20278|0.19719|0.19656|0.19884|108/108|
|Static fit|0.20323|0.19730|0.19656|0.19903|108/108|
|Dynamic fit|0.20322|0.19756|0.19614|0.19897|108/108|
|Calibrated switch|0.20469|0.19167|0.12716|0.17451|108/108|
|Swapped|1.12987|0.19489|0.16252|0.49576|72/108|
|Norm matched|0.22361|0.19585|0.13929|0.18625|108/108|

Both calibrated variants improved pooled NLL over the best single in
every order, but **hurt at the shortest Q**. Accuracy was already at
ceiling. This follow-up was designed after observing the first result.
It reuses the same artificial assignments and changes a decoder coefficient,
not the text. It is not a blind test, a matched-compute win or evidence that
this selector improves a pretrained language model.

## Assignment stability in a single decoder

```sh
cargo build --locked -p st-nn --features portable-host-lm --example query_geometry_cue
exe=target/debug/examples/query_geometry_cue
"$exe" --assignment-plan
"$exe" --assignment-run
```

Unlike the decoder perturbations above, this control changes the read
**token** in a single frozen, synthetic one-head model. Read IDs 20..31
have the same embedding norm. Their queries lie on the same axis at
the radii in `plan.q`; their keys and values are zero. Candidate keys
are 32 plus a symbol-specific offset (-1, 0, -0.5, 1, 0, 0.5). This can
make one item easier to attend to regardless of the role requested.
The offset follows the item through every role and slot swap.

Each unordered pair of symbols from 0..5 stays in one split. With
`d = min(|i-j|, 6-|i-j|)`, use distance 1 for training, 2 for calibration
and 3 for testing. For every combination and radius, generate both role
assignments, both slot orders and both questions. Only a **pair** of
questions requesting opposite roles counts as one decision. Symbols
recur; the combinations and read tokens do not cross splits.

|Split|Read Q|Rows|
|---|---|---:|
|Train|0.60, 0.90, 1.30|144|
|Calibrate|0.62, 0.74, 0.85, 0.96, 1.10, 1.26|288|
|Test|0.68, 0.93, 1.15|72|

Use the same 36 batches of two intact pairs per order to fit each
expert and then two selectors (intercepts only or intercepts and
slopes). Each step has length 0.125 with pair mix 0.5. Calibrate on
the weakest-lane cost alone. For [block stability](projected_query_mixture.md#keep-only-switches-that-survive-every-block-omission),
omit one complete radius (24 pairs) at a time. This tests sensitivity
to removing a radius, not removing one symbol. The stability selector
reuses the calibration scores. No new decoder calls are needed to fit it.

All three orders finish before testing. Restore the 11 policies per
order from their pinned checkpoints. Read ordinary attention once as a
shared baseline. The plan totals 540 updates, 2,592 calibration reads
and 2,448 test reads. Inspect `trials[].fit` for losses, features,
risks, choices and agreement counts; `trials[].reads[arm]` includes
full logits, pair margins and full-vocabulary NLL. Mixtures also
report final query weights. `constant_best` uses the fallback logits
(+6, -6, -6 with +6 at the best expert), not an exact one-hot policy.

**Decision.** `primary_pass` requires strictly more `both_pair` successes
for stable than calibrated in *every* order. Both answers must beat
their opposing item; ties fail. Compare `stable_minus` against the
other controls separately. If the swapped or constant selector matches
the stable one, do not attribute any gain to routing.

**Reference CPU result.** The primary criterion failed. Each order
had 36/36 for axis, dynamic, calibrated and stable. The best single
was always axis; even before checking stability the calibration chose
axis on both sides. Calibrated, stable, their swaps and constant-best
had identical checkpoint IDs within each order. Mean NLL across orders
was 0.224263 for axis, 0.224266 for stable and 0.227136 for dynamic.
The orders repeat the same test pairs; these are not independent samples.

An exploratory check explains a limitation. At calibration Q = 1.26
in order 97, tangent had lower cost than axis in all 12 pairs where the
inner item's key was smaller, and higher cost in all 12 where it was
larger. The last-query radial feature was identical across all 24.
The radial selector therefore cannot choose differently between those
cases based on that feature. Axis still won on average at **every**
radius and won every calibration pair in the other two orders. This
is a diagnostic of a constructed task, not evidence that a different
selector improves held-out accuracy or that language models behave this way.

## Key pressure at fixed expert capacity

```sh
cargo build --locked -p st-nn --features portable-host-lm --example query_geometry_cue
exe=target/debug/examples/query_geometry_cue
"$exe" --pressure-plan
"$exe" --pressure-run
```

In the previous control, assignment accuracy hit the ceiling. Here the
stronger key follows **neither the item nor the slot**. Cross both signs
of a key offset with both assignments, both slot orders and both questions.
At pressure p in 1..4 the candidates have keys 32+p and 32-p, along the
read axis. Their queries still encode role (0.25 or 2.5), and their values
still encode item. A projection test checks these properties in the
serialized synthetic decoder. No external weights are needed.

The vocabulary is 109 tokens: answers 0..5, candidate variants 6..101,
cues 102 and 103, then five read tokens. With the same circular separation
as above, train on distance 1 at Q = 0.70 and 1.30 (768 rows) and test
on distance 3 at Q = 0.80, 1.00 and 1.20 (576 rows). All four pressure
levels occur in each split. The same item IDs recur, but the unordered
combinations and read tokens are disjoint.

For each of three training orders, fit axis, signed tangent and signed
Poincare once. Freeze those experts. Fit three selectors from zero:
intercepts only, current query radius, and
[key tilt](projected_query_mixture.md#read-key-strength-relative-to-source-radius).
All store six coefficients; only the last two train all six. Each fit
uses the same 48 batches of eight intact question pairs, step length 0.125
and equal parts CE and weakest-lane loss. This matches the update budget,
not the runtime: key tilt reads the prior keys again. Restore all policies
from their pinned checkpoints after fitting all orders. Verify the three
embedded expert IDs in every selector.

Two **offline** controls replay the learned key-tilt weights as constant
log-weight intercepts. This works here because there is one layer and
only the final prediction matters. Identity replay must preserve each
strict win and match logits within 1e-5. Permuted replay transposes the
slot-order and stronger-role bits of the source row. Within each fixed
assignment, read token, pressure and question, each stronger role then
receives both donor signs equally often. The same multiset of final
weights is used (tolerance 1e-6). This is not a general decoder API.

**Decision.** Count an assignment only when both requested items strictly
beat their respective rivals. Key tilt must beat static, radial and
permuted in **every** order. Report beating all three singles separately.
One shared ordinary baseline and eight arms per order total 14,400 test
reads and 864 training updates. No calibration set or post-test refitting.

|Policy|Order 17 / 288|Order 41 / 288|Order 97 / 288|Mean NLL|
|---|---:|---:|---:|---:|
|Ordinary (shared)|0|0|0|2.14787|
|Axis|120|120|120|1.00401|
|Signed tangent|132|120|120|1.23238|
|Signed Poincare|0|24|24|2.52903|
|Static|132|132|132|1.00765|
|Radial|156|156|156|0.95930|
|Key tilt|132|132|132|1.00692|
|Identity replay|132|132|132|1.00692|
|Permuted replay|132|132|132|1.00792|

**Reference CPU result: both criteria failed.** The same pairs passed
under key tilt, static and permuted. A small NLL gain over permutation
did not change strict correctness. Radial gained 24 pairs and lost none
against key tilt in each order. All gains occurred at Q = 1.20, with
pressure 2 and a stronger outer key or pressure 3 and a stronger inner
key. Full-vocabulary strict top-1 pair counts matched the table.

**Exploratory follow-up.** At Q = 1.00, pressure 3 and a stronger inner
key, signed tangent alone solved 12/12 pairs in every order; radial and
key tilt each solved 0/12. Choosing the best single *after seeing test
answers* per Q yields 168/156/156 pairs; splitting also by stronger role
yields 180/168/168. These are hindsight counts, not deployable policies.
They motivate testing whether key tilt adds information **alongside**
radius instead of replacing it. The orders reuse one artificial task;
the result does not establish an effect on real language.

## Keep radius and test the sign

```sh
cargo build --locked -p st-nn --features portable-host-lm --example query_geometry_cue
exe=target/debug/examples/query_geometry_cue
"$exe" --residual-plan
"$exe" --residual-run
```

Reuse the key-pressure decoder, 768 training rows, three orders and
expert fits. Evaluate on circular distance **2**, not training distance 1
or the previous test distance 3. This changes symbol combinations, not
the role or key construction. There are 1,152 rows (576 intact pairs).
Per order compare radial (six coefficients) with two
[residual selectors](projected_query_mixture.md#keep-radius-and-add-a-key-residual)
(nine each): radial plus absolute tilt, and radial plus signed tilt. All
start at zero. Replay the signed selector's final weights unchanged and
permuted as above. In total: 864 updates and 28,800 predictions.

The primary criterion is a strict signed-selector win over **each** of
radial, magnitude and permuted on `both_pair` in **every** order. The
separate single-expert comparison uses the same strict rule. Reference
CPU counts and mean full-vocabulary NLL:

|Policy|17|41|97|NLL|
|---|---:|---:|---:|---:|
|Ordinary (shared)|0|0|0|2.14787|
|Axis|240|240|240|1.00401|
|Signed tangent|264|240|240|1.23238|
|Signed Poincare|0|48|48|2.52903|
|Radial|312|312|312|0.95930|
|Magnitude|312|312|312|0.95925|
|Signed|312|312|312|0.95872|
|Identity replay|312|312|312|0.95872|
|Permuted replay|312|300|312|0.95979|

**Primary failed.** Radial, magnitude and signed solved exactly the same
pairs, not just the same number. Strict full-vocabulary top-1 pair counts
matched the table. Signed beat every single expert, but so did radial.
The small NLL gain in all three orders is not a gain in strict accuracy.
At Q = 1.00, pressure 3, stronger inner key, tangent solved 24/24 pairs
per order while all three learned mixtures solved 0/24. Signed increased
the tangent weight by only 0.28 to 0.38 percentage points over radial
there. The signal changed routing without reversing the losing margin.
These are repeated layouts on one synthetic decoder, not independent
language tasks or evidence of transfer to pretrained weights.

## Does rescaling help routing?

```sh
cargo build --locked -p st-nn --features portable-host-lm --example query_geometry_cue
exe=target/debug/examples/query_geometry_cue
"$exe" --rms-plan
"$exe" --rms-run
```

This is a **repeat on the exposed distance-2 fixture**, not fresh test
data. Cross all three selectors with ordinary and
[damped RMS updates](projected_query_mixture.md#inspect-the-scale-of-the-selector-inputs).
Use only the current training batch for the moments, damping 1/256 and
the same 0.125 coefficient distance in every arm. The report includes
mean squares, gradients and post-step coefficients for all 864 selector
steps. Including the shared experts gives 1,296 updates. The two replays
now use the signed RMS arm. Total predictions: 39,168.

To pass, signed RMS must strictly beat each other selector and the
permuted replay on intact pairs in every order. The separate comparison
to all three single experts also requires strict wins in every order.
**Both failed** in the reference CPU run. The ordinary selectors matched
the previous experiment. Full-vocabulary strict top-1 pair counts matched
these two-candidate counts:

|Selector|17|41|97|Mean NLL|
|---|---:|---:|---:|---:|
|Radial|312|312|312|0.95930|
|Radial RMS|288|288|288|0.99814|
|Magnitude|312|312|312|0.95925|
|Magnitude RMS|240|240|240|1.05953|
|Signed|312|312|312|0.95872|
|Signed RMS|240|240|240|1.05713|
|Identity replay|240|240|240|1.05713|
|Permuted replay|240|240|228|1.06357|

Signed RMS gained no pairs and lost the same 72 in each order: outer
strong at pressure 2 and Q = 1.00 or 1.20, and inner strong at pressure 3
and Q = 1.20. The earlier inner-strong Q = 1.00, pressure 3 case stayed
at 0/24 despite tangent alone scoring 24/24.

**Descriptive diagnostics.** Change only which role has the stronger key.
Mean total variation between the two three-way mixing distributions
increased from 0.0101 to 0.0617. For each update, sum the squared changes
within each coefficient type and divide by the squared total step. Averaged
over steps and orders, signed tilt's share rose from 0.77% to 45.16%,
while the intercept share fell from 67.89% to 2.92%. Greater sensitivity
did not imply better assignment. This comparison does not isolate a causal
effect of the intercept share.

## Preserve intercepts per step

```sh
cargo build --locked -p st-nn --features portable-host-lm --example query_geometry_cue
exe=target/debug/examples/query_geometry_cue
"$exe" --slope-plan
"$exe" --slope-run
```

Repeat the six RMS comparison arms on the same exposed pairs. Add
[slope-only RMS](projected_query_mixture.md#preserve-the-slope-budget)
for magnitude and signed tilt. Radial alone would duplicate the plain
update. The signed slope arm must strictly beat each of the seven other
selectors and its permuted replay in every order. The separate comparison
to the three single experts is unchanged. The run takes 1,584 updates and
46,080 predictions. Each of the 288 new steps also records
`same_loss_plain`: the ordinary proposal on the **same** gradient and
starting coefficients. These proposals are not applied. The run rejects
any difference in the stored intercept bits at those steps.

Reference CPU results (intact pairs out of 576; strict full-vocabulary
top-1 counts were identical). The original six arms matched the previous
table. Both replays now use signed slope RMS.

|Selector|17|41|97|Mean NLL|
|---|---:|---:|---:|---:|
|Signed, plain|312|312|312|0.95872|
|Signed, full RMS|240|240|240|1.05713|
|Magnitude, slope RMS|288|288|288|0.97483|
|Signed, slope RMS|312|288|288|0.96975|
|Identity replay|312|288|288|0.96975|
|Permuted replay|300|288|288|0.97451|

**Primary failed; the single-expert comparison passed.** Of the 72 pairs
lost to full RMS, the slope rule recovered 72, 48 and 48. It solved
no pair missed by the ordinary signed selector. The remaining 24 losses
in orders 41 and 97 all had Q = 1.20, pressure 3 and a stronger inner
key. At Q = 1.00 with the same pressure and key assignment it still
solved 0/24 in each order, versus 24/24 for tangent alone.

**Post-hoc diagnostic.** At Q = 1.20 in that slice, decompose the change
from ordinary to slope-only in log(tangent weight / axis weight). Across
the three orders, the key term added 0.074 to 0.106, but the radial term
subtracted 0.174 to 0.196 and the intercept term subtracted 0.192 to
0.194. The latter difference accumulated because later gradients changed,
not because the step altered an intercept relative to its own plain
proposal. This is a decomposition of selector logits, not a causal
attribution of answer quality or a result on natural language.

## Branch from a trained radial selector

```sh
cargo build --locked -p st-nn --features portable-host-lm --example query_geometry_cue
exe=target/debug/examples/query_geometry_cue
"$exe" --adapter-plan
"$exe" --adapter-run
```

Reuse the pressure fixture and its already examined comparison rows. For
each order, train the three experts once, freeze them, then fit a radial
selector. Restore that same checkpoint for each of four continuations.
Repeat the same 48 batches with step length 0.125 and pair mix 0.5. Train
the radial coefficients again, train all coefficients with signed tilt,
or [train only the new key slopes](projected_query_mixture.md#train-only-the-key-residual)
with absolute or signed tilt. New slopes start at zero. Each continuation
records its parent ID and starting parameters. The two key-only arms
check unchanged radial bits after every step and the original checkpoint
ID after restore and removal of the residual.

The run takes 1,152 updates and 35,712 predictions, counting the shared
training once per order. The primary criterion requires signed key-only
to beat the anchor, the other three continuations and its permuted replay
strictly in every order. The secondary compares it to each single expert.
Reference CPU results: intact pairs out of 576; strict full-vocabulary
top-1 pair counts were identical. NLL is averaged over rows and orders.

|Selector|17|41|97|Mean NLL|
|---|---:|---:|---:|---:|
|Radial anchor|312|312|312|0.95930|
|Continue radial|312|312|312|0.89791|
|Continue jointly, signed|312|312|312|0.89791|
|Magnitude key only|312|312|312|0.95578|
|Signed key only|312|312|312|0.95377|
|Identity replay|312|312|312|0.95377|
|Permuted replay|312|300|312|0.95980|

**Primary failed; the single-expert comparison passed.** Signed key-only
neither gained nor lost a pair relative to the anchor in any order.
It changed the routing: flipping the stronger key changed the expert
distribution by mean total variation 0.088, 0.048 and 0.039, versus zero
for radial. At pressure 3 with a stronger inner key it retained 24/24 at
Q = 1.20 but still solved 0/24 at Q = 1.00, where tangent alone solved
24/24. Greater sensitivity did not translate into better decisions. These
are repeated orders on a synthetic fixture, not a held-out language test.

## Select or mix at fixed weights

Reuse a saved JSON report from `--adapter-run`. Only the first command
below builds the example. Neither selection command trains anything.

```sh
cargo build --locked -p st-nn --features portable-host-lm --example query_geometry_cue
exe=target/debug/examples/query_geometry_cue
"$exe" --selection-plan
"$exe" --selection-run < adapter.json
```

The replay accepts up to 32 MiB on stdin. It checks the source plan and
order, reconstructs all three experts and five selectors per order from
their coefficients and compares all 24 checkpoint IDs before inference.
Keep an independent digest of the input file: IDs supplied in the same
report check consistency, not provenance. The replay ignores prior
predictions. It runs [top-1 routing](projected_query_mixture.md#select-one-expert-at-inference)
on 17,280 prompts (5 selectors x 3 orders x 1,152 rows). The nested
`source_plan` counts describe the earlier run only.

Reference CPU replay on the same exposed pairs. Each soft selector solved
312/576 in each order. Below are pairs solved with selection, and mean
token NLL over all three orders before and after the change.

|Selector|17|41|97|Soft NLL|Selected NLL|
|---|---:|---:|---:|---:|---:|
|Radial anchor|336|312|312|0.95930|0.86788|
|Continue radial|336|312|312|0.89791|0.86788|
|Continue jointly, signed|360|312|312|0.89791|0.85867|
|Magnitude key only|336|312|312|0.95578|0.86788|
|Signed key only|336|312|312|0.95377|0.86788|

No previously solved pair was lost. **No selector gained pairs in all
three orders.** Because this fixture has only one layer and one head,
we can cross-check the last query against the saved single-expert logits
for its largest soft weight. There were no ties. All 1,883,520 logits
matched exactly. This shortcut is not valid for general decoders.

Two failures are distinct. With a stronger inner key at Q = 1.20,
pressure 4, the signed key-only arm already favored tangent. Selecting
it recovered 24 pairs in order 17. At Q = 1.00, pressure 3, the same
selector favored axis in every order, so selection alone could not
recover the 24 pairs solved by tangent. Joint training recovered those
additional 24 only in order 17.

**Post-hoc boundary check.** At Q = 1.00 the radial term is zero.
For the latter slice the final tangent-minus-axis selector logit in the
joint arm was +0.00672, -0.09779 and -0.12758. In order 17 the key
term (+0.01452) just outweighed the intercept difference (-0.00780).
In the other two orders it did not. These are selector margins, not
answer logits or evidence of improved natural-language generalization.

## Teach the selector on matched changes

Use the **adapter** report above as input, not the selection replay.
The same source plan and 24 checkpoint IDs are checked before training.

```sh
"$exe" --teaching-plan
"$exe" --teaching-run < adapter.json
```

Branch three ways from each trained radial selector with a zero signed
key column. Keep the order of the inner-strong pairs, placing each
outer-strong counterpart immediately after its match. Retrain the language
control in this new order too. Update all nine coefficients for 48 batches
of 16 rows per arm and order, step length 0.125 and pair mix 0.5.
Language uses paired decoder loss. Expert and crossed use
[relative expert costs](projected_query_mixture.md#teach-relative-expert-costs)
with contrast mix 0 and 0.5. Equal updates do not imply equal cost:
2,304 language training rows and 13,824 single-expert teacher rows in all.
After 432 updates restore all nine fits for soft and selected inference
(20,736 predictions). Nested source counts are historical.

Reference CPU run on the same exposed synthetic rows. Each entry is
pairs solved out of 576; NLL is the mean over the three orders.

|Objective|Soft 17/41/97|Selected 17/41/97|Soft NLL|Selected NLL|
|---|---|---|---:|---:|
|Language|312/312/312|360/312/312|0.90247|0.85867|
|Expert|240/240/252|336/312/312|1.04059|0.86788|
|Crossed|240/240/264|336/312/312|1.04386|0.86788|

**Primary failed.** Selected crossed did not beat both other arms in
every order. It made exactly the same selections as expert and lost
24 pairs to language in order 17, all at Q = 1.00, pressure 3, stronger
inner key. Tangent had lower risk than axis on all 24, but crossed chose
axis. The three orders are not independent models.

**Post-hoc check.** At pressure 3, subtract the outer-strong value of
`R_axis - R_tangent` from its inner-strong value. The mean difference
was negative at training Q = 0.70 and positive at training Q = 1.30 in
every order. The inner-minus-outer tilt was negative at both. In the
additive selector the intercept and radial term cancel in this contrast,
leaving a constant slope difference times tilt change. That cannot match
both signs. This limitation concerns the matched logit gaps, not every
possible top-1 decision or language tasks in general.

## Does radius change the key response?

Use the same saved `--adapter-run` JSON as for the teaching experiment:

```sh
"$exe" --quadratic-plan
"$exe" --quadratic-run < adapter.json
```

Cross two objectives (language or crossed teaching) with the additive
selector and two [quadratic extensions](projected_query_mixture.md#let-radius-modulate-the-key-response).
Both extensions start with a zero fourth coefficient. Update all 9 or 12
coefficients for 48 steps of length 0.125 per fit on the same matched
orders as above. Totals: 864 updates, 6,912 language and 20,736 individual
teacher training rows, then 41,472 final reads. The two additive arms
reproduced the previous step records, checkpoint IDs and predictions.

Reference CPU run, pairs solved out of 576 by order and mean token NLL:

|Objective and feature|Soft 17/41/97|Selected 17/41/97|Soft NLL|Selected NLL|
|---|---|---|---:|---:|
|Language, additive|312/312/312|360/312/312|0.90247|0.85867|
|Language, radius squared|312/312/312|336/312/312|0.90265|0.87539|
|Language, radius times tilt|312/312/312|360/312/312|0.90245|0.85867|
|Crossed, additive|240/240/264|336/312/312|1.04386|0.86788|
|Crossed, radius squared|240/240/264|336/312/312|1.04202|0.86788|
|Crossed, radius times tilt|240/240/264|336/312/312|1.04360|0.86788|

**Primary failed.** Selected crossed interaction solved exactly the same
pairs as both crossed controls in each order. The language interaction
recovered 24 pairs over the squared control in order 17, but none over
the additive baseline. Two distinct training radii make squared radius
an affine function of radius on the training support; this control
matches parameter count, not the number of independent training features.

**Mechanism: one of three orders.** At pressure 3 compute the mean change
in the tangent-minus-axis selector logit from outer-strong to inner-strong
using the final coefficients and analytic training features. The crossed
interaction needs negative then positive changes as Q increases:

|Order|Q = 0.70|Q = 1.30|
|---|---:|---:|
|17|-0.13360|+0.08996|
|41|-0.12532|-0.00711|
|97|-0.17352|-0.03740|

**Post-hoc distance check.** To match the two mean teacher changes at
pressure 3 exactly, divide each by the corresponding mean tilt change.
The two required slopes determine B and W in `B + W*r`, the tangent-minus-axis
key slope. Starting with both key columns zero, even splitting the required
coefficients equally and oppositely across these experts takes at least
`hypot(B, W) / sqrt(2)` in parameter distance: about 11.53, 11.03 and
11.53, versus 6 total travel. This bound concerns **exact magnitudes**,
not the sign change, ranking, or accuracy. The rows were already exposed;
this is not evidence about new language data.

## Does the full feature metric help?

Use the same radial anchors and frozen experts as above:

```sh
"$exe" --gram-plan
"$exe" --gram-run < adapter.json
```

Keep the interaction selector `[1, r, t, r*t]` in every arm. Compare plain
gradient, diagonal RMS and the [full feature Gram](projected_query_mixture.md#account-for-correlated-selector-inputs).
Both scaled steps use damping 1/256. Each fit takes 48 steps of length
1/8 on matched batches of 16. The two plain arms reproduced the preceding
interaction step records, checkpoint IDs and predictions. These are three
orders of an exposed synthetic fixture, not three independent models.

Reference CPU run, pairs solved out of 576 by order and mean token NLL:

|Objective and step|Soft 17/41/97|Selected 17/41/97|Soft NLL|Selected NLL|
|---|---|---|---:|---:|
|Language, plain|312/312/312|360/312/312|0.90245|0.85867|
|Language, RMS|312/312/312|336/312/312|0.88806|0.86788|
|Language, Gram|312/312/312|336/336/312|0.89200|0.86087|
|Crossed, plain|240/240/264|336/312/312|1.04360|0.86788|
|Crossed, RMS|312/312/288|336/312/312|0.97726|0.86788|
|Crossed, Gram|312/312/288|336/312/312|0.97838|0.86788|

**Primary failed.** With hard selection, crossed Gram had to beat both
crossed controls in every order. All three solved identical sets. With
soft mixing, Gram and RMS each recovered the same 72, 72 and 24 pairs
over plain crossed training, losing none. Neither beat plain language
training on soft pair count.

**Mechanism passed, but not uniquely.** At pressure 3 the mean change
in the tangent-minus-axis logit defined above had the requested signs
in all three crossed Gram orders (low Q: -0.349, -0.477, -0.399; high Q:
+0.271, +0.264, +0.066). Diagonal RMS also passed in all three orders.
At Q = 1, the interaction term vanishes. The 24 inner-strong pairs at
pressure 3 still failed under every crossed soft fit. Learning to reverse
the response at the training radii did not guarantee the right decision
at the midpoint.

## Does relative risk change the midpoint?

Starting from the same saved adapter report, change the expert target
from a risk difference to a [log risk ratio](projected_query_mixture.md#teach-risk-ratios-instead-of-differences).

```sh
"$exe" --log-risk-plan
"$exe" --log-risk-run < adapter.json
```

Use the matched blocks above with both mixes at 0.5. Cross target type
and plain versus diagonal RMS steps on the interaction basis. Also test
log risk with RMS on additive and squared-radius selectors. Risk offset
and RMS damping are separate controls, both fixed at 1/256. Each fit takes
48 steps of length 1/8; all 18 fits finish before scoring. The two
difference arms reproduced the preceding step records, IDs and predictions.

Reference CPU run, 576 pairs per order, mean token NLL across orders:

|Target, basis, step|Soft 17/41/97|Selected 17/41/97|Soft NLL|Selected NLL|
|---|---|---|---:|---:|
|Difference, interaction, plain|240/240/264|336/312/312|1.04360|0.86788|
|Difference, interaction, RMS|312/312/288|336/312/312|0.97726|0.86788|
|Log, interaction, plain|240/240/240|360/336/336|1.07982|0.84387|
|Log, interaction, RMS|300/288/312|360/312/312|0.98272|0.86284|
|Log, additive, RMS|264/264/240|360/336/336|1.01963|0.84269|
|Log, radius squared, RMS|312/312/312|336/312/312|0.97736|0.86788|

**Primary failed.** Selected interaction with log risk and RMS gained
24/0/0 pairs over difference and RMS, losing none. Strict improvement
was required in every order. It did not beat both other log RMS bases.
The training-radius sign reversal at pressure 3 held in two orders, not
three.

**Secondary finding.** With plain updates on the interaction basis,
switching to log risk recovered 24 pairs in each order without losses
under selection. Those totals equal the union of pairs solved by the
three frozen experts, not all 576 pairs. Additive log RMS also reached
that count, so this is not evidence that the interaction was necessary.
Soft mixing did not recover those midpoint pairs and its mean NLL rose.

**Post-hoc boundary check.** At Q = 1, only tangent solved pressure 3
inner-strong and only axis solved pressure 2 outer-strong. Both radial
terms vanish, so tangent minus axis is `B + V*t` (intercept and key
slope differences). In the plain log fits the two gaps were respectively
+0.219/+0.147/+0.137 and -0.194/-0.104/-0.131. Substituting just B or
just V into the plain difference fits never produced both required signs
in any order. This calculation uses saved coefficients, not refitting.
The task and its errors were already exposed; this does not establish
generalization to new language data.

## Can a mixture keep the selected key?

Use the adapter report and save the preceding log-risk report as
`log-risk.json`. Replay the 18 final fits without learning or changing
the queries. Both plans and the checkpoint IDs are checked before scoring.

```sh
"$exe" --key-margin-plan
"$exe" --key-margin-run log-risk.json < adapter.json
```

Use [key margin](projected_query_mixture.md#retain-an-attention-margin-without-always-picking-one-expert)
with `retain=0.5` throughout. Reuse the saved soft and selected results
as controls. Reference CPU run: 576 pairs per order, 20,736 new reads,
mean token NLL across orders. These are exposed synthetic examples.

|Target, basis, step|Margin pairs 17/41/97|Soft NLL|Margin NLL|Selected NLL|
|---|---|---:|---:|---:|
|Difference, interaction, plain|336/312/312|1.04360|1.01148|0.86788|
|Difference, interaction, RMS|336/312/312|0.97726|0.95922|0.86788|
|Log, interaction, plain|360/336/336|1.07982|1.02744|0.84387|
|Log, interaction, RMS|360/312/312|0.98272|0.96352|0.86284|
|Log, additive, RMS|360/336/336|1.01963|0.98399|0.84269|
|Log, radius squared, RMS|336/312/312|0.97736|0.96152|0.86788|

**Primary passed.** For plain log interaction the solved sets matched
selection in each order, gaining 120/96/96 pairs over soft with no losses.
Both reads of every recovered midpoint pair (Q = 1, pressure 3, inner
strong) still used all three experts. A constant halfway pull would miss
all those pairs, computed from the saved gaps. All 18 fits matched the
selected sets, including under strict vocabulary top-1. Of all read rows,
18,072 stayed soft, 2,520 changed but remained mixed and 144 became
one-hot. Matching decisions did not match selected NLL.

**Post-hoc limit.** Here the two positive symbol logits are proportional
to the corresponding attention probabilities. Their log ratio therefore
measures a pre-softmax score difference. In the primary fits every one of
the 696 remaining wrong reads had a negative difference for **all three**
experts. Even the closest expert missed by 0.00379, versus a maximum
gap reconstruction error below 0.000002. No convex mix of these fixed
scores can reverse those comparisons. This argument depends on the
one-head readout, not a property of general language models.

## Learn the amplitude of each expert

Keep the plain log-interaction selector and the preceding half-margin
rule fixed. Replace only the three experts. Use the same saved adapter
and log-risk reports; compare against the original key-margin output
offline. The new fits do not use prior predictions.

```sh
"$exe" --expert-gain-plan
"$exe" --expert-gain-run log-risk.json < adapter.json
```

For each order and expert, start at the original zero gate and calibrated
gain. [Train gate and gain](projected_query_mixture.md#learn-an-experts-score-gain)
in one step of length 1/8 per batch, using the same 48 batches and
50% paired loss. The fixed-endpoint fit starts again from zero but fixes
gain to the final learned value from its first step. This control needs
the joint fit first; it is not an independent equal-compute alternative.
The other two controls exchange only the raw gains after training.
All 864 updates precede the 55,296 new reads (each single and the
frozen selector, four branches per order). The decoder stays fixed.

Reference CPU run, 576 pairs per order. Strict vocabulary top-1 pair
counts matched the two-answer comparison. NLL is the mean over tokens.

|Expert gate and gain|Frozen selector 17/41/97|NLL|Axis alone 17/41/97|Axis NLL|
|---|---|---:|---|---:|
|Saved gate, original gain|360/336/336|1.02744|240/240/240|1.00401|
|Joint gate and gain|528/504/504|0.40631|576/576/576|0.16572|
|Saved gate, learned gain|552/552/552|0.50297|576/576/576|0.14746|
|Joint gate, original gain|288/288/288|1.14401|240/240/240|1.08303|
|Gate fit at fixed endpoint|528/504/504|0.39228|576/576/576|0.14964|

**Primary passed, stronger controls failed.** Joint training recovered
168 pairs per order with no losses and lower NLL than the saved selector.
It did not beat transplanting the gain on pair count, or keeping the
endpoint fixed throughout training. The best single beat the mixture.
This identifies a score-amplitude constraint, not an advantage of the
joint optimizer, curved geometry or routing on language.

**Post-hoc mechanism.** The original axis contribution to the two-key
gap is bounded by approximately 1: the calibrated gain times the difference
of bounded source coordinates. In 240 pairs the opposing QK advantage
`2 * Q * pressure / sqrt(24)` exceeds this even with a saturated gate.
The learned axis multiplier rose to 3.38-3.42 times its original value.
Axis then solved all 696 previously unsupported reads. The frozen selector
still missed 48/72/72 reads. All chose tangent; none was a correct choice
overturned by interpolation. These are repeated orders on an exposed
one-layer task where a single coordinate encodes the correct role.

## Can the gate follow a rotated role?

The compass control gives the two roles opposite queries of equal length:
`+a e0` and `-a e0`. Unlike the previous task, radius alone cannot reveal
the role. Train at `a=1`. Change the candidate radius, or rotate Q and K
together so that the read and role direction moves from e0 to e2. This
leaves the cue on e1, the **read** QK gap and the symbol values unchanged.
This tests one quarter turn, not arbitrary rotation invariance.

```sh
cargo build --locked -p st-nn --features portable-host-lm --example query_geometry_cue
exe="${CARGO_TARGET_DIR:-target}/debug/examples/query_geometry_cue"
"$exe" --compass-plan > compass-plan.json
"$exe" --compass-run > compass.json
# Optional: matching native Python extension and Node wasm-bindgen JS.
python bindings/st-py/tests/query_compass_transfer.py /path/to/spiraltorch_wasm.js compass.json
```

The plan contains the training archive, six decoder digests, rows and
orders. Use adjacent labels and read magnitudes 0.7/1.3 to train, opposite
labels and 0.8/1.0/1.2 to test. Each basis starts with mean absolute
channel-zero gap 1 over the two training reads. Cross fixed vs learned
gain with three pair shuffles, keeping the paired loss and step budget
above. All 24 fits finish before the first comparison. These are repeated
views of the same toy, not independent samples.

`direct` follows plan frame order: straight then rotated for each of
1, 0.25, 2.5. Copy only the final gate and gain, **not** the checkpoint's
QKV, onto the changed decoder. `oracle` rotates the slopes and the source
axis too, using the known turn. It is not unassisted transfer. Each
record retains six symbol logits after checking that the remaining 103
are zero; NLL and strict top-1 use all 109. The optional client check
restores each pinned checkpoint on its original base and compares both
full and cached logits to Rust on the first test pair, not all frames.

Reference CPU run with learned gain. Counts require **both** prompts
correct out of 288 pairs, identical for two-answer and vocabulary top-1.
Single counts apply to all three orders; triples are 17/41/97.

|Basis|1 straight|1 rotated|0.25 straight|0.25 rotated|2.5 straight|2.5 rotated|
|---|---:|---:|---:|---:|---:|---:|
|Ordinary attention|0|0|0|0|0|0|
|Axis 0|288|0|264|0|288|0|
|Signed cosine|288|288|288|288|288|288|
|Signed tangent|288|288|288|288|288|288|
|Signed Poincare|288|288|228/216/216|240/216/216|288|288|

Cosine passed the primary criterion (perfect in all direct frames and
lower NLL than unaligned axis on every rotation). Tangent also passed.
With fixed gain cosine solved only 120 pairs per frame. The oracle
restored every straight output exactly. Rotation-invariant scores alone
do not make an affine gate rotation-invariant.

**Post-hoc check:** at the smallest radius all 396 missed Poincare
pair instances had the correct sign but insufficient strength against
key pressure. With `u(t) = 0.96 t / sqrt(1 + t^2)`, the maximum two-role
gap is `16 gain atanh(u(a)) atanh(u(q))` here. That exceeded the opposing
QK gap on every miss, but multiplying by `abs(2 channel_zero - 1)`
left it below the gap. This does not establish a general advantage for
cosine over tangent or for any geometry on natural language.

## Split the step budget

Use the same executable and `compass.json` reference as above:

```sh
"$exe" --compass-split-plan > split-plan.json
"$exe" --compass-split-run > split.json
```

Compare each trial to the original `joint=true` trial with matching
basis and order. The new fits never consume the reference predictions.
The first batch uses gate-only normalization because the initial gain
gradient is zero. Then [split squared travel](projected_query_mixture.md#reserve-separate-gate-and-gain-travel)
between gate and raw gain for 47 steps. All 36 fits have the same
per-step distance, not necessarily the same endpoint displacement.

**Primary missed.** For signed Poincare, a half split had to recover
complete pairs without losing any and lower mean NLL for each order
across both small-radius frames, with no pair losses elsewhere. Each
column counts both prompts correct out of 576 pair instances. Other
shares are controls, not replacements for the primary.

|Squared share for gain|17|41|97|Small-radius mean NLL|
|---|---:|---:|---:|---:|
|Joint gradient|468|432|432|0.77781|
|0.25|396|432|432|0.80270|
|0.50|456|432|432|0.79773|
|0.75|444|468|432|0.78476|

**Post-hoc score conflict.** The far candidate and the orthogonal cue
can both benefit from the repulsive channel. Write the attention scores
as `K_i + w D_i^2`, with K the scaled QK term, w the effective positive
repulsion and D the Poincare distance from the read. For a weaker far
target F to beat the near rival N requires
`w > (K_N - K_F) / (D_F^2 - D_N^2)`. If the cue C is even farther,
F outranks it only for `w < K_F / (D_C^2 - D_F^2)` since `K_C = 0`.
At radius 0.25 these intervals are disjoint in 48 of the 144 weak-far
prompts per frame. For example at read 1 and pressure 4 the lower
bound is 0.52037 and the upper bound 0.40085. No scalar can put F
first in attention there. This is **not** an impossibility of answering:
the cue contributes zero value. Indeed 24 of 288 such instances across
both frames and all three orders were answered correctly by the joint
reference. Nor does cue mass directly reverse the two candidates' order.

## Antipodal contrast

Keep the original `compass.json` for offline comparison. Run:

```sh
"$exe" --compass-odd-plan > odd-plan.json
"$exe" --compass-odd-run > odd.json
```

Change only the score basis to [odd Poincare](projected_query_mixture.md#signed-pair-scores).
Keep the same initial raw gain as signed Poincare, frozen QKV, rows,
pair orders and 48 steps of length 1/8. Fit the gate with fixed or
learned gain for each order before evaluating. In `signed_replay`, keep
the odd fit and change only the read-time basis back to signed Poincare.
The runner does not consume any reference predictions.

Each count requires both answers correct, pooling straight and rotated
frames at radius 0.25 (576 pairs per order). Two-answer and full-vocabulary
strict wins agreed. NLL is per answer over all 109 tokens, averaged over
both frames and all three orders. Gain is learned unless marked fixed.

|Basis|17|41|97|NLL at 1|NLL at 0.25|NLL at 2.5|
|---|---:|---:|---:|---:|---:|---:|
|Signed Poincare|468|432|432|0.13034|0.77781|0.10449|
|Odd Poincare|576|576|576|0.10104|0.40386|0.10058|
|Signed replay of odd fit|576|576|576|2.35721|2.40588|0.11636|
|Odd Poincare, fixed gain|0|0|0|0.98932|1.78086|0.46977|
|Signed tangent|576|576|576|0.10130|0.24976|0.10171|
|Signed cosine|576|576|576|0.10288|0.10288|0.10288|

**Primary passed against signed Poincare.** Every order recovered pairs
and lowered small-radius NLL, with no lost pairs at any radius. These
are repeated views of one synthetic task. Tangent and cosine still had
lower small-radius NLL. This is not a language-model quality result.

**What changed?** For opposite candidates the score gap is unchanged at
fixed parameters. Replay never flipped their ranking. The recovered wins
therefore depend on the fit, not just changing the readout. Yet for far
targets at 0.25, replay assigned the correct answer nearly uniform
probability (within 1e-5 of 1/109) despite winning every time. Mean
correct probability rose from 43.9% (signed fit) to 89.4% (odd fit) for
far targets but fell from 72.0% to 57.5% for near targets. Reconstructing
attention from the scores suggests less mass on the orthogonal cue for
far targets and more on the read itself for near targets. These are
inferred weights, not a causal isolation of either effect.

## Isolate the diagonal

Does the read attend too strongly to itself? Compare `odd_poincare`
(on) to [`odd_past`](projected_query_mixture.md#signed-pair-scores)
(off). Only the geometric self score changes. Self QK, the causal mask,
all values, and all off-diagonal scores at a given gate stay intact.

```sh
"$exe" --compass-diagonal-plan > diagonal-plan.json
"$exe" --compass-diagonal-run > diagonal.json
# Optional: matching native Python extension and Node-target WASM.
python bindings/st-py/tests/query_compass_transfer.py /path/to/spiraltorch_wasm.js diagonal.json
```

Train both variants with learned gain on the same three shuffles and
initial conditions as above. Finish all 288 updates before scoring.
Each checkpoint is read twice on each direct frame: `direct` uses its
training basis, `diagonal_replay` swaps only that basis. Compare
`roles.near` and `roles.far` under both. The client check covers the
training decoder only (radius 1, straight): labels 0 and 3, 96 test
prompts per checkpoint, both bases, full and cached, Python and WASM.

Reference CPU run, radius 0.25, pooled over two frames and three orders.
NLL uses the full vocabulary; p is mean probability on the correct label.

|Train|Read|NLL|Near NLL|Far NLL|Near p|Far p|
|---|---|---:|---:|---:|---:|---:|
|On|On|0.40386|0.69615|0.11158|57.46%|89.45%|
|On|Off|0.11239|0.11300|0.11179|89.32%|89.43%|
|Off|On|1.18645|2.26923|0.10366|21.73%|90.15%|
|Off|Off|0.10385|0.10393|0.10377|90.13%|90.14%|

**Primary passed.** Comparing matched train/read modes, each order
lowered both near and overall NLL and retained every correct pair at
every radius. Far NLL also fell in each order. Switching off just at
read time recovered most of the near loss but slightly worsened far
NLL. The converse switch hurt near predictions substantially. All four
cells got every pair right, so accuracy alone cannot detect this.

**Post-hoc limit of this fixture.** With attention masses u and v on
the correct and rival symbols, the read residual has squared norm 4.
The two disjoint value pairs add `2(u^2+v^2)`. Layer normalization
(width 24, epsilon 1/12) and the frozen output head give the target logit
`4u / sqrt((6+2(u^2+v^2))/24)`. At u=1, v=0 this reaches its upper
bound of `4 sqrt(3)` and the other 108 logits are zero. Since rival
logits cannot be negative, the NLL lower bound is
`log(1 + 108 exp(-4 sqrt(3))) = 0.10058`. The matched off mode is close
to this bound, not better than the earlier signed cosine at this radius.
These are repeated views of one synthetic task, not independent samples
or evidence for masking self attention in general language models.

## When the current value matters

The previous read token carried no value. This control requires both
the **symbol** of an earlier item and a **bank bit** to predict one
answer ID, `4 * bank + symbol`. A cue chooses the near or far item.
The read cannot reveal the symbol. Both items and the read contain
copies of the bit, but only one source can pass it through V to the
frozen output head. Tests contradict the copies to check this property.

```sh
"$exe" --compass-payload-plan > payload-plan.json
"$exe" --compass-payload-run > payload.json
python bindings/st-py/tests/query_compass_transfer.py /path/to/spiraltorch_wasm.js payload.json
```

All four decoders use the same IDs, embeddings, keys, labels and head.
Only two blocks in the serialized projection vary:

* **Q:** at radius 0.25, the two candidate directions are either
  `+/-e0` or `+/-0.8 e0 + 0.6 e2`. The second case changes their mutual
  cosine from -1 to -0.28 and their alignment to the read along e0.
* **V:** the item values always supply the symbol. The bank component
  comes from the two items (`current=false`) or only the read
  (`current=true`). The read residual is orthogonal to the head.
  The read key is 32, the two item keys are 32 plus/minus pressure,
  and the cue key is zero. Turning off geometric self bias does not
  mask the read or disconnect its value.

Train on 1,024 rows (adjacent symbols, read strengths 0.7/1.3); test on
768 rows (opposite symbols, 0.8/1/1.2). Set the initial raw gains from
the antipodal training gap and keep them the same across frames. Use
the three pair orders above, paired loss weight 0.5, 64 joint gate/gain
updates of length 1/8 per fit. Fit all 36 policies before scoring any.
Each trial's `frame` selects its own base archive. `direct` uses the
trained basis. The two odd bases also have a `diagonal_replay` with only
their read-time basis swapped. The optional client check covers 48
prompts per policy and read mode, comparing all 148 logits with Rust
through both full and cached Python and WASM inference.

Mean 148-way answer NLL over three orders, direct read only:

|Directions|Bit source|Ordinary|Odd inclusive|Odd past|Signed cosine|
|---|---|---:|---:|---:|---:|
|Antipodal|Items|1.34116|0.54340|0.00670|0.15393|
|Antipodal|Read|1.61797|0.78119|0.26034|0.35895|
|Oblique|Items|1.34116|0.52988|0.00679|0.25479|
|Oblique|Read|1.61797|1.21080|0.26053|0.43624|

**Primary prediction failed.** Define D = NLL(odd past) minus
NLL(odd inclusive). We expected D to increase when the bit moved to
the read in both directions and every order. This happened only once
in six comparisons. Odd past had lower NLL in all 12 matched fits.
These are reused synthetic rows and orders, not independent trials.

**Post-hoc diagnosis.** On oblique/read, inclusive got 0/384 complete
pairs in each order. Past and cosine each got 384/384. Conditional
on the correct symbol, inclusive recovered the bit very well (bank
NLL 0.00003), but given the correct bank it lost the symbol (symbol
NLL 1.16008). Past traded some bit confidence (0.12127) for much better
symbol retrieval (0.01799). These conditional losses do not sum to the
full NLL. Inspect `direct.roles` and `direct.channel_zero`: on this frame
all inclusive fits favored the near direction for **both** cues. The
read-time swap never changed the two candidates' relative ranking.
Correct pairs required a change in the learned policy, not just a switch
at inference. This is not evidence that natural language uses this layout.

## Learn a separate current-slot score

Can the model read a bit from the current value without tying its
strength to the direction used to select an earlier item? Use the four
payload decoders above unchanged. Start at the same `odd_past` weights
with zero [self bias](projected_query_mixture.md#separate-current-and-past-attention).
Spend the same 1/8 step over gate, raw gain and **one additional scalar**
together. This matches travel and update count, not parameter count.

```sh
"$exe" --compass-self-plan > self-plan.json
"$exe" --compass-self-run > self.json
python bindings/st-py/tests/query_compass_transfer.py /path/to/spiraltorch_wasm.js self.json
```

Compare `trials[].direct` to `odd_past` in the saved `payload.json` by
`(frame, seed)`. Require identical archives, rows, order and initial gain.
`zero_replay` instead removes only the self bias from the newly trained
checkpoint. It is not a separately trained baseline. All 12 fits finish
before scoring: 768 updates and 21,504 predictions including four ordinary
reads and both modes for each fit. The client test checks 48 prompts per
fit and mode via full and cached reads, not every test prompt.

Mean 148-way NLL over three orders (lower is better):

|Directions|Bit source|Saved odd past|Learned|Zero replay|Mean self bias|
|---|---|---:|---:|---:|---:|
|Antipodal|Items|0.006699|0.006681|0.006741|-1.929|
|Antipodal|Read|0.260338|0.168126|0.370686|+1.383|
|Oblique|Items|0.006787|0.006722|0.006935|-1.737|
|Oblique|Read|0.260534|0.167643|0.366129|+1.363|

The primary condition held for both read-bit frames in all three orders:
lower NLL and no lost complete pairs. Both policies already got 384/384
pairs correct in every fit. Resetting the scalar changed no candidate
ordering but made NLL worse than the baseline. The learned gate and
gain are not interchangeable with their separately trained counterparts.

Post hoc, factor each target probability into mass on the eight answers,
probability of the right bank among answers, and probability of the right
symbol within that bank. Averaged over the two read-bit frames and three
orders, the changes in these negative logs are -0.03084, -0.06884 and
**+0.00714**, respectively. The symbol term got worse. This is a gain in
target likelihood, not accuracy. These reused synthetic rows, separate
baseline run and independently fitted frames do not establish that one
shared policy can switch between bit sources, or that this helps a
pretrained language model.

## Switch the bit source in one decoder

Give **both** sources a value. Can one fitted selector use a signed
instruction to take the bank bit from either the earlier items or the
current read, while a separate cue still selects the symbol?

```sh
"$exe" --compass-switch-plan > switch-plan.json
"$exe" --compass-switch-run > compass_switch.json
python bindings/st-py/tests/query_switch_transfer.py /path/to/spiraltorch_wasm.js compass_switch.json
```

This is a constructed routing test. The oblique decoder has one head of
width 24 and a 178-token vocabulary. Two independent signs at the read
give Q[3] (instruction) and Q[4] (nuisance) values of +/-0.5. Neither
changes the query norm, ordinary QK scores or V. Symmetric embedding
components carry these signs; the symbol head reads antisymmetric ones.
The correct symbol comes from an item even when the bit comes from the
read. This prevents solving the task by ignoring all past values.

Freeze three `odd_past` policies with the same cue slope (-3), raw gain
(2) and self biases -5, 0 and +5 respectively. Train only the selector
from zero. Compare static intercepts, a radial input and the two
[signed inputs](projected_query_mixture.md#route-on-a-signed-query-coordinate).
Only the static arm freezes slopes. Train on 4,096 conflicting rows:
adjacent symbol pairs, two read amplitudes, both cue choices, both
instructions and both nuisance signs. Keep each octet together in the
same 64-row batches across arms. Use pair mix 0.5, step length 1/8 and
64 updates per fit. All 12 fits finish before any probe (768 updates,
73,728 predictions). Probes use opposite symbols and three other read
amplitudes, once with conflicting bits and once with matching bits.

One quartet requires strict top-1 over the **whole vocabulary** for both
cues under both instructions. Require more complete conflict quartets
and lower conflict NLL against each control separately for each order
(17, 41, 97). Agreement is a secondary check. In a portable CPU run,
quartet counts were identical across orders; NLL below averages orders.

|Selector|Conflict quartets|Conflict NLL|Agreement quartets|Agreement NLL|
|---|---:|---:|---:|---:|
|Static|0/768|2.741381|768/768|0.094542|
|Radial|0/768|2.558703|768/768|0.123515|
|Nuisance axis|0/768|2.741381|768/768|0.094542|
|Instruction axis|768/768|0.459050|768/768|0.333399|

All nine comparisons passed, but agreement NLL **worsened**. Controls
answered half the individual conflict prompts correctly: the paired
instructions require different banks while their selector inputs are
identical. This tests learning a switch given a known informative axis.
It does not show axis discovery, a benefit over a non-geometric selector
given the same information, or an improvement on real language.
The transfer check restores all 12 checkpoints and compares both logits
and final mixture weights on one octet per amplitude, pressure and bank
in each split, via full and cached reads. Use only trusted local reports.

## Recover a rotated direction

Rotate the previous two Q coordinates by 45 degrees, leaving every other
model byte, prompt and schedule fixed. Neither new coordinate alone can
separate all four combinations of signs. Can the selector recover the
instruction direction `(e3 + e4) / sqrt(2)` without being told the axes?

```sh
"$exe" --compass-discovery-plan > discovery-plan.json
"$exe" --compass-discovery-run > discovery.json
python bindings/st-py/tests/query_switch_transfer.py /path/to/spiraltorch_wasm.js discovery.json
```

[Fit the direction](projected_query_mixture.md#fit-a-direction-from-training-pairs)
once on 64 training rows (one octet per pressure and bank at the first
amplitude). Fit a sham on the **same prompts** but make the nuisance
sign choose the bank, preserving answer counts. Each fit costs 192
extra expert predictions. Keep these directions fixed during training.
For both, each individual axis and an oracle supplied with the true
direction, fit the same six coefficients on the original labels.
This gives 960 updates and 92,160 probe predictions in total. These
are reused synthetic prompts, not fresh evaluation data.

Require the fitted direction to beat both axes and the sham on conflict
quartets **and** NLL per order, match the oracle's conflict quartet count
per order, and have absolute cosine at least 0.99 with the oracle.
Here is a portable CPU run. Counts are out of 768 per order; NLL is the
mean over orders. Agreement quartets were perfect for all five methods.

|Feature|Conflict quartets (17, 41, 97)|Individual accuracy|Conflict NLL|Agreement NLL|
|---|---|---:|---:|---:|
|Q[3]|96, 96, 192|75%|1.552067|0.238095|
|Q[4]|96, 96, 192|75%|1.552085|0.238088|
|Oracle|768, 768, 768|100%|0.459051|0.333394|
|Sham fit|0, 0, 0|50%|2.741382|0.094542|
|Supervised fit|768, 768, 768|100%|0.459051|0.333394|

The fitted vector matched the supplied oracle in f32. The sham was
orthogonal to it. Within each order the fitted and oracle checkpoints
were identical. Agreement NLL was worse than with either individual
axis, despite unchanged accuracy. This isolates recovery of an engineered
linear direction from balanced pairs, not general feature discovery or
a comparison with a non-geometric model. The transfer check also fits
the direction from the original 64 rows in Python and WASM and compares
full and cached predictions from all 15 saved checkpoints.

## Value agreement

Can the same instruction demand different amounts of attention to the
current value? Keep the rotated decoder and the 64 training rows used for
direction discovery. Fit the direction **once** for all four selectors.
Train on matched conflict and agreement: for every original batch of 64,
append its 64 counterparts with the read bank equal to the item bank.
Change the label only if the instruction requests the current bank.
Neither the match flag nor the answer is given to the selector.

```sh
"$exe" --compass-alignment-plan > alignment-plan.json
"$exe" --compass-alignment-run > compass_alignment.json
python bindings/st-py/tests/query_switch_transfer.py /path/to/spiraltorch_wasm.js compass_alignment.json
```

Use the [causal V feature](projected_query_mixture.md#condition-the-switch-on-value-agreement).
In this particular fixture the current V is a bank pair, the cue V is
zero, and the two items carry the same bank with distinct symbols.
Consequently the read cosine is exactly +/-sqrt(2/3) in real arithmetic.
Its **sign** distinguishes agreement; its magnitude alone cannot. The
magnitude control has as many parameters as the signed interaction.
The additive control omits the query-times-agreement term.

Each fit starts at zero. Use 64 steps of length 1/8, pair mix 0.5 and
orders 17, 41 and 97. Totals: 192 expert scores, 768 updates, then
73,728 predictions on the same probes as the rotated experiment. Compare
only within this run: the training distribution and batch size changed.
Against direction and magnitude separately in each order, require lower
agreement NLL, no higher conflict NLL and no lost complete quartets on
either split. Apply the same test separately to the additive control.

|Selector|Coefficients|Agreement NLL|Conflict NLL|Conflict quartets per order (of 768)|
|---|---:|---:|---:|---|
|Direction alone|6|0.243441|0.520464|640, 640, 640|
|Magnitude|12|0.233299|0.570443|704, 640, 448|
|Additive|9|0.010129|0.465030|704, 704, 768|
|Signed interaction|12|0.009670|0.468650|768, 704, 704|

NLL averages the three orders. Agreement accuracy was perfect throughout.
The signed interaction passed all six primary comparisons but only one
of three against additive. Both signed variants missed 128 of 9,216
conflict prompts. This supports the sign, not a general advantage for the
product term. Post hoc, all these errors had the right symbol but wrong
bank at the largest read amplitude and key advantage for the requested
item. This is a diagnostic of a deliberately constructed value geometry,
not a language benchmark or a general-purpose agreement detector.

### Key competition

```sh
"$exe" --compass-competition-plan > competition-plan.json
"$exe" --compass-competition-run > competition.json
python bindings/st-py/tests/query_switch_transfer.py /path/to/spiraltorch_wasm.js competition.json
```

Reuse the value-agreement plan, including the same probe rows. This
is a diagnostic prompted by previous misses, not a new held-out test.
Keep the projected query and signed V cosine. Compare additive (9
coefficients), signed interaction, query amplitude and key competition
(12 coefficients each). The [two new modes](projected_query_mixture.md#condition-the-switch-on-value-agreement)
separate the query radius from the raw past-versus-self score gap.
Here the better item key has first coordinate 32 + level, the read key
has 32, and the cue key is zero. At the read position the unbounded
gap is therefore `q * level / sqrt(24)` for either cue. It cannot tell
which item the cue selects.

Compare competition against each control. Require more complete
conflict quartets in total and no fewer complete quartets on either
split in any order. Report full-vocabulary NLL separately.

|Selector|Conflict quartets (17, 41, 97; of 768)|Conflict top-1 (of 9216)|Conflict NLL|Agreement NLL|
|---|---|---:|---:|---:|
|Additive|704, 704, 768|9088|0.465030|0.010129|
|Signed interaction|768, 704, 704|9088|0.468650|0.009670|
|Amplitude|768, 768, 768|9216|0.442716|0.010930|
|Competition|768, 768, 704|9152|0.471971|0.010581|

All selectors completed all agreement quartets. Competition passed only
against signed interaction: it lost 64 quartets to both additive and
amplitude in order 97. Amplitude had the lowest mean conflict NLL but
the highest mean agreement NLL. This is not a general win for radius.
In this fixture the unit direction has a read projection of +/-1/2
before normalization. Thus `x^2 = 1 / (4 (1 + dot(Q,Q)))`, so the
amplitude feature is **exactly** `1 - 8 x^2` in real arithmetic.
It gives the affine selector a quadratic term, not independent evidence.
The span is the same as adding x squared; the normalized gradient step
need not be invariant to that reparameterization.

### Fixed projection

```sh
"$exe" --compass-proxy-plan > proxy-plan.json
"$exe" --compass-proxy-run > proxy.json
python bindings/st-py/tests/query_switch_transfer.py /path/to/spiraltorch_wasm.js proxy.json
```

Keep the previous training rows, orders, labels, QKV matrix and answer
head. Change only the read embeddings for probe q = 0.8 and 1.2. Before
rotation, use instruction magnitude `sqrt((1.5 + q^2) / 10)` and put
the remaining squared length (out of 0.5) on the orthogonal nuisance
axis, preserving both signs. At q = 1.0 nothing changes. This keeps
the Q norm at each q and preserves all raw QK scores, while fixing
`abs(x) = 1/sqrt(10)` throughout the probes.

Fit additive, square and amplitude independently (576 updates over
three orders). Also convert each trained amplitude to its
[square proxy](projected_query_mixture.md#separate-projection-curvature-from-query-radius)
without training. The proxy uses the same training trajectory as its
parent, but at test time substitutes 0.2 for the varying radius.
Check that center predictions match. Across 73,728 predictions, require
amplitude to lower conflict NLL relative to the proxy and not lose
complete quartets on either split in **every** order. Other contrasts
are secondary. These are modified probes from the same synthetic task.

|Selector|Conflict quartets (17, 41, 97; of 768)|Conflict top-1 (of 9216)|Conflict NLL|Agreement NLL|
|---|---|---:|---:|---:|
|Additive|768, 768, 768|9216|0.451841|0.010071|
|Square, trained|768, 768, 704|9152|0.458028|0.009921|
|Amplitude|768, 768, 768|9216|0.440490|0.010972|
|Square, converted|768, 704, 768|9152|0.463576|0.011051|

Amplitude passed against the converted proxy in all three orders, but
only two of three against each independently trained control. All
agreement quartets were complete. The center logits of amplitude and
proxy matched within 6e-6. Post hoc, at q = 1.2 on conflict, keeping
the varying radius lowered mean NLL for current-bank requests from
1.03458 to 0.90210 but raised it for past-bank requests from 0.01080 to
0.01531. This isolates an effect at **inference** with a shared learning
path. It does not establish better optimization, or a benefit on text.

### Radial parity

```sh
"$exe" --compass-parity-plan > parity-plan.json
"$exe" --compass-parity-run > parity.json
python bindings/st-py/tests/query_switch_transfer.py /path/to/spiraltorch_wasm.js parity.json
```

Keep the [fixed projection](#fixed-projection) model and inputs. Train
amplitude and two [radial interactions](projected_query_mixture.md#learn-a-direction-dependent-radius-response)
from zero. The extra columns x*r and abs(x)*r have identical magnitudes,
but only the first changes sign when the instruction reverses. On these
probes abs(x) is constant, so the second column is proportional to r.
After joint training, also read each extended blend with only that column
removed. Across three orders this is 576 updates and 92,160 predictions.

The primary test compares odd against both even and amplitude in every
order. On conflict at q=1.2, require lower past-request NLL without
higher current-request NLL. Also require no increase in overall conflict
NLL and no loss of complete quartets on either split. Comparing with
the same trained weights minus the product is a separate diagnostic.

|Selector|High-q past NLL|High-q current NLL|Conflict NLL|Agreement NLL|
|---|---:|---:|---:|---:|
|Amplitude|0.015315|0.902099|0.440490|0.010972|
|Even|0.014501|0.907833|0.441285|0.011057|
|Even removed|0.013134|0.924863|0.445706|0.010886|
|Odd|0.011571|0.916989|0.450085|0.010692|
|Odd removed|0.013620|0.970646|0.467369|0.010420|

The first two columns are on conflict only. Odd improved high-q past
NLL in all six comparisons, but passed the full rule in only three.
All three trained selectors were perfect on strict top-1. Removing the
odd product cost 64 conflict quartets in order 17. Odd passed against
its own stripped weights in every order, while even passed against its
stripped weights in none. The odd term helped the learned model, but
jointly fitting it also changed the other four coefficients. Removing
it does not recover the independently trained amplitude baseline.

### Frozen radial adapters

Reuse a trusted `--compass-parity-run` report. Pass the corresponding
64-character SHA-256 hex digest (no prefix) from your experiment record.
Each digest covers the entire input file, including its trailing newline.

```sh
"$exe" --compass-frozen-plan "$parity_sha256" < parity.json > frozen-plan.json
"$exe" --compass-frozen-run "$parity_sha256" < parity.json > frozen.json
sha256sum frozen.json
# Record frozen_sha256 from this run before transferring the file.
"$exe" --compass-frozen-score "$frozen_sha256" < frozen.json > frozen_scores.json
python bindings/st-py/tests/query_switch_transfer.py /path/to/spiraltorch_wasm.js frozen.json
```

Both plan and run check the original plan, seed/arm sequence, and all three
amplitude checkpoints before training. The training inputs come from the
local fixture, not the saved predictions. For each order, freeze the parent
and append three zero slopes. Fit only these slopes with
[`step_amplitude_interaction_at_distance`](projected_query_mixture.md#learn-a-direction-dependent-radius-response)
for 64 steps of length 1/8, once using abs(x)*r and once using x*r.
Stripping the added column must recover the parent checkpoint exactly.
The two new arms receive equal step lengths, but their slopes travel much
farther than in the joint experiment, where other parameters share the step.

This gives 384 updates and 55,296 reads across nine checkpoints. The score
command uses only packed logits and the canonical probes, not a decoder.
It recomputes the six contrasts from [radial parity](#radial-parity),
comparing odd to the unchanged parent and even in each order.

|Selector|High-q past NLL|High-q current NLL|Conflict NLL|Agreement NLL|
|---|---:|---:|---:|---:|
|Frozen parent|0.015315|0.902099|0.440490|0.010972|
|Even slopes|0.014473|0.890188|0.435667|0.010909|
|Odd slopes|0.012320|0.878184|0.431765|0.011538|

On these reused synthetic probes, odd passed against the parent in all
three orders but against even in only two. **Five of six is a failed
primary.** For order 17, high-q past conflict NLL was 0.014354 vs
0.013945 for even. Every model was perfect on strict top-1.

The score breaks high-q NLL into three conditional losses: entering the
eight-answer set (the other 170 logits are zero), choosing the symbol
within that set, and choosing its source bit given the symbol. On
high-q current conflicts, odd reduced the first and last terms vs the
parent (0.393725 to 0.326622 and 0.020328 to 0.005148) but increased
symbol loss (0.488046 to 0.546414) in all three orders. Better full NLL
here does not imply better symbol selection.

### Pair mass transfer

Can the selector learn which source to use without taking probability
away from the correct symbol? The output schema gives each symbol two
IDs, one per source. [Infer controlled pairs](projected_query_mixture.md#discover-pairs-with-a-negative-control)
once from the 8,192 labeled training rows, requiring eight contexts per
edge. Split each matched octet into [0,2,4,6] and [1,3,5,7], holding the
cue fixed within each quartet. This supplies the switch and control
design, not the expected ID pairs. Freeze the map across orders, updates
and probes. The scorer still
checks the expected schema; no hard-coded map is supplied to the fit.
The [pair-mass readout](projected_query_mixture.md#preserve-vocabulary-pair-mass)
uses the frozen parent's total probability for each symbol and the new
blend's odds for its two sources. This is a **readout constraint**, not
evidence that the unmodified attention output preserves symbol identity.

```sh
# Use the trusted parity report and digest from the preceding experiment.
"$exe" --compass-mass-plan "$parity_sha256" < parity.json > mass-plan.json
"$exe" --compass-mass-run "$parity_sha256" < parity.json > mass.json
sha256sum mass.json
# Pin mass_sha256 to the digest recorded for this file.
"$exe" --compass-frozen-score "$mass_sha256" < mass.json > mass_scores.json
python bindings/st-py/tests/query_switch_transfer.py /path/to/spiraltorch_wasm.js mass.json
```

Fit the same three new slopes per arm and order, 64 steps at 1/64 per
step. This matches **path length**, not displacement. The ordinary odd
checkpoint is read twice, with and without the constraint. The other
fits differentiate through the readout, with an even or odd interaction.
The 576 updates use 24,576 additional frozen reference rows, computed
on prompts alone. The 73,728 decoder predictions give 92,160 outputs
after reusing ordinary odd logits. Store the reference, candidate and
pair map together; only the candidate parameters are in each trial ID.

The table below is from the original **schema-supplied** run. On the
same synthetic training data, discovery returned `[0,4,1,5,2,6,3,7]`.
The new plan matched the old plan byte for byte. For both constrained
arms and all three orders, the first loss, gradients and updated parameters
matched the archived f32 values exactly. This check did not repeat the
full fits or rescore the probes.

In earlier **uncontrolled** discovery, changing the read token supported the intended map on
8,192 distinct prompts. Changing either item supported another valid map
on 4,096 prompts. Counting contexts instead of covered prompts would
favor the wrong map (512 vs 128 contexts per edge). Conflict rows alone
still recovered the intended map. Agreement rows alone returned the
**wrong** map `[0,2,1,3,4,6,5,7]`: no read contrast changed the answer.
Full label coverage does not establish the intended factor.

To separate coverage from control, keep all 512 agreement octets and add
the first K conflict octets in training generator order. Use the same
minimum of eight distinct contexts per pair. These are training contrasts,
not the agreement and conflict evaluation splits.

| K tested | Maximum coverage | Controlled quartets |
| --- | --- | --- |
| 0, 1, 2, 4, 8, 16 | Wrong attribute | Abstain |
| 32, 64 | Wrong attribute | Intended pairs |
| 128, 256, 512 | Intended pairs | Intended pairs |

At K=16 the four support counts were 12,12,4,4. At K=32 they were all
16. This is a fixed prefix comparison, not a minimum sample requirement.
The controlled rule also abstained after swapping the switch and control,
duplicating one conflict octet 32 times, or varying an unrelated item with
fully predictive labels and inert treatments.

At K=32, apply both maps and the original schema to each order's **same**
first full-schedule training batch (128 rows, zero new slopes, mass_odd).
The controlled gradients matched the schema bit for bit. All three losses
were equal within each order, yet the slope-gradient cosines between
uncontrolled and controlled were -0.999962, -0.999995 and -0.999984 for
17, 41 and 97. At initialization the candidate matches the reference:
each map preserves the same forward logits, but the derivative moves
probability only within the chosen pairs. This checks local direction,
not finite-step improvement. No update or evaluation was run here.

Original schema-supplied results:

|Arm|High-q current bit NLL|High-q current symbol NLL|Conflict NLL|Agreement NLL|
|---|---:|---:|---:|---:|
|amplitude|0.020328|0.488046|0.440490|0.010972|
|radial_odd|0.009363|0.522258|0.435009|0.011246|
|read_odd|0.009363|0.488046|0.437674|0.010972|
|mass_even|0.006893|0.488046|0.437074|0.010972|
|mass_odd|0.006789|0.488046|0.437006|0.010972|

The first two columns use conflict rows at q=1.2. In every order,
mass_odd reduced both bit NLL there and overall conflict NLL vs each
of amplitude, read_odd and mass_even. Against amplitude it also kept
all complete quartets and did not increase high-q current symbol NLL,
high-q past NLL or agreement NLL beyond 1e-6. All nine contrasts passed.
The direction advantage over mass_even is small: bit NLL differed by
only 5.7e-7 in order 41. Ordinary odd had lower overall conflict NLL
than mass_odd, but worse symbol and agreement NLL. Strict top-1 was
perfect for all arms on these reused artificial probes.

Post hoc, about 82.5% of the bit loss reduction vs amplitude in the
high-q current conflict subset came from just one eighth of those rows:
the requested symbol was on the strongest past key at pressure level 4.
This does not establish an advantage on natural text or unknown pair maps.

### Cross training and readout

Does the gradient reversal above survive a finite fit? Derive two maps
from the same 512 agreement and first 32 conflict **training octets**:
maximum coverage (A) and controlled contrasts (C). The latter additionally
knows which training rows form the intervention design. Use the full
8,192-row training schedule for **both** fits. Only calibration uses the
subset. Starting from each saved amplitude parent, train three signed
interaction slopes per map for 64 steps of length 1/64. These fits match
path length, not final displacement. No probe gradients are used.

```sh
"$exe" --compass-cross-plan "$parity_sha256" < parity.json > cross-plan.json
"$exe" --compass-cross-run "$parity_sha256" < parity.json > cross.json
sha256sum cross.json
# Use a trusted digest for cross.json and matching Python and Node builds.
python bindings/st-py/tests/query_mass_composition.py cross.json "$cross_sha256" /path/to/spiraltorch_wasm.js
```

The report records both maps, per-step gradients, checkpoints and raw
logits. Each prompt is forwarded once per parent and candidate. Reuse
these three rows for all seven reads, including the unprojected controls.
There are 384 updates, 55,296 decoder predictions and 129,024 scored rows
across orders 17, 41 and 97. Each order uses the same 6,144 synthetic
probes. `groups.primary` reports the joint gate, not the command exit code.

|Fit / read|Conflict NLL|High-q current bit NLL|High-q current symbol NLL|Agreement NLL|Strict hits / 18,432|
|---|---:|---:|---:|---:|---:|
|Parent|0.440490|0.020328|0.488046|0.010972|18,432|
|A / raw|0.455315|0.061219|0.427998|0.010618|18,368|
|C / raw|0.433854|0.006789|0.544966|0.011460|18,432|
|A / A|0.431280|0.020328|0.460687|0.010845|18,432|
|C / A|0.449563|0.020328|0.514397|0.011147|18,432|
|A / C|0.449956|0.061219|0.488046|0.010972|18,368|
|C / C|0.437006|0.006789|0.488046|0.010972|18,432|

With **C readout fixed**, C training reduced conflict NLL and high-q
current source-bit NLL vs A training in every order with no lost complete
quartets. C/C also passed the parent preservation check above in each
order (six of six gates). All 192 comparisons of the three slope gradients
at matching step indices had negative cosine. After step one the underlying
weights differ. The C checkpoint and all its f32 step values matched the
previous schema-supplied mass_odd fit. An initial report labeled the
unchanged parent checkpoint `amplitude` rather than `parent`. Its ID
and bytes matched. The label was corrected and regression-tested without
refitting.

This is **not** a general C win. Holding the A readout fixed reverses
the conflict NLL comparison. A/A beat C/C on overall conflict NLL in
each order while C/C better selected the source bit. The two constraints
expose different strengths.

**Exploratory, after inspecting results:** the Python/Node command
above replays only stored logits. Let P be the parent logits and X,Y the
raw A,C candidates. To preserve the A/A distribution over symbols while
using C/C's conditional source odds:

```python
symbol = blend.pair_mass_logits(P, X, coverage_pairs)
combined = blend.pair_mass_logits(symbol, Y, controlled_pairs)
```

This works because the C pairs partition these eight answers by symbol.
In all three orders the combined read reduced conflict NLL vs both matched
singles (mean 0.427796), with agreement NLL 0.010845 and 18,432 strict
hits. The reverse order gave nearly identical mean NLL here; the operations
need not commute. Python and WASM agreed on all emitted logits. This
composition uses **two fitted branches plus the parent**, not a single
model trained at the same cost. The probes and approach are exposed;
these numbers are not independent estimates of language quality.

### Single-blend distillation

Can a single blend learn the composition above? Use the same trusted
`cross.json`, preserving the training order, maps and raw teacher predictions.
The [native composition](projected_query_mixture.md#compose-and-distill-pair-distributions)
reproduced the original two-call replay across all 18,432 probe rows.

```sh
python bindings/st-py/tests/query_mass_distill.py cross.json "$cross_sha256" --fit > fit.json
sha256sum fit.json
# Pin the resulting digest as fit_sha256 before scoring in a separate process.
python bindings/st-py/tests/query_mass_distill.py cross.json "$cross_sha256" --score fit.json "$fit_sha256" > score.json
```

Start two students per order from the amplitude parent. Train only three
zero-initialized signed interaction slopes. Compare last-answer CE with
prompt-only KL from the frozen P -> A -> C teacher. Use the same 64 batches
of 128 per order and step length 1/64 (384 updates). This matches student
updates, **not compute**: teacher construction adds 73,728 training row
forwards. Score raw student outputs only, after checkpoint reload.
Evaluation reuses the teacher branches' stored predictions. All 178
vocabulary entries count, including the 170 zero logits.

|Raw blend|Mean teacher KL|Conflict NLL|High-q current bit NLL|High-q current symbol NLL|Agreement NLL|
|---|---:|---:|---:|---:|---:|
|Parent|0.00042435|0.440490|0.020328|0.488046|0.010972|
|Hard CE|0.00141931|0.433980|0.007027|0.543163|0.011445|
|Distilled|0.00044325|0.437221|0.013352|0.502890|0.011064|

Both predeclared gates failed in **all three orders**. Fidelity requires
lower mean teacher KL than both comparators across the two equal splits.
Quality requires lower conflict NLL than both, agreement NLL no more than
1e-6 higher than either, and no lost complete quartets on either split.
All three methods got 18,432 strict hits and 4,608 complete quartets.
Distillation stayed closer to the teacher than CE, but not closer than
the parent. On high-q current conflicts, both fits traded lower source-bit
cost for higher symbol cost. This is a negative result for this training
rule on reused synthetic probes, not a capacity bound or a language result.

### What reversed the gradient?

An offline analysis of the stored synthetic traces compared the original
three-slope gradient with the gradient after changing only the batch,
only the weights, or both. Counts are negative dot products out of
63 transitions per order. The columns overlap.

|Distilled order|Batch only|Step only|Both (observed)|
|---|---:|---:|---:|
|17|24|5|29|
|41|23|1|23|
|97|29|1|30|

Of the 82 observed flips, 76 already occurred at fixed weights. All 192
distillation steps reduced the **same batch's** reconstructed objective
by more than 1e-9. A flip across batches is not evidence that the optimizer
stepped too far. This does not establish that the chosen step is optimal.

The experts in this fixture share past scores and differ only in self
bias. Even with arbitrary self probability t per prompt, the past weights
all scale by 1-t. The normalized logits are thus confined to a curve
`(u + v*t) / sqrt(a + b*t + c*t*t)`. Numerically minimizing teacher KL
along each curve left 76%, 44% and 70% of the respective student KL on
the combined probes. The criterion of more than half in **all** orders
failed. These numerical limits apply only to this continuous fixture.

In an exploratory KL decomposition on conflicts, mean source cost
fell from 0.000524 to 0.000181 nats while symbol cost rose from 0.000318
to 0.000542. These are probability-weighted teacher discrepancies, not
the target NLLs in the table above. This motivates
[independent pair and conditional scales](projected_query_mixture.md#calibrate-two-factors-from-a-single-read);
the new scales were not fitted or selected on these comparisons.

### Split versus tied calibration

Take the same three frozen amplitude parents, controlled map and detached
P -> A -> C targets from [single-blend distillation](#single-blend-distillation).
For each order, fit [two scales or a shared scale](projected_query_mixture.md#calibrate-two-factors-from-a-single-read)
to all 8,192 training prompts without answer tokens. Pin the resulting
file before opening the earlier score file. Set `score_sha256` to the
verified digest of that file, not the new measurements.

```sh
python bindings/st-py/tests/query_mass_calibration.py cross.json "$cross_sha256" fit.json "$fit_sha256" --fit > scales.json
sha256sum scales.json
python bindings/st-py/tests/query_mass_calibration.py cross.json "$cross_sha256" fit.json "$fit_sha256" --score scales.json "$scales_sha256" score.json "$score_sha256" > measured.json
```

Training used 24,576 parent rows and no new teacher calls. Scoring used
only archived logits on 3,072 conflicts and 3,072 agreements per order.
The single-factor rows set the other fitted scale to 1 without refitting.
These are equal-order means in nats, not independent replications or a
compute-matched comparison to the earlier SGD run.

|Readout|Mean teacher KL|Conflict NLL|High-q current bit NLL|High-q current symbol NLL|Agreement NLL|
|---|---:|---:|---:|---:|---:|
|Parent|0.00042435|0.440490|0.020328|0.488046|0.010972|
|Tied|0.00039707|0.437694|0.019987|0.483490|0.010453|
|Split|0.00037129|0.437584|0.015460|0.485673|0.010697|
|Between only|0.00041333|0.439102|0.020328|0.485673|0.010700|
|Within only|0.00038230|0.438972|0.015460|0.488046|0.010970|
|Teacher|0|0.427796|0.006789|0.460687|0.010845|

Split improved both conditional costs on high-q current conflicts over
the parent in every order. But **neither 3/3 gate passed**. Split beat
parent, tied and the prior distilled selector on pooled KL only in order
41. No order beat those three and hard CE on conflict NLL while preserving
agreement NLL (within 1e-6) and complete quartets. Tied had lower agreement
NLL in all orders and lower conflict NLL in 17 and 97. All eight arms
including the two prior students already had 18,432 strict hits and 4,608
complete quartets each. This is a probability shift on reused synthetic
probes, not a gain in accuracy or evidence about natural language.

### Query-routed pair scales

Can the sign of the [primary query coordinate](projected_query_mixture.md#route-the-scales-with-the-last-query)
choose better scales than a fixed readout? Reuse the pinned training
targets and the previous split/tied file. Check each parent's training
logits against that file before fitting, with no answer tokens in the
forward call. The control fits the same four parameters using the unrelated
sign from the switch fixture. A second control exchanges the two fitted
branches without refitting. Pin the route file before scoring.

```sh
python bindings/st-py/tests/query_pair_routing.py cross.json "$cross_sha256" fit.json "$fit_sha256" scales.json "$scales_sha256" --fit > routes.json
sha256sum routes.json
python bindings/st-py/tests/query_pair_routing.py cross.json "$cross_sha256" fit.json "$fit_sha256" scales.json "$scales_sha256" --score routes.json "$routes_sha256" > routed.json
```

Cross the missing combinations: adjacent symbols with Q at 0.8/1.0/1.2
(6,144 per panel) and opposite symbols with Q at 0.7/1.3 (2,048 per
panel). Use one read per prompt for all six arms. Equal-order means in
nats, lower is better:

|Readout|New Q: conflict|New Q: agreement|New symbols: conflict|New symbols: agreement|
|---|---:|---:|---:|---:|
|Parent|0.440490|0.010972|0.462774|0.011807|
|Tied|0.437694|0.010453|0.459964|0.011257|
|Split|0.437584|0.010697|0.458623|0.011515|
|Nuisance|0.437584|0.010697|0.458623|0.011515|
|Exchanged|0.439637|0.010800|0.461333|0.011621|
|Query-routed|0.435818|0.010668|0.456774|0.011487|

**0/6 passed.** In all three orders on both cells, routing beat all
five controls on conflict NLL and preserved complete quartets. Agreement
NLL was worse than tied by more than the 1e-6 allowance every time. The
conflict gain over split came from current-source rows; past-source NLL
rose in every comparison. In order 41, all six arms missed the same 64
opposite-symbol conflicts. They chose the correct symbol in the wrong
bank. A nonnegative within-pair multiplier cannot reverse those odds.

**Symmetry check:** all 16,384 prompts are disjoint from the three
original input sets, but this is not independent generalization evidence.
Permuting the second item's symbol back in both output banks recovers
the earlier probe or training logits within 1.91e-6 for all 49,152 parent
reads. These comparisons test routing on a symmetric synthetic fixture,
not new language skills.

### Signed value residual

Can a [local V correction](projected_query_mixture.md#correct-the-odds-with-a-signed-value-residual)
repair the wrong-bank errors instead of just changing confidence?
Reuse the three pinned amplitude parents, training-only teacher logits,
tied and split scales, and routed scales above. Each fit checks the
training raw logits and selector signals against the saved rows. Fit
one gain on the tied readout per order; fit a second one-parameter
control replacing the selector with its absolute value. Reverse the
signed gain without refitting as a direction control.

```sh
set -- cross.json "$cross_sha256" fit.json "$fit_sha256" scales.json "$scales_sha256" routes.json "$routes_sha256"
python bindings/st-py/tests/query_pair_residual.py "$@" --fit > gains.json
sha256sum gains.json
python bindings/st-py/tests/query_pair_residual.py "$@" --score gains.json "$gains_sha256" > residual.json
```

Keep the cue, roles, symbols and requested source. For each training
prompt change just the second item's key pressure. In **unequal** use
opposite sides with levels L and 5-L, instead of equal levels; in
**parallel** use the same side and level for both. Neither combination
appears in the earlier panels even up to symbol permutation. Each
column uses 4,096 prompts per training order. Mean full-vocabulary
negative log likelihood (nats) across orders 17, 41, 97:

|Readout|Unequal conflict|Unequal agreement|Parallel conflict|Parallel agreement|
|---|---:|---:|---:|---:|
|Parent|0.462897|0.011382|0.464347|0.010341|
|Tied|0.460090|0.010846|0.461541|0.009843|
|Split|0.458726|0.011098|0.460126|0.010076|
|Query-routed|0.456870|0.011070|0.458238|0.010051|
|Magnitude only|0.449475|0.010846|0.450595|0.009843|
|Reversed|0.483073|0.010846|0.485287|0.009843|
|Signed|0.448357|0.010846|0.449405|0.009843|

**6/6 panel-order comparisons passed.** Require lower conflict NLL,
agreement NLL no higher by more than 1e-6 and no lost strict top-1
hits against every control, plus at least one correction over tied
across the experiment. Both signed and magnitude-only recovered all
256 misses (128 per conflict panel, all current-source rows in order
41). The other orders were already perfect. The sign helped **NLL,
not additional hits**. Across conflict rows, past/current NLL was
0.01927/0.87849 signed versus 0.01991/0.88016 magnitude only.

The synthetic decoder exposes the source explicitly: the selector
sign identifies the requested source on every row, and its product
with the V contrast points toward the correct bank on every conflict.
This is evidence for reading out an existing distinction, not learning
the association from scratch. These are structured variants, not
independent language tasks. No base weights changed.

### Two-instruction source switch

The [coupled readout](projected_query_mixture.md#learn-a-prefix-dependent-source-rule)
sees the first and last selector scalars. Prepend one instruction to
the four-token prompt. Choose current if its bit matches the final
instruction, past otherwise. Each test pair varies **only** the first
bit. In a conflict this flips the correct bank while keeping the symbol
and final signal fixed. The two bits are balanced independently. The
first token contributes a past-bank value and also changes attention:
this is not meant to be equivalent to the four-token fixture.

```sh
python bindings/st-py/tests/query_pair_coupling.py cross.json "$cross_sha256" --fit > coupling.json
sha256sum coupling.json
python bindings/st-py/tests/query_pair_coupling.py cross.json "$cross_sha256" --score coupling.json "$coupling_sha256" > switches.json
```

Use the same three frozen parents. Fit on 16,384 five-token prompts per
parent with paired Q magnitudes (0.7,1.3) and (1.3,0.7), equal levels
and opposite pressures. Score separately at (1,1) with either unequal
levels or parallel pressures. Each panel has 2,048 conflict pairs per
parent and as many agreement pairs. Report complete conflict pairs
(both strict top-1 over all 178 IDs, out of 6,144 per panel) and mean
full-vocabulary NLL per token. Exchanged swaps the anchors only at
readout, with the fitted joint coefficients.

|Head|Unequal complete|Unequal NLL|Parallel complete|Parallel NLL|
|---|---:|---:|---:|---:|
|Base|0|6.285711|0|6.123116|
|Last only|0|3.252935|192|3.198618|
|Additive|0|3.252935|192|3.198618|
|Joint|0|3.428856|512|3.325859|
|Exchanged|0|5.009366|0|4.887527|

**0/6 passed.** Require more complete conflict pairs and lower conflict
NLL than every control, with no lost complete agreement pairs. The
joint head gained 384 parallel pairs over additive but lost 64. Agreement
pairs were unchanged. The joint fit did not beat additive on conflict
NLL in any order. Training the interaction is not sufficient here.

**Post-hoc bounds, not a second fit.** Across both panels, 10,752 of
12,288 conflict pairs contain a wrong source gap larger than the maximum
correction (8 times absolute V contrast, allowing 1e-5 for rounding).
Even a perfect choice of coefficient signs cannot repair these. In the
unequal panel only half the pairs have the correct symbol's summed mass
ranked first on both rows. These limitations overlap. All heads reached
their coefficient budget; the joint fits still had a nonzero first-order
optimality gap. The architecture bound and optimization error are
different issues. This comparison does not establish language quality.

### Tempering the source prior

Keep the previous 128 steps and coefficient budget. Fit a separate
[attenuation strength](projected_query_mixture.md#temper-the-prior-before-learning-a-source-rule)
from the pinned training rows, then learn the head on the softened
logits. Use exactly the same signed contrast in every downstream head.
The uniform control fits the same one parameter but ignores the
contrast when softening. Reconstruct the untempered fit as a check.

```sh
python bindings/st-py/tests/query_pair_tempering.py cross.json "$cross_sha256" coupling.json "$coupling_sha256" --fit > temper.json
sha256sum temper.json
python bindings/st-py/tests/query_pair_tempering.py cross.json "$cross_sha256" coupling.json "$coupling_sha256" --score temper.json "$temper_sha256" > tempered.json
```

Cross (anchor Q, final Q) magnitudes (0.8,1.2) and (1.2,0.8) with both
pressure patterns. Keep one clockwise neighbour per symbol. All 16,384
prompts are disjoint from the previous five-token training and test
prompts. The same three parents see each prompt. The table shows both
answers strictly correct out of 12,288 conflict pairs and full-vocabulary
NLL per answer for conflict and agreement separately. All listed arms
complete 9,216 agreement pairs. Compare arms **within this run**, not
the counts from the previous panel.

|Prior / head|Conflict complete|Conflict NLL|Agreement NLL|
|---|---:|---:|---:|
|Raw / joint|352|3.410587|0.542022|
|Uniform / joint|9,216|1.115052|0.754159|
|Local / no head|64|1.772066|0.542022|
|Local / last only|384|1.766434|0.542022|
|Local / additive|448|1.766435|0.542022|
|Local / joint|9,216|1.115361|0.542022|
|Local / exchanged|0|4.218202|0.542022|

Both predeclared tests passed in all 12 parent-panel comparisons:

- Local joint beat raw joint, local no-head, last-only, additive and
  exchanged on conflict completions and NLL, losing no agreement pairs.
- Versus uniform joint it preserved the conflict completion count,
  lost no agreement pairs and lowered agreement and pooled NLL. It did
  **not** gain additional completions. Conflict NLL alone was slightly
  better for uniform in nine of the twelve comparisons.

Local strength reached one; uniform fitted 0.89236 to 0.89319. Neither
is a recommended global default. The fixed-step joint fits still had
nonzero first-order gaps. Post-hoc, all local joint misses selected the
other symbol in the correct bank when the requested item had negative
pressure. Source correction preserves symbol mass by design. This is
a controlled readout comparison, not language-model fine-tuning.

### Binding items after source correction

Freeze the three amplitude parents and their local + joint source heads
above. Train a separate [bilinear readout](projected_query_mixture.md#bind-a-cue-to-two-candidate-slots)
on 4,096 of the previous training prompts per parent. Use the first
final-read magnitude and one clockwise symbol neighbour. Only the new
readout learns from answer IDs. All three arms share one decoder pass
per prompt; the exchanged control substitutes only the cue coordinates
from an otherwise identical prompt with the opposite cue.

```sh
python bindings/st-py/tests/query_pair_binding.py cross.json "$cross_sha256" coupling.json "$coupling_sha256" temper.json "$temper_sha256" --fit > binding.json
sha256sum binding.json
python bindings/st-py/tests/query_pair_binding.py cross.json "$cross_sha256" coupling.json "$coupling_sha256" temper.json "$temper_sha256" --score binding.json "$binding_sha256" > bound.json
```

Set both instruction magnitudes to one. The second candidate's pressure
level now differs from the first by two, with opposite or matching signs.
The 16,384 prompts are disjoint from the previous 49,152 five-token
inputs. Each pattern below has 6,144 anchor-switch pairs per source
condition across three parents. A completion requires both strict top-1
answers; NLL includes all 178 tokens.

|Signs / readout|Conflict complete|Agreement complete|Conflict NLL|Agreement NLL|
|---|---:|---:|---:|---:|
|Opposite / frozen|3,072|3,072|1.088729|0.689670|
|Opposite / binding|6,144|6,144|0.156665|0.009108|
|Opposite / exchanged|0|0|15.028943|14.351538|
|Matching / frozen|6,144|6,144|1.019380|0.437563|
|Matching / binding|6,144|6,144|0.200442|0.010911|
|Matching / exchanged|0|0|15.022896|14.224482|

The predeclared test **did not pass overall** (3/6 parent-pattern cells).
It required strictly more conflict completions, lower NLL on both halves
and no lost agreement completions versus both controls. For matching
signs the frozen head already completed every pair. No completions were
lost. The source given the correct item was already correct everywhere.
All three maps used just coordinate (1, 0), at the gain limit of 8.
This fixture deliberately exposes the cue and role on separate axes.
The result shows that the readout uses this relation, not that it
discovers arbitrary slots or improves natural-language learning.

### Transporting the item map

Test a [change of coordinates](projected_query_mixture.md#change-the-query-frame)
in the actual packed Q and K weights, not just in the recorded features.
Use the three frozen amplitude parents, local joint heads and original
maps above. Apply a quarter turn in 12 disjoint planes or a dense signed
Hadamard/3D product. Both frames move the cue and slot axes. Restore the
rotated checkpoints before reading. Compare moving the trained map
without labels against refitting it on the **same** 4,096 training rows
per parent and keeping the old map unchanged (stale).

```sh
python bindings/st-py/tests/query_pair_frame.py cross.json "$cross_sha256" temper.json "$temper_sha256" binding.json "$binding_sha256" --fit > frames.json
sha256sum frames.json
python bindings/st-py/tests/query_pair_frame.py cross.json "$cross_sha256" temper.json "$temper_sha256" binding.json "$binding_sha256" --score frames.json "$frames_sha256" > frame_scores.json
```

The new 8,192 prompts use opposite instead of adjacent symbols on the
four-symbol ring. Positions and source rules are unchanged. Each row
below covers 3,072 anchor-switch pairs over the three parents. Both
members must win strict full-vocabulary top-1. NLL is per answer.

|Signs / sources|Quarter stale|Dense stale|Carried or refit, either frame|Dense NLL stale / carried|
|---|---:|---:|---:|---:|
|Opposite / conflict|1,536|768|3,072|1.498174 / 0.156665|
|Opposite / agree|1,536|1,536|3,072|1.045781 / 0.009108|
|Parallel / conflict|3,072|672|3,072|1.402559 / 0.200441|
|Parallel / agree|3,072|1,440|3,072|0.730858 / 0.010911|

Both prospective checks passed in 24/24 parent, frame and panel cells:

- The carried and refitted maps agreed within 2e-5 Frobenius distance
  (maximum 5.37e-7). Both matched the original complete-pair bitmap.
  Maximum logit drift versus the corresponding original arm was 1.03e-5
  or less, including the source-only control (limit 2e-4).
- Both reduced NLL versus stale without losing any complete pair. In
  the quarter turn the stale map was inactive. In the dense frame its
  coefficient along the correct relation was negative.

In the dense frame the carried rank-one map spreads across all 576
entries. This demonstrates transfer under a supplied isometry, not
recovery of an unknown alignment, learning more relations, or transfer
between independently trained language models.

### Recovering only the observed directions

Can the same map be transported without supplying either rotation?
Use [paired Q alignment](projected_query_mixture.md#align-a-readout-from-paired-queries).
Prepare the first 128 training rows before scoring. The estimator sees
paired Q features, not labels, logits, fitted readout weights or oracle
matrices. V support is zeroed. After fitting, transport the original
readout. Freeze that result before loading the scoring inputs.

```sh
python bindings/st-py/tests/query_pair_anchors.py cross.json "$cross_sha256" binding.json "$binding_sha256" frames.json "$frames_sha256" > anchors.json
sha256sum anchors.json
python bindings/st-py/tests/query_pair_alignment.py anchors.json "$anchors_sha256" --fit > alignment.json
sha256sum alignment.json
python bindings/st-py/tests/query_pair_alignment.py anchors.json "$anchors_sha256" --score cross.json "$cross_sha256" binding.json "$binding_sha256" frames.json "$frames_sha256" temper.json "$temper_sha256" alignment.json "$alignment_sha256" > alignment_scores.json
```

Each of the six fits recovered rank 2 of 24. No full frame was
returned. Removing the slot observations prevented transport, and
swapping just one cue observation prevented fitting. In contrast,
swapping **every** target cue was consistent: the same maximum
relative residual (at most 6.33e-8) as the correct correspondence.

Keep the opposed symbols but move the right token by one pressure
level modulo four instead of two. The 8,192 new prompts are disjoint
from the 73,728 previous coupling, tempering, binding and frame prompts.
For each frame and row, count 3,072 complete switch pairs over three
fixed parents. The last two columns apply to **each** frame.

|Signs / sources|Quarter stale|Dense stale|Estimated or known|Swapped cue|
|---|---:|---:|---:|---:|
|Opposite / conflict|1,920|768|3,072|0|
|Opposite / agree|1,920|1,536|3,072|0|
|Parallel / conflict|3,072|848|3,072|0|
|Parallel / agree|3,072|1,872|3,072|0|

In 24/24 parent, frame and panel cells, estimated and known transports
gave identical complete-pair hit masks. Maximum map distance was
5.37e-7 (limit 2e-5), maximum logit gap 1.91e-6 (limit 2e-4).
Estimated transport also lowered full-vocabulary NLL without losing
any complete pair against both stale and swapped in 24/24 cells.
Source-bank comparisons remained correct even with swapped cues.
The controlled result identifies a readout on a shared subspace,
not the remaining 22 directions or the meaning of arbitrary matches.
These are repeated synthetic probes, not independent language tasks.

For a supervised follow-up, see [calibrating a transported map on
eight training rows](query_binding_orientation.md). It tests both a
wrong cue orientation and an error in the labels used to correct it.

## Construction

Each row is `[cue, first, second, read, answer]`. IDs 0..5 denote answers,
6..11 the same symbols in the inner role, and 12..17 in the outer role.
Cue 18 requests inner, 19 outer; 20 is read. Each distinct pair occurs
in both role assignments and both slot orders. Only the answer is supervised;
the decoder sees the four prompt IDs, not the answer. The three unordered
pairs (0,3), (1,4), (2,5) are excluded from training in every orientation.
This yields 96 training rows and 24 evaluation rows, not 24 independent tasks.

The one-layer, one-head decoder is intentionally asymmetric. At read,
the candidates have equal QK scores. Their queries and the read query
are collinear at 0.25, 2.5 and 0.9 respectively. Mapping a radial query
to `x = 0.96 q / sqrt(1 + q^2)` puts the read closer to the outer candidate
in the tangent score, but closer to the inner one under the Poincare
distance `2 |atanh(x_read) - atanh(x_candidate)|`. Only candidate values
carry the symbols. The cue changes the sign of an orthogonal query component;
its key and value are zero. Thus neither distance from the read to the cue
depends on the requested role. The gate can access that sign via its moving
mean, while a static gate or a gate remembering just the previous query
cannot. This advantage is **built in**. Another cue-aware mechanism could
also solve it; this test cannot establish that curvature is necessary.

## Controls and decision rule

Read ordinary attention and a frozen equal mixture once. For each ChaCha8
shuffle (17, 41, 97), start the following gates at zero on identical weights:

- Intercept only: learn a shared static mixture with `sgd_intercepts`.
- Previous only: train all parameters with decay 0.
- Dynamic: train all parameters with decay 0.875.

Use 24 batches of four in each arm, SGD rate 0.25, curvature -1 and raw
gain 2. Then evaluate the dynamic parameters unchanged with decay set to
zero (`history_removed`, which still sees the previous query). The orders
measure sensitivity to shuffling, not independent model initializations.

Count unique correct maxima, top-1 with lowest-ID ties, ties, and complete
pairs (both cue variants uniquely correct). Margins are target minus best
non-target logit; NLL is over all 21 classes in nats. For **each** order
require at least 22 unique correct answers and 10 of 12 complete pairs for
the dynamic gate, a mean NLL advantage of at least 0.10 over the lowest-NLL
control, and zero complete pairs for every control. Report all arms even
on a miss. In total this is 216 updates and 336 scored predictions.

Also inspect two diagnostics separately from that decision rule.
`max_cue_logit_delta` measures the largest absolute change over all 21
logits and 12 cue swaps; expect zero for the controls. A positive
`min_inner_poincare_advantage` means the inner cue gives Poincare more
weight than the outer cue in **every** pair (null without a gate). Neither
quantity measures symbol reasoning: Q encodes roles, not symbol identities.

## Same history without a distance

```sh
cargo run --locked -p st-nn --example query_geometry_cue -- --axis-plan
cargo run --locked -p st-nn --example query_geometry_cue -- --axis-run
```

This separate experiment inserts one copy of ID 20 immediately after
the cue for training and primary evaluation. A transfer condition uses
three copies at evaluation only. ID 20 has a nonzero Q, so changing the
gap also changes the attention context. No zero-gap prompt is scored in
this mode. The manufactured decoder, role assignments, symbol split and
cue pairs stay fixed. Treat these as variants of the same three held-out
pairs, not another independent sample.
In fact Q and K ignore symbol identity; in exact arithmetic the value
and readout channels are permutation symmetric. Each gap has just two
slot orders, each repeated six times under relabeling. Apart from
roundoff, the 10/12 criterion therefore requires both orders to work.

Compare the distance gate (`source_axis: null`) with the signed
source control (`source_axis: 0`). Axis zero was chosen by construction:
it is the role channel, not the cue or a token identity. Its negative
score prefers the inner source; the positive score prefers the outer.
Both use 25 trainable parameters, the same decay, raw gain, labels,
batch size, SGD rate and three shared ChaCha8 orders (29, 53, 83).
Equal raw gains do **not** equate score ranges or calibration. A lower
NLL in either arm does not isolate the effect of curvature.

After each fit, also read the same parameters at decay 0 without
retraining. This gives 144 updates and 576 scored answers. For each
arm and gap, require at least 10 of 12 strict cue pairs, positive
inner-minus-outer channel-zero probability for every pair, and both
zero complete pairs and zero cue logit difference at decay 0, in
**every** order. Read `primary_passed` and `transfer_passed` separately
under each entry of `arms`. Channel zero is reported as `poincare`
for the distance gate and `negative_source` for the signed control.
If both work, the task does not require a distance bias. Failure of a
single control would not prove a distance is necessary.

An arbitrarily small sign change can break the equal-mixture tie in
the signed control. Inspect `min_retained_margin` (smallest target minus
best competitor logit) and `retention_nll_gain` (mean NLL at decay 0
minus mean NLL with retention) in each gap. These are descriptive, not
additional pass criteria.

## Two cues and a rotated frame

```sh
cargo run --locked -p st-nn --example query_geometry_cue -- --frame-plan
cargo run --locked -p st-nn --example query_geometry_cue -- --frame-run
```

Now the five-token input is `[cue A, first, second, cue B, read]`. The
answer is inner for matching signs (18/18 or 19/19), outer otherwise.
Each batch contains all four combinations in the order ++, +-, --, -+.
Shuffle the 48 training groups with seeds 13, 47, 89. There are 12 test
groups, again effectively two slot orders under symbol relabeling.

Cross two gate inputs (25 component parameters vs 2 energy parameters)
with three score pairs: distances, signed axis 0 and signed source
energy. Use the original settings except for decay 0.65. A component
gate is affine in the signs, whereas the squared innovation includes a
cross-term. This intentionally tests a relative-sign rule, not a fair
proxy for general language modeling. Signs on the cue axis tell neither
candidate apart via QK. The same-gain channels need not have equal scale.

Fit each arm once per order. Read unchanged parameters on the original
frame and on Q and K rotated together in the (0,2) and (1,3) planes with
cosine -0.6 and sine 0.8. V and all other weights are fixed. Separately
set decay to zero in the original frame without refitting. Include
ordinary attention once per frame. Total: 864 updates and 2,688 reads.

- `frame_invariant`: max logit change at most 1e-5 for ordinary attention,
  and both max logit and read-position channel-zero changes at most 1e-5
  in every energy-gated metric and radial comparison.
- `axis_control`: with energy gating, unchanged probabilities to 1e-5
  but a logit change above 1e-4 in every fixed-axis comparison. This
  rotation reverses and shrinks axis 0. A co-rotated direction is not tested
  by this negative control.
- `sufficient` per arm: in both frames, at least 10 of 12 groups have
  all four cues strictly correct and the worst margin over **all** answers
  is at least 0.05 (which already requires all 12 groups). At decay zero
  require zero complete groups. All three orders must pass.

Passing a frame check need not mean answering correctly. Inspect
`answers_pass` independently in `original` and `rotated`. The diagnostic
`max_first_cue_change` holds cue B and the slots fixed while swapping cue A:
zero complete groups alone need not imply zero response. In exact arithmetic
the symmetric four-row batches at zero initialization cancel the component
gate's cue-direction gradient. This is a property of the task and schedule,
not evidence that component gates cannot learn in other settings. All 21 logits,
read-position probabilities, losses and margins are included even on a miss.

## Equal-radius control

Use `cargo run -p st-nn --example query_geometry_cue -- --angle-plan`
to export inputs only. Replace the flag with `--angle-run` to train.
This is a synthetic routing check, not a language benchmark.

For [A,X,Y,B,R], cues A and B are +/-e1. Candidate roles have Q = +/-e0
and identical K = 48 e3, regardless of symbol and slot. The two reads
(21 and 22) have Q = +/-0.8 e0 + 0.6 e3. Cues and reads have zero K and V.
All Q rows have unit norm. When A equals B choose the symbol with larger
cosine to R; otherwise choose the smaller one. Swap slots, role assignments
and reference signs. Only the answer has a label. Withhold both directions
of symbol pairs (0,3), (1,4), (2,5). The 96 test answers are repeated
orientations of three pairs, not 96 independent samples.

Fit only the two energy gate parameters from zero. For each of five bases
and three group orders (31,59,103), train on 96 balanced four-answer
batches at rate 0.125 and decay 0.65. Test original, changed candidates
(+/-0.6 e0 + 0.8 e2) and original with decay zero, without refitting.
The changed candidates alter both read angles and the gate history.
Include ordinary attention on both decoders. Total: 1,440 updates,
4,512 reads. Retain training losses, parameters, 23 logits and read
probability of channel zero (`channel_zero` for routed answers).

Per order, `behavior_pass` requires every group correct and worst
margin >= 0.05 in both decoders, and no complete groups with decay
zero. Also inspect `max_first_cue_change`: zero complete groups alone
does not prove independence. Metric channels both prefer the closer
candidate. Source energy is constant. Signed channels can reverse order.

At curvature -1 and radius 0.5, the ball coordinates are Q/(2 sqrt(2)).
Thus 4d^2 = 1 - cos, so signed tangent scores differ from signed cosine
by a query-constant shift after mixing. Compare losses, final parameters,
read probabilities and logits under the same order (absolute tolerance
1e-4), independently of correctness. The `agreement` array reports the
four maximum absolute differences and `passed` for each order, pooling
all three read settings. This equivalence is specific to
the chosen radii. The experiment cannot establish a curvature advantage.

## Batch composition and centering

```sh
cargo run -p st-nn --example query_geometry_cue -- --balance-plan
cargo run -p st-nn --example query_geometry_cue -- --balance-run
```

Separate the choice of optimizer from which examples share an update.
The plan exports both synthetic decoder hashes and all orders before
any optimization. Compared with the equal-radius control above, read
tokens 23 through 26 now have Q = +/-c e0 + sqrt(1-c^2) e3 for c = 0.5
or 0.7. The two candidates have equal base scores within each prompt;
their common score changes with c. The same three unordered symbol
pairs are held out. These are related synthetic conditions.

For each assignment of symbol roles and c, make 16 rows: four slot
order/reference sign combinations crossed with four cue combinations.
Grouped batches contain the four cues in one orientation. In crossed
batches, XOR the orientation index (slot bit 1, sign bit 0) with the
bit-reversed cue index (++,+-,--,-+ mapped to 0,2,1,3).
Every update now contains all four orientations and both choices of
closer/farther crossed with both possible positions of the nearer symbol.
Both targets and both target positions occur twice. This changes a joint
distribution, not one individual nuisance factor. For centered SGD
the policy also changes the per-batch center, so it is not a comparison
at a fixed preconditioner. Plain SGD has no such explicit centering.

Train only two energy coefficients, starting at zero (plain SGD or
[centered SGD](projected_query_mixture.md#centered-gate-updates)), for
signed cosine and signed Poincare separately. Orders 37, 71 and 109
shuffle groups. The same role assignment and c occur at each matched
step. Each fit sees the same 768 rows once, batch size 4, rate 0.125,
decay 0.65. Record parameter travel, not just the nominal step count.
For each fit evaluate 192 prompts three ways: unchanged, with changed
candidate directions as above, and with decay zero without refitting.
Including ordinary attention on each decoder gives 14,208 predictions
and 4,608 updates across 24 fits.

`summary` reports behavior separately from the range of thresholds
(-b/w) across orders. A nonpositive slope makes the range unavailable.
For each optimizer and basis compare grouped vs crossed range; for
each batch policy and basis compare centered vs plain worst margin
across both decoders and all orders. The behavior criterion remains
all answers strictly correct with minimum margin 0.05 on both decoders,
and zero complete groups at decay zero, for **every** order. Consistent
thresholds alone need not solve the task. The raw step and prediction
records remain available regardless of the outcome.

## Prefix-only stratification

```sh
cargo run -p st-nn --example query_geometry_cue -- --strata-plan
cargo run -p st-nn --example query_geometry_cue -- --strata-run
```

The plan exports both archive digests, rows and shuffle maps without
running a prompt. New reference IDs 27..32 use signed cosines of magnitude
0.35, 0.55 and 0.75. There are 1,152 train and 288 test rows, still only
three held-out unordered symbol pairs. The run profiles all **training**
prefixes once in chunks of 32 in the first shuffle's order. No target IDs,
roles or cue labels go to the [planner](projected_query_mixture.md#plan-batches-from-prompts).

For ChaCha8 seeds 43, 83 and 127 compare the same shuffle unchanged,
stratified using aligned profiles, and stratified after permuting the
profiles among shuffled positions with seed + 10000. In all cases the
answer stays attached to its row. The emitted profiles use dataset order;
`realized` includes each resulting index sequence and the largest absolute
batch-mean deviation from the global mean using the **true** profiles.

Reuse these nine orders for both signed bases and both optimizers above.
One epoch per fit gives 36 fits, 10,368 updates and 31,680 predictions
including ordinary attention. For each basis and optimizer the matched
threshold range must be strictly smaller than **both** controls for
`stability_pass` (null if any slope is nonpositive). Behavior is checked
independently under the same margin, transfer and zero-decay rules as
above. Changing batches also changes the preconditioner for centered SGD.
Neither criterion demonstrates an advantage on natural language.

There is an exact confound here. Let A and B be the cue signs, X the
first candidate's sign, S the reference sign and c its cosine magnitude.
Before transfer, the profile is a constant plus
`0.09611875 A B + 0.079625 c X S` (up to rounding). The four equal-size
sign cells are disjoint in energy. Taking one row from each quartile is
therefore equivalent to explicitly balancing cue agreement and the
nearer candidate's position. It also balances the correct slot 2:2.
The sham tests alignment, not whether an effect comes from mean energy,
cell balance or target position. A different fixture is needed to
separate those explanations.

## Tilted read

```sh
cargo run -p st-nn --example query_geometry_cue -- --tilt-plan
cargo run -p st-nn --example query_geometry_cue -- --tilt-run
```

Use fresh read IDs 33..36 and keep their unit norm, but tilt the signed
component toward the cue axis. For c in {0.30, 0.38}, read sign S:

```text
Q = S c (sqrt(.96) e0 + .2 e1) + sqrt(1-c^2) e3
E = C + .09611875 A B + .079625 sqrt(.96) c X S
      - .2 c S (.274625 A + .35 B)
```

Here A and B denote cue signs, X the first candidate sign. On the
training decoder the lower two energy quartiles have opposite cues and
split by which candidate is nearer. The upper two have equal cues and
split by A S, independently of the nearer slot. The run checks this
prediction on all training profiles before fitting. The same 768 rows
are shuffled with seeds 53, 89, 131. The 192 evaluation rows still come
from only three held-out symbol pairs.

Compare the raw shuffle, the unmodified prefix-only sampler and an
explicit cue agreement x nearer slot sampler. Only the first two need
no knowledge of this task. Four additional experimental orders use a
common set of three examples per update. Take one row from each lower
quartile, then two upper rows. For the upper rows make four queues keyed
by (quartile bit, nearer slot). In each block take two per queue. Visit
the first members in shuffle priority order. Pair the first member of
queue j with the second from j XOR mask, then restore priority in each
batch. Every four updates see the same 16 rows.

| Mask | Policy | One per quartile | Two answers in each slot |
|---|---|---|---|
| 0 | neither | no | no |
| 1 | slot | no | yes |
| 2 | rank | yes | no |
| 3 | both | yes | yes |

The unbalanced conditions deliberately pair like with like. These are
experimental interventions, not generic samplers. The rank bit changes
cue/reference alignment; slot balance here also balances which candidate
is nearer among equal cues. Neither bit isolates a single scalar moment.
The experiment does not constrain answer-token frequency per batch.
In particular, in the upper pair the product of A S and X S is A X.
The two rows match on A X for both and neither, and differ for slot
and rank. This also determines whether magnitudes of energy offsets
from the equal-cue center lie in the same band. The interaction cannot
be distinguished from this pairing effect; even both minus slot changes
the pairing. Interpret contrasts as scheduling policies, not causal
effects of energy moments.

For each basis and optimizer compare the **minimum logit margin** over
both decoders and all orders. The primary contrast is both minus slot:
does adding quartile balance help when slot counts already match?
Also report both minus rank, each factor minus neither, the difference
of rank effects and profile minus cells. Per-seed margins remain in the
summary; minima may come from different seeds. Use the same behavior
and threshold definitions as above. In total 84 fits, 16,128 updates
and 48,768 predictions including the ordinary comparators.

## Equal travel updates

```sh
cargo run -p st-nn --example query_geometry_cue -- --metric-plan
cargo run -p st-nn --example query_geometry_cue -- --metric-run
```

Use the tilted construction with new read IDs 37..40, c = 0.28, 0.40,
and both signs. Compare two schedules (ChaCha8 shuffle and prefix-only
stratification) on seeds 61, 103, 149. Within each schedule and signed
basis, all five updates use the same order, zero initialization and
[L2 distance](projected_query_mixture.md#compare-gate-updates-at-fixed-distance)
of 1/32 per step:

- Plain and centered normalize their respective SGD directions.
- Local scales the centered slope by 1 / (1/64 + v) for each batch.
- Fixed uses the arithmetic mean of the local multipliers in this order.
- Rotated uses the multiplier from 96 of 192 batches ahead, cyclically.

The last two controls use the frozen training profiles, never evaluation
inputs. This one-head, one-target-per-row fixture makes their variance
directly comparable to the observed dispersion. A multi-head average or
a different label mask generally would not. The controls require advance
access to training inputs; the local optimizer itself does not.

In 60 fits, 11,520 updates and 34,944 predictions including ordinary
attention, test whether local's worst margin beats **both** fixed and
rotated (`timing_pass`) within each basis and ordering policy. Compare
each rule's own minimum over both frames and all three seeds: the
minima may come from different seeds. This does not require winning
on every seed. See `paired_local_minus_fixed` and
`paired_local_minus_rotated` for within-seed differences of the two-frame
minima in the stated seed order. Report behavior and threshold checks
separately. A fit error stops the comparison with a nonzero exit status;
stdout retains the completed fits, a null summary and the failing seed,
policy, basis, rule and error (including the one-based step for an update
rejection). Do not interpret that partial report as a timing result.
Nominal path length is six per fit. Endpoints, losses, cost and later
gradients can differ. A comparison to plain or centered alone cannot
attribute any difference to the timing of the multiplier.

## Fixed pivot control

```bash
cargo run -p st-nn --example query_geometry_cue -- --pivot-plan
cargo run -p st-nn --example query_geometry_cue -- --pivot-run
```

Keep the tilted fixture but use read IDs 41..44 with c = 0.27, 0.39,
both signs. Calculate one [pivot](projected_query_mixture.md#separate-slope-from-motion-at-a-reference-point)
from the last query features of 768 training prompts without answers.
Cross-check against 32-row chunks used for ordering. No recalibration on
the transfer frame, no short-decay refit. Run shuffled and stratified
orders for seeds 71, 109, 157 on each signed basis (cosine, Poincare).

| Reference | Free (1) | Slow (1/40) | Locked (0) |
| --- | --- | --- | --- |
| Current batch | batch_free | batch_slow | not used |
| Training pivot | pivot_free | pivot_slow | pivot_locked |

All directions are centered, even when the reference is not the batch
mean. Batch slow scales slopes by 40 via the fixed variance control:
global normalization makes this equivalent to scaling reference motion
by 1/40. All 60 fits start at zero with step distance 1/32, 192 updates
each. Evaluate the original, transfer and zero-decay frames; include the
ordinary baseline on both full frames (34,944 predictions total).

For each basis and policy, `lock_pass` requires the locked minimum margin
over both full frames and all three seeds to beat both slow controls.
Also report corresponding seed differences and the fixed vs moving
contrasts at matched mobility. This criterion is distinct from
`behavior_pass` (all full-frame margins at least 0.05 with all answers
correct, zero complete groups at zero decay). An incomplete fit returns
the completed results and failure context without a summary, exit nonzero.

Inspect the log odds at the training pivot after each update and the
number of sign changes between consecutive nonzero slope increments.
A locked scalar gate with fixed travel might simply follow a single ray
regardless of gradient magnitude. Good margins here do not establish
generalization beyond the constructed feature symmetry.

For a gradient-free check, `positive_ray_path_matches` counts updates
matching the stored parameter pair produced by adding
`(1/32) * (-p, 1) / hypot(p, 1)` at every step, starting at zero and
rounding each parameter to f32 each time. `positive_ray_endpoint_gap`
is the L2 distance to its last pair. A zero gap means the learned gate
and that rule give the same logits for the same frozen decoder and basis.
The positive orientation is specified by hand; this control measures
whether the path adds anything beyond that prior and the training pivot.

## Same prompts, different directions

```bash
cargo run -p st-nn --example query_geometry_cue -- --directions-plan
cargo run -p st-nn --example query_geometry_cue -- --directions-run
```

Can supervision select a direction rather than simply extend a ray?
Here every task sees the same [cue, candidate, candidate, read] prefixes.
The cue's projected query is +e1, -e1, +e4 or -e4 (zero-based). It
carries neither a key nor a value and is orthogonal to the read query.
The two candidate roles carry symbols i and j and have equal ordinary
attention scores. Read IDs 45 to 48 have signed cosines 0.32, -0.32,
0.48 and -0.48 with the first role in the original frame. On transfer,
both candidate queries are tilted away from the read, multiplying those
cosines by 0.6 without changing the cue, K or V.

Each of four tasks supplies two independent signs, one per cue axis.
Choose i when the task sign times cue polarity agrees with the sign of
the read cosine; otherwise choose j, regardless of slot order. Each
prompt has two votes for each answer across tasks. A fixed task-blind
predictor therefore gets at most half the strict answers across all four,
even if it perfectly solves one task. Neither cue axis alone suffices.

Use [component features](projected_query_mixture.md#inspect-the-gate-input-before-pooling)
to check information flow on the training prefixes. At the read position
the retained cue enters the innovation with a minus sign and factor
decay squared. Fit a separate gate per task using the **same** unlabelled
training pivot, mobility zero, zero start and step distance 1/32. No task
ID reaches the model. Each seed (83, 127, 173) fixes one shuffle for all
tasks and both signed bases, plus a second stream (seed + 10000) for
permuting only the training answers inside each four-cue group. This
control preserves the two-two answer counts; permutations can have fixed
points. One epoch of 768 training prompts, four per update. Evaluate
on 192 prompts using held-out symbol pairs, not unseen cue classes.

The run performs 9,216 updates and 38,016 row predictions. Each fitted
gate runs on the original and transfer frames and on the original with
decay disabled. For aligned fits, also stretch the first stored update
by 192 (one f32 rounding) and evaluate both full frames. This matches
nominal path length, not final norm, compute or repeated f32 addition.
Compare with ordinary attention and a fixed vector favoring the ++ task
(both cue slopes -6/sqrt(2), other parameters zero). For each read,
`by_task` rescales nothing: it scores the same logits against all four
answer assignments. Individual prediction records use the fitted task's
true answers, or task zero for the shared baselines.

Read each seed, basis and full frame separately. A claim about all
orders requires every block, not the best seed:

- `behavior_pass`: each aligned task has all correct with minimum
  logit margin at least 0.05, the expected two slope signs, and no
  complete quartet at zero decay. Also require exactly equal vocabulary
  logits across all four cues within each zero-decay group.
- `label_gain_pass`: pooled aligned strict accuracy across tasks exceeds
  both permuted and fixed by at least 20 percentage points.
- `first_gain_pass`: separately check for a gain of at least 10 points
  over stretching the first update. The random first batch can omit a
  cue or an axis. This comparison alone cannot distinguish additional
  optimization from broader input coverage.

A failed control or fit stops the run with a nonzero exit and retains
completed controls, blocks and fits in JSON. This tests a constructed mechanism, not language
quality or superiority over ordinary trained attention.

## Can repeated updates turn away from a bad initial direction?

```sh
cargo run -p st-nn --example query_geometry_cue -- --oblique-plan
cargo run -p st-nn --example query_geometry_cue -- --oblique-run
```

This contrast removes the first-batch coverage problem. Every update sees
the **same complete 144 rows**, in the same order. It also exercises
[loss accumulation](projected_query_mixture.md#accumulate-query-gradients-across-microbatches):
merge groups of 19, 31, 41 and 53 active targets before computing the
locked-pivot step. At every step, compare with a dense call at the same
weights. In order, `dense_errors` contains absolute differences for loss,
gradient, feature center, covariance trace and proposed parameters (maximum
over coordinates, tolerance 2e-5). Only the merged proposal advances.

Use the same two roles, four read angles and transfer as in the two-axis
experiment. Replace the cues by IDs 51..56, signed pairs on three unit
vectors u=(1,0), v=(0.8,0.6) and w=(0.8,-0.6) in coordinates 1 and 4.
Train with role pairs (0,1), (2,3), (4,5); evaluate (0,3), (2,5), (4,1).
Include every cue, slot order and angle for each pair. For each sign map
(++-, +-+, -+-, --+), choose the first role iff its active sign times cue
polarity matches the read cosine sign. The task is supplied by labels only.

For ++-, symmetry makes the initial full gradient point along u+v-w in
the cue coordinates. Since the feature subtracts the retained cue, the
negative slopes are the decision vector. The dot with w is +0.08, but the
target needs a negative sign. Scaling cannot change it. A separator does
exist: (1,3) gives dots 1, 2.6 and -1. Reflect or negate for the other
tasks. This is an intentionally solvable construction, not a language test.

From zero, compare 32 refreshed steps of 0.25 with two single steps using
the very first merged gradient. Match either nominal travel (8) or the
refreshed endpoint norm. The latter is a retrospective control, not a
training policy. Both use the same fixed training pivot, mobility zero.
Read each frame, task and basis separately: require all 144 refreshed
predictions correct with minimum logit margin at least 0.05; each control
must get at most 96 right and strictly miss every example on the predicted
hard axis. JSON preserves predictions and criteria separately from execution
status. A failed fit stops the run and retains preceding fits. Totals:
256 applied updates, 1,280 loss calls including reference batches and
6,912 predictions. A gain concerns this initial gradient ray only, not
all possible one-step optimizers or a preference for one geometry.
