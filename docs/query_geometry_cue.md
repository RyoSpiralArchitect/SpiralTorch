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
