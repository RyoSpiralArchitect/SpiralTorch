# Route a decoder between two learned geometries

A position chart can favor the first slot. A token chart can favor a
particular kind of value. `MetricEncoder.product` lets the current query
decide which preference should matter, without running two decoders.

For each query and head, let `a` be the left probability from the decoder's
[query policy](projected_query_mixture.md#learn-when-to-use-the-curved-channel).
The bias on a visible key is

```text
-a * softplus(g_left) * distance_left(query,key)^2
- (1-a) * softplus(g_right) * distance_right(query,key)^2
```

Both distances default to Poincare. Each factor can instead use categorical
Fisher-Rao or complex projective chord distance. These are **not** the curved and flat channels of a
single encoder. Each side has its own affine map,
feature source, dimension, curvature, radius and raw per-head gains.
At fixed weights this uses the squared distance of a weighted product.
With query-dependent weights it is a directed attention bias, not a
symmetric metric on a sequence.

## Train and branch

This example uses only repository fixtures and the native Python extension.
Run from the root of the repository.

```python
import base64
import json
from pathlib import Path
import spiraltorch as st

fixtures = Path("bindings/fixtures")
q = json.loads((fixtures / "query_geometry.json").read_text())
c = json.loads((fixtures / "lm_metric_encoder.json").read_text())
data = json.loads(Path("bindings/st-wasm/tests/native_causal_lm_cache_fixture.json").read_text())
archive = st.SafeTensorArchive.from_bytes(base64.b64decode(data["weights"]))
model = st.NativeCausalLm.from_gpt2(data["cases"][0]["config"], archive)
controls = {k: q[k] for k in ("curvature", "radius", "raw_gain", "decay")}
gate = model.query_geometry(0, q["parameters"], **controls)
position = model.metric_encoder(
    0, 2, c["parameters"], c["raw_gain"], curvature=c["curvature"], radius=c["radius"]
).with_chart_source("position")
right = model.metric_encoder(
    0, 1, [0.125, -2, 3, 1], c["raw_gain"], curvature=-0.625, radius=0.9375
).with_chart_source("token")
pair = position.with_query_policy(gate).product(right)
a, b = pair.loss_gradients(q["windows"], [2, 5], labels=q["labels"])
assert a.loss == b.loss and a.target_tokens == b.target_tokens == 5
updated = a.sgd_joint(8, 1, 1, 16).product(b.sgd(8, 1, 1))
ids = c["transfer"]
logits, mix = updated.forward(ids, [1, 4])
prefix = updated.prefill(ids[:2])
tail = prefix.with_suffix(ids[2:])
assert prefix.token_count == 2 and tail.token_count == 4
assert max(abs(x-y) for x, y in zip(logits, tail.next_logits(), strict=True)) < 2e-6
```

The left side owns the decoder and **must** carry a policy. The right
side must not carry a policy. Both must have the same layer index,
decoder width and head count. The right chart is applied to the left
model's features; decoder weights, adapters and prefix history are not
transferred. The query policy uses the left model's actual Q, not a
separate feature extractor.

`loss_gradients` returns two partials of **one** masked mean loss. Do
not sum the loss values. Only the left result has policy gradients.
Use `a.sgd_policy(1, 1).product(right)` to move just the policy. To update
both charts, recompose the two proposals before evaluating. The decoder
is frozen. Start a fresh prefix after an update.

Rust uses `left.product(&right)?`, `forward(ids, [batch, steps], last_only)`,
`loss_gradients(windows, [batch, length], Some(labels))` and
`prefill(ids, budget)`. Python returns flat last logits by default.
Mixture weights always have logical shape `[batch, heads, steps, 2]`
in left/right order, not a distribution over keys. A branch exposes
only the last mixture per head and the next-token logits.

In WASM use `left.product(right)`, `forward(ids, batch, steps, true)`,
`const [a,b] = pair.lossGradients(windows, batch, length, labels)`,
`a.sgdJoint(...)`, `b.sgd(...)`, `prefill(prompt, budget)` and
`prefix.withSuffix(ids)`. IDs are Uint32Array, labels are Int32Array.
Free both loss handles, each proposal, read, product and branch separately.
The [Node example](../bindings/st-wasm/tests/metric_product_routing.cjs)
shows ownership and cleanup.

For S tokens, H heads and decoder width W, add the following scalar
values to the ordinary KV budget: both affine parameter counts, 2H
gains, four chart scalars (two curvatures and radii), the policy
parameters and four settings, W running means, 2H last weights and
`S * (left_dimension + right_dimension)` coordinates. No pair matrix is
retained. Branching copies coordinate histories and evaluates new query
rows against the available keys. The cache budget is not a bound on
temporary allocations or the sum across branches.

## Choose the product distances

The chart produces bounded coordinates. Select how to compare them
independently of the feature source. For example, reuse the two-dimensional
position chart above and change only how distances are computed:

```python
left = position.with_query_policy(gate)
categorical = position.with_product_metric("fisher_rao")
assert left.product_metric == "poincare"
assert left.coordinates(ids, [1, 4]) == categorical.coordinates(ids, [1, 4])
mixed = left.product(categorical)
dl, dr = mixed.loss_gradients(q["windows"], [2, 5], labels=q["labels"])
next_l, next_r = dl.sgd_joint(8, 1, 1, 16), dr.sgd(8, 1, 1)
assert next_r.product_metric == "fisher_rao"
next_product = next_l.product(next_r)

rays = position.with_product_metric("complex_projective")
assert rays.product_metric == "complex_projective"
hybrid = left.product(rays)
prefix = hybrid.prefill(ids[:2])
branch = prefix.with_suffix(ids[2:])
assert branch.token_count == len(ids)
```

In Rust use `encoder.with_product_metric(ProductMetric::ComplexProjective)?`
or select `FisherRao` or `Poincare` and inspect `product_metric()`. In WASM use
`encoder.withProductMetric("complex_projective")` with the same keys as Python and read
`productMetric`. The selection belongs to a **product factor** and
survives SGD and KV branching. It does not change standalone encoder
reads, which still mix Poincare and the origin-matched flat distance.
Two factors with equal initial parameters are not tied during training.

For `fisher_rao`, a row of at least two coordinates is a vector of
categorical logits, not vocabulary probabilities. With p and q their
rowwise softmax distributions, the squared distance is
`4 * acos(sum(sqrt(p_i * q_i)))^2`. Adding the same constant to every
logit in one row leaves that distribution unchanged. This invariance
applies **after** the bounded map, not to its affine inputs. The kernel
uses the equivalent square-root chord and a close-pair calculation.
The map's curvature still receives gradients through its coordinates;
there is no separate Fisher curvature to learn.

For `complex_projective`, D must be positive and even. Treat successive
real/imaginary pairs as z and form the unit vector u = (1,z) / ||(1,z)||.
The **squared** distance to v is `1 - |u^H v|^2`, not the squared
Fubini-Study angle. Rust evaluates it via squared complex wedges to avoid
cancellation. The fixed anchor makes zero a valid chart point. Reordering
the axes can change the complex pairing even when all real dot products
are preserved. Gradients reach both endpoints, the gains and the chart
(including its curvature); no extra curvature is fitted to the chord.

An append compares only new queries to the available keys. Training keeps
the Fisher or projective pullback tape for the full input. In addition to
the existing limits, `B * Q * T * (cost_left + cost_right)` may not exceed
16,777,216. Q is the number of new queries, T the total context including
them. In training Q = T and T excludes the final target. Cost is D for
Poincare and Fisher inference, D squared for the worst-case close Fisher
pullback and for projective wedges in both directions.

## Select a distance on the current training batch

Keep the charts, gains, mask and policy fixed for the comparison. Select
the distance on factor 0 (left) or 1 (right). The returned gradients
already belong to the selected pair. No optimizer step has been taken.

```python
da, db, distance = pair.select_metric_gradients(
    q["windows"], [2, 5], 0, labels=q["labels"]
)
assert distance.metrics[0] == "poincare"
assert distance.metrics[distance.selected] == distance.encoder.product_metric
assert da.loss == db.loss == distance.losses[distance.selected]
chosen = distance.encoder.product(right)  # left factor was selected
trained = da.sgd_joint(8, 1, 1, 16).product(db.sgd(8, 1, 1))
trained_branch = trained.prefill(ids[:2]).with_suffix(ids[2:])
```

In Rust use `pair.select_metric_gradients(&windows, [2, 5], Some(&labels), 0)?`.
In WASM use `pair.selectMetricGradients(windows, 2, 5, 0, labels)`.
Free the two losses, the `ProductMetricChoice` and every retrieved
`encoder` handle independently. For a right-side decision compose
`left.product(distance.encoder)` before any updates. Rebuild KV prefixes
for the new pair; the old product and its caches do not change.

The incumbent comes first. The rest follow in order: Poincare,
Fisher-Rao (at least two coordinates), complex projective (even width),
without duplicates. A one-coordinate chart therefore has only one choice.
Admission checks the backward budget of **every** compatible candidate
before decoding. Among masked training losses, exact ties keep the first
minimum. A switch requires a drop from the incumbent greater than eight
f32 epsilons times max(1, absolute incumbent loss). The discrete switch
is not differentiated. This compares scores at the given gains; it does
not calibrate different distance scales or establish a better geometry.

The decoder prefix and both coordinate tables run once. The fixed distance
is scored once. With K candidates there are K suffix forwards and just one
backward. An earlier winner needs one extra suffix forward; the last
candidate reuses its tape. See `forward_passes()` in Rust, `forward_passes`
in Python and `forwardPasses` in WASM.

To compare three fixed right-side distances against selecting on step
one or on every step, run the two synthetic controls below. Add
`--wasm /path/to/spiraltorch_wasm.js` for the Node peer or replace
`--run` with `--plan` to inspect the split and schedule.

```sh
python -I -B bindings/st-py/tests/metric_product_choice.py --run
python -I -B bindings/st-py/tests/metric_product_choice.py --run --projective
```

The two layouts use different fixed gains and slope rates. Within each
layout only the query slope is trained, for 16 updates on the same 24
training windows. Each run scores 12 previously used prompts. Compare
within a layout, not across layouts. Passing checks selection, cached
reads and control agreement, not improved accuracy or equal compute.

## Fit a separate gate for each distance

To choose by **trainability** instead of immediate loss, give each compatible
distance the same short run. Only the query policy changes. This is a
proposal on the supplied training windows, not a held-out evaluation.

```python
fit = pair.fit_metric_policy(
    q["windows"], [2, 5], 0, 3,
    intercept_rate=0.25, slope_rate=2, labels=q["labels"],
)
assert fit.left.product_metric == fit.metrics[fit.selected]
assert fit.losses == fit.trace[fit.steps::fit.steps + 1]
assert (fit.forward_passes, fit.backward_passes) == (12, 9)
continued = fit.left.product(fit.right)
fit_prefix = continued.prefill(ids[:2])
next_a, next_b = continued.loss_gradients(q["windows"], [2, 5], labels=q["labels"])
assert next_a.loss == next_b.loss == fit.losses[fit.selected]
```

In Rust: `pair.fit_metric_policy(&windows, [2, 5], Some(&labels), 0, 3, [0.25, 2.])?`.
In WASM: `pair.fitMetricPolicy(windows, 2, 5, 0, 3, 0.25, 2, labels)`.
Free the fit and each retrieved encoder handle independently.

For K distances and H steps (1 through 8), every branch starts from
the original gate, applies H full-batch SGD updates, then scores the
endpoint. Rates are intercept first, slope second; zero freezes that
part. Trace is candidate-major, with H pre-update losses and the final
loss for each distance. The candidate order and switch threshold are
the same as for `select_metric_gradients`, applied to **final** losses.
An endpoint can be worse than the starting point; there is no extra
no-update candidate. Invalid branches fail the whole fit.

The fit shares the decoder prefix and frozen chart scores across policy
steps. It uses K(H+1) suffix forwards and KH backwards. The winning
H steps are already present in the returned pair; do not apply them
twice. **Use both encoders**, even for a right-side search: the gate
is always on the left. The original pair and prefixes are unchanged.

```sh
python -I -B bindings/st-py/tests/metric_product_fit.py --run
python -I -B bindings/st-py/tests/metric_product_fit.py --run --projective
```

Use the same `--plan` and `--wasm` options as above. The synthetic study
checks H = 1 through 5 against independent fixed-distance trajectories.
`retained_H` keeps 16 steps on the winner (16 + 2H backwards total).
`budget_H` spends 16 backwards total, leaving 16 - 2H on the winner.
Both use three extra endpoint forwards. Equal backward counts do not
imply equal time. The 12 probes were used before; this is a control for
learning dynamics and client parity, not a generalization test.

## Spend fewer updates on uncompetitive distances

`race_metric_policy` is an opt-in alternative to a full policy fit.
Give it the same inputs and horizon H (1 through 8). Every candidate
gets at least one update. **Only candidates reaching H can win.**
The left gate has already taken H steps, not the sum of all steps.

```python
race = pair.race_metric_policy(
    q["windows"], [2, 5], 0, 3,
    intercept_rate=0.25, slope_rate=2, labels=q["labels"],
)
assert race.updates[race.selected] == 3
assert race.backward_passes == sum(race.updates)
assert race.forward_passes == race.backward_passes + len(race.metrics)
offset = 0
for name, n in zip(race.metrics, race.updates, strict=True):
    history = race.trace[offset:offset + n + 1]
    assert len(history) == n + 1
    offset += len(history)
raced = race.left.product(race.right)
race_prefix = raced.prefill(ids[:2])
```

Rust: `pair.race_metric_policy(&windows, [2, 5], Some(&labels), 0, 3, [0.25, 2.])?`.
WASM: `pair.raceMetricPolicy(windows, 2, 5, 0, 3, 0.25, 2, labels)`.
As with the full fit, both returned encoders are independently owned.
In WASM, free each handle separately.

After t updates, score the previous round's leader **at t** first.
Freeze that reference CE for this round. A challenger survives if

```text
loss[t] - reference <= (H - t) * max(0, loss[t-1] - loss[t]) + tolerance
```

Tolerance is eight f32 epsilons times max(1, absolute reference).
The leader always advances. Re-rank survivors in original order after
the round using the same loss guard as full fitting, with the first
survivor as incumbent. After H updates, rank the remaining measured
endpoints directly. H = 1 is exhaustive. The trace is candidate-major
and includes each last measured loss, not an extrapolation. Do not rank
the last entries of short and full trajectories against each other.

This is a heuristic: a late acceleration can be missed. Use the full
fit when the cost of a missed winner matters more than saved updates.
One shared prefix is followed by one suffix forward per recorded CE.
A stopped candidate consumes no backward at its stopping score. Changing
the active distance can recompute its score rows. Pass counts are not
a wall-time or memory guarantee.

```sh
python -I -B bindings/st-py/tests/metric_product_race.py --run
python -I -B bindings/st-py/tests/metric_product_race.py --run --projective
```

Use `--scale 0.5` or `--scale 2` to change only the slope rate within
a layout. The same `--plan` and `--wasm` options apply. For H = 1..5
the study gives both searches 16 backwards and 19 suffix forwards;
updates saved on discarded candidates continue the winner. Compare
`race_H` with `budget_H` (full search) and `budget_1` (choose after
one update). Fixed trajectories check the selected state independently.
`search_regret` is the winning branch's CE at H minus the minimum CE
at H over all fixed controls. This diagnostic uses training windows,
not answers. A miss does not fail the parity check.

## Share one update budget across distances

Use `budget_metric_policy` when you know the total number of policy
backwards B, not the best horizon to try. B must be between the number
of compatible distances K and 24, inclusive. The returned encoders
include **all** continuation steps. Rebuild the cache from that pair:

```python
allocation = pair.budget_metric_policy(
    q["windows"], [2, 5], 0, budget=16,
    intercept_rate=0.25, slope_rate=2, labels=q["labels"],
)
decision = allocation.search
assert allocation.backward_passes == 16
assert sum(decision.updates) + len(allocation.continuation) == 16
kept = decision.updates[decision.selected] + len(allocation.continuation)
assert kept <= 16
budget_prefix = allocation.left.product(allocation.right).prefill(ids[:2])
```

Rust: `pair.budget_metric_policy(&windows, [2, 5], Some(&labels), 0, 16, [0.25, 2.])?`
returns a proposal with `left` and `right()`. In WASM call
`pair.budgetMetricPolicy(windows, 2, 5, 0, 16, 0.25, 2, labels)`.
Free the returned proposal, search and any encoder handles separately.

Before each round t, choose `H = min(8, t + floor((B - spent) / live))`.
Use the race rule above for the entire round. Savings affect the next
round only. For example, with three distances and B=16, H starts at 5.
If one drops after one update and the two survivors reach t=2, five
updates have been spent. H becomes 7. If both reach 7, one remaining
update goes to the winner: it retains 8 steps, not 16.

`horizons` includes round zero and the decision round. `search` is the
snapshot when just one candidate remains or t reaches H. For K=1 this
is the original gate at t=0. `continuation` records pre-update training
CE for winner-only steps, not a final evaluation. When the protected
leader survives alone before H, its scoring pass also starts continuation
(`reused_endpoint`, WASM `reusedEndpoint`). The total number of suffix
forwards is B + K minus one in this case, B + K otherwise. Counts exclude
the shared prefix. Neither late improvements nor lower latency are guaranteed.

```sh
python -I -B bindings/st-py/tests/metric_product_budget.py --run --projective --scale 0.5
```

The same options as the race study apply. Compare `dynamic` against
`race_5` and `budget_5` at 16 backwards. Independent fixed trajectories
check each measured prefix and the final continued model. The synthetic
probes were used in designing this comparison; they are not a held-out test.

## Track a changing stream of batches

The budget above spends many updates **on one batch**. A tracker takes
one gate update **per incoming batch** and remembers which alternatives
have been consistently better. Keep the returned tracker for the next step.
You can fork it without changing either the original pair or the prior state.

```python
stream = pair.track_metric_policy(0, switch_cost=0.25)
for start in (0, 5):
    stream = stream.step(
        q["windows"][start:start + 5], [1, 5],
        intercept_rate=0.25, slope_rate=2, labels=q["labels"][start:start + 5],
    )
assert stream.steps == 2
active_distance = stream.metrics[stream.selected]
stream_prefix = stream.left.product(stream.right).prefill(ids[:2])
```

In Rust use `let next = tracker.step(&ids, shape, Some(&labels), [0.25, 2.])?;`
after `let tracker = pair.track_metric_policy(0, 0.25)?;`. In WASM use
`pair.trackMetricPolicy(0, 0.25)` and
`tracker.step(windows, batch, length, 0.25, 2, labels)`. Free each tracker
and encoder handle independently. Rebuild the inference cache after a step.

Each step measures the compatible distances using the **same incoming
policy**. The first entry in `metrics` is the incumbent before that step.
`losses` contains masked mean training CE in that order. Each challenger
accumulates `max(0, credit + (incumbent_ce - its_ce - tolerance))` using
the same f32 tolerance as selection. Each batch contributes one mean, not a
sum over tokens. Switch to the largest credit strictly above the cost;
exact ties prefer the first challenger. Reset all credits on switching.
Zero cost gives the same choice as `select_metric_gradients` and stores
no credit. Only the selected policy gets a backward. Chart parameters,
gains and decoder weights do not change. The next batch starts with the
updated gate even if the distance changed. Reconstructing a tracker from
the two encoders alone resets its evidence and counters.

```sh
python -I -B bindings/st-py/tests/metric_product_tracker.py --run
python -I -B bindings/st-py/tests/metric_product_tracker.py --run --projective
```

The synthetic study varies the order, not the frequency, of the two cues.
Compare `carry` with `reset` (same cost and learned gate; discard evidence
between batches), `greedy` (zero cost), `patient` (higher cost) and three
fixed distances. `before` measures predictions **before** learning from
each batch; `after` scores the same probes immediately after the update.
They count repeated observations, not independent test examples. Compare
only within a chart layout. Work counts exclude probes and independent
verification. Fixed distances do not pay for candidate comparisons.

## Recall a route before learning the answer

`policy_bank` remembers a distance by the **exact token suffix** of an
observed prompt. It does not infer semantic similarity. Use a bank for
repeated instruction endings; use the tracker above for a single changing
stream. Both start from your current gate, not necessarily a zero gate.

```python
bank = pair.policy_bank(0, suffix_len=3, separate_gates=True)
prompt = q["windows"][:4]
left0, right0 = bank.recall(prompt)
before_logits = left0.product(right0).prefill(prompt).next_logits()
# Two [prompt, answer] rows. Their prompts both end in [2, 3, 4].
trained = bank.step(
    q["windows"], [2, 5], intercept_rate=0.25, slope_rate=2,
)
assert bank.contexts == 0 and trained.contexts == 1
left1, right1 = trained.recall([8, 2, 3, 4])
assert left1.product_metric == trained.metrics[trained.selected]
recalled_prefix = left1.product(right1).prefill([8, 2, 3, 4])
```

In Rust use `pair.policy_bank(0, 3, true)?`, then
`bank.step(&windows, [2, 5], [0.25, 2.])?` and `trained.recall(&prompt)?`.
In WASM use `pair.policyBank(0, 3, true)`, then
`bank.step(windows, 2, 5, 0.25, 2)` and `trained.recall(prompt)`.
Free the two returned encoder handles and each bank separately.

- A suffix has 0 to 8 token IDs. Zero means one global route. Unknown
  suffixes use the starting distance and its current gate. The bank retains
  the suffix IDs in memory (including IDs masked from chart coordinates).
  It rejects a 257th distinct key rather than silently evicting an old one.
- A training row is a nonempty prompt followed by **one** answer ID. All
  rows must have the same prompt suffix. Only the last ID is supervised;
  it never enters the lookup key. There is no padding inference.
- `separate_gates=True` stores a policy per compatible distance, not per
  prompt. Each trial uses its own most recently learned gate. With false,
  all candidates share the incoming gate. Rank measured training CE with
  the recalled incumbent first and the same tolerance as greedy selection.
  Update only the winning policy once and remember its distance for the key.
- `recall` does no training or decoder work. Use the pair to score the
  **next** token. Rebuild the cache on route or weight changes. Extending
  an existing prefix does not reconsult the bank or change its fixed pair.

```sh
python -I -B bindings/st-py/tests/metric_product_bank.py --run
python -I -B bindings/st-py/tests/metric_product_bank.py --run --projective
```

The same synthetic streams, prompts and before/after scores as the tracker
study are used. Compare `global_shared` to `cue_shared` for context alone;
compare `cue_shared` to `cue_split` for per-distance policy storage with
recall. The fourth arm, `global_split`, separates the two changes. A
switch here means replacing a key's incumbent, not looking up a different
key. There is no requirement for better accuracy to pass parity checks.

### Refine a registered attention chart

A route can select the intended distance and still rank the wrong token
first. To test the geometry rather than change the route, continue with
the bank above:

```python
fit = trained.refine_chart(q["windows"], [2, 5], radius=0.0625)
print(fit.metric, fit.gradient_norm, fit.before, fit.proposal, fit.applied)
updated = fit.bank
assert updated.steps == trained.steps
assert updated.refinements == trained.refinements + 1
left2, right2 = updated.recall(prompt)
after_logits = left2.product(right2).prefill(prompt).next_logits()
```

In Rust use `trained.refine_chart(&windows, [2, 5], 0.0625)?`.
In WASM use `trained.refineChart(windows, 2, 5, 0.0625)`; read
`gradientNorm` and keep the returned `bank` handle before freeing the
result. Free each bank separately. None of these calls mutates the input
bank. Rebuild any prefix cache that should see the new parameters.

- Use one **already registered exact suffix** per batch. Only the last ID
  of each window is scored. No key is created, and no search is performed.
- On the factor chosen by `policy_bank`, move only the chart slopes along
  the normalized negative gradient. The radius in `(0, 1]` is the L2 step
  length before rounding to f32, not a learning rate. Intercepts, gains,
  curvature, the gate, decoder weights and the search chart stay fixed.
- With a nonzero slope gradient, try one proposal. Keep it only if the
  training CE drops by more than `8 * f32::EPSILON * max(1, abs(before))`.
  Otherwise the new bank retains the old weights. A zero gradient skips
  the trial and reports `proposal == before`. Each call counts as one
  refinement and costs one forward plus one more if a trial is made.
  Selection history still describes `step`, not these trials.
- Specialization is **per distance**, not per key, even with a shared
  gate. All keys selecting that distance, including successful nearby
  lookups, use its refined chart. Subsequent `step` competitions use the
  specialized candidates too. Unknown exact keys and abstentions still
  fall back to the original chart with the current base policy.

The following synthetic check holds the search chart fixed and compares
no update, each distance alone, and both. It reuses the paired-view
prompts, so recovered errors diagnose a mechanism, not generalization.
Use a new private directory to record; replay does not train.

```sh
python -ISB bindings/st-py/tests/metric_product_refinement.py --plan
python -I -B bindings/st-py/tests/metric_product_refinement.py --run --record ../refinement-check
python -ISB bindings/st-py/tests/metric_product_refinement.py --run --replay ../refinement-check
```

### Test which symbols inherit an update

The previous comparison withholds ordered pairs, not individual values.
To separate a new ID from a new embedding direction, use:

```sh
python -ISB bindings/st-py/tests/test_metric_product_overlap.py
python -ISB bindings/st-py/tests/metric_product_overlap.py --plan
python -I -B bindings/st-py/tests/metric_product_overlap.py --run --record ../overlap-check
python -ISB bindings/st-py/tests/metric_product_overlap.py --run --replay ../overlap-check
```

In this 42-ID fixture each new value has embedding
`rho * training_value + sqrt(1 - rho^2) * private_value`. The two
directions are orthogonal with equal norm. Private slopes compensate for
the initial overlap, so the three groups start with matched attention
contrasts. No new ID occurs in an update window, even as a label. All
18 are still competitors in the tied output vocabulary.

The ordinary slope update cannot touch private directions. Its change
to the affine chart input therefore scales with the **signed** overlap:
positive, zero or negative. A lower training loss can coexist with worse
predictions on the negative group. Compare `groups` within each client,
not only pooled accuracy. `odd_contrast_delta` is the mean change in the
log ratio of two positive **raw logits** on odd requests, not a probability
ratio. That identity with the attention contrast is specific to this
orthogonal two-value decoder. Compare CE to the same group's frozen arm;
other vocabulary logits need not be matched. The 72 prompts per group
reuse six ordered pairs, not 72 independent draws.

### Protect coordinates during one update

If some features must stay put, choose **unlabeled** reference contexts
before training, independently of any evaluation split. For example, to
protect the first position of a reference sequence while refining the
registered distance above:

```python
anchors = [8]
guarded = trained.refine_chart_protected(
    q["windows"], [2, 5], anchors, [1, 1], radius=0.0625,
)
print(guarded.protected_rank, guarded.gradient_norm, guarded.anchor_drift)
updated = guarded.bank
```

In Rust use
`trained.refine_chart_protected(&windows, [2, 5], &anchors, [1, 1], 0.0625)?`.
In WASM use
`trained.refineChartProtected(windows, 2, 5, anchors, 1, 1, 0.0625)`
with two `Uint32Array` inputs. Read `protectedRank` and `anchorDrift`;
free the result and the returned bank independently.

- Provide 1 to 128 anchor IDs in rectangular contexts. Positions start
  at zero in each row. This uses the selected factor's actual input
  source and token mask. Anchor IDs do not register or select a route.
- Rust removes each slope gradient's component in the span of those
  features **before** normalizing. The rank counts independent directions,
  not IDs. The usable norm is reported as zero if projection leaves at
  most `8 * f32::EPSILON` times the original norm. No trial is made then.
- A trial must still improve training CE. The rounded proposal is also
  re-encoded on the anchors: the call errors if any coordinate changes
  by more than `8 * f32::EPSILON * max(1, abs(old_coordinate))`.
  The drift field describes the trial even when CE rejects it.
- The constraint is local to this step on this expert. Supply anchors
  again on future updates. It does **not** freeze logits on unprotected
  contexts, future routing decisions, or a full model's behavior.

### Check transfer beyond protected coordinates

Does a projected update protect other symbols, or just act like a smaller
step? Compare two disjoint sets of unlabeled anchors against two families
of probe symbols. Run from the repository root with a matching extension;
add `--wasm PATH` once per Node module to the recording command. Replay
scores the saved observations without running a model.

```sh
python -ISB bindings/st-py/tests/test_metric_product_shield.py
python -ISB bindings/st-py/tests/metric_product_shield.py --plan
python -I -B bindings/st-py/tests/metric_product_shield.py --run --record ../shield-check
python -ISB bindings/st-py/tests/metric_product_shield.py --run --replay ../shield-check
```

In this 60-ID fixture, write `t` for one training direction. For each
role the two anchors are `-.6t + .8u` and `-.6t + .8v`. The two opposed
probes are `-.6t + .6u + sqrt(.28)e_A` and `-.6t + .6v + sqrt(.28)e_B`.
All named directions are orthogonal with equal norm. Probes have their
own IDs and residual directions, but deliberately share features. They
are neither update inputs nor references; all IDs still compete in the
tied output vocabulary. Aligned and orthogonal probes serve as controls.

Each arm starts from the same registered bank. The plain and protected
steps have radius `1/16`. The unprotected controls `short` and
`joint_short` multiply this by `0.8` and `0.8/sqrt(1 + 0.6^2)` respectively.
They match the step **along training directions**, not the full length.
Protecting A requires `-.6 dt + .8 du = 0` for each slope, where `dt` and
`du` are changes along those axes. The A probe then sees `-.15 dt` rather
than `-.6 dt` before the chart nonlinearity. The B probe still sees
`-.6 dt` unless B is also protected. This predicts attenuation, not a
guarantee that the winner stays the same.

- `matched_shield_effect` averages the own-anchor minus other-anchor
  difference in `odd_contrast_delta` over the two opposed families.
- `joint_minus_short` compares joint protection to its matched control
  separately in each group. Check the aligned and orthogonal groups too.
- Read `recovered`, `lost` and full-vocabulary CE against `frozen` together.
  In a local synthetic check, joint protection lost 8 previously correct
  prompts rather than 16 for its matched control. Both recovered 4.
  CE improved over frozen, but top-1 still fell from 80 to 76 of 96.
  Those 8 losses repeat one role pair in two orders, two cues and two
  families. They are not independent samples or evidence on natural text.

### Preserve a next-token decision during training

Use this when keeping an existing prediction matters more than keeping
a coordinate fixed. Choose **training-time reference prompts** before
the update. Do not include an answer ID or use evaluation examples.
With `trained` from [exact recall](#recall-a-route-before-learning-the-answer):

```python
refs = [8, 2, 3, 4]
fit = trained.refine_chart_ranked(
    q["windows"], [2, 5], refs, [1, 4], radius=0.125, retain=0.5,
)
print(fit.trials, fit.rank_rejections, fit.applied_radius, fit.retained_margin)
next_bank = fit.bank
left, right = next_bank.recall(refs)
logits, _ = left.product(right).forward(refs, [1, 4], last_only=True)
```

In Rust use
`trained.refine_chart_ranked(&windows, [2, 5], (&refs, [1, 4]), None, 0.125, 0.5)?`.
In WASM use
`trained.refineChartRanked(windows, 2, 5, refs, 1, 4, 0.125, 0.5)`
with `Uint32Array` inputs. Read `trials`, `rankRejections`, `appliedRadius`
and `retainedMargin`. Free the result and the returned bank independently.
To also project the gradient, pass `anchors=ids, anchor_shape=[n, t]`
in Python, replace `None` with `Some((&ids, [n, t]))` in Rust, or append
`ids, n, t` in WASM. The coordinate and decision constraints are separate.

1. Each prompt must already select the updated distance by exact suffix.
   The batch contains 1 to 128 **tokens** in total. For each row, let
   `w` be the original unique winner and `gap(z) = z[w] - max(z[j], j != w)`
   for full-vocabulary next-token logits. An initial tie is an error.
2. By default, compute one slope gradient. Try up to five radii from the same
   starting point: `r`, `r/2`, `r/4`, `r/8`, `r/16`. Keep the first
   rounded proposal that improves training CE beyond the usual tolerance
   and has a strictly positive gap of at least `retain * original_gap`
   on **every** row. The strongest rival can change. Use `retain=0` for
   a strict win alone, or `retain=1` for no shrinkage. Errors propagate.
3. If no proposal qualifies, the returned bank keeps its weights and
   `applied_radius` is zero. `proposal`, `anchor_drift` and `retained_margin`
   describe the **last trial**, not necessarily the returned weights.
   The margin is the minimum signed gap ratio over rows, absent when no
   ranked trial ran. `rank_rejections` counts all trials violating the
   rank rule, even if CE also failed. The default costs two initial forward
   passes plus two per trial. A fully projected-out gradient skips trials.

This preserves a decision, not its correctness. It can preserve a mistake.
The check is on that batch's full forward at this update only, not a
certificate for other prompts, cache arithmetic, sampling, nearby routes
or subsequent training. Use a fresh cache after changing a chart.

### When a rank guard misses a change

The rank check chooses a **length**, not a new slope direction. Test
those two effects separately using a fresh synthetic 66-ID decoder:

```sh
python -ISB bindings/st-py/tests/test_metric_product_boundary.py
python -ISB bindings/st-py/tests/metric_product_boundary.py --plan
python -I -B bindings/st-py/tests/metric_product_boundary.py --run --record ../boundary-check
python -ISB bindings/st-py/tests/metric_product_boundary.py --run --replay ../boundary-check
```

Add `--wasm PATH` for each matching Node module when recording. Use an
unused output directory. Replay needs no model or Node. It checks the
minimum gap ratio against all vocabulary rivals at each visited radius,
the first eligible endpoint and equality of its parameters, full reads
and cached reads. Each direct trial must improve training CE to witness
its proposed logits; the original bank is not a rejected trial's readout.

The two directions are ordinary and coordinate-projected. For each,
compare five direct steps (`1/16` to `1/256`) to rank guards with either
linked or orthogonal reference features. Each guard starts at `1/16`
with `retain=0.6`. Both reference batches end in exact key 7. The
separate probes use new value symbols and nearby lookup on cues 14 and
15. They deliberately reuse feature directions, not independent samples.
All value IDs still participate in the tied output vocabulary.

| Local synthetic check | Chosen radius | Worst reference gap ratio | Correct / 48 | Gained | Lost | Probe CE |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 0 | n/a | 40 | 0 | 0 | 0.3712 |
| Ordinary, orthogonal references | 1/16 | 1.000 | 34 | 2 | 8 | 0.4321 |
| Ordinary, linked references | 1/128 | 0.783 | 40 | 0 | 0 | 0.3767 |
| Projected, orthogonal references | 1/16 | 1.000 | 36 | 2 | 6 | 0.3931 |
| Projected, linked references | 1/16 | 0.653 | 36 | 2 | 6 | 0.3931 |

Why does projecting make the linked guard *less* sensitive here?
Write `t` for a training axis and `u` for the extra axis in its
coordinate anchor `-.6t + .8u`. At equal parameter length, projecting
a unit step along `t` and renormalizing yields `.8t + .6u`. Only the
components below contribute to a change in the affine chart input;
each symbol also has its own untouched residual:

| Feature | Ordinary | Projected |
|---|---:|---:|
| Linked reference: `-.6t + .6u` | -0.60 | -0.12 |
| Near probe: `-.6t + .5u` | -0.60 | -0.18 |
| Far probe: `-.6t` | -0.60 | -0.48 |

These are signed projections, not probabilities or bounds on logits.
The linked references passed at full projected radius while two near
and four far prompts lost their original correct answer. In hindsight
the direct projected `1/64` recovered two with no losses, but neither
guard chose it and its probe CE (0.3749) was still above frozen.
Do not tune the guard on these probes or count this as an improvement
on the earlier 60-ID study.

### Limit motion outside the reference span

The rank test observes decisions, not every direction the chart can
move in. For example, a one-token prompt has no competing attention
keys. Its winner can stay fixed while an update changes longer reads.
Use a **preselected absolute budget** in slope units to limit such
motion. With `pair` and `q` from [Train and branch](#train-and-branch):

```python
short = pair.policy_bank(1, suffix_len=1, separate_gates=True).step(
    q["windows"], [2, 5], intercept_rate=0.25, slope_rate=2,
)
limited = short.refine_chart_ranked(
    q["windows"], [2, 5], [4], [1, 1],
    radius=0.125, retain=1, max_unseen_norm=0.04,
)
print(limited.reference_rank, limited.visible_fraction, limited.unseen_norm)
print(limited.visibility_rejections, limited.applied_radius)
if limited.applied:
    assert limited.unseen_norm <= 0.04
```

In Rust use `short.refine_chart_ranked_with_limit(&windows, [2, 5],
(&[4], [1, 1]), None, 0.125, 1., Some(0.04))?`. In WASM use
`short.refineChartRanked(windows, 2, 5, Uint32Array.of(4), 1, 1, 0.125, 1,
undefined, undefined, undefined, 0.04)`. The three optional slots before
the limit are still for anchors. Read `referenceRank`, `visibleFraction`,
`unseenNorm` and `visibilityRejections`. Omit the limit for the original
rank-only cost and behavior (no span measurements, zero rejections by
this rule). A supplied limit must be finite and nonnegative.

Let P project onto the span of **all rank prompt feature rows** for the
selected chart, using its source, mask and positions starting at zero per
prompt. This is not the optional anchor span. The numerical rank is
`reference_rank`; duplicates do not add directions. For each trial, D is
the difference between the rounded f32 slopes and the starting slopes,
excluding the intercept. Rust measures in f64:

- `visible_fraction = ||D P||_F / ||D||_F`, absent for zero displacement.
- `unseen_norm = ||D (I - P)||_F`, evaluated as a residual, not by
  subtracting squared norms. It equals the full step norm for an empty
  span and zero for full rank.

Halving a step can reduce the absolute norm without changing the fraction.
Accept only if the residual is at most the limit **and** both the CE
and rank tests pass. A zero limit tests for a numerically zero residual;
use a positive tolerance to allow roundoff. No extra decoder runs are
needed. Each rejection counter is independent. The measurements describe
the accepted endpoint or, on failure, the last rejected trial. They
are absent if no trial ran.

Coverage is geometric, not a sensitivity estimate. Full rank alone says
nothing about conditioning, downstream logits or correctness on new text.

### Does the limit beat a fixed half step?

In this synthetic check, **no**. The limit recovered two predictions
relative to the full projected step for one reference set, but the
fixed half step recovered exactly the same two. The other reference
set kept the full step and both losses.

```sh
python -ISB bindings/st-py/tests/test_metric_product_visibility.py
python -ISB bindings/st-py/tests/metric_product_visibility.py --plan
python -I -B bindings/st-py/tests/metric_product_visibility.py --run --record ../visibility-check
python -ISB bindings/st-py/tests/metric_product_visibility.py --run --replay ../visibility-check
```

Use an unused recording directory. Add `--wasm PATH` once per Node
package when recording, not on replay. The 72-symbol tied decoder uses
separate symbols for training, anchors, two rank sets and five probe
families. The six value roles deliberately share features. All 18
refinements start from the same registered bank, before any probe reads.

Why do the reference sets disagree? Let t denote a training direction
and u an orthogonal auxiliary direction. Protecting the coordinate
`-.8t + .6u` rotates the unit step from t to `.6t + .8u`. The two
reference sets contain `.6t + .7u` and `.6t - .7u`, each completed to
unit length with its own orthogonal residual. Both see .60 of the
original step. After projection the signed components are .92 and
-.20. With radius 1/16, the residual norms are .02449 and .06124.
Only the latter exceeds the fixed limit 1/32. All rank-only calls
accept the full radius at gap retention .5.

| Nearby reads | Radius | Correct / 60 | Gained | Lost | Probe CE | Train CE |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 0 | 50 | 0 | 0 | .4194 | .9154 |
| Ordinary, rank only | 1/16 | 50 | 4 | 4 | .4466 | .3599 |
| Ordinary, either limit or fixed half | 1/32 | 50 | 4 | 4 | .4271 | .5970 |
| Projected, rank only or limited plus | 1/16 | 46 | 2 | 6 | .4592 | .5423 |
| Projected, limited minus or fixed half | 1/32 | 48 | 2 | 4 | .4330 | .7161 |

Gains and losses are relative to frozen. Inspect `paired` for changes
relative to the rank-only and fixed half controls as well. The extra
two wins are the **same pair in both orders**, not independent evidence:
on prompts `[51,49,17]` and `[49,51,17]`, the margin of the requested
symbol 49 went from +.417 frozen to -.009 at full length and +.203
at half length. Neither projected endpoint beats frozen.

`interaction` measures how the effect of adding the limit differs
between plus and minus references after projection, minus the same
difference before projection. For odd requests the mean log ratio of
the target and rival raw logits changed by +.0570 on aligned values,
-.0498 on opposed, -.0115 on reversed and less than 1e-6 in magnitude
on screened and orthogonal values. Norm alone cannot distinguish
helpful from harmful signs. The harness checks every selected endpoint
against direct steps, including the read from the cache. It also checks
all vocabulary rivals at unvisited steps using this fixture's tied
embeddings. These are engineering checks, not a natural-language result.

### Steer a step before shortening it

Instead of shrinking the entire step, try removing the part of its
direction that would reduce the mean winning gap. Start both branches
from **the same bank**, with the same radius and retention rule.
With `model`, `gate`, `q` and `c` from [Train and branch](#train-and-branch):

```python
chart = model.metric_encoder(
    0, 2, c["parameters"], c["raw_gain"], curvature=c["curvature"], radius=c["radius"]
)
combined = chart.with_query_policy(gate).product(chart.with_chart_source("token"))
bank = combined.policy_bank(1, suffix_len=3, separate_gates=True)
bank = bank.step(q["windows"], [2, 5], intercept_rate=0.25, slope_rate=2)
refs = [8, 2, 3, 4]
for strength in (0.0, 0.5):
    fit = bank.refine_chart_ranked(
        q["windows"], [2, 5], refs, [1, 4], radius=0.125, retain=0,
        margin_steering=strength,
    )
    print(fit.applied_radius, fit.retained_margin, fit.margin_cosine, fit.margin_gradient_norm)
```

In Rust pass `RankedChartStep { radius: 0.125, retain: 0.0,
max_unseen_norm: None, margin_steering: 0.5 }` as `step` to
`bank.refine_chart_ranked_step(&windows, [2, 5], (&refs, [1, 4]), None, step)?`.
In WASM the last optional argument follows the unseen norm limit:
`bank.refineChartRanked(windows, 2, 5, refs, 1, 4, 0.125, 0,
undefined, undefined, undefined, undefined, 0.5)`.
Read `marginCosine` and `marginGradientNorm` before freeing the result.

Let `g` be the training CE gradient and `h` the gradient of the **negative
mean raw gap** across the unlabeled prompts, both restricted to the
selected chart's slopes and projected off any anchors. Freeze each
original winner; split the derivative equally across tied strongest
rivals. If `dot(g,h) < 0`, replace `g` by
`g - strength * dot(g,h) / dot(h,h) * h` **before** normalizing the step.
Otherwise keep it. Strength is in [0, 1]. Zero or omission costs no
extra passes and leaves both optional diagnostics absent. A positive
strength adds one reference forward and backward, not one per trial.

`margin_gradient_norm` measures the allowed reference gradient. The
cosine is measured before correction and absent if either gradient
vanishes. `gradient_norm` is measured after correction. A zero reference
gradient leaves training alone; a numerically cancelled training direction
skips the trials. Partial correction cannot rotate a collinear direction.
Even full correction controls only a first-order mean for the selected
subgradient, not each prompt or a finite step. The ordinary per-prompt
rank, training CE and optional unseen norm checks still decide acceptance.
Compare actual radii before attributing a difference to direction.

### Separate opposing reference prompts

The mean can hide conflicts. For example, take training slopes `(3, 4)`
and negative-gap gradients `(2, 0)` and `(-1, 0)`. Their mean agrees
with training, but descent shrinks the second gap. At full strength the
per-prompt projection keeps `(0, 4)` before normalization. It does not
give the first constraint twice the vote because its norm is twice as large.

Continue from the same `bank` above. Compare like-sized accepted steps,
not just the requested radius:

```python
prompts = [8, 2, 3, 4, 1, 2, 3, 4]
fits = {}
for scope in ("mean", "per_prompt"):
    result = bank.refine_chart_ranked(
        q["windows"], [2, 5], prompts, [2, 4], radius=0.125, retain=0,
        margin_steering=0.5, margin_scope=scope,
    )
    fits[scope] = result
    print(scope, result.margin_conflicts, result.margin_cosine,
          result.applied_radius, result.retained_margin, result.proposal)
```

In Rust use `RankedChartUpdate::PerPrompt(step)` in place of `step`
for both `ranked_step_counts` and `refine_chart_ranked_step`.
In WASM use `bank.refineChartRanked(windows, 2, 5, prompts, 2, 4,
0.125, 0, undefined, undefined, undefined, undefined, 0.5, "per_prompt")`
with typed arrays. Read `marginConflicts` before freeing the result.
Omitting the scope selects `"mean"`, and zero strength skips steering
in either scope.

With positive per-prompt steering, `margin_conflicts` counts reference
rows with negative cosine before correction, including duplicates. It is
absent otherwise. `margin_cosine` gives the smallest defined cosine and
`margin_gradient_norm` the norm of that row (largest norm for ties or
if no cosine is defined). Null gradients impose no constraint.

Rust runs one batched reference backward, splitting the chart gradient
by prompt before summing over shared parameters. For allowed training
gradient `g` and allowed negative-gap gradients `h_i`, find the closest
vector `p` to `g` satisfying `dot(p, h_i) >= 0` for all rows. Blend
`g + strength * (p - g)` before normalization. Only full strength
targets all these first-order constraints. Even then, a tied rival,
curvature or rounding can still change a finite step. The per-row
retention test is not replaced, and protecting a winner does not prove
it correct.

For `n` prompts and `s` slope parameters, the work check bounds `n*n*s`
in addition to the chart, anchor and reference limits. Storage includes
one gradient per prompt and the active orthogonal basis. The QR solver
allows up to `3*n` axis constructions, including replacements; unresolved
directions, a failed numerical check or exhausted work return an error
instead of silently switching back to the mean.

Two synthetic checks illustrate why this is opt-in:

- In the example above **both** rows conflict. At strength 0.5 and
  radius 0.125, the minimum retained ratio was about 0.99422 for the
  mean and 0.99414 per prompt, with the same reported training CE.
  Correcting individual slopes does not necessarily improve the worst
  finite gap, especially after renormalizing a partial correction.
- In the Rust test
  `mirrored_poincare_keys_expose_a_conflict_hidden_by_the_mean`,
  two keys lie on opposite sides of the query. Repeating the aligned
  prompt hides a conflict in the mean. At full strength the per-prompt
  update keeps a larger minimum ratio at the same radius (1/64), and
  repeating that prompt does not change the returned weights.

These are different fixtures and strengths, not an accuracy comparison
or a rule for choosing a steering strength.

### Compare finite steps before committing

Use `margin_scope="paired"` when you can afford to check both
directions on the **training-time** references. Continue with the same
`bank` and `prompts` from [the two-row example](#separate-opposing-reference-prompts).
Do not pass evaluation prompts: these logits influence the update.

```python
paired = bank.refine_chart_ranked(
    q["windows"], [2, 5], prompts, [2, 4], radius=0.125, retain=0,
    margin_steering=0.5, margin_scope="paired",
)
print(paired.applied_margin_scope, paired.radii_tried, paired.trials)
print(paired.retained_margin, paired.proposal)
next_bank = paired.bank
```

In Rust use `RankedChartUpdate::Paired(step)` for admission and execution.
In WASM use `"paired"` as the scope argument to `refineChartRanked`;
read `appliedMarginScope` and `radiiTried`. As before, free the result and
the returned bank separately.

1. Starting at the requested radius, score the two rounded charts from
   the **same** initial weights. Skip null directions and score bitwise
   identical endpoints only once per radius. The usual minimum training
   CE improvement, per-row rank rule and optional unseen norm bound
   apply independently to each endpoint.
2. Among admissible candidates prefer the larger minimum retained ratio,
   then lower training CE, then the mean direction. This prioritizes
   retention over extra loss reduction. Only halve the radius if neither
   qualifies. No comparison across different radii is made.
3. `trials` counts scored endpoints (up to ten), `radii_tried` counts
   tested radii (up to five). Rejection counts cover both directions.
   The selected scope is `"mean"` or `"per_prompt"`, never `"paired"`.
   It is absent if no step was applied or steering was off. The bank
   records one refinement. Endpoint diagnostics describe the winner,
   or the final rejected proposal if all failed.

With multiple rows and positive steering, the shared training gradient
and starting logits save work. The two reference pullbacks reuse their
prefix but keep separate seeds: averaging already rounded gradients
need not match the direct mean call. The cost is **four initial forwards
plus two per scored endpoint**, and three backwards total. On this example
the mean wins in eight forwards rather than ten for two separate calls.
One reference row uses the mean path only, and zero strength uses the
ordinary unsteered path. Admission includes both scopes; invalid input
or a failed projection returns an error, not a single-scope fallback.

### Keep the original gap across several updates

Two calls with `retain=0.995` can each pass while retaining less than
99.5% of the starting gap: the second call measures against the first
call's bank. Use one bounded series on the **same training windows and
reference prompts** instead. This does not evaluate held-out quality.

```python
prompt = prompts[:4]
old = bank.prefill(prompt)
series = bank.refine_chart_ranked(
    q["windows"], [2, 5], prompts, [2, 4], radius=0.125, retain=0.995,
    margin_steering=0.5, margin_scope="paired", max_steps=2,
)
print(series.applied_steps, series.initial_loss, series.final_loss)
print(series.committed_margin, series.bank.forward_passes - bank.forward_passes)
fresh = series.bank.prefill(prompt)
print(old.next_logits(), fresh.next_logits())
continued = fresh.with_suffix([7])
```

`max_steps` is 1 by default, at most 16. The initial winners and their
individual gaps are captured once. At every update the current gradients
and strongest challengers are recomputed. The radius search starts over
at the requested radius. Every accepted endpoint must improve the current
training loss and preserve each **initial** winner and gap fraction.
Anchor drift and the optional unseen norm limit are per step, not cumulative.
The first unsuccessful search ends the series. Invalid input or a numerical
error returns no partial result; the input bank is immutable.

The comparison uses each runtime's own logits. Even one float32 rounding
step in the runner-up can matter when the initial gap is small: a change
of `2.98e-8` divided by a gap of `0.0129` changes the ratio by about
`2.31e-6`. Do not assume identical decisions across targets near the
threshold. To investigate a discrepancy, compare both winning and rival
logits before and after the update, not just the ratios.

Read `applied_steps`, `final_loss` and `committed_margin` for the **returned
bank**. The last is the minimum ratio across prompts at that endpoint,
not the minimum across time. It is 1 if no ranked step was accepted and
absent for unranked calls. Other diagnostics, including `applied`, `before`,
`proposal`, `retained_margin` and `trials`, refer to the **last attempt**.
For example, `applied=False` with `applied_steps=1` means the first update
is kept and the second failed. The difference in bank `refinements` counts
attempts. For paired steering with multiple rows, budget one initial
reference forward, three forwards per attempt and two per scored trial.

In Rust use `ranked_series_counts` and `refine_chart_ranked_steps` with
the same arguments as the single-step methods plus a final step limit.
In WASM pass the limit after the scope, e.g.
`bank.refineChartRanked(windows, 2, 5, prompts, 2, 4, 0.125, 0.995,
undefined, undefined, undefined, undefined, 0.5, "paired", 2)`.
Read `appliedSteps`, `initialLoss`, `finalLoss`, and `committedMargin`.

`bank.prefill` uses exact suffix recall, not nearby search. An unknown
suffix gets the base product. Before copying IDs, the cache budget and
prompt must admit the base and every registered metric. The cache keeps
that one product even when appended IDs would recall another expert.
Prefill again on a new bank to use its weights. The rank constraint is
checked on the original full prompts, not on subsequent generated tokens.
Rust and WASM require a cache budget in values, e.g. `bank.prefill(ids, 512)`
for this fixture. Free each WASM bank, result and context separately.

### Change training batches without resetting the gap floor

Use a ranked session when successive batches have different tokens, row
counts or lengths. The reference prompts still influence training: use
training data only. This example continues from the two-row example above.

```python
from spiraltorch.nn import RankedChartSession

root = bank.ranked_chart_session(
    prompts, [2, 4], radius=0.125, retain=0.995,
    margin_steering=0.5, margin_scope="paired",
)
assert isinstance(root, RankedChartSession) and root.last is None
first = root.advance(q["windows"], [2, 5])
if first.remaining_steps:
    # The observed suffix is [2, 3, 4]; the final 5 is only the target.
    changed = first.advance([2, 1, 2, 3, 4, 5], [1, 6])
    report = changed.last
    print(report.applied, report.initial_loss, report.final_loss)
    print(changed.applied_steps, changed.committed_margin)
    fresh = changed.bank.prefill(prompts[:4])
```

The root charges one reference forward and freezes the expert's initial
winners, gaps, controls and feature spans. Each `advance` attempts one
update on the new batch. All rows in that batch must share one suffix.
Different batches may use different registered suffixes **only if they
recall the same expert**. Unknown suffixes are errors, not fallback reads.
The bank's routes and gates never change. Optional anchors and the unseen
limit have the same per-update semantics as the fixed series.

The session is immutable: assign the returned branch to continue. Calling
`first.advance(...)` again makes a sibling, not a third update. A child
keeps the fixed constraints, its current bank and the last batch report,
not the earlier training windows or parent handles. A failed search keeps
the previous committed margin and weights and closes that branch.
An invalid batch raises an error and leaves the parent usable. Stop when
`remaining_steps` reaches zero (first rejection or 16 accepted batches).
Starting a new session intentionally captures a new baseline.

Compare `last.initial_loss` and `last.final_loss` **within one batch**.
The report's `applied_steps` is 0 or 1. The session's `applied_steps` is
cumulative, and its `committed_margin` is relative to the original root.
The latter is 1 before the first update. Reference retention is not a
claim about loss on previous batches, held-out quality, or generated text.

In Rust use `bank.ranked_chart_session((refs, [2, 4]), None, update)?`
then `root.advance(windows, [2, 5])?`; `last()` borrows the last report.
In WASM use `bank.rankedChartSession(refs, 2, 4, 0.125, 0.995,
undefined, undefined, undefined, undefined, 0.5, "paired")` and
`root.advance(windows, 2, 5)`. Read `appliedSteps`, `committedMargin`,
`remainingSteps` and `last` (initially undefined). Free each returned
WASM session, report, bank and cache separately.

### Save learned routes and reuse them on another host

Use the same frozen model, charts and policy configuration on the receiver.
Starting with `combined` and `q` from [Steer a step](#steer-a-step-before-shortening-it):

```python
empty = combined.policy_bank(1, suffix_len=3, separate_gates=True)
trained = empty.step(q["windows"], [2, 5], intercept_rate=0.25, slope_rate=2)
payload, expected_id = trained.checkpoint_with_id()
# Keep the trusted ID separately from the bytes.
loaded = empty.restore_checkpoint(payload, expected_id)
cache = loaded.prefill([8, 2, 3, 4])
assert cache.next_logits() == trained.prefill([8, 2, 3, 4]).next_logits()
next_bank = loaded.step(q["windows"], [2, 5], intercept_rate=0.25, slope_rate=2)
```

In Rust use `let (bytes, id) = trained.checkpoint()?` and
`empty.restore_checkpoint(&bytes, &id)?`. In WASM, `trained.checkpoint()`
returns a handle with `payload` (a Uint8Array copy) and `id`. Call
`empty.restoreCheckpoint(bytes, expectedId)` and free the handle and
the new bank separately. None of these operations mutate the template.

The v1 payload includes **suffix token IDs** (potentially sensitive),
all learned gates, specialized chart weights, the last trial and counts.
The template supplies the original charts, gains, masks and feature sources.
Initial gate weights are replaced. The decoder, adapters, chart configuration,
factor, suffix length, gate mode and host math policies must match.
A digest checks integrity against a trusted ID; it does not authenticate
the producer or prove the training history. Use a new cache after loading.

Saving `session.bank` saves its committed bank, **not** a ranked session.
Starting another session captures new reference gaps and a new step budget.
Keep the original session for updates subject to its original constraints.

### Compare ranked updates across native Python and WASM

A one-ULP difference in a runner-up logit can grow when the winning gap
is small and divided by its original value. For a matched host comparison,
build both clients with `portable-host-lm`. This opt-in Cargo feature on
`st-nn` bundles `portable-host-attention-exp` and `portable-host-gelu`.
Both binding features enable `nn` and forward the choice to Rust. The
attention reference and its backward pass use `libm::exp` (the forward
recurrence stays f32); host GELU and its derivative use `libm::tanhf`.
Defaults, the vocabulary readout policy and GPU shaders are unchanged.

From the repository root, with an active Python virtual environment,
the Rust WASM target and a matching wasm-bindgen CLI:

```sh
maturin develop --manifest-path bindings/st-py/Cargo.toml \
  --no-default-features --features python-default,portable-host-lm
cargo build -p spiraltorch-wasm --target wasm32-unknown-unknown \
  --no-default-features --features nn,portable-host-lm
work=$(mktemp -d)
wasm-bindgen --target nodejs --out-dir "$work/node" \
  "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/debug/spiraltorch_wasm.wasm"
python -I bindings/st-wasm/tests/ranked_chart_portable.py > "$work/python.json"
node bindings/st-wasm/tests/ranked_chart_portable.cjs \
  "$work/node/spiraltorch_wasm.js" "$work/python.json" "$work/return.json"
python -I bindings/st-wasm/tests/ranked_chart_portable.py \
  --verify-return "$work/python.json" "$work/return.json"
```

The scripts check the actual model properties (`host_attention_exp`,
`host_gelu_tanh`; JS: `hostAttentionExp`, `hostGeluTanh`) before training.
Using only the tiny checked-in fixtures, they compare the first update
and both second steps above. Scope, step count, radius, trials and forward
counts must agree exactly. Losses, both gap ratios, the retained minimum,
chart parameters, prompt logits and cached continuation logits must agree
within `2e-6` absolute. The transfer check additionally requires identical
fixed-bank bytes, one matching subsequent policy step from those bytes
in WASM, and exact checkpoint identity, gate parameters and next logits on
return to Python. Both clients branch from that same fixed bank with zero
rates as a control: the route, candidate losses and chart must agree, but
the gate and next logits must differ on this fixture. Python also checks
the learned gate against a direct policy SGD step with last-token labels.
Run without Python optimization flags so the checks cannot be disabled.
This tests those host paths, not bitwise portability of arbitrary models,
or WebGPU execution.

## Transfer a route to an unseen suffix

`recall_nearby` is an opt-in inference read. Training and `recall` still use
exact IDs. Supply a separate search chart if the attention charts hide
the cue, or if you want to compare search metrics on the same trained bank.
The search chart uses **its own** embeddings, feature source, mask and
product metric, not its policy or head gains. It needs the same vocabulary
size and token meanings (the latter cannot be checked). Suffix positions
start at zero, even when the prompt contains a longer prefix.

```python
search = position.with_chart_source("token").with_product_metric("fisher_rao")
prompt = [8, 2, 3, 5]  # 2, 3, 5 was not registered
hit = trained.recall_nearby(prompt, search, max_squared=0.25, min_gap=0.01)
assert hit.nearest_squared is not None and hit.rival_squared is None
prediction = hit.left.product(hit.right).prefill(prompt).next_logits()
assert trained.contexts == 1
```

In Rust use `trained.recall_nearby(&prompt, &search, 0.25, 0.01)?`.
In WASM use `trained.recallNearby(prompt, search, 0.25, 0.01)`; free the
result and each encoder handle independently. The distance properties are
`nearestSquared` and `rivalSquared` in JS.

1. An exact match wins without a search (`exact`); an empty bank returns
   the original distance with its current gate (`empty`). Both omit distances.
2. Compare corresponding suffix positions by mean squared Poincare or
   Fisher-Rao distance, or mean squared chord on anchored complex rays.
   The closest key supplies the proposed metric. A rival is the nearest
   key prescribing **another metric**, not just the second key. If none
   exists only the radius test applies, even for a collapsed chart.
3. Use the proposed metric and its current gate (`neighbor`) only if
   `nearest_squared <= max_squared` and the rival gap strictly exceeds
   both `min_gap` and eight f32 epsilons times the rival distance. Otherwise
   return the original distance with its current gate (`distant` or
   `ambiguous`, in that order). Thresholds must be finite and nonnegative.
   They are **not** calibrated across different chart scales.

This re-encodes the bounded key set on a miss, without a decoder pass,
cache reuse or new memory entry. It does not learn a similarity map.
For a synthetic test with four unseen IDs, identical gates per comparison,
a masked map and a deliberately misleading map, run:

```sh
python -I -B bindings/st-py/tests/metric_product_nearby.py --run
python -I -B bindings/st-py/tests/metric_product_nearby.py --run --projective
```

The cue sign is built into these embeddings. This tests the effect of
retrieval on next-token predictions, not natural-language generalization.

## Calibrate a search chart with paired suffixes

Distances alone cannot distinguish a useful map from a reflection that
exchanges the meanings of two commands. If you have independent examples of
equivalent instructions, use `align_chart` on a trained bank. Only the
**search map** is fitted. The decoder, gates and registered keys stay put.

```python
# Three independent protected rows span this tiny search chart.
fit = trained.align_chart(search, [2, 3, 5], [2, 3, 4], ridge=0.125)
assert fit.paired_tokens == 3 and fit.protected_rank == 3 and not fit.applied

# Protect just the final cue. Pair an alias with the registered key,
# not with a next-token answer.
single = pair.policy_bank(0, suffix_len=1, separate_gates=True).step(
    q["windows"], [2, 5], intercept_rate=0.25, slope_rate=2,
)
fit = single.align_chart(search, [8], [4], ridge=0.125)
assert fit.applied and fit.proposal_squared < fit.before_squared
# A separate query, not one of the calibration suffixes:
read = single.recall_nearby([1, 2, 3, 6], fit.chart, max_squared=0.25, min_gap=0.01)
calibrated = read.left.product(read.right).prefill([1, 2, 3, 6]).next_logits()
assert single.contexts == 1
```

In Rust use `single.align_chart(&search, &aliases, &anchors, 0.125)?`.
In WASM use `single.alignChart(search, aliases, anchors, 0.125)` with two
`Uint32Array` inputs. Free the result and each retrieved chart separately.
Pass equally long, flat arrays of complete suffixes, with at most 128
tokens per array. Alias keys must be distinct and unregistered; every
anchor must be registered. A global or empty bank cannot be calibrated.
The same vocabulary and suffix-relative positions as in retrieval apply.

The fit pairs corresponding positions. Let X be the alias feature rows,
Y the matched anchor rows, W the old chart slopes and Z the part of X
orthogonal to **all** stored feature rows. The intercept stays fixed.
With n paired tokens and positive ridge r the slope change is

```text
delta W = ((Y - X) W^T)^T (Z Z^T + n r I)^(-1) Z
```

Rust solves this small system in f64, then evaluates the rounded f32
proposal using the actual search distance (not the affine objective).
`protected_rank` counts independent protected directions. `anchor_drift`
is the largest absolute coordinate change on stored keys. A component
moving more than eight f32 epsilons times max(1, its original magnitude)
is an error. If mean squared calibration distance does not strictly
decrease, `applied` is false and `chart` returns the unmodified map.
This includes masks or a protected span leaving no usable direction.
Use separate validation pairs: a lower calibration loss can also mean
that a **wrong** correspondence was fitted successfully.

```sh
python -I -B bindings/st-py/tests/metric_product_alignment.py --check
python -I -B bindings/st-py/tests/metric_product_alignment.py --run
python -I -B bindings/st-py/tests/metric_product_alignment.py --run --projective
```

`--check` exercises the signed-pair ridge solution on a separate ten-ID
fixture with zero learning rates and no evaluation prompts. The full
synthetic comparison keeps bank keys, calibration IDs and probe IDs
disjoint. It varies a distracting feature on the probes and includes a
wrong pairing, an untouched map and a separately trained fixed baseline.

### Learn invariance without a target key

If you know two unseen suffixes express the same instruction but do not
know which stored key to use, align the views to each other. For a bank
with one-token keys 6 and 7, and unregistered tokens 8 through 11:

```python
fit = bank.align_views(search, [8, 9], [10, 11], ridge=1 / 16)
hit = bank.recall_nearby([12], fit.chart, max_squared=0.25, min_gap=0.01)
```

In Rust use `bank.align_views(&search, &first, &second, ridge)?`; in WASM
use `bank.alignViews(search, first, second, ridge)` with two `Uint32Array`
inputs. The result has the same fields and ownership as `alignChart`.
Each side contains at most 128 tokens in complete suffixes, paired in
order. All suffixes across both sides must be distinct and unregistered.
The bank, its gates, and the original search chart are unchanged.

Both views move. With feature rows X and Y, let D = X - Y and let Z be
the projection of **D** off the stored feature span. The update is

```text
delta W = - (D W^T)^T (Z Z^T + n r I)^(-1) Z
```

Exchanging the two views negates both D and Z, leaving the solution
unchanged. Differences confined to protected directions cannot be
removed. The rounded proposal must still reduce mean squared distance
in the selected geometry. This is supervision about equivalence, not
proof that the views represent the same intent. A bad pair can hide a
useful signal outside the protected span.

```sh
python -I -B bindings/st-py/tests/metric_product_views.py --plan
python -I -B bindings/st-py/tests/metric_product_views.py --run --record ../paired-views
python -ISB bindings/st-py/tests/metric_product_views.py --run --replay ../paired-views
```

This artificial 24-ID test separates registration, paired views and
probes. Only the search chart is fitted; policy learning rates are zero.
Compare `frozen/shared/poincare` with `unchanged`, `clean`, `reverse` and
`crossed` under the same, absent and opposite nuisance. `competing`
counts prompts where the two stored keys select different metrics;
`matched` counts transfers to the intended metric among those. Compare
these separately with strict next-token wins (`correct`) and mean CE.
Shared and split gates are controls, not independent samples. The cue
direction is constructed explicitly, not discovered in natural text.

### Save observations before checking them

The selector and product comparison scripts accept an optional new local
directory. For example, from the repository root:

```sh
python -I -B bindings/st-py/tests/metric_product_alignment.py --check --record ../alias-check
python -ISB bindings/st-py/tests/metric_product_alignment.py --check --replay ../alias-check
```

For a full comparison use `--run` in both commands, with the same study
flags. Add repeated `--wasm` paths only when recording. Replay rebuilds the
synthetic inputs with the standard library, checks the study, ordered plan,
weight digest and output hashes, and runs the current scorer. It does not
load the native extension, execute Node or fill in missing peers.

Recording refuses existing directories. It saves the native return value
before scoring and each successful peer's stdout before parsing, in argument
order. A peer that times out or exits unsuccessfully may leave a diagnostic
`.partial` file, never a score. A hard interruption can leave raw files
without a finished manifest; replay refuses such directories. Keep records
private: they include evaluation labels and logits. The hashes check local
integrity, not authenticity or the identity of a particular build.

After a scorer exception, a fixed scorer can recheck available observations.
Read `replay.complete` separately from `replay.rescored_passed`: the latter
only covers recorded outputs. An original error or failed comparison still
reports `passed: false` and exits nonzero, even if rescoring succeeds.

## Learn how the real axes form complex components

The projective chord depends on the real **and** imaginary parts of the
overlap. A real Givens rotation across two different complex components
preserves the real Gram matrix but can change the imaginary overlap.
Use it to change the pairing without unconstrained updates to the map.

Continue the Python example with a four-dimensional right factor:

```python
chart = model.metric_encoder(
    0, 4, c["parameters"] + [1, -2, 0, 3, 0.25, 2, 1, -4],
    c["raw_gain"], curvature=c["curvature"], radius=c["radius"],
).with_product_metric("complex_projective")
tilted = chart.rotated_projective_plane(1, 3, 0.5)  # radians
first = position.with_query_policy(gate)
dl, dr = first.product(tilted).loss_gradients(q["windows"], [2, 5], labels=q["labels"])
angular = dr.projective_plane_gradient(1, 3)
learned = dr.sgd_projective_plane(1, 3, 2.0)
updated_product = dl.sgd_policy(0, 4).product(learned)
new_prefix = updated_product.prefill(c["transfer"][:2])
```

Rust uses the same three plane methods, returning results. WASM exposes
`rotatedProjectivePlane`, `projectivePlaneGradient` and `sgdProjectivePlane`.
Use zero-based real axes from **different** pairs. Rotating both axes
of one component would be a common phase change and cannot help.
Only a product partial using the projective chord supplies this gradient.
A standalone loss is not eligible even on a configured projective encoder.

For affine rows A and B including intercepts, the new rows are
`cos(t) A - sin(t) B` and `sin(t) A + cos(t) B`. The derivative at zero
is `dot(A, grad_B) - dot(B, grad_A)`; the step uses minus rate times
that derivative. The radial map commutes with the rotation, up to float
roundoff. The orientation lives in the returned parameters, not a side
table of angles. This adds no cache entries or decoder operations. Rebuild
the prefix after each update. A previous branch retains its original map.
Repeated f32 updates can accumulate drift, so measure Gram error over the
intended training horizon.

## Keep an instruction out of one chart

The decoder and a token chart usually read the same token IDs. If a
chart learns to recognize the instruction itself, a correct answer need
not involve the gate. Replace the set of IDs hidden from one chart to
separate those two paths. Continuing the example above:

```python
hidden = right.with_masked_chart_tokens([10, 9])
assert hidden.masked_chart_tokens == [9, 10]
x = hidden.coordinates(ids, [1, 4])  # the fixture starts with 9, 7, 10
assert x[0] == x[2]  # same input to the token-only affine map
restricted = position.with_query_policy(gate).product(hidden)
da, db = restricted.loss_gradients(q["windows"], [2, 5], labels=q["labels"])
next_right = db.sgd(1, 0, 0)
assert next_right.masked_chart_tokens == [9, 10]
unmasked = next_right.with_masked_chart_tokens([])  # keep the new weights
```

In Rust use `right.with_masked_chart_tokens(vec![10, 9])?` and
`masked_chart_tokens()`. In WASM use
`right.withMaskedChartTokens(Uint32Array.of(10, 9))` and the
`maskedChartTokens` getter. Bindings return copies. Pass distinct IDs
in any order; each call replaces the whole set. An empty set clears it.

- The token term becomes zero **before** the affine map at every
  occurrence. A token-only chart still has its trainable intercept; a
  combined chart also keeps the absolute position. Position-only charts
  retain the setting but ignore it until the source changes.
- This is neither an attention mask nor a loss mask. Q, K, V, residuals,
  position IDs and labels are not censored. Decoder paths can still use
  the cue, and learned attention can affect later layers. This is not a
  general guarantee that a model cannot recognize the instruction.
- The set belongs to the chart, including during SGD and KV branching.
  Add one logical value per ID per chart to both the parameter and cache
  budgets. Rebuild a prefix after changing visibility. Product transfer
  checks mask IDs against the receiving vocabulary but cannot tell whether
  they have the same meaning in different tokenizers.

## Distinguish routing from a cue shortcut

```sh
python -I -B bindings/st-py/tests/metric_product_routing.py --plan
python -I -B bindings/st-py/tests/metric_product_routing.py --run
python -I -B bindings/st-py/tests/metric_product_routing.py --run --wasm /path/to/spiraltorch_wasm.js
```

Use a Node-target build with the NN bindings. Repeat `--wasm` to check
additional builds in the same execution. Each client trains independently.
The script compares the loss traces, parameters, token coordinates, mixture
weights, ordinary, cached and reset logits (absolute tolerance 1e-5).

The [constructed decoder](metric_policy_selector.md) receives two values
from 0 through 5, one even and one odd, followed by cue 6 (first) or 7
(even). Hold out unordered pairs (0,1), (2,3) and (4,5) in both orders.
Train on the six other mixed-parity pairs, also in both orders. All six
symbols occur in training. Each full batch has 24 windows; only the answer
is supervised. Take 16 steps from zero gate parameters. The reported loss
trace is before each step. Test all 12 held-out prompts by strict margin
against the strongest other token. Six answers are shared between the
instructions; only three ordered pairs require a switch.

| Arm | Learn | What to check |
| --- | --- | --- |
| offset | intercept only | cue-invariant logits, at most 9/12 |
| energy | intercept and unsigned energy slope | same control |
| signed | intercept and signed slopes | all margins at least 0.1 and loss decreases |
| charts | both affine maps | diagnostic: can token coordinates use the cue? |
| joint | both maps and signed gate | diagnostic: reset just the gate |

Use rate 1 for active gate entries and 1/256 for active maps. Gains and
curvature stay fixed. In the first three arms the token chart cannot see
the cue: the corresponding coefficients start at zero and the maps stay
fixed. Resetting the policy must remove any cue response. A trained map,
however, can read the cue itself. Compare `token_cue_delta`, `reset` and
`left_weights` before crediting a correct answer to the policy. A solved
fixture does not show that routing or curvature is necessary in general,
or that a pretrained language model improves.

### Isolate the signed gate

```sh
python -I -B bindings/st-py/tests/metric_product_routing.py --plan --mask-cues
python -I -B bindings/st-py/tests/metric_product_routing.py --run --mask-cues --wasm /path/to/spiraltorch_wasm.js
```

This runs just `charts` and `joint`, with exactly the same weights at
initialization, windows, rates and prompts as their unmasked counterparts.
The token chart alone hides IDs 6 and 7. The position chart already
ignores token content. In this fixture, only the instruction embeddings
use input axes 12 and 13. Both coefficients start at zero and must
receive zero gradient at every step. The two instruction coordinates
must agree exactly. Branch logits and final mixtures must match full
reads within the same tolerance as above.

With the initial 50/50 policy, switching cues must not change logits
by more than 1e-5, and the score must be at most 9/12. With a learned
signed gate all 12 strict margins must reach 0.1 and training loss must
fall. Resetting that gate alone, keeping both learned charts, must
restore the cue-invariant control. These requirements depend on the
constructed decoder: they are not invariants of arbitrary weights.

## Can the gate select a distance alone?

```sh
python -I -B bindings/st-py/tests/metric_product_distances.py --plan
python -I -B bindings/st-py/tests/metric_product_distances.py --run --wasm /path/to/spiraltorch_wasm.js
```

This uses the same synthetic decoder and value-pair split, but cue 6
now means **even** and cue 7 means **odd**. Every ordered pair needs a
switch. Both factors see exactly the same frozen token chart with the
cue IDs masked. Even symbols map to (x, -x); odd symbols to (y, y)
with larger norm. The request maps to (0, 0). Poincare prefers the
smaller norm. Fisher-Rao prefers the odd symbol because both it and
the request give a uniform distribution. This reversal is constructed,
not discovered in language data.

Only the gate learns, for 16 full-batch steps on 24 prompts. Each arm
starts with equal mixing. Use raw gains 0 and 24 to put the distance
contrasts on comparable scales for this fixture. With Poincare on both
sides or Fisher-Rao on both sides, a signed gate can change the strength
but not the preference. With different metrics, an offset-only gate or
an energy gate loses the sign. None of these controls should solve both
instructions for a pair or exceed 6/12 strict wins.

The signed mixed gate must reach a full-vocabulary margin of 0.1 on
every prompt and lower training loss. Resetting the gate must remove
the switch. Swapping the entire (metric, gain) factors must negate the
learned gate parameters, exchange the two weights, and preserve the
loss trace and logits within 1e-5. The same tolerance applies to
cross-client and cached comparisons. This tests routing in a controlled
decoder, not which distance works best for pretrained language models.

## Does the complex pairing matter?

```sh
python -I -B bindings/st-py/tests/metric_product_distances.py --projective --plan
python -I -B bindings/st-py/tests/metric_product_distances.py --projective --run --wasm /path/to/spiraltorch_wasm.js
```

Reuse the same 24 training and 12 test prompts, this time with identical
four-dimensional charts. Both masked requests see the same nonzero
intercept. All rows have norm `0.9 / sqrt(2)`. Even keys have greater
real overlap with the request. Odd keys have enough imaginary overlap
to win under the projective chord. The split holds out combinations,
not symbols. The preference reversal is deliberately built into the maps.

Use raw gains -0.5 and 5.5, gate learning rate 4, and the same 16 updates
and acceptance checks as above. The signed arm also rereads the test
prompts without training after exchanging axes 1 and 3 (zero-based) in
both maps. This preserves all real dot products but removes the imaginary
overlap with the request. The gate must be unchanged and both instructions
must then select the even key. Inspect strict wins and paired wins, not
just training loss: different distance scales also affect how much mass
each value gets compared with the request itself.

## Can training recover a tilted pairing?

```sh
python -I -B bindings/st-py/tests/metric_product_plane.py --plan
python -I -B bindings/st-py/tests/metric_product_plane.py --run --wasm /path/to/spiraltorch_wasm.js > plane.json
python -I -B bindings/st-py/tests/metric_product_plane_reference.py plane.json
```

Reuse the same synthetic archive, split, gains and masks. Rotate axes
1 and 3 of just the right chart by 60 degrees. Compare gate slope only,
angle only, and both updated from the same masked loss. Mirror the joint
start at -60 degrees. Use 24 full-batch steps, slope rate 4 and angular
rate 2 when enabled. No unrestricted affine updates. Both joint arms
must switch on all six ordered pairs, with margin at least 0.1. Resetting
either learned part must remove the switch. Check real Gram matrices,
rotations, cache branches and cross-client observations within 1e-5.

The fifth arm starts with the imaginary axes exchanged **exactly**, not
a rounded quarter-turn. At zero imaginary overlap the derivative of its
square is zero. This is a deliberate failure control: training the gate
cannot dislodge the plane by first-order updates in this fixture. The
offline reference recomputes the trajectory from scalar finite differences;
it also reports the stationary arm's angular second differences at 0.01
and 0.001 radians before each update, holding the gate fixed. They are
local derivatives, not a global optimum test or evidence about natural text.

## Can a stationary pairing move?

When the projected overlap is zero, a small turn in *either* direction
can lower loss even though the angle gradient vanishes. Ask the product
for a proposal **on training windows only**, before computing the next
gradients. Continuing the four-dimensional example:

```python
probe = first.product(tilted).probe_projective_plane(
    q["windows"], [2, 5], 1, 1, 3, 0.25, labels=q["labels"]
)
assert probe.losses[1] == dr.loss and probe.target_tokens == dr.target_tokens
candidate = first.product(probe.encoder)  # accept the proposed right factor
fresh = candidate.loss_gradients(q["windows"], [2, 5], labels=q["labels"])
prefix = candidate.prefill(c["transfer"][:2])
```

In Rust use `product.probe_projective_plane(&ids, [2, 5], Some(&labels), 1, [1, 3], 0.25)?`.
In WASM use `product.probeProjectivePlane(ids, 2, 5, 1, 1, 3, 0.25, labels)`.
Free the WASM probe and each owned `encoder` handle separately. Factor 0
means left, 1 means right. Only the chosen factor must be projective.
The radius must be in [0.001, pi/4] radians. The call costs three
forwards and no backward pass. It changes neither the product nor the
gate. Rebuild any cached prefix after accepting a change.

`losses` is the masked mean cross-entropy at angles -radius, 0, +radius.
Both endpoints must beat the center by more than
`8 * f32::EPSILON * max(1, abs(center))`; otherwise `angle` is zero.
Choose the lower endpoint, breaking exact ties toward positive rotation
in ascending axis order. The returned `angular_curvature` (WASM:
`angularCurvature`) is the central second difference divided by radius
squared, not the curvature of the embedding space. It can reflect f32
roundoff at small radii. A negative value alone does not trigger a move.

```sh
python -I -B bindings/st-py/tests/metric_product_bend.py --plan
python -I -B bindings/st-py/tests/metric_product_bend.py --run --wasm /path/to/spiraltorch_wasm.js
```

Start every arm at the exact exchanged pairing above. Keep the 24 updates,
rates, split and checks. All arms pay for one probe of radius 0.25.
Compare ignoring the proposal, accepting it then learning just the gate
or just the angle, learning both, reversing the probe axes while learning
both, and delaying the probe until just before update 24. The early joint
arms must solve all six pairs; the delayed arm should reject the turn
and reproduce the no-change trajectory. The scalar reference predicts
these choices in advance rather than fitting to the reported angles.
This tests timing on an engineered symmetry, not a general schedule.

## Let the training gradient trigger the trial

Instead of choosing an update number, ask the product for both partials
and an optional probe. Here the left factor learns the query slope and the
right factor learns the angle. Allow at most one actual probe in this loop:

```python
left_chart, right_chart = first, tilted
allow_probe = True
for _ in range(3):
    pair = left_chart.product(right_chart)
    if allow_probe:
        gate_loss, angle_loss, trial = pair.adaptive_projective_gradients(
            q["windows"], [2, 5], 1, 1, 3, 0.25, labels=q["labels"]
        )
        allow_probe = trial is None  # a skipped check costs no trial
    else:
        gate_loss, angle_loss = pair.loss_gradients(q["windows"], [2, 5], labels=q["labels"])
    left_chart = gate_loss.sgd_policy(0, 4)
    right_chart = angle_loss.sgd_projective_plane(1, 3, 2)
trained = left_chart.product(right_chart)
trained_prefix = trained.prefill(c["transfer"][:2])
```

In Rust use `pair.adaptive_projective_gradients(&ids, [2, 5], Some(&labels), 1, [1, 3], 0.25)?`.
In WASM use `pair.adaptiveProjectiveGradients(ids, 2, 5, 1, 1, 3, 0.25, labels)`.
Both partials already include any accepted rotation. **Do not rotate twice**
or combine an old gate gradient with the returned chart gradient. Free each
non-null WASM handle. As before, use a fresh prefix with an updated pair.

The trigger is local to this batch, not a history of training loss. If
`abs(dCE / dAngle) * radius` exceeds the same roundoff guard as above,
keep the ordinary gradients. Otherwise reuse training CE as the center
and test both endpoints. This is a linear estimate, not a bound on the
actual loss change. The call is stateless; the caller owns the probe budget.

| Third return value | Returned gradients | Forwards | Backwards |
| --- | --- | ---: | ---: |
| None (WASM null) | Original, endpoints skipped | 1 | 1 |
| Probe with zero angle | Original, change rejected | 3 | 1 |
| Probe with nonzero angle | Both recomputed after the turn | 4 | 2 |

```sh
python -I -B bindings/st-py/tests/metric_product_adaptive.py --plan
python -I -B bindings/st-py/tests/metric_product_adaptive.py --run --wasm /path/to/spiraltorch_wasm.js
python -I -B bindings/st-py/tests/metric_product_adaptive.py --run --once --wasm /path/to/spiraltorch_wasm.js
```

Compare ordinary and adaptive gradients on the same 24-update task.
Start exactly exchanged, exchanged plus 1e-6 radians, tilted by 60 degrees,
or already aligned. Only the first two should turn. In the last two,
compare the entire training trajectory against ordinary gradients, not
just wins. The independent scalar reference checks the probes as well as
the gradients. In each adaptive observation, `attempts` stores five numbers
per update: target count, three losses and angle. All zeros means skipped.
Forward/backward counts follow from those decisions, excluding evaluation.

With `--once` run just the four adaptive arms and spend the allowance on
the first actual probe, including rejection. This avoids repeated tests at
an already aligned solution, but may miss a later opportunity after a change
of batch or gate. It is not a universal recommendation for streaming data.

## Choose the plane from training windows

When the chart layout is unknown, let the product choose the axes on
the first update. In the four-dimensional example above:

```python
gate_loss, angle_loss, choice = first.product(tilted).select_projective_gradients(
    q["windows"], [2, 5], 1, 0.25, max_planes=2, labels=q["labels"]
)
assert choice.candidates == 2
i, j = choice.axes
new_left = gate_loss.sgd_policy(0, 4)
new_right = angle_loss.sgd_projective_plane(i, j, 2)
selected_product = new_left.product(new_right)
selected_prefix = selected_product.prefill(c["transfer"][:2])
```

In Rust use `pair.select_projective_gradients(&ids, [2, 5], Some(&labels), 1, 0.25, 2)?`.
In WASM use `pair.selectProjectiveGradients(ids, 2, 5, 1, 0.25, 2, labels)`.
These return two partials and a `ProjectivePlaneChoice`. Each WASM handle
is owned; `choice.probe` returns a new handle or `undefined`. Free it
separately. As with the adaptive method, never apply a selected turn twice.
For later updates use ordinary `loss_gradients` and keep `i, j` for angular
SGD. Use the fixed-axis method instead if you already know the plane.

For m complex components (2m real rows), the search covers m(m-1)
representatives: (2i+1, 2j) and (2i+1, 2j+1) for i < j. The other
two rotations per component pair give the same projective distances
up to angle sign and rounding. Rotating both real and imaginary planes
by equal angles is unitary, as is rotating both crossed planes by
opposite angles. This equivalence is specific to the projective chord,
not an assertion that the underlying affine rows are identical.
The chosen factor must be projective. Require at least two components
and a `max_planes` budget between 1 and 32 covering the whole search.
Insufficient budgets are errors, never a partial scan.

1. Compute ordinary gradients once. Pick the largest absolute angular
   derivative. If its projected loss change clears the guard, use it
   without trials. The signed derivative at the original chart is
   `initial_gradient` (WASM: `initialGradient`).
2. Otherwise test both turns on every representative, sharing the
   center CE. Among planes passing the two-sided guard, pick the lowest
   endpoint CE and refresh both partials once. Equal scores prefer the
   first axes in ascending order. If no turn passes, retain the steepest
   original direction. Only the chosen probe is returned.

For N candidates, the first update costs one forward and one backward
when no trials are needed. Trials add 2N forwards. Acceptance adds one
more forward and backward. Only the routed suffix and readout repeat:
all candidates reuse the decoder prefix, both feature lookups and the
fixed factor's scores. Each endpoint rotates the original chart, never
the preceding trial. Standalone probes need no backward checkpoints.
This selects a coordinate direction, not an
arbitrary subspace or a global optimum.

```sh
python -I -B bindings/st-py/tests/metric_product_selection.py --plan
python -I -B bindings/st-py/tests/metric_product_selection.py --run --wasm /path/to/spiraltorch_wasm.js
```

Keep the same synthetic tokens, split, training labels and update rates.
In six dimensions move the distinguishing odd-key coordinate among rows
2, 3, 4 and 5. Compare a fixed (1, 3) plane with selection from six
representatives. Also test a partial turn and an already aligned map.
Choose only on the first training batch; keep the returned axes for all
24 updates. The scalar check predicts the choice from the initial map,
then checks gradients, held-out logits and cached branches. The
`selected` array records two axes, candidate count, signed initial
derivative (zero placeholder for fixed arms), then target count, three
CEs and turn (five zeros if no trial). Forward and backward counts are
derived from the executed branches, excluding evaluation. This checks
coordinate changes on an engineered task, not equal compute or improved
quality on natural language.

## Rotate several planes together

Use a joint step instead of keeping a single pair of axes when a feature
occupies several rows. Starting from the **same** partials as above:

```python
slopes = angle_loss.projective_tangent_gradients()
assert len(slopes) == 2  # (1, 2), (1, 3) for four real rows
joint_right = angle_loss.sgd_projective_tangent(2, max_norm=0.25)
joint_prefix = new_left.product(joint_right).prefill(c["transfer"][:2])
```

This is an alternative to `new_right`, not another turn on top of it.
Continue with fresh product gradients at each step. No trials are made
by the tangent update itself: an exactly zero gradient stays stationary.
The left policy and the right chart may be updated from the same loss.
The chart step does not update the gains, mask, policy or language model.

Rust uses `angle_loss.projective_tangent_gradients()?` and
`angle_loss.sgd_projective_tangent(2.0, 0.25)?`. WASM uses
`angleLoss.projectiveTangentGradients()` (a copied array) and
`angleLoss.sgdProjectiveTangent(2, 0.25)` (a new encoder to free).
Use a complex-projective product partial with an even number of
real rows from 4 to 12. The derivatives follow the canonical order above.

For each representative (a, b), split the rotation equally between
(a, b) and (a-1, b XOR 1), negating the second half for odd b. This
removes the unitary part, which cannot change the chord distance. The
resulting skew generators are orthonormal in the Frobenius inner product.
Scale the negative gradient by the learning rate, limit its **joint**
Euclidean norm to `max_norm` in (0, 1] radians, and apply one matrix
exponential to all columns, including the intercept. The bound is on
the generator, not the loss or the displacement of the affine weights.
This preserves real inner products up to rounding and avoids choosing
an execution order for overlapping rotations.

```sh
python -I -B bindings/st-py/tests/metric_product_tangent.py --plan
python -I -B bindings/st-py/tests/metric_product_tangent.py --run --wasm /path/to/spiraltorch_wasm.js
```

The synthetic decoder spreads the same odd-key feature over one, two
or three rows. Each layout starts with the same six-plane search across
its three arms. Compare 24 updates along the selected plane, a joint
step limited to 0.25 radians, and a joint step also capped by each
corresponding single-plane step. This last control uses only training
gradients. `path` sums requested horizontal lengths after clipping,
excluding the common initial trial. It is not endpoint distance.

The check predicts the trajectory by finite differences on the scalar
decoder and tracks three moving basis vectors. It checks cached and
uncached inference and resets the policy or chart separately. `passed`
checks numerical agreement and controls, not a quality win. Inspect
`correct`, `pairs`, `min_margin` and `clears_margin` separately. The
12 prompts reuse the earlier synthetic split, not a new language test.

## Choose a step length on the training batch

If a fixed rate is too small early on but overshoots near a minimum,
search along the current negative horizontal gradient. This is a
**chart-first** alternative to simultaneous SGD. Start from the tilted
product above:

```python
policy_loss, chart_loss, step = first.product(tilted).search_projective_tangent(
    q["windows"], [2, 5], 1, 0.25, labels=q["labels"]
)
distance = step.lengths[step.selected]
work = (step.forward_passes, step.backward_passes)
assert chart_loss.loss == policy_loss.loss == step.losses[step.selected]
# The selected rotation is already in both partials. Only update the policy.
fitted = policy_loss.sgd_policy(0, 4).product(step.encoder)
fitted_prefix = fitted.prefill(c["transfer"][:2])
```

In Rust call `pair.search_projective_tangent(&ids, [2, 5], Some(&labels), 1, 0.25)?`.
In WASM call `pair.searchProjectiveTangent(ids, 2, 5, 1, 0.25, labels)`.
Free both partials, the `ProjectiveTangentStep` and each returned encoder
handle separately. Lengths and losses are copied arrays. Factor 1 is the
right chart. For factor 0 the left partial already contains the chosen
chart: use its policy update with the original right encoder.

The search uses the same masked training targets throughout, keeping
the other chart, decoder and policy fixed. The radius is in [0.001, 1]
radians. This is a per-batch line search, not persistent optimizer state.

1. Compute both partials and the horizontal gradient norm g at the
   original chart. If g times the radius is below or equal to the CE
   guard (eight f32 epsilons times max(1, absolute center loss)), stop.
   For an exactly stationary start consider the plane selector first.
2. Measure the loss at the radius along the normalized negative gradient.
   Fit a quadratic using the center, initial slope -g and boundary loss.
   Try its interior minimum only if the predicted improvement over both
   measured losses exceeds the guard. Both trials start at the origin.
3. Keep the lowest measured loss only if it improves on the center by
   more than the guard. Ties prefer the first measurement. A nonzero
   selection refreshes both partials and checks the accepted loss again.

Index zero of `lengths` and `losses` is the original chart. A zero
`selected` means no rotation. `gradient_norm` (WASM: `gradientNorm`)
refers to the **original** chart. The returned gradients refer to the
**selected** chart. Only the chart step is checked; the following policy
update, other batches and held-out predictions have no descent guarantee.

The latest trial retains its training checkpoints and projected logits
only until the decision. When that trial wins, backward consumes them
directly. The CE check reuses the same logits, not a second decode.
Before an interior trial, the boundary tape is released. If the boundary
still wins, only that earlier winner needs another forward. No tape
crosses a call, batch or policy update.

Within one search, the decoder input to the routed layer, both chart
feature lookups and the **unchanged** factor's coordinates and scores are
computed once. Only the moving factor's parameters change. A new point
replaces its coordinate and distance tape, then runs the routed layer
and everything after it. Both factors still receive new gradients at an
accepted point: the seed for the fixed column depends on its partner.

Rust exposes `step.forward_passes()` and `step.backward_passes()`; WASM
uses `step.forwardPasses` and `step.backwardPasses`. These logical counts
include the origin. A rejected search has one backward; an accepted
search has two. Forwards equal the number of measured lengths, plus
one only when the boundary wins after an interior trial. Backward
checkpoint replay is not a new full forward. For a route at zero-based
layer `L` in a decoder of depth `D`, `F` forwards therefore execute
`L + F * (D - L)` forward blocks, `F` readouts and `1 + F` chart score
computations. These are counts, not a latency or memory guarantee.

```sh
python -I -B bindings/st-py/tests/metric_product_ray.py --plan
python -I -B bindings/st-py/tests/metric_product_ray.py --run --wasm /path/to/spiraltorch_wasm.js
```

The check reuses the synthetic split and seeds all nine arms with a
0.25 radian turn in (1, 3). Compare fixed rates 2 and 8 with search,
all bounded by 0.25 radians. For eight iterations, update the chart
first and then the policy at the new chart, including in the controls.
This differs from simultaneous SGD above. Each nine-value `rays` row
holds count, chosen index, original norm, three lengths and three losses
(zero-padded). The loss trace is after the chart step but before the
policy update. `uphill` counts chart-only increases. Search observations
include flat `passes` pairs (forwards, backwards) for each iteration.
The check compares them with the decisions, excluding evaluation. Compare
them alongside the margins; equal iterations do not mean equal work.
