# Finding an item from a cue in the prefix

Use this optional **next-token readout** when the cue position is known
but the item positions are not. It fits two small maps on the frozen
decoder's Q/K/V history. It neither edits decoder attention nor trains QKV.
For two explicitly identified witnesses and possible V polarity errors,
see [item transport](query_binding_transport.md) instead.

## Using the head

Start with a soft `QueryGeometryBlend` containing at least one expert with
full query coordinates (not all axis or energy). Supply flat **prompt-only**
rows, one zero-based cue index shared across the batch and a flat list of
disjoint answer-token pairs. Each pair represents the **same item** under
two different response conditions. There must be at least three tokens
per prompt. Every non-cue position participates, including any padding;
group rows by length and cue index rather than padding them.

```python
# Training: 32 six-token prefixes, cue first. One next-token target per row.
pairs = [0, 4, 1, 5, 2, 6, 3, 7]
head = blend.fit_binding_attention(train_ids, [32, 6], targets, pairs, 0)
assert len(head) == blend.binding_attention_parameter_count()

# Read a seven-token prefix with the cue now at index 3.
logits, weights = blend.forward_binding_attention(ids, [1, 7], pairs, 3, head)
ctx = blend.prefill_pair(ids[:2]).with_suffix(ids[2:])
cached_logits, cached_weights = ctx.binding_attention(pairs, 3, head)
```

All targets must be in the pair list. The Rust methods have the same names
and return a flat parameter vector or a `QueryGeometryRead`. Logits are
`[batch, vocabulary]`; weights here are **position probabilities** of shape
`[batch, steps]`, not decoder routing weights. A soft context uses the
existing history without replaying the decoder. A top-1 context is rejected.

In WASM use `Uint32Array` for IDs, targets and pairs. Keep the returned
`Float32Array` head. Release returned read objects when finished:

```js
const head = blend.fitBindingAttention(trainIds, 32, 6, targets, pairs, 0);
const out = blend.forwardBindingAttention(ids, 1, 7, pairs, 3, head);
try {
  console.log(out.logits, out.weights);
} finally {
  out.free();
}
```

For a cached read use `ctx.bindingAttention(pairs, 3, head)` and likewise
free the result. The blend checkpoint **does not contain this head**.
Keep the head separately with its checkpoint ID, ordered pairs and cue
convention. Shape checks cannot detect a different same-width decoder.

## What changes

For the first full-coordinate expert, normalize each query source and key
over the full model width, leaving zeros at zero. Sum head-local bilinear
scores over heads: `Qcue Bq Qi + Qcue Bk Ki`. The two maps are stored in that
order, each row-major `[heads, head_width, head_width]`, followed by one
gain. The score softmax excludes the cue (weight exactly zero). Positions
after the cue are visible because the **entire prefix** precedes the answer.

Subtract the non-cue mean V and apply the attention output projection to
the displacement. For each item, take its dot product with the mean of
the two output token rows and bound it by `d / hypot(1, d)`. Average these
supports under learned attention **minus** uniform attention. Add the
gain-scaled result equally to both logits of each pair and renormalize
over the union of pairs. Within-pair odds and total probability of the
union are preserved up to rounding. Other logits are untouched. This
cannot repair a wrong choice *within* a pair. Zero maps or zero gain
leave logits unchanged.

Fitting uses one normalized log-likelihood gradient at uniform attention
and unit gain (joint map norm eight, or zero for a negligible direction),
then optimizes the scalar gain in `[0, 8]` on those training rows. No
position labels or candidate IDs are needed beyond the output pairs.
This is not a globally optimal fit.

## Cost and numerical behavior

The Rust implementation keeps one cue per prompt and contracts it with
each map once. For the gradient it first sums the slot coordinates
weighted by centered utility, then takes the outer product with the cue.
There is no full-vocabulary output per slot: the logit budget applies to
one row per prompt. The decoder's QKV and attention limits still apply.

With fewer item pairs than non-cue positions **per prompt**, project the
item centroids through the adjoint of the attention output layer once
per batch. The identity is `(delta O) c^T = delta (c O^T)^T`. This uses
the same input pullback as decoder training, including active or frozen
output LoRA. Otherwise project the displacements directly. Batch size
does not switch paths. The operations are algebraically equivalent, but
f32 rounding and intermediate range can differ. The adjoint can lazily
initialize a model-side cached transpose. Neither path adds KV entries.

Example: 48 prompts of length 11, four pairs, width 768 and 12 heads.
These are **shape calculations**, not timing or a real-model result:

| Readout quantity | Expanded | Factored |
| --- | ---: | ---: |
| Dense output projection multiply-adds (no LoRA) | 283,115,520 | 2,359,296 |
| Stored feature elements | 1,478,400 | 776,064 |
| Logit elements charged at vocabulary 50,257 | 48,246,720 | 2,412,336 |

The feature count excludes temporary displacements, decoder buffers and
parameter storage. Large candidate lists, long prompts or wide layers can
still exceed a checked limit. Reducing the batch is valid for inference;
averaging separately fitted heads is **not** equivalent to a joint fit.

## Constructed regression

[The self-contained test](../bindings/st-py/tests/test_query_binding_attention.py)
builds a one-layer, width-16 decoder. A role has two bits. The cue contains
both; a slot exposes one in Q and the other in K. V identifies the item.
The final flag selects one of two output banks. Train on four cyclic
assignments, then reverse the assignment rule and vary all 24 slot orders,
move the cue, and add a blank. Every individual role-item token was seen.
The single-map controls zero the other fitted block without changing gain.

| Readout | Both banks correct / 384 | Unique correct position / 768 | Answer NLL (nats) |
| --- | ---: | ---: | ---: |
| Disabled | 96 | 0 | 1.485472 |
| QQ only | 96 | 0 | 0.794484 |
| QK only | 96 | 0 | 0.794484 |
| QQ + QK | 384 | 768 | 0.098241 |

A hit requires a lead greater than `1e-5` over every other logit or
position probability respectively. Each single map improved likelihood
without uniquely selecting the correct position. The result tests
retrieval of deliberately separated information, not language quality
or an advantage over conventional attention.

## Does changing the person change the answer?

[The matched contrast](../bindings/st-py/examples/binding_attention_contrast.py)
compares four next-token predictions per prefix: the frozen model, a fixed
geometry blend, and that same blend with either a correctly supervised
readout or a readout trained on the other person's item. Both readouts
are fitted independently on the same 48 prefixes with the same target
frequencies. Only the readout parameters are fitted.

For example, after ` Nora packed coffee. Ian packed tea.`, ask both
` Nora packed` and ` Ian packed`. Then exchange coffee and tea and ask
both questions again. The cue is the last person's name (index 8).
Use single-token IDs from the model's own tokenizer, including the leading
space on each word, but no space before the periods. Check the encoding
of the entire ten-token prefix. A pair is **one item and its alias**,
such as ` coffee` and ` Coffee`, not the two competing items.

With the examples directory on the Python path, a loaded native GPT-2
`model`, its configuration dictionary and a valid layer index:

```python
from pathlib import Path
from binding_attention_contrast import ARMS, prepare, run, score

# 24 distinct name IDs per split, no shared names. Four (item, alias)
# pairs flattened to eight IDs. All IDs, including verb and period, differ.
packet, answers = prepare(train_names, test_names, verb, period, pairs)
folder = Path("binding-contrast")
folder.mkdir(exist_ok=False)

def emit(name, data):
    with (folder / name).open("xb") as f:
        f.write(data)

blend_id = run(model, config, packet, layer, emit)
for arm in ARMS:
    raw = (folder / (arm + ".logits")).read_bytes()
    result = score(raw, config["vocab_size"], answers)
    print(arm, result["both"], result["complete"], result["nll"])
```

Only canonical tokens are targets. A win requires a strictly higher logit
than the other canonical item. `both` counts assignments where **both**
questions win (out of 24); `complete` counts four-question blocks where
this holds under **both** assignments (out of 12). Always choosing the
most recent item gives 24/48 individual wins but zero on both measures.
Full-vocabulary greedy hits and NLL are separate: boosting both items
can improve likelihood without recovering the association.

The split changes names, not vocabulary, template or answer order. Use it
to test a shared, row-independent readout, not as evidence of transfer to
unseen tasks. The [small-model test](../bindings/st-py/tests/test_binding_attention_contrast.py)
constructs its own weights and token IDs; it needs no downloads.

To separate the effect of decoder geometry from learning a readout, see
[Crossing query bias at fit and read time](binding_geometry_ablation.md).

## Training on the assignment

The four-arm example above uses ordinary token likelihood for both fits.
To train directly on **which item goes with which cue**, use a separate
fit on the same packet. Adjacent rows (0, 1), (2, 3), ... must be identical
except for a different token at the cue. Provide one target per row, from
two distinct items in each matched set. Do not shuffle individual rows.
The item pairs still describe aliases, not these adjacent training rows.

```python
# Use the same soft blend as for the ordinary fit. Both fits return
# the same parameter layout; no additional inputs are needed at inference.
head = blend.fit_matched_binding_attention(
    packet["train_ids"], [48, 10], packet["labels"], packet["pairs"], 8
)
one = packet["test_ids"][:10]
logits, weights = blend.forward_binding_attention(one, [1, 10], packet["pairs"], 8, head)
```

Rust exposes `fit_matched_binding_attention` with the same argument order.
In WASM use `fitMatchedBindingAttention(ids, batch, steps, targets, pairs, cue)`
with three `Uint32Array` inputs. Use the resulting head with the existing
full-prefix or cached inference API. Neither the decoder nor the blend
checkpoint is modified.

For adjacent prompts with logits `u`, `v` and target tokens `a`, `b`, the
log odds of the observed assignment against the exchanged one are
`D = (u[a] - v[a]) - (u[b] - v[b])`. The loss is `softplus(-D)`. An additive
preference for one item shared by both prompts cancels. At zero maps,
the coefficient of the first row's item support difference is
`sigmoid(-D)`; the other row has the opposite sign. The same position
softmax gradient and map norm limit apply. Gain is fitted to this same
two-assignment loss using the rounded maps.

Use ordinary fitting for unpaired examples. A positive assignment margin
only says the two target logits **together** favor the observed assignment.
One row may still prefer the wrong item, or a third token may outrank
both. Always measure individual and joint hits on separate examples.

## Checking a frozen head against trusted examples

If labels may be noisy, reserve **three disjoint sets**: fit the maps on
training rows, adjust the gain on trusted calibration rows, then measure
quality on untouched probe rows. Calibration is opt-in. The caller must
enforce separation and supply the same model, blend, vocabulary and item
pairs. No target tokens or companion rows are needed for inference.

```python
# Eight matched pairs of ten-token prompts, distinct from training and test.
# Each adjacent pair differs only at position 8. Give one label per row.
checked = blend.calibrate_matched_binding_attention(
    trusted_ids, [16, 10], trusted_labels, packet["pairs"], 8, head
)
assert checked[:-1] == head[:-1] and 0 <= checked[-1] <= head[-1]
ctx = blend.prefill_pair(one[:2]).with_suffix(one[2:])
logits, weights = ctx.binding_attention(packet["pairs"], 8, checked)
```

Rust takes the same arguments with slices. In WASM call
`calibrateMatchedBindingAttention(ids, batch, steps, targets, pairs, cue, head)`.
The head is a `Float32Array`; the result is a new array, not an in-place edit.

The two maps are frozen. With one decoder pass, Rust searches along the
gain axis between zero and the supplied gain. It stops at the smaller of
the assignment-loss and token-loss minimizers in that interval. It then
checks the actual rounded logits against the unmodified blend. If either
aggregate loss fails to improve beyond numerical tolerance, the final
gain is zero. Invalid inputs and unrepresentable shifts return errors.

Zero gain means **no logit correction**. The position weights may still
be nonuniform because they come from the frozen maps. Calibration never
reverses a map, revives a disabled head or guarantees individual hits.
Even correct relative assignments can lose to a common item bias when
the calibrated gain is small. Check full-vocabulary answers separately.

## From calibration to cached inference

For matched data, use a `QueryBindingReadout` to keep the calibrated head,
item order and offsets together. This combines the gain check above with
the optional prior below in **one calibration pass**. It is an alternative
to the separate calibration calls, not another step after correction.
The decoder and QKV weights stay frozen.

```python
# Flat arrays: 8 training prompts and 16 distinct calibration prompts.
# All are six tokens long. Adjacent prompts differ only at the first token.
pairs = [0, 4, 1, 5, 2, 6, 3, 7]
raw = blend.fit_matched_binding_attention(train_ids, [8, 6], train_labels, pairs, 0)
reader = blend.calibrate_binding_readout(
    cal_ids, [16, 6], cal_labels, pairs, 0, raw
)

# Bundle the checked head and its prior. Keep both expected IDs separately.
blend_bytes, blend_id = blend.checkpoint_with_id()
readout_bytes, readout_id = reader.checkpoint_with_id()

# On the same frozen base, including any required adapters:
restored = model.restore_query_blend(blend_bytes, blend_id)
reader = restored.restore_binding_readout(readout_bytes, readout_id)
logits, weights = reader.forward(ids, [1, 7], 3)
ctx = restored.prefill_pair(ids[:3]).with_suffix(ids[3:])
cached_logits, cached_weights = reader.cached(ctx, 3)
```

In Rust use the same calibration, restore and read method names, with
`checkpoint()` for the bytes and ID. To consume a Python export via WASM
on the same base, pass bytes as `Uint8Array`, IDs as strings and tokens
as `Uint32Array`:

```js
const restored = model.restoreQueryBlend(blendBytes, blendId);
const reader = restored.restoreBindingReadout(readoutBytes, readoutId);
const ctx = restored.prefillPair(ids, maxCacheValues);
const out = reader.cached(ctx, 3);
try {
  console.log(out.logits, out.weights);
} finally {
  out.free(); ctx.free(); reader.free(); restored.free();
}
```

WASM can also create the readout with
`blend.calibrateBindingReadout(calIds, 16, 6, calLabels, pairs, 0, raw)`.
Use `reader.forward(ids, 1, 7, 3)` for a full read. Both reads start from
unmodified logits and apply the prior once. Reading the same prefix again
does not accumulate corrections. Do not feed the result into
`binding_prior_logits`. A disabled head has zero offsets.

The readout checkpoint contains the blend digest, head parameters,
ordered item IDs with offsets, and an optional item-mass gain (below).
It does not contain model weights, training
data, a cue index or a cache. Verify both IDs against trusted records.
Create soft caches on the **same blend instance** used to calibrate or
restore the reader. A separately reconstructed blend needs its own
restore and new caches, even if its digest is identical. Top-1 or
different-selector caches are not interchangeable. The caller still owns
the original fit's provenance, cue convention and calibration split:
calibration cannot tell where an untyped input head came from.

## Removing a shared item preference

If two prompts jointly favor the right assignment but both prefer the
same item in isolation, try a **frozen item prior**. Unlike setting the
between-item temperature to zero, this does not remove differences in
how the model responds to different cues. This step is optional and
does not change the head, blend checkpoint or cached prefix.

```python
# Collect raw [rows, vocab] final logits on representative calibration rows.
# Each adjacent pair must match except at the cue. Pass the same pair order
# and vocabulary at every step. Never fit on the test prompts.
pairs = packet["pairs"]
ref, _ = blend.forward(trusted_ids, [16, 10], last_only=True)
post, _ = blend.forward_binding_attention(trusted_ids, [16, 10], pairs, 8, checked)
offsets = blend.fit_matched_binding_prior(16, ref, post, trusted_labels, pairs)

# Only the single post-head logit row is needed here, not the reference,
# another question, the calibration labels or the correct answer.
single, _ = ctx.binding_attention(pairs, 8, checked)
corrected = blend.binding_prior_logits(1, single, pairs, offsets)
```

In Rust use the same names and argument order. In WASM use
`fitMatchedBindingPrior(batch, reference, logits, targets, pairs)` and
`bindingPriorLogits(batch, logits, pairs, offsets)`. Target and pair IDs
are `Uint32Array`; logits and offsets are `Float32Array`.

For item i, average its two-token log-sum-exp across **reference** rows
to obtain m[i]. Fit one scalar t in [0,1] to minimize calibration token
loss on **post-head** rows along d[i] = min(8, max(m) - m[i]).
The result is one additive offset t*d[i] in nats per item, not per token.
Both aliases receive the same shift. A row constant subtracted from all
selected logits preserves their total mass; other logits do not change.
In exact arithmetic the offsets cancel in D. The implementation rejects
an individual shift with rounding error above 1e-5.

The head must already improve both calibration losses over the reference.
Rounded corrected logits must retain both improvements and further reduce
token loss. Otherwise offsets are zero: applying them keeps the **supplied**
logits, not necessarily the reference. This does not disable a bad head.
Detached arrays cannot verify prompt alignment, labels, or provenance.
Store the offsets with the model, head, ordered pairs and calibration
distribution. Do not apply twice. If the item frequencies are meaningful
or the skew changes, a fixed correction can hurt. Measure on separate rows.

## Competing with the rest of the vocabulary

The matched head and prior **preserve the total probability of the item
tokens**. Even perfect assignment scores can leave a repeated verb ahead
of every answer. To change that total, optionally fit one additional
coefficient on a separate panel containing both item and non-item targets.
Include plausible distractions, especially items belonging to somebody
other than the person being asked about. An empty inventory alone is a
poor negative control.

```python
# reader is the unlifted QueryBindingReadout above. These labels are
# next-token vocabulary IDs, not booleans. Rows need not be paired.
candidate = reader.calibrate_item_mass(mass_ids, [rows, steps], targets, cue)
print(candidate.item_mass_gain)  # 0 means no change
logits, weights = candidate.forward(ids, [1, 7], 3)
cached_logits, cached_weights = candidate.cached(ctx, 3)
```

In Rust use the same method names with slices and `item_mass_gain()`.
In WASM use `reader.calibrateItemMass(ids, batch, steps, targets, cue)`
with two `Uint32Array` inputs and read `candidate.itemMassGain`.
Both full and cached reads apply the change once, after the prior. There
is no runtime target, extra decoder pass or mask. Save and restore as
above. Zero gain retains the exact `STQBRO01` format; positive gain uses
`STQBRO02` and needs a reader that understands that version. Start from
the original unlifted reader for a new calibration.

Let A and B be the largest and second-largest item probabilities, each
summed across its two aliases. Add `g * (A-B)/(A+B)` to **every** selected
logit, leaving other logits untouched. This increases the odds of the
item set, not any one item's conditional odds, up to float rounding. A
tie gets no change. Rust solves for g in [0,8] by minimizing full-token
cross-entropy. It returns zero if the head is disabled, if any non-item
calibration row would change its set of top tokens, or if the rounded
candidate fails to beat both no change and the best constant boost in
[0,8] by more than 1e-6 nats per row on average. This is a rejection
check, not a search for a smaller safe coefficient.

Confidence between two items is **not evidence that either is appropriate**.
Check held-out full-vocabulary accuracy on item prompts and false item
selections on non-item prompts separately. A gain of zero retains the
calibrated head and prior, not necessarily the original decoder logits.
See the [small offline test](../bindings/st-py/tests/test_binding_item_mass.py)
for a self-contained active checkpoint and prefix-cache example.

## Constraining the lift and checking cue recurrence

The original method can reject an otherwise useful coefficient because
one non-item row would change winner. To constrain the search itself,
start from the same **unlifted** readout and compare two fits:

```python
args = (mass_ids, [rows, steps], targets, cue)
bounded = reader.calibrate_guarded_item_mass(*args, match_cue=False)
witness = reader.calibrate_guarded_item_mass(*args, match_cue=True)
print(witness.item_mass_gain, witness.uses_cue_match)
logits, positions = witness.forward(ids, [1, 7], 3)
cached_logits, cached_positions = witness.cached(ctx, 3)
```

In Rust pass the boolean last and call `uses_cue_match()`. In WASM call
`reader.calibrateGuardedItemMass(ids, batch, steps, targets, cue, matchCue)`
and inspect `usesCueMatch`. The two ID arrays are `Uint32Array`. The
returned reader, not the original, carries the new policy.

For each non-item calibration target where an outside token already
strictly beats all items, cap the gain so that the **rounded f32** best
item stays strictly below that winner. Minimize loss in the remaining
interval. Keep the final winner-set check (including pre-existing ties)
and both loss comparisons, still against the best constant boost in
[0,8]. These constraints protect calibration rows only.

With matching on, multiply the item signal by
`max(0, max_{t < cue} dot(q_cue, q_t))^2`. Here q is the normalized
full-coordinate Q representation from the binding scan, not a token ID,
an attention weight, or the final decoder state. A zero cue or empty
strict prefix gives zero. The attention map can still read later slots
for ranking; they cannot authorize a lift. Cached reads reuse the same
Q history. A positive matched lift uses checkpoint header `STQBRO03`;
the bounded version without a match uses `STQBRO02`. A disabled lift
keeps `STQBRO01` and reports no active cue match.

**Recurrence is not identity.** A similar but unrelated earlier Q can
still authorize a large shift. Evaluate near-neighbor distractors as well
as empty contexts and absent cues. If the cue is always first, use the
unmatched control instead.

## Learning how much to trust a match

A projection of 0.96 can still be the wrong person. Instead of choosing a
cutoff on the test set, label prefixes separately for cue presence: 1 if
the person in the question occurs before the cue, 0 otherwise. Include
aliases as positives and close but different people as negatives. If a
person is present but no item is available, the person label is still 1;
use an outside token for that row in the **separate** item calibration.

```python
# reader has neither a lift nor a cue curve. Use different prompts for
# matching, item calibration and the final comparison.
prepared = reader.calibrate_cue_match(cue_ids, [n, steps], present, cue)
assert prepared.has_cue_calibration and not prepared.uses_cue_match
args = (mass_ids, [rows, steps], targets, cue)
raw = reader.calibrate_guarded_item_mass(*args, match_cue=True)
candidate = prepared.calibrate_guarded_item_mass(*args, match_cue=True)
print(candidate.item_mass_gain, candidate.uses_cue_match)
scores = candidate.cue_match_scores(ids, [1, 7], 3)
logits, positions = candidate.forward(ids, [1, 7], 3)
restored = blend.restore_binding_readout(*candidate.checkpoint_with_id())
```

In Rust use the same methods with slices and the two boolean accessors
`has_cue_calibration()` and `uses_cue_match()`. WASM exposes
`calibrateCueMatch(ids, batch, steps, labels, cue)` with two `Uint32Array`
inputs, `cueMatchScores(ids, batch, steps, cue)` returning a `Float32Array`,
`hasCueCalibration` and `usesCueMatch`. The score accessor runs only the
blocks before the binding layer, its QKV projection and the selected
expert's Q transform. It does not evaluate the vocabulary head or validate
downstream logits. Normal inference still reuses the full binding scan.

For 2 to 8192 rows with both binary labels and a nonempty prefix, fit
`sigmoid(a * logit(r) + b)` on the squared projection r. Clip the feature
input to [1/65536, 1-1/65536]. Smooth the positive and negative targets
to (P+1)/(P+2) and 1/(N+2), using the respective class counts. Minimize
binary cross-entropy over slopes from 0 to 64 by solving for the intercept
at each slope. Reject constant or reversed evidence (no positive difference
in mean feature beyond numerical tolerance). At inference r=0 always returns
zero, even for an empty prefix. Before calibration the score accessor
returns r. The learned score depends on the calibration population and
is not an identity guarantee.

The curve alone does not change any logits. It can only be used with the
guarded, cue-matched fit. The fitted gain is still subject to all previous
checks; zero means inactive even when the curve is present. Both states
use `STQBRO04` (gain, slope and intercept as little-endian f32 immediately
after the blend ID). Earlier readers cannot load this version. Readers
without a curve still use the original 01/02/03 formats. Save the original
reader for controls or refitting.

## Mining cue negatives without presence labels

For **canonical, single-token entities**, the matched training rows can
also teach the presence curve. Each row must ask about a token that
occurs before the question. Only pass prompt IDs; no answer token or
padding. Use a batch containing different records, not just several
questions about the same two people.

```python
# Start with a reader that has neither a mass gain nor a curve.
prepared = reader.calibrate_cue_contrast(train_ids, [rows, steps], cue)
candidate = prepared.calibrate_guarded_item_mass(
    mass_ids, [mass_rows, steps], targets, cue, match_cue=True)

# Optional inspection: this runs the positive probe again.
replacements = reader.mine_cue_negatives(train_ids, [rows, steps], cue)
negative_ids = list(train_ids)
negative_ids[cue::steps] = replacements
```

In Rust use the same methods with slices. In WASM use
`reader.calibrateCueContrast(ids, batch, steps, cue)` and
`reader.mineCueNegatives(ids, batch, steps, cue)` with a `Uint32Array`.
The latter returns one replacement **token ID**, not a row number, per
prompt. It does not change the reader or input. Fit the mass gain on a
separate split and evaluate on a third.

For each normalized cue Q, choose the other cue with the largest signed
dot product whose token does not appear in this row's strict prefix.
Exact ties choose the smaller ID. Rows can reuse donors. A later token
does not veto a negative. Replace only the cue, then compute the new
query in the recipient context; the donor's original Q is not the
negative score. This requires two short probes rather than a decoder
pass per candidate. The same curve is fitted as for explicit labels
with all original rows followed by the counterexamples, one of each
per input. The checkpoint format and inference cost do not change.

The fit accepts 2 to 4096 rows subject to the existing scan limits and
a comparison budget of `rows * rows * (width + cue) <= 16 * 2^20`.
It rejects zero cue vectors, missing positive repeats, rows without an
eligible donor, and uninformative or reversed evidence. No rows are
silently skipped. This is a token-recurrence proxy, not a way to infer
identity. For aliases, homonyms, or names spanning several tokens,
use explicit presence labels with `calibrate_cue_match` instead.

## Adjusting how strongly an item margin should count

If the correct item already leads the other items but still loses to a
non-item word, try a bounded nonlinear response. Start with an unlifted
reader with a cue curve (explicit or mined). Use separate calibration
rows containing both item and non-item targets, not the final test rows.

```python
args = mass_ids, [mass_rows, steps], targets, cue
linear = prepared.calibrate_guarded_item_mass(*args, match_cue=True)
adaptive = prepared.calibrate_adaptive_item_mass(*args)
print(adaptive.item_mass_gain, adaptive.item_mass_mix)
```

In Rust use the same method with slices and the getters
`item_mass_gain()` and `item_mass_mix()`. In WASM use
`prepared.calibrateAdaptiveItemMass(ids, batch, steps, targets, cue)`
with two `Uint32Array` inputs; inspect `itemMassGain` and `itemMassMix`.
The original reader remains unchanged. Do not stack lifts.

For margin `x = (A-B)/(A+B)` and calibrated cue score `r`, add
`g*r*((1-m)*x + m*2*x/(1+x*x))` to each selected logit. The second
response doubles hyperbolic distance from zero along a diameter of the
unit ball. Its rational form is defined even at x=1. Both responses
are monotone, give no lift at a tie or zero cue score, and have the
same ceiling. They cannot correct a wrong assignment between items.

One decoder pass supplies the logits for all five fits. For each mix
in 0, 0.25, 0.5, 0.75, 1, Rust fits a separate guarded gain in [0,8].
Each candidate must preserve the top-token set on every non-item
calibration row and pass the existing loss checks. A nonlinear response
must also beat the accepted linear response by more than 1e-6 nats per
row on average. Lowest rounded token loss wins; ties favor smaller mixes.
This extra search uses calibration data, not a guarantee for new inputs.

Zero mix retains the linear reader's exact `STQBRO04` bytes, including
an inactive lift. A positive mix uses `STQBRO05`: one additional
little-endian f32 immediately after the cue intercept. Restore it with
a reader supporting that version. Full and cached reads use the same
fixed response without refitting.

## Requiring positive net evidence for the lift

The adaptive recipe can promote an item even when the evidence for a
matching cue is weak. To compare a more conservative policy, start
from the **same unlifted** reader with a fitted cue curve. Use balanced
presence examples (as in `calibrate_cue_contrast`); a midpoint of 0.5
is a policy choice, not a population probability or an identity test.

```python
args = mass_ids, [mass_rows, steps], targets, cue
adaptive = prepared.calibrate_adaptive_item_mass(*args)
excess = prepared.calibrate_excess_item_mass(*args)
if excess.uses_cue_excess:
    # Optional independent probes. Neither modifies the readout or cache.
    scores = excess.cue_match_scores(ids, [rows, steps], cue)
    weights = excess.cue_lift_weights(ids, [rows, steps], cue)
    logits, positions = excess.forward(ids, [rows, steps], cue)
```

In Rust use the same names with slices and `uses_cue_excess()`. In
WASM use `calibrateExcessItemMass(ids, batch, steps, targets, cue)`,
`usesCueExcess`, `cueMatchScores(ids, batch, steps, cue)` and
`cueLiftWeights(ids, batch, steps, cue)`. Pass token IDs and targets
as `Uint32Array`. Both probes return one value per prompt.

The curve still reports the original match score r. The excess recipe
uses `max(0, r - (1 - r))` as the cue factor **during both fitting and
inference**. Each gain and margin mix is fitted anew with the same caps
and checks as above, against the linear response under that same factor.
The lift-weight probe returns the actual factor before gain and item
margin; it returns r for older cue-conditioned lifts and rejects readers
with no active cue-conditioned lift. Neither probe is needed to decode.

A rejected fit retains the prepared reader and its original bytes.
An active excess policy uses `STQBRO06` with the same fields as 05,
including an explicit mix even when the linear response wins (mix zero).
Restore via `blend.restore_binding_readout(*excess.checkpoint_with_id())`
or the corresponding Rust or WASM method on the same blend.

Suppressing the lift is not abstention: the rest of the model can still
select an item. Two cues with indistinguishable representations can both
receive high scores. Check alias recall and false item selections on
nearby absent cues separately; lower weights can also lose correct items.

## Calibrating recurrence by distance to the question

The same Q similarity can mean different things at different distances.
Use the lagged recipe to learn local curves without supplying a reference
position. Start from a reader **without** a cue curve or mass gain.

```python
# Canonical single-token names only. Replaces the cue with an absent
# in-batch donor and recomputes its strongest match in the new context.
prepared = reader.calibrate_lagged_cue_contrast(train_ids, [rows, steps], cue)

# Alternative for aliases: binary presence labels, not item or position IDs.
# prepared = reader.calibrate_lagged_cue_match(ids, [n, steps], labels, cue)

print(prepared.calibrated_cue_lags)  # sorted list, possibly empty
fitted = prepared.calibrate_adaptive_item_mass(
    mass_ids, [mass_rows, steps], targets, cue)
lags = fitted.cue_match_lags(probe_ids, [probe_rows, steps], cue)
scores = fitted.cue_match_scores(probe_ids, [probe_rows, steps], cue)
```

In Rust use the same methods with slices and `calibrated_cue_lags()`.
In WASM use `calibrateLaggedCueContrast(ids, batch, steps, cue)`,
`calibrateLaggedCueMatch(ids, batch, steps, labels, cue)`,
`cueMatchLags(ids, batch, steps, cue)` and the read-only
`calibratedCueLags` property. IDs, labels and lag arrays are `Uint32Array`.

The lag is the number of steps back from the cue to the strongest
positive normalized Q projection in the strict prefix. A tie takes the
most recent site. Zero means no positive representable score, never the
cue itself. This is a geometric witness, not necessarily a name or the
position carrying the highest binding attention. The optional probes
use the short Q path. Normal and cached reads reuse the existing scan.
With [cue swap](#matching-interchangeable-facts), they also run a second
short Q pass and the reported lag combines both views.

The usual pooled fit must succeed. At each nonzero lag with at least
four positive and four negative rows, fit the same increasing curve
on that subset. Sparse, uninformative, reversed and unseen lags use
the pooled curve. Counts are rows, not independent samples. Check
unseen examples and changes of prompt layout separately. The local
curves only affect the extra item lift; before fitting that lift, the
reader's logits are unchanged.

### Checking coverage before fitting

On a fresh readout, inspect the same data and the same eligibility checks
used by the lagged and shared fits. Neither probe fits a curve or changes
the reader. For example, with canonical names:

```python
support = reader.cue_contrast_support(train_ids, [rows, steps], cue)
if support["pooled"] == "eligible":
    for row in support["lags"]:
        print(row["lag"], row["positives"], row["negatives"], row["status"])
# With explicit presence labels instead:
# support = reader.cue_match_support(ids, [n, steps], labels, cue)
```

In Rust the same methods return `QueryCueSupport` with `pooled` and
`lags: Vec<QueryCueLagSupport>`. In WASM use `cueContrastSupport` and
`cueMatchSupport` with the same arguments as the corresponding calibration
methods. JS and Python return plain records. These are counts of rows, not
unique entities. The automatic path re-encodes each mined negative in its
new context. It does not inspect a checkpoint's training history.

Only observed lags appear, in ascending order. The status checks are:

1. `no_projection`: lag zero. These rows still enter the pooled fit.
2. `sparse_positive`, `sparse_negative`, or `sparse_both`: fewer than four
   examples in the named class or classes.
3. `inverted` or `flat`: the positive mean logit of the clipped raw match
   is lower than the negative mean or tied within the fit tolerance (1e-11).
4. `eligible`: the group supports an increasing curve.

The pooled check only needs one example per class. Malformed input or a
missing class is an error; a valid flat or inverted pool can be inspected
but blocks calibration even if some local groups are eligible. An omitted
lag is unseen, not evidence that the cue is absent. Neither eligibility
nor the counts establish performance on new queries.

### Sharing the slope across positions

When individual lags have little data, fitting an entire curve per lag
can flatten its slope and raise the scores of weak matches. To vary
only the intercept, replace the preparation step above:

```python
prepared = reader.calibrate_shared_cue_contrast(train_ids, [rows, steps], cue)
# Or for explicit binary labels:
# prepared = reader.calibrate_shared_cue_match(ids, [n, steps], labels, cue)
```

Rust uses the same names. WASM exposes `calibrateSharedCueContrast` and
`calibrateSharedCueMatch` with the same arguments as their lagged variants.
Both methods fit the pooled curve first. They keep its slope and, for each
supported lag, minimize the **sum** of the local smoothed binary log losses
plus `(intercept - pooled_intercept)^2 / 2`. This pulls small groups toward
the pooled intercept without changing eligibility or the hard zero at no
match. It does not guarantee fewer false selections. Compare the probability
assigned to items on absent cues as well as correct top choices on aliases.

Fit the mass gain separately as above. Shared and independent fits use the
same inference path and checkpoint format: the bytes encode the fitted
coefficients, not the training recipe. Record the recipe separately.

With no local fits the pooled bytes are unchanged. Otherwise `STQBRO07`
wraps a curved reader (04, 05 or 06) with a little-endian u32 count
and sorted (u32 lag, f32 slope, f32 intercept) triples before the inner
header. One digest covers the entire payload. Nested wrappers, duplicate
or out-of-context lags and invalid coefficients are rejected.

### Separating alias supervision from harder negatives

The [matched cue example](../bindings/st-py/examples/binding_cue_contrasts.py)
crosses two changes at a fixed example count. For each canonical name supply
three reserved single-token IDs: another spelling of that name, a distant
nonmember, and a similar but **different** nonmember. Verify these relations
before looking at the probe answers. ID checks cannot establish identity or
semantic distance. In particular, never mine spelling variants as negatives.

Put `bindings/st-py/examples` on the Python path. Use a fresh, unlifted
reader. Have separate groups of people for fitting the head, calibrating
the head and offsets, learning cue presence, tuning the mass lift, and
testing. Only the cue changes within a comparison.

```python
import binding_cue_contrasts as study

# Two canonical names in the cue-calibration split. Substitute IDs from
# the model's vocabulary, distinct from all prompt and item IDs.
variants = {32: (90, 92, 94), 33: (91, 93, 95)}
fitted = {}
for cell, support, curves in study.calibrate(
        reader, cue_ids, [rows, steps], cue, variants, vocab):
    print(cell, support)
    if not curves:
        raise ValueError(f"{cell}: pooled fit is not supported")
    for recipe, curve in curves.items():
        fitted[cell, recipe] = curve.calibrate_adaptive_item_mass(
            mass_ids, mass_shape, mass_targets, cue)
```

The cells are `literal_far`, `literal_near`, `alias_far`, and `alias_near`.
Each uses one positive and one negative per prompt, in that order by
block. Both the pooled and shared-slope fits use the same Rust readout.
Record the fitted gains and mixes: independently fitting the lift can
change them. For the same comparison from Rust or WASM, `panels(...)`
yields the flat IDs, doubled shape and binary labels after each cell name.

Freeze all readers before opening a **new** probe split. Keep the same
row order and context in the two probe arrays. One asks about an alias,
the other about a near nonmember. Use the same nonmember target throughout.

```python
for key, model in fitted.items():
    yes, _ = model.forward(alias_prompts, probe_shape, cue)
    no, _ = model.forward(absent_prompts, probe_shape, cue)
    print(key, study.paired_score(yes, no, item_targets, absent_id, vocab))
```

`both` counts contexts where both exact targets win outright over the
whole vocabulary. A tie fails. Report `alias` and `absent` separately:
always boosting items or always declining them can make one look good.
Compare cells within a recipe and recipes within a cell, and recheck
after reversing the order of the facts. These are next-token decisions,
not evidence of long-form generation quality.

### Matching interchangeable facts

When two adjacent facts answer the same question in either order, use
both orders to estimate **whether the cue belongs to the prefix**. Do
not use this if order matters (chronology, corrections, priority), the
two blocks have different token lengths, or their boundaries are unknown.
The library checks indices, not semantic equivalence.

For example, consider ten tokens: two four-token records followed by a
name at position 8 and a verb. Configure a fresh readout **before**
calibrating cue presence and item lift. Use the same block layout across
the splits. A swap does not change the original reader.

```python
two = reader.with_cue_swap(start=0, span=4)
assert two.cue_swap == [0, 4]
curve = two.calibrate_cue_match(cue_ids, [n, 10], labels, 8)
active = curve.calibrate_adaptive_item_mass(mass_ids, [m, 10], targets, 8)
scores = active.cue_match_scores(ids, [batch, 10], 8)
logits, positions = active.forward(ids, [batch, 10], 8)
```

In Rust use `reader.with_cue_swap(0, 4)?` and inspect `cue_swap()`
(`Option<[usize; 2]>`). In WASM use `reader.withCueSwap(0, 4)`
and the read-only `cueSwap` property (`Uint32Array`). When disabled,
Python returns an empty list, WASM an empty array and Rust `None`.
Free the new WASM reader separately. The two spans must fit entirely
before the cue: `span > 0` and `start + 2 * span <= cue`.

The original and swapped contexts each give a raw squared positive Q
projection and its lag. Use the arithmetic mean **before** applying the
curve, and the smaller lag of the two winners for local overrides. If
either has no positive match, both the combined score and lag are zero.
This veto only suppresses the extra lift, not the decoder prediction.
Use explicit binary labels, not mined donors. Pooled, lagged and
shared-slope fits are supported; the lift must be cue-conditioned.

Only the match and its lag are symmetric. Position weights, item choice,
margin and base logits all come from the original order. Check actual
answer quality in both orders, not just match agreement. With an active
lift, even a cached read re-encodes the swapped input through the query
source layer. It does not modify the cache or run a second vocabulary
head. An unlifted reader still validates the layout but skips this extra
pass during prediction.

An enabled checkpoint prepends `STQBRO08`, then two little-endian u32s
(`start`, `span`), to the reader including any `STQBRO07` lag table.
The digest covers the entire payload. Nested swaps and unconditional
mass lifts are invalid. Disabled readers keep their previous bytes.

### Restricting the two witnesses

For aligned templates, use `reader.with_cue_swap_site(start, span, offset)`
(Rust / Python) or `reader.withCueSwapSite(start, span, offset)` (WASM)
**instead of** the unrestricted swap, before fitting the cue and lift.
For example, with two four-token records `[name, verb, item, stop]` and
the question at index 8, `(0, 4, 0)` compares the question only to slots
0 and 4. `(0, 4, 2)` uses slots 2 and 6. The offset is zero-based and
must be smaller than the span. Both complete records must precede the cue.
Check token boundaries yourself; this reader does not parse the fields.

Only the maximum positive projection is restricted, in **both** orders.
Attention and item prediction still see the entire input. Context can
carry a name to an item slot. Lags count tokens, not eligible sites;
zero still means no usable match. Inspect `cue_sites()` in Rust
(`Option<[usize; 2]>`), `cue_sites` in Python or `cueSites` in WASM
(empty when unrestricted). Refit calibration when changing sites.

Checkpoints with this restriction use `STQBRO09` followed by three
little-endian u32s (start, span, offset) instead of the `STQBRO08`
header. The remainder is unchanged. Earlier readers reject this format.

### Learning which field to read

Use a fresh, **unrestricted** swap with two or more fields per record.
Field order may vary across prompts, but both records of a prompt must
have the same schema and be safe to exchange. Supply one binary presence
label per prompt, at least four of each class (2..8192 rows for the
underlying cue fit). Do not supply field indices or item targets here.

```python
swap = reader.with_cue_swap(0, 4)
routed = swap.calibrate_cue_route(ids, [rows, steps], present, cue)
print(routed.cue_route_weight)  # learned zero is valid
ready = routed.calibrate_adaptive_item_mass(other_ids, other_shape, targets, cue)
lags = ready.cue_match_lags(probe_ids, probe_shape, cue)
# For this start=0, span=4 template only:
fields = [(cue - lag) % 4 if lag else None for lag in lags]
```

Rust uses the same method names (`cue_route_weight()` returns
`Option<f32>`). WASM uses `calibrateCueRoute(ids, batch, steps, labels, cue)`
and the read-only `cueRouteWeight` (undefined without a route). The static
`cue_sites` / `cueSites` list stays empty. For other templates use
`(cue - lag - start) % span` on nonzero lags.

For each offset, take the best positive squared Q projection over the
two records in each order. Average the two scores as in a fixed-site
swap; a missing match in either order excludes that field. Call this
score C. L is the strongest positive squared cosine between the **input
token embeddings** of the cue and the two tokens at this offset (zero for
a zero vector). The selector maximizes C + w L, with exact ties going to
the nearer witness. Only C goes into the pooled calibration curve, never
the sum. If no field survives, the cue contributes zero.

Fit w from [0, 1/64, 1/16, 1/4, 1, 4, 16] by maximizing the minimum
positive-label C minus the maximum negative-label C. Ties prefer smaller
w. The selected scores must still support an increasing pooled curve.
A single atypical row can affect this criterion. Use separate data for
mass fitting and for evaluation. This is a supervised field selector,
not a new decoder attention mask. It cannot change which item wins
within the lifted set except for rounding.

The two orders are encoded once each, not per field or weight. Even w=0
selects a common field across orders, unlike unrestricted swap. A routed
checkpoint uses `STQBRO10` followed by little-endian u32 start, span,
weight index, then the ordinary pooled curve reader. No examples are
serialized. Restore it with the matching blend and a trusted digest.

#### Which fields may count as evidence?

If each interchangeable record contains two people, an item and a
separator, let the marker decide *which person* without letting a strong
item projection answer a question about a person. Choose eligible offsets
from the schema, not from per-row answers, before fitting the cue curve:

```python
# [marker, A, B, item, stop, C, D, item, stop, alias, verb]
swap = reader.with_cue_swap(1, 4)
people = swap.calibrate_cue_route_fields(ids, [rows, 11], present, 9, [0, 1])
assert people.cue_route_fields == [0, 1]
# Continue mass and optional record calibration on separate rows.
ready = people.calibrate_adaptive_item_mass(other_ids, other_shape, targets, 9)
```

In Rust use `calibrate_cue_route_fields(&ids, [rows, 11], &present, 9, &[0, 1])`
and `cue_route_fields()`. WASM exposes
`swap.calibrateCueRouteFields(ids, rows, 11, present, 9, Uint32Array.of(0, 1))`
and the read-only `cueRouteFields`. Use 2 to 64 strictly increasing,
zero-based offsets within a record; they need not be adjacent. For one
fixed field use `with_cue_swap_site`. For unrestricted selection keep
`calibrate_cue_route`. Readers without an explicit candidate list report
an empty list, which is not valid input for this method.

The same offsets compete in every weight trial and at inference, including
cache reads. If none matches, no excluded field can fill in. This is not
an attention mask or a hard rejection rule: other tokens still influence
the hidden states and the base prediction. For record contrast the item
offset must be outside an explicit candidate list. A constrained route
serializes as `STQBRO17`, then little-endian u32 start, span, weight index,
count, sorted offsets, and the pooled reader; the ordinary `STQBRO10`
format is unchanged. Restore with a matching blend, not by editing a
fitted unrestricted checkpoint.

#### Can a change of instruction change the answer?

[binding_role_switch.py](../bindings/st-py/examples/binding_role_switch.py)
constructs two records `A B x .` and `B A y .` after an instruction token.
Both fields contain both names, so the best lexical match alone ties.
The first instruction asks for the item associated with the first
field, the second for the other field. A model needs to encode this
distinction; adding an arbitrary token does not teach it a role.

```python
# Run from bindings/st-py/examples. Use IDs appropriate for your model.
import binding_role_switch as roles

ids, gold = roles.prepare(range(8, 32), [418, 419], 128, 129,
                          [2, 3, 0, 1, 6, 7, 4, 5])
# ready is a reader fitted on separate names, with swap (1, 4).
logits, _ = ready.forward(ids, [96, roles.STEPS], roles.CUE)
print(roles.score(logits, gold, 421))  # vocabulary size in this example
```

Rows i and i+48 differ only at the instruction. `switched` requires
both unique full-vocabulary winners to be correct; `complete` requires
all four such pairs in a scene. Repeat with `exchange=True` to test
record order. Compare against the reader before mass calibration:
field selection can suppress a spurious item but cannot repair an
incorrect ordering between two items that receive the same lift.

#### Is the person present in the requested role?

[binding_role_presence.py](../bindings/st-py/examples/binding_role_presence.py)
uses four **different** people in `A B x . C D y .`. The query is a
separate alias for one of them. A marker selects the first or second
field. If the person is only in the other field, the correct answer
is the rejection token, not the item beside their name. Changing the
marker never changes the name, alias or lexical distance.

```python
import binding_role_presence as presence

# Illustrative token IDs; the model must already encode the alias mapping.
ids, gold = presence.prepare(range(8, 32), range(32, 56), [56, 57],
                             58, 59, [6, 7, 2, 3, 4, 5, 0, 1])
# Use a cue-conditioned reader fitted on separate people and the same pairs.
shape = [presence.ROWS, presence.STEPS]
logits, weights, lift, lags = ready.forward_with_cue(ids, shape, presence.CUE)
print(presence.score(logits, gold, vocab, reject=58))
```

Rust `forward_with_cue` returns the regular read plus effective lift
weights and lags. Python and WASM (`ready.forwardWithCue(ids, 192, 11, 9)`
with Uint32Array IDs) return logits, ordinary weights, effective cue
weights and lags in that order. This reuses the projections from the
prediction, without extra diagnostic passes. It requires an active
cue-conditioned lift. For this two-record layout with swap (1, 4), a
nonzero lag selects field `(9 - lag - 1) % 4`, **not** which record won.
A zero lag means no match; a weight is not a probability of correctness.

Rows i and i+96 differ only in the marker. `paired` counts both answers
right (out of 96); `complete` also requires both answers after reversing
the person fields (out of 48). Ties fail. A marker-blind predictor can
get half the rows right but cannot win a pair. Repeat with `exchange=True`
or `alternate=True` to change record order or item spelling independently.
Check the same groups across variants rather than adding up pass counts.

### Transferring odds between two records

When a common lift still promotes the **wrong** item, an optional
record contrast can change the relative odds of the two items actually
mentioned. This is a structured readout, not a way to discover a schema.
Use two interchangeable equal-length records. Each must name a distinct
known item (either member of a token pair) at the same offset.

```python
# Start with an active matched head and a calibrated fixed site or
# learned route. Fit the common lift first if desired. Here each
# record is [person, other_person, item, stop], starting at position 1.
ranked = ready.calibrate_record_contrast(
    fit_ids, [rows, 11], fit_targets, 9, item_offset=2
)
print(ranked.record_contrast_gain, ranked.record_item_offset)
z, weights = ranked.forward(new_ids, [1, 11], 9)
cached_z, cached_weights = ranked.cached(context, 9)
```

Use fresh matched calibration rows: adjacent prompts differ only at
the cue, with one answer from each of the two records. Never use test
labels. Rust has the same method and getters (call them as methods);
WASM uses `calibrateRecordContrast(ids, batch, steps, targets, cue, itemOffset)`,
`recordContrastGain` and `recordItemOffset`. No correction means gain
zero and no offset (None in Rust and Python, undefined in JS).

The swap lag identifies a **field**, not the winning record. In that
field compare both original token embeddings to the query token using
positive squared cosine. Multiply their signed difference by the
calibrated cue score (the excess factor for an active excess lift).
If this gives d, shift the left and right item logits by +g d/2 and
-g d/2, then subtract a shared log normalizer over just those four
tokens to preserve their total mass. Both aliases of an item receive
the same shift. Other logits, position weights and cache are untouched.
This follows the prior and any common lift, not another decoder pass.
The lift's `uses_cue_match` flag does not describe record contrast.

Fit g in [0,8] by token likelihood. Keep it only if both token and
matched assignment losses improve on the actual rounded logits;
otherwise return an unchanged reader. Fit the original common lift
before the contrast. Optional record mass feedback can follow it.
At inference a missing or duplicated item, a tie in lexical evidence,
a missing witness or a route to the item field leaves the original
read unchanged. A fixed site equal to the item field is invalid.
This mechanism can fail for opaque aliases or if input embedding
similarity is misleading. Check unseen names, both record orders and
rejections. Compare the same reader before and after the fit.

An active checkpoint adds `STQBRO11`, little-endian u32 item offset
and f32 gain before the existing swap checkpoint. The same trusted
digest and blend checks apply. No prompts or labels are stored.

### Learning when the corrected ranking warrants an answer

Record contrast conserves the total probability of the two mentioned
items. Even a perfect item ranking can therefore lose to a non-item
token. With **both** a cue-conditioned lift and record contrast active,
fit one last scalar on disjoint, representative examples:

```python
# Include targets inside the item set and outside it (e.g. "unknown").
# No adjacent pairing is needed at this step. Do not use the test set.
final = ranked.calibrate_record_mass(ids, [rows, steps], targets, cue)
print(final.record_mass_mix)  # 0 preserves the original read exactly
logits, positions = final.forward(probe_ids, probe_shape, cue)
cached_logits, cached_positions = final.cached(context, cue)
```

Rust uses the same method names (call `record_mass_mix()`). WASM uses
`calibrateRecordMass(ids, batch, steps, targets, cue)` and the read-only
`recordMassMix`. Save and restore the result like any other readout.

Let A and B be the common shifts computed on the unlifted logits
before and after record contrast. Both use the same top-two item
margin, response curve, cue factor and gain. With learned t in (0,1],
apply the contrast first, then shift every item token **once** by
`(1-t) A + t B`. Unlike `item_mass_mix`, t interpolates between two
stages, not two response curves. This can lower as well as raise the
common shift. No increase to the gain cap and no change to the head,
record gain or outside logits. Inference reuses the same decoder pass.

Calibration minimizes token NLL along this segment, guarding the
boundary against rounded ties. Compare actual f32 outputs against
the original lift-then-contrast order, using a second logit buffer
only during fitting. Keep the original reader unless mean NLL falls
by more than 1e-6 and winner sets remain unchanged on every non-item
target and every already-correct item row. This is a calibration
guard, not a held-out guarantee. Test near-miss rejections separately.
An accepted reader cannot fit this stage again. It adds `STQBRO12`
and one little-endian f32 mixing weight before the `STQBRO11`
checkpoint. Without an accepted mix, old checkpoints and the original
order of operations are unchanged.

### Calibrating the answer decision separately from the match

A correct item can still lose to an outside token. If the cue factor
`c` is small, no redistribution within the named records can exceed
the common lift cap times `c`. Do not change the match used to select
the source just to encourage an answer. Instead fit an optional response
stage on fresh examples of both members and nonmembers:

```python
# reader has a calibrated cue curve and active cue-conditioned item lift.
# Finish any record contrast and feedback fits first.
args = (cal_ids, [cal_rows, steps], cal_targets, cue)
candidate = reader.calibrate_cue_response(*args, "mobius")
control = reader.calibrate_cue_response(*args, "clipped_linear")
print(candidate.cue_response, candidate.cue_response_mix)
```

Both use one fitted scalar t. The answer lift uses
`(1-t)c + t f(c)`, where c is the usual cue factor **after** any excess
rule. The Mobius map doubles rapidity on a diameter:
`f(c) = 2c/(1+c*c)`. The comparison clips the tangent:
`f(c) = min(2c,1)`. Both preserve zero and one and the existing gain
bound. Neither changes cue matching, routing, position weights or the
evidence used for record contrast. `cue_match_scores` still reports the
original match; `cue_lift_weights` reports the effective factor as f32.

The solver uses the same guarded token NLL test as record feedback.
An accepted policy computes any relative transfer first, then adds a
single common shift. With zero record feedback the item margin still
comes from before transfer; the comparison includes the old path's
actual f32 rounding. No improvement means the original reader, byte for
byte, with no response kind and mix zero. Otherwise the companion adds
`STQBRO13`, one byte (1 Mobius or 2 clipped linear), and a positive
little-endian f32 mix at most one before the previous checkpoint.
Compare both arms to the same parent on withheld prompts. In particular,
include nearby wrong names: a stronger response can cause false answers.

Rust takes `QueryCueResponse::Mobius` or `QueryCueResponse::ClippedLinear`
as the last argument. WASM exposes `calibrateCueResponse(ids, batch,
steps, targets, cue, kind)`, `cueResponse` and `cueResponseMix`.

### Choosing a spelling without changing which item is likely

When two tokens name the same item, their combined probability can be
high even though neither token beats an outside answer. After fitting
record contrast (and any feedback or cue response), fit a final
within-pair preference on **fresh** prompts:

```python
# Include targets for both named items and non-item answers.
args = (cal_ids, [cal_rows, steps], cal_targets, cue)
copy = ranked.calibrate_record_aliases(*args, "mentioned")
fixed = ranked.calibrate_record_aliases(*args, "pair_first")
print(copy.record_alias_rule, copy.record_alias_gain)
```

For **each** of the two records, `mentioned` prefers the token written
at the fitted item offset. The control `pair_first` prefers the first
token of its declared pair, not the first record. Neither rule sees
the target at inference. For preferred/other logits `a, b`, add a
shared learned gain `g` to `a` and subtract
`logsumexp(a+g, b) - logsumexp(a, b)` from both. This preserves the
pair's mass up to f32 rounding; the implementation checks the two
probabilities relative to the old pair mass (L1 error at most 1e-5).
Other logits and position weights stay unchanged. Concentrating mass
can still change the winning token, including on an unseen rejection.
Compare item-level and exact-token accuracy separately, with both
spellings, both record orders and absent names.

Calibration requires two distinct known items on every row. Each
target must be one token of a named item or outside all declared pairs.
The fit minimizes conditional token loss for named items over
`0 <= g <= 8`, capping the gain to protect correct outside answers.
It accepts only a mean token NLL drop above 1e-6 after rounding, with
unchanged winner sets on outside rows and already-correct named rows.
Otherwise the original checkpoint is returned. A fitted gain is final:
the checkpoint prepends `STQBRO14`, one rule byte (1 mentioned, 2 pair
first) and a positive little-endian f32 gain. At inference, missing or
duplicate items skip this spelling step.

Rust takes `QueryRecordAlias::Mentioned` or `QueryRecordAlias::PairFirst`.
WASM exposes `calibrateRecordAliases(ids, batch, steps, targets, cue, rule)`,
`recordAliasRule` and `recordAliasGain`. An inactive rule is `None` in
Rust/Python or `undefined` in JS, with zero gain.

### Calibrating one explicit rejection token

When a reader selects the right item but often abstains, compare three
policies **from the same frozen parent**. This optional final fit needs
active cue-conditioned lift and record alias calibration. Use a fresh
split with two distinct known items in each row. Each target must be
a token of one of them or the designated rejection ID (outside every
pair). Do not use a generic stop token unless it really means rejection.

```python
args = (ids, [rows, steps], targets, cue, reject_id)
uniform = copy.calibrate_record_boundary(*args, "uniform")
radial = copy.calibrate_record_boundary(*args, "radial")
reverse = copy.calibrate_record_boundary(*args, "reverse")
print(radial.record_boundary_rule, radial.record_boundary_gain,
      radial.record_boundary_reject)
```

For these three one-sided rules, only the rejection logit changes:
subtract `g * c * f`, where
`0 < g <= 8` is fitted and `c` is the effective cue lift weight.
The uniform control uses `f = 1`. For radial, let A and B be squared
input embedding norms of the written and alternate tokens respectively.
Average `max(0, (B-A)/(B+A))` across the two records, taking 0 for
two zero vectors. Reverse exchanges A and B. This is a relative energy
feature, not a hyperbolic distance. Missing or duplicate items skip the
correction. Non-rejection logits (and their relative odds) stay fixed,
but their absolute probabilities can change, as can the winning token.

The solver balances the two classes in a binary logistic loss against
the strongest non-rejection logit. Only rows with nonzero signal supply
loss terms. A positive whose target is not the unique best alternative
cannot be rescued. It can still limit the gain, as can correct rejections:
reserve a quarter of those margins before rounding. Require support on
both sides, a balanced loss drop above 1e-6 and at least one newly
correct unique answer after f32 rounding. Otherwise the parent checkpoint
is unchanged, with zero gain and no rule or rejection ID. Check negative
recall and full-vocabulary NLL on fresh prompts: an overconfident
correction can hurt either, even when calibration improves.

Rust takes `QueryRecordBoundary::{Uniform, Radial, Reverse}`. WASM exposes
`calibrateRecordBoundary(ids, batch, steps, targets, cue, reject, rule)`,
`recordBoundaryRule`, `recordBoundaryGain` and `recordBoundaryReject`.
Accepted policies prepend `STQBRO15`, one rule byte (1 uniform, 2 radial,
3 reverse), a little-endian u32 rejection ID and little-endian f32 gain.

#### Learning when to increase rejection as well

A one-sided fit can gain exact answers but assign less probability
to **correct** rejections. Compare signed rules from the same
unmodified parent using the same mixed calibration rows:

```python
linear = copy.calibrate_record_boundary(*args, "signed_linear")
mobius = copy.calibrate_record_boundary(*args, "signed_mobius")
geometric = copy.calibrate_record_boundary(*args, "signed_geometric_mobius")
print(mobius.record_boundary_pivot, mobius.record_boundary_gain)
```

Let `a` and `b` be the mean effective cue weights of named and rejected
examples. The first two rules use `p = (a+b)/2`. For a cue weight `c`, subtract `g*c*h`
from the rejection logit alone. Use either Mobius subtraction on a
diameter, `h = (c-p)/(1-c*p)`, or its slope-matched linear control,
`h = clip((c-p)/(1-p*p), -1, 1)`. Below the midpoint rejection becomes
more likely; above it rejection becomes less likely. Zero evidence
still produces zero change. No labels are required at inference.

The solver minimizes the **mean full-vocabulary token NLL**, not
balanced top-two loss. Only the rejection logit moves, so its log odds
against the log-sum-exp of *all* other tokens suffice. The remaining
conditional loss is constant. The gain is bounded by 8 and constrained
to protect existing correct answers and rejections on calibration rows.
Retain the parent if cues fail to separate the class means in the
expected direction, either side lacks support, or the rounded result
fails to improve mean NLL by more than 1e-6 without worsening either
class mean. Unlike the original rules this need not change any winner.
Test both class losses and exact answers on fresh examples.

The opt-in `signed_geometric_mobius` uses the same Mobius response but
centers the **class means** at equal log distance, `p = sqrt(a*b)`. This
is not a geometric mean over individual prompts. Compute the product in
f64 and round the pivot to f32 before fitting the gain. Zero class means
do not get an artificial floor: the fit declines a zero pivot. The pivot
can be much smaller when rejected examples have tiny cue weights. This
can recover correct items behind rejection, but a different person with
a nearby alias can also get past the boundary. Never infer identity from
the cue alone. Keep separate hard negatives in validation.

Use Rust `QueryRecordBoundary::{SignedLinear, SignedMobius, SignedGeometricMobius}` with
`record_boundary_pivot()`; WASM exposes `recordBoundaryPivot`. Only
accepted signed rules have a pivot. Their checkpoint header is
`STQBRO16`, rule byte 4, 5 or 6 respectively, u32 rejection ID, f32
gain and f32 pivot strictly between zero and one (little-endian).
This replaces, rather than wraps, an `STQBRO15` header; neither kind
can be stacked on a fitted boundary.

[binding_alias_distance.py](../bindings/st-py/examples/binding_alias_distance.py)
varies only the queried alias within each item assignment. Pass disjoint
banks of 24 IDs ordered like the people, with distances checked in your
own embedding table. To separate rejection from ranking errors:

```python
import binding_alias_distance as aliases

for name, x, y in aliases.panels(names, banks, markers, reject, stop, pairs):
    logits, _ = geometric.forward(x, [192, 11], 9)
    failures = aliases.errors(logits, y, vocab, reject)
    print(name, len(failures["over_reject"]), len(failures["rank_miss"]))
```

`over_reject` requires the target to beat every non-rejection token.
Moving only rejection cannot fix a `rank_miss`. Ties with rejection are
reported separately. The panel helper assumes **in-record** aliases;
for outsiders verify ownership separately and pass explicit rejection
targets to `errors` instead.

### A second witness: direction of a spelling change

Two candidates can be equally close to a name while lying on opposite
sides of it. If the application has a trusted example for each name,
fit an optional residual **after** the rejection boundary. This assumes
other valid variants follow a similar direction. It does not infer a
person's identity from an arbitrary embedding.

```python
# Reader with fixed cue sites or explicitly restricted route fields.
# Use fresh calibration prompts, not the prompts used to fit the boundary.
refs = [12, 72, 18, 83]  # anchor 12 -> spelling 72; anchor 18 -> spelling 83
reader = mobius.calibrate_record_direction(ids, [rows, steps], targets, cue, refs)
print(reader.record_direction_gain, reader.record_direction_pairs)
logits, weights = reader.forward(query_ids, [batch, steps], cue)
```

Rust: `calibrate_record_direction(&ids, [rows, steps], &targets, cue, &refs)`.
WASM: `calibrateRecordDirection(ids, rows, steps, targets, cue, refs)` with
`Uint32Array` inputs and `recordDirectionGain`, `recordDirectionPairs` getters.
Supply 1 to 256 interleaved pairs in strictly increasing anchor order.
All IDs must be distinct, in vocabulary, and outside item and rejection
IDs. Calibration requires both named answers and rejections. If the
boundary itself declined to fit, fit no direction on that reader.

The pooled lag selects a field. In that field, compare the two original
tokens by the same positive squared cosine as record contrast. Only the
unique winner may supply a reference. Project unit reference and query
embeddings into the tangent plane at the unit anchor, obtaining `u,v`.
Subtract the following residual from the already adjusted rejection logit:

    gain * effective_cue_weight * 2 dot(u,v) / (dot(u,u) + dot(v,v))

Missing references, ties, absent cues, nonpositive anchor similarities
or either projected length at most f32 epsilon contribute zero. Agreement
lowers rejection; opposition raises it. No other logit changes. Only the
scalar gain is learned, with the same cap, two-class support, winner and
full-vocabulary loss checks as the signed boundary, now relative to its
frozen output. A declined fit keeps the original checkpoint, zero gain
and empty references. Ordinary and cached reads use the same correction.

Accepted checkpoints prepend `STQBRO18`, little-endian f32 gain, u32 pair
count and u32 reference pairs to the existing boundary. **The token IDs
are stored, not anonymized.** Exclude sensitive examples when sharing.
Check both unseen spellings and mismatched references; on a curved or
multimodal alias distribution a single example can point the wrong way.

### Sharing the rejection budget

The additive correction has its own budget. If the boundary already
lowered rejection by 8, even the strongest contrary reference can only
cancel that change. To let the reference reverse the decision without
doubling the maximum adjustment, fit the **fused** alternative from the
same frozen boundary, not from an already directional reader:

```python
additive = mobius.calibrate_record_direction(ids, [rows, steps], targets, cue, refs)
joint = mobius.calibrate_fused_record_direction(ids, [rows, steps], targets, cue, refs)
if joint.uses_fused_record_direction:
    print(joint.record_direction_gain)
```

Rust uses the same method names (including `uses_fused_record_direction()`).
WASM exposes `calibrateFusedRecordDirection` and the read-only boolean
`usesFusedRecordDirection`. The inputs, calibration guards, cached reads
and reference privacy requirements are the same as for additive fitting.
The checkpoint marker is `STQBRO19` instead of `STQBRO18`, with identical
field layout. Declining a fit preserves the parent bytes and reports false.

Let `z` be the rejection logit before the boundary, `p` its rounded result,
and `s` the signed tangent agreement times effective cue weight. For fitted
gain `g` in [0,8], the fused logit is, up to float rounding:

    t = g * abs(s) / 8
    result = (1 - t) * p + t * (z - 8 * sign(s))

Missing evidence leaves the parent alone. A fully agreeing reference
cannot reinforce an already saturated decision beyond its budget. Strong
opposition can move rejection to the other side of the original logit.
This is a bound relative to `z`, not relative to the parent or a bound on
earlier item-mass adjustments. The optimizer still fits a single scalar
against full-vocabulary NLL. A bad reference at inference time can now
reverse a good decision: include unrelated references and held-out names
in validation, not just aliases drawn from the calibration distribution.

### When two references disagree

If two trusted variants are available per anchor, fit **consensus** from
the same frozen boundary. This uses the fused budget, not two gains.

```python
# Flat triples: anchor, first reference, second reference.
triples = [alice, alice_variant_a, alice_variant_b, bob, bob_variant_a, bob_variant_b]
reader = mobius.calibrate_consensus_record_direction(ids, [rows, steps], targets, cue, triples)
if reader.record_direction_triples:
    print(reader.record_direction_gain, reader.record_direction_triples)
```

Supply 1 to 256 groups in strictly increasing anchor ID order. All IDs
must be distinct, in vocabulary and outside the item pairs and rejection.
The two references are interchangeable. Rust uses the same names as Python
with getter methods. WASM exposes `calibrateConsensusRecordDirection(ids,
rows, steps, targets, cue, triples)` with `Uint32Array` inputs and
`recordDirectionTriples`. A fitted consensus reader reports fused mode,
returns **empty pairs** and saves `STQBRO20`, little-endian f32 gain, u32
group count and u32 triples (lower reference ID first), then the parent.
These IDs are not anonymized. Older modes return empty triples. A declined
fit retains the original boundary without a direction.

Use the tangent agreement above for both reference-to-query scores `a,b`
and for the agreement `h` between references at the same anchor. If
`h <= 0` or the query scores lack a shared nonzero sign, use the parent
unchanged. Otherwise substitute the following into the fused formula:

    s = effective_cue_weight * h * sign(a) * min(abs(a), abs(b))

Falling back is **not** a rejection: it also preserves the parent's false
acceptances. Two variants with the same error can still reinforce it.
Distinct token IDs do not imply independent evidence. Check each single
reversal and joint reversals separately on held-out anchors.

### Learning which source to use

When two sources disagree, a third input can break the symmetry: separate
anchors with independently labeled examples of a valid variant and a
lookalike. The resolver is optional. Run it on a boundary **before** fitting
any directional correction:

```python
# Flat arrays sorted by anchor. Include both support and deployment anchors
# in sources, but only independently labeled support anchors in contrasts.
# sources:   [anchor, ref_a, source_a, ref_b, source_b, ...]
# contrasts: [anchor, known_alias, known_outsider, ...]
pairs = mobius.resolve_record_directions(sources, contrasts)
reader = mobius
if pairs:
    reader = mobius.calibrate_fused_record_direction(ids, [rows, steps], targets, cue, pairs)
```

Rust: `resolve_record_directions(&sources, &contrasts)?`. WASM:
`resolveRecordDirections(sources, contrasts)` uses `Uint32Array` inputs
and output. Each array has 1 to 256 groups with strictly increasing
anchor IDs. A contrast must refer to an anchor in the source list.
Except for that join, token IDs must be disjoint, in vocabulary, outside
the item pairs and rejection. Source IDs are distinct within each pair
and are opaque u32 metadata, not indices into the vocabulary.

Each unordered pair of sources is judged separately. Require at least
three distinct support anchors for that pair. At **every** one, the
same source must have tangent agreement at least 0.5 with the known
alias and at most -0.5 with the outsider. The rival must satisfy the
reverse bounds. One weak, ambiguous or dissenting example vetoes the
whole pair. There is no transitive or global trust ranking.

The result contains only supported non-contrast anchors and their chosen
references, in anchor order. Omitted anchors keep the boundary; an empty
result is not a request to choose the first source. Keep support, gain
calibration and evaluation people separate. This function sees no prompt
labels and cannot enforce the latter split. It selects a reference even
when both agree; it does not authenticate metadata or detect a source
changing behavior. Check swapped provenance and common errors before use.
An accepted fused checkpoint stores selected token IDs as usual, not
source IDs or contrasts. Keep the provenance separately for auditing.

### Comparing source votes

The original resolver still uses `strong_tangent`. To vary **only** the
support decision, Rust accepts a `QuerySourceRule` as the third argument
to `resolve_record_directions_with_rule`. Python accepts its name; WASM
uses `resolveRecordDirectionsWithRule(sources, contrasts, rule)`. Inputs
and output have the same layout as above. No metric is silently selected
for an unknown name.

```python
for rule in ("strong_tangent", "paired_cosine", "chord_cosine", "tangent_cosine"):
    pairs = mobius.resolve_record_directions_with_rule(sources, contrasts, rule)
    print(rule, len(pairs) // 2)  # coverage, not accuracy
```

For each candidate compute its score against the positive spelling minus
its score against the negative. Except for the two special rules below,
one gap must exceed f32 epsilon and the other must be below its negative.
Otherwise the anchor does not support a winner. Scores use unit vectors
`r` (candidate), `x` (labeled spelling) and `o` (anchor).

| Rule | Score or decision |
|---|---|
| `cosine` | Dot product of `r` and `x`. |
| `chord_cosine` | Cosine of `r-o` and `x-o`. |
| `tangent_cosine` | Cosine of `u = r - dot(o,r) o` and `v = x - dot(o,x) o`. |
| `tangent_agreement` | `2 dot(u,v) / (dot(u,u) + dot(v,v))`; also penalizes unequal tangent lengths. |
| `paired_cosine` | Special: larger raw cosine gap wins if the gaps differ by more than f32 epsilon, even if they have the same sign. |
| `strong_tangent` | Special: the original four signed agreement bounds, not a gap test. |

All rules require positive anchor similarities and tangent lengths above
f32 epsilon, including the raw cosine controls. Three or more distinct
anchors and unanimity are still required. Test both coverage and mistakes:
near-orthogonal references can give tiny but consistent preferences. A
common error across all support labels can reverse an entire source choice.
These rules do not change the correction used at inference. Identical
selected pairs on the same frozen parent and calibration rows need only
one gain fit. Keep a copy of the selection rule with the training records.

### Bounded drift of support directions

Use `resolve_record_directions_with_drift(sources, contrasts, max_turn)`
in Rust or Python, or `resolveRecordDirectionsWithDrift` in WASM. This
opt-in selector compares tangent cosines only. Pass a finite angle in
radians from 0 to pi. Zero gives exactly the `tangent_cosine` decision;
it is **not** the default `strong_tangent` rule.

```python
# Example only: allow 0.002 radians of relative motion per comparison.
pairs = mobius.resolve_record_directions_with_drift(sources, contrasts, 0.002)
reader = (mobius.calibrate_fused_record_direction(ids, shape, targets, cue, pairs)
          if pairs else mobius)
```

Bound the change in angle **between projected, normalized directions**
for each reference and labeled spelling, not the original embeddings.
For a fixed anchor, if both directions can each rotate by 0.001 radians,
budget 0.002. Set the budget from a separate calibration set or a known
perturbation, never from test answers.

For a current angle `a` and budget `d`, the score interval is
`[cos(min(pi, a+d)), cos(max(0, a-d))]`. Both candidates must prefer
opposite labels even comparing the preferred label's lower endpoint to
the other label's upper endpoint, with the same strict f32 epsilon gap.
This is conservative when motions are correlated. Every support anchor
must still agree. The guarantee is conditional on valid tangents and the
angle bounds; it does not detect swapped labels, mistaken source IDs or
larger shifts. Selection and its budget are not recorded in the reader:
save them with the calibration metadata.

### Local agreement when no source wins

Only if **both references are admissible** for each deployment anchor,
you can opt into a shared fit instead of dropping every uncertain pair:

```python
reader = mobius.calibrate_guarded_record_direction(
    ids, [rows, steps], targets, cue, sources, contrasts, max_turn=0.008
)
print(reader.record_direction_gain)
print(reader.record_direction_pairs)    # one selected reference per anchor
print(reader.record_direction_triples)  # two references per remaining eligible anchor
```

Rust takes the same arguments (slices and an f64 angle); WASM uses
`calibrateGuardedRecordDirection(ids, rows, steps, targets, cue, sources, contrasts, max_turn)`.
Use the source tables above and separate support, calibration and evaluation
anchors. The caller must enforce those splits. No old resolver changes.

Each unordered source pair still needs at least three support anchors:

- All select the same source under the drift guard: use its reference.
- All are inconclusive with viable tangents and distinguishable labels:
  use local consensus. A query gets no correction unless the references
  have positive mutual tangent agreement and agree in sign on this query.
  Their mutual agreement scales the weaker magnitude.
- Otherwise omit that source pair. An inconclusive vote mixed with a
  decisive one is not unanimous. No comparison transfers across pairs.

The fit errors if no deployment anchor qualifies. A fit without a useful
gain returns the parent. Both sections share one gain and the same fused
budget. The checkpoint stores reference token IDs, not provenance or the
angle. Mixed checkpoints (`STQBRO21`) require a reader supporting both
sections. Pure selections and pure consensus keep their existing formats.
Agreement is not authentication: two references can agree on the wrong
answer. Do not treat a larger angle budget as a stricter rejection rule
here: it can switch a selected source to local agreement.

### Restricting local agreement by distance

Two references may drift together. When known aliases represent the
expected range of distances, opt into
`calibrate_nearby_record_direction` (WASM: `calibrateNearbyRecordDirection`)
with exactly the same arguments as the guarded fit above.

For each unordered source pair, Rust takes the **lower median** of the
angles from support anchors to their known positive aliases. Both local
references must be within that angle of their own anchor, including
equality. The comparison uses squared sine on the forward hemisphere;
opposite, absent or unresolved tangents are ineligible. Only local
triples are filtered. A unanimous single-source decision is unchanged.
No eligible anchor still means a fit error, not a successful no-op.

This is a fixed selection before fitting the gain. Inspect
`record_direction_triples` for retained IDs. Save the choice of method
and support tables separately: existing checkpoint formats replay the
selection, not its rationale. A nearby impostor can still pass, and a
distant legitimate alias can lose its correction. Keep the unfiltered
fit as a control.

### Transferring an alias direction from neighboring people

If aliases for similar anchors tend to point in similar directions,
try a different filter instead of the median distance cutoff:

```python
reader = mobius.calibrate_transported_record_direction(
    ids, [rows, steps], targets, cue, sources, contrasts, max_turn=0.008
)
print(reader.record_direction_triples)
```

Rust takes the same arguments; WASM calls
`calibrateTransportedRecordDirection(ids, rows, steps, targets, cue, sources, contrasts, max_turn)`.
As for the guarded fit, only unanimously inconclusive source pairs
can use local consensus. For each such deployment anchor, Rust:

1. Selects the three nearest support anchors of that source pair by
   strictly positive embedding cosine. Include ties within one f32 epsilon
   of the third score. Fewer than three means omit this anchor.
2. Moves each neighbor's unit tangent directions for its known alias and
   outsider onto the deployment tangent plane. For unit anchors s and x,
   spherical parallel transport of a tangent v from s to x is
   `v - (v.x) (s+x) / (1+s.x)`. This uses the unit embedding sphere,
   regardless of the attention score geometry.
3. Keeps the triple only if **each** reference prefers the alias over the
   outsider for **every** selected neighbor under the same angular guard.
   The usual query-time consensus check and shared gain fit still apply.

Single-source decisions are unchanged. No survivors at all is a fit
error. The reader stores the chosen reference IDs, not the neighbors;
save calibration provenance separately. Keep support labels disjoint
from calibration and evaluation. Compare with the guarded and nearby
fits: an inconsistent neighborhood can suppress good references, and a
coherently mislabeled one can pass bad references. This is not identity
verification.

### Reading the query directly

When both available aliases might be wrong, selecting or dropping those
aliases may not be enough. Fit a separate reader on the same frozen
boundary. This method needs no candidate references for the deployment
anchors. Supply **one coherent bank** of labeled examples instead.

```python
field = mobius.calibrate_record_query_field(
    ids, [rows, steps], targets, cue, anchors, contrasts, 0.008, "parallel"
)
print(field.record_query_field_rule, field.record_direction_gain)
```

In Rust use `QueryFieldRule::Parallel` or `QueryFieldRule::Ambient`.
WASM exposes `calibrateRecordQueryField(ids, rows, steps, targets, cue,
anchors, contrasts, max_turn, rule)` with Uint32Array inputs. Use
`"ambient"` as a control that compares directions without moving them.

- Provide 1..256 sorted deployment token IDs and 3..256 flat triples of
  (support anchor, known alias, outsider), sorted by support anchor. All
  IDs across both tables must be unique and outside the item and reject
  tokens. Use independent support examples and separate calibration and
  evaluation prompts. Deployment includes the anchors needed by both.
- Each matched anchor uses the same three-nearest plus ties convention as
  above. Compare the **query** tangent with each neighbor's two label
  directions. Require unanimous preference under the angular guard. A
  missing match, insufficient neighborhood, unresolved query tangent,
  tie or disagreement leaves the frozen boundary unchanged.
- The signed evidence is the weakest half difference of alias and outsider
  cosines times the existing cue weight. This feeds the same single-gain
  fit and shared logit budget. It can favor rejection even if no reference
  would have been accepted. A fit without a safe gain returns the parent.

The `STQBRO22` checkpoint records deployment and labeled support IDs,
the rule, turn bound in radians, and gain. Do not share private examples
in a reader. Neighborhoods are rebuilt on restore, not searched per query.
Inspect `record_query_field_anchors`, `record_query_field_contrasts`,
`record_query_field_rule`, and `record_query_field_max_turn` (camelCase
in WASM). Pair/triple getters remain empty for this mode. This is a local
orientation assumption, not a way to verify identities.

### Fill missing references without overriding a veto

If you already have trusted references for some people, keep them. Fit a
field **separately on the same frozen boundary**. Compose the two resulting
readers, not their logits:

```python
# references is a fitted fused, consensus or mixed reference reader.
# field is the result of calibrate_record_query_field above.
if field.record_query_field_rule is not None:
    reader = references.with_record_query_fallback(field)
    print(reader.record_direction_gain, reader.record_query_fallback_gain)
```

Rust uses `references.with_record_query_fallback(&field)?`; WASM uses
`references.withRecordQueryFallback(field)` and `recordQueryFallbackGain`.
The primary reader must have a positive fused reference gain. A calibration
that returned its unchanged parent is not a fitted reader. A field must add
at least one deployment key outside the primary table. The two tables may
share deployment keys, but not references or support labels.

Only the matched anchor decides which table is used. Even when the primary
references disagree or yield zero evidence, their key prevents fallback.
If the key is missing, the field may still abstain. No second decoder pass,
extra training, label lookup from the answer, or sum of two corrections is
involved. The fallback can change a previously correct answer **on an
uncovered key**; evaluate that subset separately before deployment.

The `STQBRO23` checkpoint holds one field, one reference table and one
shared parent. Pair/triple getters refer to the primary; field getters to
the secondary. The fallback gain is absent on older readers and on a
standalone field. The composition is immutable and cannot be stacked.

### Keeping full-prefix reads within client budgets

For **inference only**, ask the reader for a batch size first. This
checks the decoder and binding scan shape limits of the current build
without running a decoder or inspecting inputs. It does not reserve
memory or validate token contents. A single inadmissible row is an
error. Native and WASM limits can differ even with identical pins.

```python
chunk = candidate.read_batch_size(rows, steps, cue)
for start in range(0, rows, chunk):
    stop = min(rows, start + chunk)
    batch = ids[start * steps:stop * steps]
    logits, positions = candidate.forward(batch, [stop - start, steps], cue)
    # Consume this slice before the next forward.
```

Rust uses `read_batch_size(rows, steps, cue)?`. In WASM use
`readBatchSize(rows, steps, cue)`, pass a Uint32Array slice and free
each returned read after consuming it. For cross-client comparisons
use a common chunk size no larger than either result. Do not fit one
reader per chunk: fitting, cue mining and matched groups are not
row-independent.

### Balancing directions at a fixed example count

Position balance is not direction balance. A variant of a name can move
closer to or farther from the *other* name in the same context. A set of
substitutions can cover both positions yet contain only closer variants.
Choose a representation and metric before constructing the split. For
example, compare the token embedding distances to the other name before
and after substitution. This is not a measurement of contextual Q.

The [contrast example](../bindings/st-py/examples/binding_cue_contrasts.py)
accepts two calibration rows per name, each with the same partner. Supply
four reserved IDs per name, in order: **alias toward, alias away,
nonmember toward, nonmember away**. Check semantics independently and
match the displacement from the original within each class. Do not infer
identity from distance. Use a separate name split for evaluation.

```python
import binding_cue_contrasts as study

# Illustrative IDs. The queried names in these four rows are 32, 33, 32, 33.
variants = {32: (90, 91, 92, 93), 33: (94, 95, 96, 97)}
panels = study.direction_panels(
    cue_ids, [4, steps], cue, variants, vocab,
    within=[0, 1, 1, 0], away_names=[33], item_ids=reader.pairs,
)
fitted = {}
for name, x, shape, labels in panels:
    # reader can be a fresh cue-swap reader for interchangeable facts.
    prepared = reader.calibrate_cue_match(x, shape, labels, cue)
    fitted[name] = prepared.calibrate_adaptive_item_mass(
        mass_ids, mass_shape, mass_targets, cue)
```

Each condition uses one positive and one negative per source row. Only
the cue ID changes. `within` marks the one row per name to take the away
variant. `away_names` picks exactly half the names for a separate control.
Check balance across positions, partners and assignments yourself; the
helper validates IDs and counts, not prompt semantics.

- `toward`, `alias_only`, `negative_only`, `both` cross whether to mix
  directions for each class. `reversed` complements the within-name mask.
- `between` and `complement` balance directions across names without
  increasing the number of distinct substitutes per name. `away` tests
  the opposite one-sided condition.

Freeze the fits before testing. For each, pass two tuples of flat logit
arrays to `study.paired_order_score((yes, no), (yes_swapped, no_swapped),
item_targets, absent_id, vocab)`. Exchange only the facts, not the
questions, row order or targets. `stable` counts rows where **all four**
strict predictions are right. Equal hit counts in two orders can hide
completely different successes; inspect `lost` and `gained` too.
