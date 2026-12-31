# Language Waves in Causal Attention

This is a **source-build** API. It is not in the signed 0.4.35 candidate.
The CPU and WebAssembly clients share the Rust decoder and optimizer. Neither
the model nor the text dictionary is downloaded. No Torch or NumPy is needed.

## Start at Zero

Use a supported [native GPT-2 decoder](native-causal-lm.md) as `model`.
These tiny example IDs are arbitrary; replace them **and** the fixed dictionary
with entries from your own vocabulary. They are not a tokenizer. Do not assign
a token a different meaning based on a later answer. The first update changes
only the geometric coefficients, the second enables QKV AdamW as well.

```python
import json
import spiraltorch as st

config = {
    "curvature": -1.0, "temperature": 0.55, "window": 3,
    "frame": [2, 2, 2],
    "active": [True, True, True],
    "symbols": [
        {"id": 1, "text": "a", "index": [0, 0, 0]},
        {"id": 2, "text": "b", "index": [0, 1, 0]},
        {"id": 3, "text": "ab", "index": [1, 0, 1]},
    ],
}
qkv = st.NativeCausalLmQkvAdamW(model, 0)
wave = st.NativeCausalLmWaveAttention(qkv, json.dumps(config))
prompt = [1, 2, 3]
before = wave.logits_f32le(prompt, [1, len(prompt)])
window = prompt + [4]
labels = [-100, -100, -100, 4]
g = wave.gradients(window, [1, 4], labels=labels)
assert g["target_tokens"] == 1
step = wave.step_windows(window, [1, 4], labels=labels,
                         geometry_rate=0.25, qkv_rate=0.0)
assert (step["geometry_steps"], step["qkv_steps"]) == (1, 0)
wave.step_windows(window, [1, 4], labels=labels,
                  geometry_rate=0.25, qkv_rate=0.001)
payload, pin = wave.checkpoint_with_id()
resume = st.NativeCausalLmWaveAttention.from_bytes(model, payload, pin)
assert resume.logits_f32le(prompt, [1, 3]) == wave.logits_f32le(prompt, [1, 3])
```

The constructor forks the QKV optimizer, including its moments, and leaves
the source unchanged. The dictionary needs the **context** IDs only. The final
target, 4, is never fed to the encoder here. Windows are row-major; labels
are unshifted. Masking a label changes the loss, not the available history.
Use `last_only=False` for all positions. `logits_f32le` on a learner computes
the full prefix. For incremental inference use the **wave** context below,
not the underlying QKV projection: a plain cache has no wave history.

## Continue a Learned Prefix

The context freezes the deployed QKV matrix, adapters, wave coefficients
and dictionary. Continue one branch without changing the others:

```python
prefix = resume.prefill([1, 2], max_cache_values=1 << 24)
assert isinstance(prefix, st.NativeCausalLmWaveContext)
assert prefix.serving_id == resume.serving_id
branch = prefix.with_suffix([3])
assert branch.token_ids == [1, 2, 3] and prefix.token_ids == [1, 2]
assert branch.logits_f32le() == resume.logits_f32le([1, 2, 3], [1, 3])
prefix.append(3)  # advance in place only after a successful decode
assert branch.logits_f32le() == prefix.logits_f32le()
```

Only the new queries need new pair scores. Each still compares with all
visible keys. With the wave or product channel enabled, the encoder checks
the **expanded** text of the entire prefix and suffix against the 1 MiB
UTF-8 budget, but runs the Fourier transform only for the suffix. An
index-only field still checks every ID and the dictionary size, not the
expanded text size. Branching copies history and reuses old coordinates;
this is not constant time per token.
The history budget counts f32 values, not bytes: in addition to the native
decoder cache, a wave or product channel costs `2 * window` values per
position. An index-only field stores no wave coordinates. The budget excludes
the frozen model, dictionary, token IDs, output logits and temporary buffers.
It is a per-branch limit, not a cap on all branches combined.

`serving_id` identifies the forward map, not the training checkpoint:
optimizer moments and update clocks are not part of this ID. Read the
snapshot's `geometry_steps` and `qkv_steps` separately. After training,
existing branches stay on their original snapshot. Call `prefill` again
for the new weights. To resume training use the learner checkpoint, not a
context. All appended IDs need dictionary entries, even if they were
previously used only as labels.

## What Changes

Each prefix ends at one dictionary piece. Its last `window` Unicode scalar
values feed `LanguageWaveEncoder.encode_causal_pieces`. Rows reset at batch
boundaries. The left pad is zero signal, not the character U+0000.
The Z index of a piece is its fixed `[band, sheet, echo]` inside `frame`.
For a visible query-slot pair the three features are:

1. `W = sech^2(sqrt(-curvature) * d / 2)`, where d is the chart distance
   between the two encoded prefixes.
2. `I`, the existing Z-RBA product kernel on the two indices with its default metric.
3. `W * I`, an independent interaction column.

The dot product with a head's three weights is added to its attention scores
at the chosen layer before softmax. Lag changes the key source, not the slot.
Set an `active` flag to false to remove **that column** from both passes.
To remove all effects of text, disable both W and the interaction. Optional
`coefficients` are ordered by head then column. Disabled entries must be zero;
each head lies inside the open ball. All-zero coefficients start at the
unmodified QKV scores, not necessarily zero coefficient gradients.

One backward pass differentiates the score features and the QKV matrix.
The encoder, index table, all other weights and any attached adapters are
fixed. `AmegaHypergrad` accumulates the actual coefficient VJP, not another
encoding of the loss. It applies the existing per-coordinate update with
boundary projection and a fresh neutral tape per accepted step. This is
not an exponential map. Zero rate freezes the corresponding optimizer and
clock. Both candidates must pass validation before they can commit.
`atlas_volume` counts guarded elements, not allocated memory or accuracy.

Dictionary: up to 65,536 distinct in-vocabulary IDs, nonempty pieces,
1 MiB total UTF-8, 8 MiB configuration JSON. The window is 1 to 64.
Expanded wave text, DFT work, pair distances, atlas volume and model context
have separate limits. The distance budget uses a conservative rectangle
(new queries by all keys), not the smaller causal triangle. A whole prefill
can exceed that estimate when appending the same tokens in groups fits.
Oversized requests fail instead of truncating.

## Edit One Pair, Watch Another

Use one prefix and two different vocabulary IDs. The indexed objective is
`softplus(logit[rival] - logit[target])`, not full-vocabulary CE. The decoder
still computes all final logits; only the two indicated output columns seed
the vocabulary pullback. Neither candidate is appended. The QKV and geometry
optimizer, clocks, checkpoint and all validation are shared with window
training. The read-only probe and gradient call do not change either clock.
Use built-in Python floats or ints for controls, coefficients and timestamps.
The binary loss and rival mass are strictly positive for finite logits.
If they round to zero, the indexed step fails without advancing either clock.

```python
# Continue with the restored learner above. ID 5 is a rival, not an input.
route = st.telemetry.AtlasRoute()
def snapshot(ids, target, rival):
    return resume.probe_atlas(ids, target, rival)

control = prompt[::-1]
edited = snapshot(prompt, 4, 5)
held = snapshot(control, 5, 4)
route.push_bounded(edited.to_frame(1.0), 2)
grad = resume.indexed_gradients(prompt, 4, 5)
receipt = resume.step_indexed(prompt, 4, 5, geometry_rate=2.0, qkv_rate=0.0)
assert receipt["contrast"] == grad["contrast"]  # measured BEFORE the update
updated = snapshot(prompt, 4, 5)
untouched = snapshot(control, 5, 4)
route.push_bounded(updated.to_frame(2.0), 2)
for label, a, b in [("edit", edited, updated), ("control", held, untouched)]:
    first, last = [json.loads(p.report_json()) for p in (a, b)]
    # Only geometry moved. Removing all bias must give the same answer.
    assert first["arms"][0] == last["arms"][0]
    for phase, report in [("before", first), ("after", last)]:
        arm = report["arms"][-1]
        print(label, phase, arm["contrast"]["target_minus_alternative"],
              arm["target_nll"], report["margin_contributions"])
```

A positive margin favors the chosen ID over the rival. The control is not
trained on, but its margin can still change. Check it independently. A small
update can also leave every visible f32 logit unchanged. A better
binary margin does not imply a lower full-vocabulary negative log-likelihood
or a better greedy prediction.

`arms` contains every subset of the enabled columns in order of increasing
mask: W = 1, I = 2, interaction = 4. The interaction can act alone. Mask zero
is **the current learner without score bias**, not necessarily the initial
model. The last arm is the deployed configuration. `margin_from_zero`
and `fisher_rao_from_zero` compare against that first arm, respectively in
logit gap and on the full next-token distribution. `margin_contributions`
averages each column's marginal gap change over the six orders of enabling
the columns. Disabled columns get zero. This attributes one prediction at
fixed weights, not the effect of training each ablation separately.

The JSON report retains all arms, including candidate IDs. The native
`st.telemetry.AtlasFrame` excludes IDs. Its note has the layer, step counters
and mask. The metrics contain just the deployed arm's
measurements and three contributions as f32. Choose distinct f32 times
at least `2**-23`; timestamps below the floor would alias in the Atlas.
The model's pair budget includes the shared prefix once and the remaining
layers once per arm. The logit budget counts all arms. Probing also caps
the vocabulary at 1,048,576 entries.

## What Changed on the Last Words?

Compare a full-prompt intervention with one that holds earlier K/V fixed:

```python
history = resume.prefill([1, 2])
whole = json.loads(resume.probe_atlas([1, 2, 3], 4, 5).report_json())
probe = history.probe_suffix_atlas([3], 4, 5)
local = json.loads(probe.report_json())
assert local["fixed_prefix"] == {"tokens": 2, "serving_id": resume.serving_id}
assert local["arms"][-1]["contrast"] == whole["arms"][-1]["contrast"]
assert history.token_ids == [1, 2]
print(whole["margin_contributions"], local["margin_contributions"])
```

In Rust use `context.probe_suffix_atlas(&[3], 4, 5)?`; in WASM use
`context.probeSuffixAtlas(Uint32Array.of(3), 4, 5)`. The suffix must be
nonempty. Neither candidate is appended. The probe leaves the cache and
training state untouched. It reads the **snapshot**, even after the learner
has moved; compare with the whole prompt only at the same serving ID.

The last arm is the ordinary continuation. Mask zero removes scores only
from the **new query rows**, including their attention to old keys. Later
blocks may already carry effects of the original scores in their cached
values. That is why the two zero arms, and thus their relative margins,
can differ. Subtracting these attributions is not an isolated causal
estimate of a past word's effect.

The suffix atlas shares the new feature rows across arms and charges every
arm for all decoder layers on the new queries. It never needs a square
score matrix for the old prefix. It reports its own
`wave_attention_suffix` metrics and a note with prefix length and serving
ID, not token IDs. The full-prompt report has no `fixed_prefix` field.

Try [the two-block memory example](../../bindings/st-py/examples/native_wave_history.py):

```bash
python bindings/st-py/examples/native_wave_history.py
```

Block 0 writes a signed value and block 1 reads it. One geometry step at
fixed QKV changes the balanced question's answer from 7 to 6. The whole
margin changes by about +0.657, but toggling only the last row has zero
effect. With the very same query embedding and a different Z index, the
whole effect stays positive (about +0.211) while the last-row effect is
negative (about -0.446). The example checks the balanced case against
a scalar derivation, independent of the attention and wave implementations.
The two prefix waves deliberately coincide, so index and interaction are
indistinguishable there. This is a mechanism check, not an accuracy claim.

## Try a Head-Scoped Edit

From a source checkout with its native Python extension, run
[`python bindings/st-py/examples/native_wave_head_edit.py`](../../bindings/st-py/examples/native_wave_head_edit.py).
It builds an eight-token, two-head decoder entirely in memory. Both heads
carry values for the edit. Only head 1 carries values for the control. This
is a deliberately constructed interference case, not an accuracy benchmark.

```python
# In the example, these prompts start with greedy choices [7, 7].
wave = learner()
decision = wave.step_guarded_indexed(
    [1, 2, 5], 6, 7,       # increase 6 relative to 7
    [3, 4, 5], 7, 6,       # retain 7 relative to 6
    heads=[0], geometry_rate=0.25,
)
print(decision["accepted"], scores(wave))
```

With the same starting weights, one unrestricted geometry step changes both
answers to 6. The guard rejects that proposal. Selecting head 0 alone
changes just the first answer to 6 and leaves **every** control logit
unchanged. Selecting head 1 alone also fails the guard. These are separate
calls from identical initial states, not automatic search or a retry loop.

- The edit provides the binary gradient. The control provides **no gradient**.
  Head IDs must be strictly increasing and nonempty. Only those coefficient
  rows enter the AmegaHypergrad tape. QKV weights, moments and clock stay put.
- A candidate must strictly improve the edit margin and meet `min_gain`.
  It must preserve the control's greedy ID and pair ordering (including ties),
  and cannot reduce its margin by more than `max_margin_drop`.
- At `max_fisher_rao=0` the entire f32 control logit row must be bit-identical.
  A positive limit instead checks the computed Fisher-Rao distance between
  the two full control distributions. All three bounds default to zero in Python.
  Python integer guard bounds must convert exactly to binary64: `2**53 + 1`
  is rejected, but `2**53 + 2` is allowed. Bounds are compared with the
  unrounded change, not with a subtraction of two reported margins.
- The result distinguishes `edit_candidate` and `control_candidate` from the
  actual state: rejection is a normal result with `accepted=False`, not an
  exception. It does not consume a step. A valid proposal may warm the
  model's read-only training caches even if rejected, without changing any
  checkpoint bytes. An improvement need not flip a token.
  Protection covers this control and this update, not all inputs.
- Budget for one indexed training forward and two reads per prompt, with
  their pre-intervention blocks shared between the two reads. This is five
  final vocabulary rows in total. The usual backward limits still apply.

Rust: `step_guarded_indexed(edit, control, policy)`, using two borrowed
`CausalLmWavePair` values and `CausalLmWaveGuard`. WASM:
`stepGuardedIndexedJson(ids, target, rival, controlIds, controlTarget, controlRival, heads, rate, minGain, maxMarginDrop, maxFisherRao)`.
Pass all three arrays as `Uint32Array` and specify all bounds explicitly.

## Learn from Selected Queries

Which writes should teach the geometry? In the two-block
[`native_wave_history.py`](../../bindings/st-py/examples/native_wave_history.py)
example, the balanced question has almost no local gradient. Earlier writes
teach the model, even though the loss is measured on the very last token.
For the other question the history and question gradients have opposite
signs in the Index column at initialization.

```python
# Use learner() from native_wave_history.py, not the two-head example.
wave = learner()
edit = ([1, 2, 3], 6, 7)
hold = ([1, 1], 6, 7)  # invariant duplicate write, not a generalization test
report = wave.indexed_partition_gradients(*edit, [2, 3])
spans = report["span_geometry_gradients"]
history, question = spans[:3], spans[3:]  # one head, three coefficients
decision = wave.step_guarded_indexed(
    *edit, *hold, heads=[0], geometry_rate=0.05, row_start=0, row_end=2,
)
print(history, question, decision["accepted"])
```

Rows are zero-based **query positions** in the edit, not key indices,
label positions or character offsets. Supply both bounds of a nonempty
half-open interval within the prompt, or omit both for the ordinary step.
The complete forward pass, binary loss and QKV derivative are unchanged.
Only the derivative with respect to the geometry is restricted: imagine a
second copy of the coefficients used on just these queries and differentiate
it at equality. At fixed weights, disjoint spans that cover every query
exactly once sum to the full gradient up to rounding. This does not hold
for separate parameter updates. The candidate uses **shared** coefficients on
every row; both the edit and control are checked on their entire prompts.
The row decision adds `row_start`, `row_end` and the raw flat
`geometry_gradient` (three entries per head, before head selection).

**One backward pass for many spans.** Supply the exclusive ends of a
complete partition to `indexed_partition_gradients`. For five input tokens,
`[1, 3, 5]` selects `[0,1)`, `[1,3)`, `[3,5)` in order. Ends must increase
strictly from a positive value to the prompt length. The extra output is
limited to 65,536 scalars. The ordinary result, including `geometry_gradient`
for the **whole** prompt, comes with `row_ends` and flat
`span_geometry_gradients` in [span, head, column] order. Read the full
gradient directly: adding rounded f32 span values can lose small residuals.
This saves repeated decoder work, not the guard's independent checks.
Use `indexed_row_gradients(*edit, 0, 2)` for just one span.

Python reads sequences element by element. Keep both the IDs and ends stable
through the call; this is not an atomic snapshot of custom or mutable inputs.
For a producer that reuses its buffers, pass tuples made while it is idle.

Rust returns `CausalLmWavePartitionGradient { full, row_ends, span_geometry }`.
WASM: `indexedPartitionGradients(ids, target, rival, Uint32Array.of(2, 3))`;
read `rowEnds`, `spanGeometryGradients` and the usual gradient fields,
then free the handle. These two arrays are empty for non-partition calls.

Rust: `indexed_row_gradients(ids, target, rival, 0..2)` and
`step_guarded_indexed_rows(edit, control, policy, 0..2)`.
WASM: `indexedRowGradients(ids, target, rival, 0, 2)`; append
`0, 2` after the three bounds in `stepGuardedIndexedJson`.

## Other Clients

Rust: `st_nn::causal_lm::NativeCausalLmWaveAttention`, with
`CausalLmWaveConfig` and `NativeCausalLmQkvAdamW`.
Call `prefill` for a `NativeCausalLmWaveContext` and read `logit_values()`.
The tensor-level entry points are `encode_causal_pieces`, `encode_causal_suffix`,
`accumulate_vjp` and `apply_projected`. In Python the tape is named `st.Hypergrad`.

To work without a decoder, call
`st.LanguageWaveEncoder(-1.0, 0.55).encode_causal_suffix(["a", "b", "ab"], 2, 3)`
or `encodeCausalSuffixJson('["a","b","ab"]', 2, 3, -1, .55)` in WASM.
Pass the **complete** piece list and a zero-based starting piece index.
The result contains only new rows (one row of six f32 values here), with
the preceding scalar history still available. The UTF-8 input limit applies
to all the text, but only returned rows consume the Fourier work budget.
The WASM entry point also caps the **entire JSON string** at 1 MiB,
including quotes and delimiters, and the output at 262,144 f32 values.

WASM with `nn`: `model.waveAttention(layer, configJson, coefficients?)`,
or `model.waveAttentionFromQkv(payload, id, configJson, coefficients?)`.
Use `Uint32Array` IDs and `Int32Array` labels, or explicit `null` labels.
`gradients`, `stepWindowsJson`, `logits` and `checkpoint` use the same Rust
state. Restore with `model.restoreWaveAttention(payload, id)`. Free returned
WASM objects after use. Use `probeAtlas(ids, target, rival)` with
`reportJson()` or `frameJson(time)`, `indexedGradients` with `contrastJson()`,
and `stepIndexedJson(ids, target, rival, geometryRate, qkvRate, weightDecay)`
for the same contrast workflow.

In WASM use `wave.prefill(Uint32Array.of(1, 2), 1 << 20)`, then
`prefix.withSuffix(Uint32Array.of(3))` or `prefix.append(3)`.
The explicit WASM limit is at most `1 << 20` f32 values, lower than
the native Python default of `1 << 24`.
`nextLogits()` returns a copy. Inspect `servingId`, `tokenIds`,
`geometrySteps`, `qkvSteps`, `cacheValues` and `maxCacheValues` on the context.
Free each branch separately, including the original prefix.

Preserve the expected ID separately from the bytes
and restore against the matching base. Snapshots carry the dictionary and
can therefore contain private text. Cross-client round trips preserve stored
bytes; independently computed floating-point updates need not be bit-identical.
