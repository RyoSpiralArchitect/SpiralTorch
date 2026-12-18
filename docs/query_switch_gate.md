# When to switch between two vocabulary reads

The [residual lift](query_binding_lift.md) changed a small number of
winning tokens but changed many more probability distributions. Keep
the original distribution by default. Allow an entire candidate row to
replace it only if its winner changes and its margin clears a threshold.
This is an opt-in decision after the reads, not a new decoder pass.

## What is compared?

Supply two finite, flat, row-major `[batch, vocabulary]` logit matrices
from the same prompts, token IDs and comparable temperatures. These
can be a routed mixture and its lift, or two other frozen reads.
Use **all** logits before top-k, penalties, sampling or other processors.

* If either read has a tied maximum, or the winners match, keep the
  original row including its entire probability distribution.
* Otherwise let `a` and `b` be the original and candidate top-two gaps.
  Adopt the candidate if `b / (a + b) > threshold`. Each gap uses its
  own runner-up, which need not be the winner of the other read.
* At 0 all distinct unique winners switch; at 0.5 the candidate must
  have the larger margin; at 1 no candidate can replace the original.

The gate compares actual F32 outputs and computes differences in F64.
It copies the chosen row without blending or renormalizing it. The
score is not the probability that a change is correct. A wrong candidate
can have the larger margin. Unlike `guarded_binding_logits`, this policy
explicitly allows the greedy prediction to change.

## Fit once and reuse

Use separate calibration rows. Each alternative receives probability
`p` and the primary target receives `1-p`. For hard labels one can
supply the primary IDs twice and zero probabilities. Both ID arrays
must be valid for every row, even if a proposal cannot be accepted.
Inference needs only the two reads and the fitted scalar.

```python
threshold, saved = blend.fit_soft_switch_gate(
    n, baseline, candidate, targets, alternatives, probabilities,
)
out = blend.switch_gate_logits(m, fresh_baseline, fresh_candidate, threshold)
```

```rust
let [threshold, saved] = blend.fit_soft_switch_gate(
    n, &baseline, &candidate, &targets, &alternatives, &probabilities,
)?;
let out = blend.switch_gate_logits(m, &fresh_baseline, &fresh_candidate, threshold)?;
```

```js
// Float32Array logits, Uint32Array token IDs, Float64Array probabilities.
const [threshold, saved] = blend.fitSoftSwitchGate(
  n, baseline, candidate, targets, alternatives, probabilities,
);
const out = blend.switchGateLogits(m, freshBaseline, freshCandidate, threshold);
```

Rust sorts eligible rows by descending score. Each possible cutoff
accepts a prefix, never part of a tied score group. For each prefix
it sums the savings in full-vocabulary soft cross-entropy, divided by
**all** calibration rows, including unchanged ones. It keeps the
shortest prefix on an exact tie. Between distinct groups the cutoff
is their midpoint, or the excluded score if rounding requires it.
If no prefix saves more than 1e-12 nats/token, the result is `[1, 0]`.
Taking every proposal yields threshold 0. The saving is a calibration
statistic, not a prediction about future rows.

For N rows, vocabulary size V, and K eligible switches, fitting costs
O(NV + K log K) time and O(K) temporary storage in Rust. Applying the
gate is O(NV) and returns one new matrix. Both paths are detached;
neither performs backpropagation or mutates a checkpoint.

## Can margin alone detect a misleading channel?

**No, on this balanced synthetic stress test.** The
[harness](../bindings/st-py/tests/query_pair_switch.py) reuses the
one-layer width-24 training features. It crosses the same inputs with
both signs of the last four projected item supports. This preserves
spread while reversing the direction of the evidence. Both reads see
the altered features; neither gate gets the sign as an input.

Fit on left symbol 2 with magnitudes 0.5 and 0.65625, then check on
symbol 3 at 0.53125, 0.640625 and 0.8125. A separate 0.9375 control
has zero exposure. A complete switch requires both sources to have
the correct unique maximum. The 147,456 active decisions reuse 128
underlying switches at four affinities, six signed multipliers and 48
profiles (three orders, two supplied laws, two supplied contexts and
four confusion levels). They are not independent samples.

| Policy | Correct | Repaired | Lost | Soft CE (nats/token) |
| --- | ---: | ---: | ---: | ---: |
| Original spread route | 78276 | 0 | 0 | 1.447676 |
| Unrestricted lift | 75712 | 448 | 3012 | 1.729133 |
| Accept all changes | 75712 | 448 | 3012 | 1.456341 |
| Larger margin only | 76908 | 448 | 1816 | 1.453237 |
| Fitted threshold | 78144 | 0 | 132 | 1.447995 |

The calibrated gate made fewer damaging switches than accepting all
changes, but **did not beat the original route**. It accepted none of
the 712 helpful proposals and 196 of 7,360 harmful proposals. The row
counts differ from complete-switch counts because changing either
source can break a pair. All 98,304 strong-control rows were identical.

Post hoc, even choosing the best cutoff on the check data separately
for every profile could not improve either loss or net correct switches
over abstaining. This bound concerns **one upper threshold on this
score**, not all possible gates. A large new margin can also be the
result of a strongly misdirected intervention.

The sign distribution matters. On matched inputs, accepting all changes
saved 0.001409 nats/token relative to the original. On inverted inputs
it cost 0.018739. Reweighting these same averages gives break-even at
about 7% inverted inputs. That is a sensitivity calculation, not an
estimate of how often real language inputs contain inverted evidence.
Keep this gate opt-in and test independent evidence about direction
before trusting winner changes.

## Does the input support the same direction?

`binding_input_alignments` (WASM: `bindingInputAlignments`) compares
the signed item support in a binding feature row with a second view
that bypasses attention. For each answer pair (a, b), project the
difference of the left and right **input token embeddings** onto
the average of output rows a and b. Return the centered cosine of
these projections and the V supports across pairs, in [-1, 1]. A
constant view, including a single pair, gives zero. This uses neither
position embeddings nor labels. It does not run or update the decoder.

```python
# One row. Use the same slots and pair order as the cached feature read.
cue, left, right = positions
features = ctx.pair_binding_features(pairs, positions)
slot_ids = [prefix[left], prefix[right]]  # token IDs, not positions
agreement, = blend.binding_input_alignments(1, pairs, slot_ids, features)
proposed = blend.switch_gate_logits(1, baseline, candidate, 0.0)
result = proposed if agreement > 0 else baseline  # diagnostic policy only
```

For a batch, supply flat [left, right] IDs for **each** row, and
features from the same model, either cached or from `forward_pair_binding`.
Rust and Python take (batch, pairs, slot_ids, features). WASM takes
(number, Uint32Array, Uint32Array, Float32Array) and returns Float64Array.
Swapping only the input IDs reverses the score. Swapping both views
preserves it. With two pairs any nonconstant views have magnitude one;
even with more pairs a tiny contrast can score highly. This is a
direction check, not a measure of confidence or a default policy.

**Retrospective replay of the same artificial rows above**, not another
test set. Only accept changed unique winners if agreement is positive.
The values below count complete switches; the decision is per row.

| Input check | Correct | Repaired | Lost | Soft CE (nats/token) |
| --- | ---: | ---: | ---: | ---: |
| None, keep baseline | 78276 | 0 | 0 | 1.447676 |
| None, allow all changes | 75712 | 448 | 3012 | 1.456341 |
| Ordered input slots | 78724 | 448 | 0 | 1.446971 |
| Input slots reversed in error | 75264 | 0 | 3012 | 1.457045 |

This fixture encodes item identity directly in the embedding coordinates
used by the answer centroids. The intervention negates only the V support,
so agreement can distinguish the signs perfectly here. It rejected every
change on inverted rows, leaving just 4,996 of 73,728 switches correct
on that side. It did **not** repair the underlying inverted read. The two
views share an output head and can agree on the wrong answer. Validate
slot localization and the input-to-output correspondence independently
before applying this diagnostic to other models.

If the two views use different item coordinates, see [learning a binding
transport](query_binding_transport.md). That operation changes the support
before the read, rather than choosing between two finished distributions.
