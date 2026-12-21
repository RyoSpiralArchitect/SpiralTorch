# Learning an item correspondence before a binding read

The [input agreement diagnostic](query_switch_gate.md) assumes the input
and projected V already describe items in the same coordinates. For a
stable mismatch, fit a partial orthogonal map from trusted observations.
This optional operation can correct the polarity of the item channel.
It does not update the decoder, identify the slots or repair arbitrary
permutations of V at inference.

## Usage

Use the **same model, layer and ordered answer pairs** throughout. Both
feature matrices come from `forward_pair_binding` or the corresponding
cached read. For every row pass two **token IDs**, not positions: the
left and right witnesses in the order used to compute the features.
Do not fit on the rows whose orientation is in doubt.

```python
transport = blend.fit_binding_input_transport(n, pairs, anchor_ids, anchor_features)
scores = transport.alignments(m, slot_ids, features)
oriented = transport.orient_features(m, slot_ids, features, threshold=0.75)
out = blend.binding_pair_logits(m, logits, transport.pairs, oriented, weights)
```

```rust
let transport = blend.fit_binding_input_transport(n, &pairs, &anchor_ids, &anchor_features)?;
let oriented = transport.orient_features(m, &slot_ids, &features, 0.75)?;
let out = blend.binding_pair_logits(m, &logits, transport.pairs(), &oriented, &weights)?;
```

```js
// Uint32Array IDs, Float32Array features, logits and weights.
const tr = blend.fitBindingInputTransport(n, pairs, anchorIds, anchorFeatures);
try {
  const oriented = tr.orientFeatures(m, slotIds, features, 0.75);
  const out = blend.bindingPairLogits(m, logits, tr.pairs, oriented, weights);
} finally {
  tr.free();
}
```

The returned object holds the frozen blend and pair order in memory,
not the anchor rows. It is not part of the decoder checkpoint. The order
of a detached feature matrix cannot be inferred from its shape.

## What is learned?

For each anchor, center and normalize the input contrast x (difference
of the two token embeddings projected onto each pair's output centroid)
and the V support y, separately. Constant views contribute nothing.
For the cross moment sum of y x^T, take its singular vectors U and V.
The map T = U V^T uses only directions with singular values above
1e-6 times the largest. An empty or cancelling signal fails the fit.
With P pairs, the learned rank is at most P-1; the map costs O(P^2)
storage. The Rust implementation reuses the query frame polar solver.

At inference the score is y^T T x in [-1, 1]. Do **not** renormalize T x:
unsupported directions must not count as fully observed. For scores
strictly below minus the supplied threshold in [0, 1], negate the V
support tail of a copy. All Q coordinates and all other rows stay intact.
1 disables correction. Small input differences can still give large
scores. Calibrate for your own data; 0.75 is a test setting, not a default.

## Synthetic check

The [self-contained test](../bindings/st-py/tests/test_nn_query_mixture.py)
`test_transport_completes_an_unseen_edge_not_unseen_directions` uses four
item centroids at the corners of a regular tetrahedron. The input IDs
are shifted cyclically. Three trusted edges (0 to 1, 1 to 2, 2 to 3)
span the centered space. The fourth edge is unseen, but its items are not.

A separate replay used 128 archived artificial training pairs, three
orders and both signs of V support. The input alias affects only the
witness. With 25% of a neighboring contrast mixed in, the frozen binding
read produced the following results. Each pair requires both sources to
win uniquely. These are repeated decisions, not 768 independent examples.

| Witness and map | Correct / 768 | Repaired | Lost | NLL (nats/token) |
| --- | ---: | ---: | ---: | ---: |
| No correction | 384 | 0 | 0 | 3.214139 |
| Unshifted anchors | 384 | 0 | 0 | 3.214139 |
| Two shifted anchors | 384 | 0 | 0 | 3.214139 |
| Three shifted anchors | 768 | 384 | 0 | 0.177951 |
| Three shifted anchors, swapped input slots | 0 | 0 | 384 | 6.250327 |

**Agreement is not a slot validator.** With one wrong ID, the absolute
score rose from 0.5 without mixing to 0.755929 with mixing, enough to
pass the same threshold. Swapping the two IDs reverses the sign without
changing the magnitude. A sign error in V and an ordering error in the
input cannot be distinguished by this score alone. These constructed
interventions are not evidence of improved natural-language accuracy.

If the cue is known but the two witness positions are not, see
[binding attention](query_binding_attention.md) for a separate readout
that scores all non-cue positions without ordered slot labels.
