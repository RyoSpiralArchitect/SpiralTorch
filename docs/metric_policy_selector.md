# Does the request change which slot the model reads?

A CPU positive control for the [metric encoder's query policy](projected_query_mixture.md#learn-when-to-use-the-curved-channel).
Unlike the [earlier-cue test](query_geometry_cue.md), the request is the
last token. In the default test the coordinate map sees position but ignores content. A separate
query sees the request. Nothing depends on remembering a distant cue.

From the repo root, with the Python extension built from this tree:

```sh
python -I -B bindings/st-py/tests/metric_policy_selector.py --plan
python -I -B bindings/st-py/tests/metric_policy_selector.py --run
# Optional: use a local Node-target wasm-bindgen package with nn.
python -I -B bindings/st-py/tests/metric_policy_selector.py --run --wasm path/to/spiraltorch_wasm.js
```

The plan command requires only Python 3.10+ and the standard library. It
prints all rows and controls and a digest of the in-memory safetensors
archive, without importing the model or training. The run emits a JSON
report with the plan, observations, scores and pass flag, and exits nonzero
on a failed check. Repeat `--wasm` to check multiple builds in the same run.
The optional Node client receives the same bytes and training rows, but
not the test answers. It trains independently; no trained gate is copied.

## Construction

The prompt is two distinct value IDs followed by 6 (first) or 7 (second).
Only the fourth token, the requested ID, is supervised. Each of the 12
ordered pairs from IDs 0..3 occurs with both requests in the full training
batch. Test the other 18 ordered pairs, both ways. Every test pair contains
4 or 5, absent from training but already represented in the tied embeddings.
These are **not** 36 independent examples of language understanding.

The one-block GPT-2-shaped decoder has one head. Keys are zero. Values pass
through independent, equal-norm symbol channels. Cue tokens have zero V
and opposite Q; both earlier Q rows are zero. The final norm masks cue and
position channels. Each cue has zero channel sum and equal magnitude, so
changing its sign cannot change the residual's normalization at fixed mixing.
With a content-independent chart this leaves the signed policy as the only
instruction-dependent path.

The frozen scalar chart sends positions to
`x = 0.98 u / sqrt(1 + u^2)` for `u = (2, 0.25, 0.875)`. At the request,
the squared distances to the two slots are approximately:

| Distance | First | Second |
| --- | ---: | ---: |
| Origin-matched flat, 4 times squared difference | 0.214 | 0.665 |
| Poincare, 4 times squared atanh difference | 1.408 | 1.102 |

Both scores share a negative gain. The preferred slot switches at Poincare
weight about 0.596. The request itself contributes no value. A constant
mixture can get at most one answer per pair. Squared innovation also loses
the sign. A signed slope can move the mixture across the switch in both
directions. This is designed into the fixture; it does not show that
curvature is necessary or better than another cue-aware readout.

## Decision rule

Start each arm at equal mixing. Use 16 full-batch updates, learning rate
one in each active group, with no decoder or chart updates. The loss trace
is **before** each step. Evaluate once after the last step. Score by strict
full-vocabulary margin against the strongest other token; ties never win.

| Arm | Features | Train | Required |
| --- | --- | --- | --- |
| offset | signed components | intercept | no solved pairs, at most 18 wins |
| energy | squared norm | both | no solved pairs, at most 18 wins |
| slope | signed components | slopes | 36 wins with minimum margin 0.1 |
| both | signed components | both | 36 wins with minimum margin 0.1 |

The first two arms must have cue-invariant logits. The last two must lower
their training loss. Fork both requests from one cached pair and compare
last logits and both channel weights to a full forward. Check client
agreement for every loss, final parameter, full logit, mixture weight
and cached observation. Absolute tolerance: 1e-5. This checks a constructed
mechanism and cache parity, not optimizer fairness, latency or GPU execution.

## Learn the chart and the gate

```sh
python -I -B bindings/st-py/tests/metric_policy_selector.py --plan --learn-chart
python -I -B bindings/st-py/tests/metric_policy_selector.py --run --learn-chart
# As above, optionally add --wasm path/to/spiraltorch_wasm.js
```

Reuse the same constructed decoder and rows. These prompts are not a fresh
evaluation set. Remove the initial request offset: the three affine outputs
are now (2, 0.25, 1.125). At the request, flat squared distances start at
(0.083, 0.979) and Poincare squared distances at (0.728, 1.914). Both
prefer the first slot. No convex mix can reverse that preference.

Use the same 32 full-batch updates in each arm. The two rates in the plan
are now **chart and policy**, passed to `sgd_joint(chart, 0, 0, policy)`.
Only the affine coordinate generator and/or the gate can change. Gains,
curvature, radius, base weights and the embedding tables stay fixed.

| Arm | Chart input | Chart rate | Gate and rate |
| --- | --- | ---: | --- |
| gate | position | 0 | signed, 1 |
| chart | position | 1/256 | fixed equal mix |
| energy | position | 1/256 | squared norm, 1 |
| joint | position | 1/256 | signed, 1 |
| combined | token + position | 1/256 | fixed equal mix |

Check that only active groups move, that the four position arms produce
the same three coordinates across prompts **within each arm**, and that
cache and client parity hold as above. The first three arms must get at
most one answer per pair and at most 18 wins. Chart and energy must also
produce cue-invariant logits. Joint must lower training loss and get all 36
with margin at least 0.1. From this same endpoint restore just the initial
chart or just the initial gate, without training again. Each reset must
lose the ability to solve both requests in any pair.

The combined arm is diagnostic, with **no accuracy requirement**. A learned
map that sees token identity can move the request itself. Perfect accuracy
here does not demonstrate a routing policy: inspect `coord_spread` and
`mean_mix` together. This alternative path is useful when prediction is
the goal, but a confound when testing whether the gate matters.

To inspect a learned switch, use the three scalar coordinates in
`observations.joint.coords[:3]`. Compute flat and Poincare distances as
above. Let F and H be second minus first squared distance in each channel.
If their signs differ, the winning slot flips at Poincare probability
`F / (F - H)`. Compare that threshold with the two request probabilities
in `scores.joint.mean_mix`. These probabilities weight **metrics**, not slots.
