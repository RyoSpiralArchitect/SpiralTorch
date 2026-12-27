# Change what moved, keep what did not

A [choice orbit](choice-orbit-learning.md) describes alternate views of one
answer. A **transport** describes a sequence of edits. If IDs 0, 1, 2 cycle
and ID 3 stays put, the right response depends on which ID the model tracked.
To **learn which edit to apply** in the forward pass, see
[choice patches](choice-patch.md). A transport loss uses a known edit
at training time; a patch chooses between candidates even at inference.
For a source build with the Python extension:

```python
import spiraltorch as st

# Old ID -> new ID, in local coordinates. The second edit is a no-op.
steps = [[1, 2, 0, 3], [0, 1, 2, 3]]
rows = [[4., 1., 0., 2.], [0., 4., 1., 2.], [0., 4., 1., 2.]]
report = st.choice_transport_penalty(rows, steps)
assert report["penalty"] == 0.
assert report["orders"][1] == [2, 0, 1, 3]  # current slot -> time-zero ID
assert st.choice_transport_penalty([rows[0]] * 3, steps)["penalty"] > 0.

# Here the middle row still favors the old answer.
values = [v for row in (rows[0], rows[0], rows[2]) for v in row]
z = st.AutogradTensor.variable(st.Tensor(3, 4, values))
ce = z.cross_entropy_with_logits([-100, 1, 1])  # initial frame is observed
extra = st.choice_transport_loss(z, steps, move_weight=1., keep_weight=1.)
ce.add(extra).backward()
assert z.grad().shape() == (3, 4)
```

Ignoring the first CE label does **not** freeze the first row for transport.
The loss acts on both endpoints. Make the observed part a graph constant
when only predictions should be trainable. For a recurrent example with
shared kernels, ordinary SGD and no external dependencies, run:

```sh
# From the repository root with a matching installed wheel:
python bindings/st-py/examples/choice_transport_learning.py
# Or select the source package after building its native extension:
PYTHONPATH=bindings/st-py python bindings/st-py/examples/choice_transport_learning.py
```

[The predictor](../../bindings/st-py/examples/choice_transport_learning.py)
observes a column, an initial ID, and a sequence of column/symbol/ordered
triple events. It uses its own previous prediction, not a teacher-forced ID.
A fixed relabeling puts the three roles first and is inverted after each
learned kernel. The predictor never receives the expected permutation, menu
or probe position. A tied prediction prints as `None` instead of picking
the first ID. The example is a symbolic demonstration, not a comparison
with CE or a claim that the network can parse text.

## What is measured

For T edges, let r[t,i] be the square root of the softmax probability at
frame t and local ID i, and f[t,i] its destination at the next frame.

```text
D = sum(t,i) w[t,i] * (r[t,i] - r[t+1, f[t,i]])^2 / (4 T)
w[t,i] = keep_weight if f[t,i] == i else move_weight
```

- Weights apply to IDs, **not** to the correct answer or to whole time
  steps. Even IDs with zero weight can get a logit gradient through softmax.
  Equal unit weights give half the squared Hellinger distance per edge.
- The raw report includes unweighted per-edge `moved_dispersion` and
  `fixed_dispersion`, each including the 1/4 factor, `moved_ids` counts,
  and the weighted mean's `logit_gradient` in original frame slots.
- Uniform predictions cost zero. A transported wrong answer may also cost
  zero. Add to supervision, never treat D as accuracy. Do not separately
  seed gradients already attached by `choice_transport_loss`.
- One call = one trajectory, **2..64 consecutive rows by 2..64 IDs**. Use
  a bijection for **every** adjacent pair, including explicit identities.
  No merges, deletions, missing edits or unrelated batch boundaries. Average
  independent scalar losses instead of concatenating unrelated rows.
- A hidden transition computed by solving the task is supervision, not a
  legal inference feature. Keep all possible intermediate IDs even if a
  final menu contains fewer options. Test both members of a counterfactual
  pair: require a correct prior, correct change and correct preservation.

## Interfaces

`st_core::inference::choice_orbit::ChoiceTransport::new(transitions,
move_weight, keep_weight)` validates a reusable plan. Call `evaluate` for
a host f64 report or `autograd_loss` for a first-order scalar on a local
`st_tensor::AutogradTensor`. The latter casts the scalar and derivative to
f32 once at graph construction; tiny values may round to zero. This is
not accelerator-resident or a derivative through a hosted language model.

Both weights must be finite in [0, f32::MAX]. Python defaults both to one.
WASM takes explicit weights. Pass the full request to obtain a report, or
pass only the plan to a live autograd node:

```js
const request = {
  logits: [[4, 1, 0, 2], [0, 4, 1, 2]],
  transitions: [[1, 2, 0, 3]],
  move_weight: 1, keep_weight: 1,
};
const report = wasm.choiceTransportPenaltyObject(request);
const same = JSON.parse(wasm.choiceTransportPenaltyJson(JSON.stringify(request)));
const {logits, ...plan} = request;
const z = new wasm.AutogradTensor(2, 4, new Float32Array(logits.flat()), true);
const extra = z.choiceTransportLoss(plan);
const ce = z.crossEntropyWithLogits(new Int32Array([-100, 1]));
const total = ce.add(extra);
total.backward();
const gradient = z.gradientValues();
for (const node of [total, ce, extra, z]) node.free();
```
