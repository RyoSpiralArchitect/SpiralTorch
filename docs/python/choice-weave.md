# Learn a link, leave both observations intact

Two bells each turn a letter left or right with probability 1/2.
That alone says **nothing** about how often it comes back. Always
reverse the first turn and the letter returns. Repeat it and it never
does. Independent bells give 1/2. Learning a single turn more confidently
cannot resolve a question about the pair.

```python
import spiraltorch as st

A = st.AutogradTensor
plan = st.choice_weave_plan([1, 1], [1, 1])
assert plan["basis"] == [[.5, 0, 0, .5], [0, .5, .5, 0]]
z = A.variable(st.Tensor(1, 2, [0, 0]))
joint = st.choice_weave(z.row_entmax15(), [1, 1], [1, 1])
assert joint.value().tolist() == [[.25, .25, .25, .25]]
# Give credit only for a return (off-diagonal histories).
joint.backward(st.Tensor(1, 4, [0, 1, 1, 0]))
assert z.grad().tolist()[0][1] > 0
```

[Train the example](../../bindings/st-py/examples/choice_weave_bells.py)
from two **final destination histograms**, without observed turn pairs:

```sh
python bindings/st-py/examples/choice_weave_bells.py
```

|context|left-left|left-right|right-left|right-right|return|
|---|---:|---:|---:|---:|---:|
|brass|.125|.375|.375|.125|.75|
|glass|.375|.125|.125|.375|.25|

These are constructed frequencies, not evidence about real bells.
A single hard choice of alignment cannot represent either mixture.

## Updating probabilities directly

Instead of fitting scores, put a **trainable probability leaf** on the
orders. The gradient here is with respect to the order probabilities.

```python
import spiraltorch as st

p = st.AutogradTensor.variable(st.Tensor(2, 2, [1, 0, .75, .25]))
joint = st.choice_weave(p, [1, 1], [1, 1])
joint.backward(st.Tensor(2, 4, [1, 0, 0, 1, 2, 2, 2, 2]))
q = p.choice_mirror_step(.5, geometry="root")
assert q.value().tolist()[0][1] > 0          # excluded order revived
assert q.value().tolist()[1] == [.75, .25]   # indifferent row untouched
assert q.grad() is None                       # fresh trainable leaf
```

Reassign the leaf for the next update. Old graphs and gradients remain
intact. This CPU step is **not** a higher-order graph operation. It needs
a positive finite learning rate and a gradient on the leaf. Do not feed
it logits, predictions, or the gradient of another parameterization.

- Root: take a step from dual coordinates `2 sqrt(p)` and project back.
  The potential is `(4/3) sum(p_i^(3/2))`, not Hellinger distance. On
  the simplex, `q_i = max(sqrt(p_i) - rate * grad_i / 2 - tau, 0)^2`.
- Euclidean control: `q_i = max(p_i - rate * grad_i - tau, 0)`.
- The row threshold sets unit mass. For f32 inputs the solver uses the
  original near-unit mass then normalizes. Rows whose support already
  minimizes the linear cost keep every bit, including dormant entries.
  A zero probability is not a permanent ban. For hard constraints,
  remove the order from the menu rather than initializing it to zero.

Rust: `AutogradTensor::choice_mirror_step` or the explicit-gradient
`Tensor::choice_mirror_step` with `ChoiceMirrorGeometry`. In WASM call
`p.choiceMirrorStep(rate, "root")` or `p.choiceMirrorStep(rate, "euclidean")`.

## How to use it

1. Give integer counts for each observation separately. Bins can be zero.
   Each side needs 2..64 counts in the unsigned 32-bit range and a positive
   total. Totals and widths may differ. Use Python lists or tuples.
   For **counts of the same population** check equal totals and use
   [event bounds](choice-event-bounds.md) instead of inferring guarantees
   from the mixture. A weave normalizes its two inputs separately.
2. Each order lists the canonical **right** IDs along the same interval
   as the canonical left histogram. Default: all left rotations. To include
   the other orientation use `orders=st.choice_orbit_orders(m, mirrored=True)`,
   where `m` is the right width (3..32 for both directions). Each order must
   be a permutation. There must be 2..64 orders, at most
   4096 cells across all orders, left IDs and right IDs.
3. Rust intersects intervals with exact integer endpoints. For order k,
   `basis[k][i*m+j]` is the normalized length where left ID i and right
   ID j meet. Overlap is stored as f64 in the plan. Every basis row has
   the same two marginals. Repeated orders count as separate options.
4. Call `st.choice_weave(weights, left, right, orders=orders)` on a graph of
   probability rows, one column per order. Use `row_softmax()` or
   `row_entmax15()` for scores. Each output row is a left-major joint law.
   Input entries must be in [0,1], with row sums within 8 f32 epsilons
   of 1. The contraction uses integer counts, divides by actual row mass
   and returns f32. Its derivative includes this normalization, so a
   constant payoff vanishes. Marginals are preserved up to rounding.
5. Compose the consequences of each pair *before* taking the mean:
   use [choice paths](choice-paths.md) on explicit histories, then
   `joint.matmul(outcomes)` with one outcome row per pair. For indirect
   writes, resolve the [current addresses](choice-relay.md) separately
   **within** each history.
   A weave can have more pairs than one paths request can hold. For
   example, 9 by 9 gives 81 pairs. Split histories into blocks of at
   most 64 satisfying the 4096 path-frame-ID limit, then concatenate
   outcome rows in original left-major order. Do not mix or decide
   unanimity independently inside each block.

For inference only, wrap values in a tensor before making them constant:

```python
import spiraltorch as st

weights = st.AutogradTensor.constant(st.tensor([[1/3, 1/3, 1/3]]))
joint = st.choice_weave(weights, [2, 2, 2], [1, 2, 3])
assert abs(sum(joint.tolist()[0]) - 1) < 1e-6
```

Do not turn a small rounded probability into a proof of impossibility.
Given a declared set of admissible orders, use the union of positive
cells of their **basis** rows to enumerate possible pairs. A learned
support is a prediction, not a logical guarantee. A root-space average
of the joint laws need not keep either marginal; apply geometry to the
order weights and take the ordinary convex mixture of laws instead.

The orbit is an inductive bias, not all possible couplings. Even with
all orders the fit may be non-unique or fail to represent the data.
For equal-size inventories, [ask for a counterexample](choice-event-bounds.md)
before treating an event in the learned model as guaranteed by the evidence.
Single-event marginals cannot identify the weights. This example uses a
destination observation that distinguishes the two kinds of history.

Rust: `st_core::inference::choice_orbit::ChoiceWeaveSpec { left, right, orders }.build()?`
then `plan.basis()` or `plan.joint(&weights)?`. WASM:
`choiceWeavePlanObject({ left, right })`, `choiceWeavePlanJson(text)` and
`weights.choiceWeave({ left, right })`. Free returned graph handles.
