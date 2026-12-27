# Learn where to write

A categorical memory has one row of logits per relation. A **patch** mixes
alternative edits of that memory. Unlike [transport supervision](choice-transport.md),
it never needs the correct edit or the next state at inference.
When successive edits share a hidden cause, use
[choice paths](choice-paths.md) to compose compatible histories before
mixing them. A chain of independent patches cannot recover a lost link.
If an instruction names values whose addresses can change, try
[an indirect write](choice-relay.md) through the current prediction.

```python
import spiraltorch as st

A = st.AutogradTensor
state = A.constant(st.Tensor(2, 4, [4, 0, 1, -2, 0, 1, 0, 4]))
scores = A.variable(st.Tensor(1, 2, [0, 0]))  # one score row shared by both relations
choices = [[0, 1, 2, 3], [1, 2, 0, 3]]     # stay or cycle; ID 3 cannot move
updated = st.choice_patch(state, scores, choices, geometry="root")
assert updated.value().tolist()[1][3] == 4.
updated.cross_entropy_with_logits([1, 3]).backward()
assert scores.grad().tolist()[0][1] < 0  # SGD would favor the cycle
```

All inputs live in a local graph. Use a constant to read without training.
For a [full recurrent example](../../bindings/st-py/examples/choice_patch_ledger.py):

```sh
python bindings/st-py/examples/choice_patch_ledger.py
```

Each event names three IDs. All fields see all six possible permutations of
those IDs, including identity. No input specifies which action is correct.
The learned table is indexed by event field, symbol and memory field. It
learns the action from **final** labels for all relations. This is a finite
controller, not a parser. Candidate construction provides strong structure.
Evaluate entire trajectories: a correct endpoint can hide intervening errors.

## Correct one row, protect the others

An identity logit is a **preference**, not a lock. A secondary score can
overtake the winner even when the route favors the identity. When the
application knows which records may change, bind one boolean per state row.
Do not derive this permission from hidden answers during evaluation.

```python
import spiraltorch as st

rows = [[4., 0., 0.], [4., 0., 3.875]]  # kite show and fair: Fri, Sat, Sun
desk = st.AutogradTensor(st.tensor(rows))
routes = st.AutogradTensor(st.tensor([[0., 1.], [1., 0.]]))
plans = [[0, 1, 2], [1, 0, 2]]
update = st.choice_patch(desk, routes, plans, write_mask=[True, False])
show, fair = update.value().tolist()
assert show[1] > max(show[0], show[2]) and fair == rows[1]
update.backward(st.tensor([[1., 0., -1.], [2., 4., -3.]]))
assert desk.grad().tolist()[1] == [2., 4., -3.]
assert routes.grad().tolist()[1] == [0., 0.]
```

In Rust use `plan.with_write_mask(vec![true, false])`. In WASM include
`write_mask: [true, false]` in the plan object. Omission permits every
row. The mask never broadcasts. Locked rows preserve every logit, and send
the upstream derivative unchanged to the state and nothing to the routes.
Input shapes and finiteness are checked even on locked rows. This controls
one operation, not future optimizer steps on shared model parameters.

## Keep a receipt through many edits

For repeated writes, bind permissions **once**. The first row is the
receipt at drop-off. The second follows the parcel. Forgetting a mask on
even one standalone patch can change the receipt while the current slot
is perfectly correct. A later mask cannot restore a lost value.

```python
import spiraltorch as st

state = st.AutogradTensor.variable(st.tensor([[6., 0., 0.], [6., 0., 0.]]))
book = st.choice_ledger(state, write_mask=[False, True])
route = st.AutogradTensor.constant(st.tensor([[0.]]))  # one possible move
branch = book
for move in ([1, 2, 0], [0, 2, 1], [1, 2, 0]):
    branch = branch.advance(route, [move])
    assert branch.state().tolist()[0] == [6., 0., 0.]
assert branch.state().tolist()[1] == [6., 0., 0.]  # 0 -> 1 -> 2 -> 0
assert branch.detach().write_mask() == (False, True)
assert book.state().id() == state.id()  # still available for an alternative
```

Each `advance` returns a new ledger. Reassign it for the next move.
Its state retains the graph. Use `detach()` to cut that history without
changing the locks. This protects the **chain**, not an extracted tensor
used to start a separate edit or a model shared by another task.

Rust: `st_tensor::ChoiceLedger::new(&state, vec![false, true])?`, then
`book.advance(&routes, plan)?` with an unmasked `ChoicePatch`. WASM:
`new st.ChoiceLedger(state, {write_mask:[false,true]})`, then
`book.advance(routes, {candidates,geometry:"root"})`. Supplying a second
`write_mask` is an error. Free all returned WASM handles, including
`state()` results.

## Skip one edit without locking the next

The permanent `write_mask` says which rows **may** change. An optional
`event_mask` says which rows this particular edit addresses. Only their
intersection can change. Omit the event mask for an edit of all writable
rows. Pass one boolean per row, not a list of IDs.

```python
import spiraltorch as st

A = st.AutogradTensor
book = st.choice_ledger(A.constant(st.tensor([[4., 0.]] * 3)),
                        write_mask=[False, True, True])
vote = A.variable(st.tensor([[.25, 0.]]))
menu = [[0, 1], [1, 0]]
first = book.advance(vote, menu, event_mask=[True, True, False])
assert first.route_history() == (False, True, False)
second = first.advance(vote, menu, event_mask=[False, False, True])
assert second.route_history() == (False, True, True)
assert second.state().tolist()[0] == [4., 0.]
assert second.detach().route_history() == (False, False, False)
```

`route_history()` reports rows that have seen a permitted update with a
tracked routes tensor and at least two distinct permutations since creation,
detach or restore. Tracking is **tensor-wide**: a constant row inside a
tracked routes tensor can qualify, even without a path to any parameter.
It is not a gradient, a count of edits or a test of the initial state.
For a specific credit question, probe with an output seed without touching
accumulated gradients:

```python
# Continuing the example above, hold every output coordinate but one.
seed = st.tensor([[0., 0.], [1., 0.], [0., 0.]])
credit = second.state().vector_jacobian_product(vote, seed)
assert credit.tolist()[0][0] != 0 and vote.grad() is None
```

Symmetry, saturation or the seed can also yield zero. To compare two
rows that both accepted an edit, run
`python -m spiraltorch.example_check choice-sensitivity --show` to print
an example: one row is tied so changing its route votes cannot change
the right-minus-left margin. A zero local derivative does not, in
general, prove that all finite changes would leave an output unchanged.
For late supervision,
retain the live branch or replay the relevant edits. Use `restrict` to
close a row without breaking its existing history. A fully skipped ledger
event validates inputs and reuses the previous graph, so an otherwise
unconnected route receives **no** gradient, not a stored zero. Intentional
sharing still applies: clearing a graph can affect shared ancestors.

Rust: `book.advance_for(&routes, plan, &event_mask)?` and
`book.route_history()`. WASM: pass `event_mask` alongside `candidates`
and call `book.routeHistory()`. Python `None` omits this optional argument;
do not send a JSON null in the Rust or WASM event.

## Handoff between shifts

Use lowercase `st.tensor([[1., 2.]])` to supply **values** to autograd.
In contrast, `st.Tensor([1, 2])` specifies a **shape**, a zero row with
two columns. The two tensors have identical shape but different routes.

```python
import json
import spiraltorch as st

axes = dict(row_ids=["receipt", "current"], column_ids=["left", "right"])
policy = [False, True]
A = st.AutogradTensor
logits = A.variable(st.tensor([[6., -0.], [6., 0.]]))
book = st.choice_ledger(logits, write_mask=policy)
routes = A.constant(st.tensor([[1., 2.]]))
assert routes.tolist() == [[1., 2.]]
book = book.advance(routes, [[0, 1], [1, 0]])
text = json.dumps(book.snapshot(**axes))

# New process: supply the expected order and policy independently.
next_book = st.ChoiceLedger.from_snapshot(json.loads(text), **axes, write_mask=policy)
assert next_book.snapshot(**axes) == book.snapshot(**axes)
assert not next_book.state().requires_grad()
sealed = next_book.restrict(write_mask=[False, False])
assert sealed.write_mask() == (False, False)
assert next_book.write_mask() == (False, True)
```

The handoff accepts 1..64 rows and 2..64 columns. Supply ordered, unique
nonblank IDs of at most 64 UTF-8 bytes **per axis** at export. IDs compare
exactly, without normalization. The application is responsible for naming the
original tensor correctly. Import checks the ordered IDs and policy against
an independent expectation, never sorting or guessing. The payload is
unsigned; use a trusted source. Structural checks cannot detect a change
from one valid number to another. Treat IDs and logits as data, not telemetry.

The v1 payload stores finite f32 logits as row-major unsigned 32-bit bit
patterns. Do not round or convert the bits to signed JS integers. This is
**not** an optimizer checkpoint. Supply subsequent routes, permutations
and geometry separately. New routes may be differentiable. Use
`restrict` to lock more rows on a new branch without detaching; it cannot
unlock any. If a row must never change again, do not edit an older branch.

Rust: `ChoiceLedger::snapshot(ChoiceLedgerAxes { row_ids, column_ids })`
and `ChoiceLedger::from_snapshot(saved, &axes, &write_mask)`. WASM:
`book.snapshot({row_ids, column_ids})` and
`st.ChoiceLedger.fromSnapshot(saved, {row_ids, column_ids}, {write_mask})`.
Use `book.restrict({write_mask})` to seal rows, and free each handle.

## Coordinates and guarantees

- State: nonempty rows by 2..64 ID logits. Routes: one score row per state
  row, or one shared row whose gradients sum. Candidates: 1..64 permutations
  of all IDs. Each maps **old ID to new ID**. Repeats contribute separately.
  The rows of this plan are alternatives **at the same instant**, not a chain.
- Connect each ID to every candidate destination. For each connected group
  separately, let p be its conditional softmax and a the softmax of route
  scores. With inverse permutations s, compute

```text
v[j] = (sum_k a[k] * p[s[k,j]]^beta)^(1/beta)
q    = v / sum(v)
```

  Root geometry uses beta=1/2, a normalized mean of square roots. The
  probability control uses beta=1, an ordinary mixture. Both restore the
  original group log-sum-exp, and return **logits** rather than probabilities.
  They provide soft mixtures, not an actual permutation or a joint
  distribution over consistent assignments.
- Every ID fixed by **all** candidates keeps its exact logit. Every group's
  probability mass is preserved in exact arithmetic. The CPU kernel uses
  f64 internally, rounds outputs to f32, and rejects a group whose rounded
  exponential sum changes by more than 32 f32 epsilons relatively. Center
  very large common offsets first. Repeated rounding can accumulate. Other
  logits may change even if the correct answer should stay put; a model
  must still learn that distinction. Use explicit identity candidates.
- The VJP propagates to state and route logits, not to the integer maps.
  The plan is captured at forward time. Evaluate a new graph after changing
  scores. No GPU dispatch, provider gradients or hidden transcript access.

Rust: `st_tensor::ChoicePatch::new(candidates, ChoicePatchGeometry::Root)`,
then `plan.apply(&state, &routes)` for tensors or
`state.choice_patch(&routes, &plan)` for graph nodes. Python defaults to
`"root"`; pass `"probability"` for the control. WASM takes the same plan:

```js
const updated = state.choicePatch(routes, {
    candidates: [[0,1,2,3], [1,2,0,3]], geometry: "root",
});
const loss = updated.crossEntropyWithLogits(new Int32Array([1,3]));
loss.backward();
const gradient = routes.gradientValues();
loss.free();
updated.free();
```

## Resuming across storage layouts

New JSON and bincode weight files store logical row-major values. Older
files stored physical slices without a layout tag. If every supported
reading gives the same weights, no action is needed. Otherwise check the
original writer's layout **for each parameter** before migrating. Use a
fresh output directory: saving overwrites an existing weights file.

```python
import spiraltorch as st

# Example only: the original writer confirmed column-major storage for W.
from pathlib import Path

state = st.nn.load("old.bin", legacy_layouts={"W": "column_major"})
out = Path("migrated")
out.mkdir(exist_ok=False)
st.nn.save(out / "weights.bin", state)
restored = st.nn.load(out / "weights.bin")
```

Saving a list of weights writes only the weights. Saving a module with
`state_dict()` additionally creates a neighboring `.manifest.json`.

The same keyword works with `st.nn.load_json` and `st.nn.load_bincode`.
Values are `"row_major"`, `"column_major"`, or e.g.
`{"chimera": {"stripes": 2, "tile": 2}}` for a verified four-column layout.
Rust uses `st_nn::io::load_state_dict_json_with_layouts` or
`load_state_dict_bincode_with_layouts` and `st_tensor::CheckpointCoordinates`.
Unknown names and overrides of tagged weights are errors.

This converts **weights**, not training history. Old parameter fingerprints
describe physical storage; a transpose can match the wrong parameter.
Even an all-zero gradient can hide updates accumulated in mixed layouts.
New optimizer states distinguish logical fingerprints (`row-v1:`) and
mark layout-sensitive buffers. Do not edit an integrity-bound checkpoint
or re-sign guessed values. For ambiguous legacy states, verify and export
the weights using the original version and a known layout, then start a
new optimizer. This is not an exact resume. If the origin is unknown,
recover the writer's records before using the weights.
