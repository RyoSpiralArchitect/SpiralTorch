# Remember how edits are linked

Two signals can each say "clockwise or counterclockwise, half and half".
What if the second signal **undoes** the first? What if it **repeats** the
first? Mixing twice gives the same answer in both cases. Keep compatible
histories together until the point where a decision must be made. Both
Python snippets below use the same session and a native extension built
from this source checkout, not a previous wheel.

For long streams, tracked subsets, first visits, or differentiable joint
readouts after a branch-local handoff, use a [choice trace](choice-trace.md).

```python
import spiraltorch as st

a = [1, 2, 0, 3]  # 0 -> 1 -> 2 -> 0; 3 is untouched
b = [2, 0, 1, 3]  # inverse

def facts(histories, start=0):
    frame = st.choice_paths(histories)["frames"][-1]
    possible = {p[start] for p in frame["candidates"]}
    return frame["unanimous"][start], possible

assert facts([[a, b], [b, a]]) == (0, {0})                    # must return
assert facts([[a, a], [b, b]]) == (None, {1, 2})              # cannot return
assert facts([[a, a], [a, b], [b, a], [b, b]]) == (None, {0, 1, 2})
assert facts([[a, a], [b, b]], start=3) == (3, {3})           # unchanged
```

These are **conditional** conclusions. You supply the possible histories
and the starting ID. This is not a parser, a discovery algorithm or a
check that the histories are exhaustive. Even one dissenting path blocks
agreement. `None` means disagreement, not "none of the above". The
candidate set distinguishes a ruled-out value from an unresolved one.

## Soft readout

If a downstream model needs logits, pass the cumulative maps to a
[choice patch](choice-patch.md) on the **initial** state. One route
logit per history, in the supplied order. Repeated histories count
separately, even when they have the same endpoint.

```python
A = st.AutogradTensor
initial = A.constant(st.Tensor(1, 4, [6., 0., 0., 0.]))
routes = A.constant(st.Tensor(1, 2, [0., 0.]))
frame = st.choice_paths([[a, b], [b, a]])["frames"][-1]
joint = st.choice_patch(initial, routes, frame["candidates"])
assert joint.value().tolist() == initial.value().tolist()

# This different model forgets the link, allowing four histories.
first = st.choice_patch(initial, routes, [a, b])
local = st.choice_patch(first, routes, [a, b])
assert local.value().tolist() != joint.value().tolist()
```

Patch scores can be learned; the integer histories are not differentiated.
The normalized root mixture is not a probability over paths. Neither the
mixture nor a confidence threshold defines agreement. Omit an impossible
path from both inputs instead of downweighting it.

## Contract

- In Python, use lists or tuples at all levels, not arbitrary iterables.
  `paths[h][t][i]` is the new ID for old **local** ID `i` at edit `t` of
  history `h`. Every edit must be a permutation of the same IDs.
- The result includes frame zero (identity). In every frame,
  `candidates[h][i]` maps **initial ID to current ID**, the reverse
  direction to [transport orders](choice-transport.md).
  `unanimous[i]` stores the common destination or null.
- 1..64 histories of equal length, 1..63 edits, 2..64 IDs, at most
  4096 cells (`histories * (edits + 1) * IDs`). Large or incomplete
  requests fail rather than silently discarding branches.

Rust: `st_core::inference::choice_orbit::ChoicePathRequest { paths }.evaluate()?`.
WASM accepts the same nested arrays, for example:

```js
const a = [1, 2, 0, 3], b = [2, 0, 1, 3];
const { frames } = wasm.choicePathsObject({ paths: [[a, b], [b, a]] });
const end = initial.choicePatch(routes, {
    candidates: frames.at(-1).candidates, geometry: "root",
});
end.free();
```

For learned references through changing memory rather than supplied
histories, see [choice relay](choice-relay.md). It works on marginal
addresses and does not preserve correlations between branches.
To learn which pairs of edits go together without changing single-event
frequencies, see [choice weave](choice-weave.md).
