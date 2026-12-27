# Follow only the relations you need

A box returns to the dock. Did it **visit** the inspection slot? The final
location alone cannot tell you. Track the box along every declared path;
mix *after* reading the history. This API needs a matching native build.

```python
import spiraltorch as st

# ID 0 starts at the dock. Each signal swaps it with inspection (I)
# or the spare slot (S) if it is still there. Keep paths II, IS, SI, SS.
inspect, spare = [1, 0, 2], [2, 1, 0]
start = st.choice_trace([0], width=3, paths=4, watch=1)
first = start.advance(maps=[inspect, inspect, spare, spare])
last = first.advance(maps=[inspect, spare, inspect, spare])
assert last.frame()["positions"] == [[0], [1], [2], [0]]
assert last.frame()["first_hits"] == [[1], [1], [None], [None]]

# Hypothetical path weights, not inferred from the final position.
law = st.AutogradTensor(st.tensor([[.4375, .3125, .0625, .1875]]))
query = dict(ids=[0], include_hits=True)
table = last.outcomes(**query)
masses = last.readout(law, **query).value().tolist()[0]
back = [(o["first_hits"][0], p) for o, p in zip(table["outcomes"], masses)
        if o["positions"] == [0]]
den = sum(p for _, p in back)
visited = sum(p for time, p in back if time is not None)
print(den, visited / den if den else None)  # 0.625 0.7
```

This is a conditional calculation given the menu and law, not sensor evidence.
Changing the law can change the answer. A visit is not a successful inspection.
If only two inventories survive, [bound a visit count across all pairings](choice-event-bounds.md).

## Keep labels with their probabilities

Three paths can collapse to two outcomes. Zipping those two labels with
the **original** three weights drops a path and can reverse the winner.
For inspection use `weighted` instead. It returns one record per outcome
with its path IDs and one probability per input row, in input order.

```python
import spiraltorch as st

cursor = st.choice_trace([0], width=2, paths=3, watch=1)
cursor = cursor.advance(maps=[[1, 0], [1, 0], [0, 1]])
laws = st.AutogradTensor.constant(st.tensor([[.5, .375, .125], [1., 0., 0.]]))
stay, moved = cursor.weighted(laws, [0], include_hits=True)
assert moved["outcome"]["positions"] == [1]
assert moved["paths"] == [0, 1] and moved["probabilities"] == [.875, 1.]
assert stay["paths"] == [2] and stay["probabilities"] == [.125, 0.]
```

The inspection snapshot accepts 1..64 laws. For derivatives use
`readout()`, not this list. Rust: `table.weighted(&laws)?`.
WASM: `cursor.weighted(laws, {ids:[0], include_hits:true})`.

## Current holders

A second kind of edit names objects, not slots. `holders=[2,0,4]` and
`shared=[2,0,1]` send object 2 to object 4's current slot, 0 to 2's,
and 4 to 0's, **simultaneously inside each path**. Include all referenced
objects in `starts`. Never replace their locations by independent averages
if only coherent tuples are possible.

```python
from itertools import permutations

moves = list(permutations(range(3)))
t = st.choice_trace([0, 1, 2, 3, 4], width=5, paths=6)
t = t.advance(holders=[0, 1, 2], maps=moves)
t = t.advance(holders=[2, 0, 4], shared=[2, 0, 1])
t = t.advance(holders=[4, 1, 3], shared=[1, 0, 2])
table = t.outcomes([0, 1])
pairs = [table["outcomes"][k]["positions"] for k in table["path_to_outcome"]]
assert pairs == [[2, 0], [1, 0], [2, 1], [0, 1], [1, 2], [0, 2]]
```

- **State:** width 2..64, paths 1..64, nonempty distinct initial IDs.
  Positions and optional first visits take space proportional to paths times
  tracked IDs per live cursor, independent of elapsed steps. Step 0 counts.
  The step counter stops at `u32::MAX`. Discard old cursors unless forking.
  Equal outcomes never merge the underlying paths. No automatic path expansion.
- **Direction:** supply one `shared` map or one forward map per path. Slot
  edits validate a whole permutation even for a single tracked ID.
  `frame()["positions"][p][i]` is the current slot of `starts[i]`.
  With all IDs tracked, `gather_orders()[p][slot]` gives the original ID,
  independent of starts order. For initial IDs 0,1,2 advancing by [1,2,0],
  gather by [2,0,1].
- **Read:** joint outcomes are sorted by requested positions and then
  optionally first visits (missing first). `path_to_outcome` maps original
  paths to compact columns. Query the table for each cursor; columns need
  not align across edits. No dense product or invented slot combination.
- **Learn:** supply one or more probability rows (one column per path).
  Each must have unit mass within eight f32 epsilons. Rust accounts for
  actual row mass in forward and backward. Only the law gets gradients,
  not IDs or permutations. The gradient of a constant outcome is zero.
  Zero probability does not erase the declared possibility.
- **Choose the right representation:** use [paths](choice-paths.md) for all
  frames, [relay](choice-relay.md) to differentiate through uncertain keys,
  or [weave](choice-weave.md) to learn the path law for two observed histograms.

## Rust and WebAssembly

Rust uses `st_core::inference::choice_orbit::ChoiceTraceSpec::build`,
`ChoiceTrace::advance` and `ChoiceTrace::outcomes`, then
`ChoiceTraceOutcomes::readout`. In a loaded WASM module `st`:

```js
const start = new st.ChoiceTrace({width: 3, paths: 1, starts: [0,1,2]});
const next = start.advance({shared: [1,2,0]});
try {
    console.log(next.gatherOrders()); // [[2,0,1]]
    console.log(next.outcomes({ids:[0,1]})); // joint positions [1,2]
} finally {
    next.free();
    start.free();
}
```

Use ordinary arrays (`Array.from` for typed rows) and snake_case request keys.
`next.readout(law, {ids:[0,1]})` returns a new AutogradTensor. Free owned
WASM handles after use, including intermediate cursors and tensor outputs.
