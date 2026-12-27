# When zero distance matters

A table of n points with d coordinates has shape (n, d). Use
`points.poincare_distances(query, curvature)` for a **list of n distances**.
A query with one row compares against every point. With n rows the comparison
is pairwise. No pair matrix, flattening or implicit clipping. Coordinates are
f32. Distances are f64, computed with the same open-ball metric as Poincare
attention, before squaring for a score, applying gain or reducing precision.

```python
import spiraltorch as st

names = ["\u821f\u5f71", "\u821f\u5370", "\u661f\u5f71"]
batch = st.z.encode_many(names, width=4)
points = batch.tensor
# Print both names in a collision. Reordering candidates is not a tie breaker.
print([[names[i] for i in g] for g in batch.report["coordinate_collisions"]])
q = points.gather_rows([0], backend="cpu")
d = points.poincare_distances(q, -1.)
assert d[0] == d[2] == 0. < d[1]
print([name for name, distance in zip(names, d) if distance == min(d)])

lifted = st.z.encode_many(names, width=4, encoding="lifted").tensor
d = lifted.poincare_distances(lifted.gather_rows([0], backend="cpu"), -1.)
assert d[0] == 0. and min(d[1:]) > 0.
```

The older `hyperbolic_distance` is a **single f32 estimate** on flattened
inputs. Its acosh argument can round to 1 for two close but unequal points.
Do not deduplicate text by zero distance. The strict metric uses
`2 asinh(sqrt(c) ||x-y|| / sqrt(a b)) / sqrt(c)`, where c is minus the
curvature, a = 1 - c ||x||² and likewise for b. Adding zero columns to
both points preserves this distance. Use a finite negative curvature.
A point on or outside the ball is an error, even compared to itself.

## An update that leaves the interior alone

```python
import spiraltorch as st

# A separate copy. Only the second row needs repair for radius 1.
raw = st.tensor([[.75], [2.]])
w = raw.clip_to_poincare(-1.)
assert raw.tolist() == [[.75], [2.]]
assert w.tolist() == w.clip_to_poincare(-1.).tolist()
assert w.tolist()[0] == [.75] and w.tolist()[1][0] < 1

tape = st.Hypergrad(-1., .1, 2, 1)
tape.accumulate_wave(st.tensor([[1.], [0.]]))
held = w.tolist()[1]
tape.apply_projected(w)  # updates w; clears accumulated gradient
assert w.tolist()[1] == held
assert abs(w.tolist()[0][0] - .718) < 1e-6
```

- `clip_to_poincare(k)` preserves strict interior rows bit for bit. Other
  finite rows move radially to approximately
  `(1 - 4 * f32::EPSILON) / sqrt(-k)`, checked again after f32 rounding.
  This is a feasibility repair, not a continuous retraction or a guarantee
  of a uniform margin. A point already closer to the boundary stays put.
- `apply_projected` changes **only** the last stage of a standalone CPU
  Hypergrad step on row-major weights. The usual gradient transform, scaling,
  optional bias, momentum and Topos saturation can still move a point.
  The tape's curvature must match its guard. An error commits neither weights,
  accumulated gradients nor momentum. For exact replay, select this method
  explicitly each time, including after a checkpoint. This is not a new
  Riemannian gradient, a different checkpoint type or a promise that an
  additional Euclidean step stays inside the ball.
- `apply`, `project_to_poincare`, the network trainer, paired Amegagrad
  and GPU routes do not automatically opt into this repair. Paired
  Hypergrad/Realgrad updates validate both tapes before committing a
  parameter, which is distinct from choosing a projection. The legacy
  radial map rewrites even interior rows as
  `tanh(norm / sqrt(-k))` times the unit vector and need not produce a point
  inside the curvature-specific ball. Neither constrained path can represent
  slope 2 with a single weight at k = -1.

Rust: `Tensor::clip_to_poincare`, `Tensor::poincare_distances`, and
`AmegaHypergrad::apply_projected`. In WASM use row-major Float32Array
inputs, at most 262144 cells each. No WebGPU or implicit mutation of the
JavaScript inputs. Returned weights must be used for the next step.

```js
const points = new Float32Array([.75, 2]);
const w = st.clipPoincareRows(points, 1, -1);
const tape = new st.Hypergrad(-1, .1, 2, 1);
try {
  tape.accumulateWave(new Float32Array([1, 0]));
  const next = tape.applyProjected(w);
  console.log(st.poincareDistances(next, new Float32Array([0]), 1, -1));
} finally {
  tape.free();
}
```
