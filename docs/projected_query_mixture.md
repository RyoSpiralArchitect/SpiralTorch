# Geometry mixtures from query projections

`ProjectedQueryMixture` takes scores from several geometries and chooses a
convex combination **per batch item, head and query**. All keys at that query
share the same weights. For example, two channels can be a Poincare score
and a Euclidean chord score, already scaled into comparable units.

The raw mixture does not compute distances, mask keys or train the projection.
Use finite scores; do not pass a mask of negative infinities as a component.
The optional `causal_attention` read below applies a structural causal mask
and normalizes over visible keys. Neither operation can detect future
information already present in its inputs. Build them from causal features.

## Python

With the native `nn` feature, no torch or NumPy is needed:

```python
import spiraltorch as st

# Two heads, two queries, one key, two geometry channels per score.
mix = st.nn.ProjectedQueryMixture(
    [1, 2, 2, 1, 2],
    components=[0, 2, 0, 4, 0, 8, 0, 16],
    projection=[0.0] * 8,
)
assert mix.output == [1.0, 2.0, 4.0, 8.0]
grads = mix.backward([1.0] * 4)
assert grads.projection == [-0.5, 0.5, -2.0, 2.0, -1.0, 1.0, -4.0, 4.0]
```

With this seed the loss is the sum of scores. At equal weights, the
derivative of a two-channel score with respect to its first logit is
`(x0 - x1) / 4`. The second pair of gradients is for query 0, head 1,
not query 1, head 0.

### Adapt only the shared logits

The optional fourth argument is a flat `[H,K]` table. Rust adds it to each
`[B,Q,H*K]` projection row **before** softmax, as in a contextual byte
decoder router. Pass only the query-dependent part in `projection`; do not
add the same offset twice. Omitting the table is equivalent to a zero offset.

This example minimizes the sum of two mixed scores. The projection stays
fixed. Both queries favor the first channel, so their gradients reinforce
one another. Opposite seeds cancel instead.

```python
import spiraltorch as st

args = ([1, 1, 2, 1, 2], [0, 4, 0, 4], [0.0] * 4)
tape = st.nn.ProjectedQueryMixture(*args)
grad = tape.backward([1, 1])
assert grad.projection == [-1.0, 1.0, -1.0, 1.0]
shared = grad.sum_for_shared_logits()
assert shared == [-2.0, 2.0]
assert tape.backward([1, -1]).sum_for_shared_logits() == [0.0, 0.0]

updated = st.nn.ProjectedQueryMixture(*args, shared_logits=grad.sgd_shared_logits(0.25))
assert sum(updated.output) < sum(tape.output)
```

The pullback is a sum over batch and query, not a mean. It uses the Rust
`BroadcastAdjoint` reduction tree for the decoder's pointwise add. It is
computed on demand: an overflowing sum fails without discarding the local
gradients. This is the derivative of an additive table even if you start at
zero; it is not an extra gradient to add back into the projection.

### Learn from a causal read

Use the mixed scores as a pair bias **after** scaling QK by `1/sqrt(D)`.
The following example adapts only two shared logits, not Q/K/V or the
per-query projection. The first query can see values 0 and 4. The third
slot has an enormous bias but is still in the future.

```python
import spiraltorch as st

shape = [1, 1, 2, 3, 2]  # B, H, Q, S, K
scores = [2, -2, -2, 2, 1000, 1000, 2, -2, -2, 2, 4, 0]
mix = st.nn.ProjectedQueryMixture(shape, scores, [0.0] * 4)
q, k, v = [1, 1], [1, -1, 9], [0, 4, 12]
read = mix.causal_attention(q, k, v, head_dim=1, query_offset=1, key_lag=1)
assert read.output[0] == 2.0

# Loss = (first read - 1)^2 / 2. No loss on the second query.
grad = read.backward_router([read.output[0] - 1.0, 0.0])
table = grad.sgd_shared_logits(0.125)
assert table == [0.25, -0.25]

# Reuse the table for one query against the same keys and values.
single = st.nn.ProjectedQueryMixture([1, 1, 1, 3, 2], scores[:6], [0, 0], table)
after = single.causal_attention(q[:1], k, v, 1, 1, 1)
assert abs(after.output[0] - 1.0) < 0.1
```

Queries and read seeds are flat `[B,H,Q,D]`, keys and values `[B,H,S,D]`.
Query `i` sees slots through `query_offset + i` inclusive. The offset plus Q
must fit in S. Slot `j` reads key `max(0, j - key_lag)` but keeps its own
value and bias. Offset and lag default to zero. Each Q/K/V buffer is capped
at 1,048,576 values and `B*H*Q*S*D` at 16,777,216 before copying.

Use `read.backward_router(seed)` for errors on read values, or
`mix.backward(seed)` for errors on scores. Both return component and
projection gradients, not Q/K/V gradients. `sgd_shared_logits(rate)` subtracts
the rate times the summed gradient from the **saved** table. It never mutates
the tape: repeating the call proposes the same step. To continue training,
make a new mixture with the returned table, preserving head and component
order. Keep the unmodified projection separate. A zero rate validates the
gradient but preserves the saved table. A finite candidate is not a guarantee
of a lower loss or of finite logits with a different projection.

In real arithmetic, adding the same bias to every visible key does not
change the read. A large common shift can erase differences when the
forward scores are rounded to f32; keep the bias scale moderate. The
host attention pullback keeps the numerator of each score derivative as
a compensated sum. For the router gradient, `backward_router` contracts
these sums over visible keys before dividing by the common denominator.
This avoids training a common shift from independently rounded scores. Raw
`mix.backward` makes no such zero-sum assumption. The two paths therefore
need not be bit-identical when given independently rounded cotangents.

## WebAssembly

After initializing the package with the `nn` feature, pass an ordinary JS
array or a `Uint32Array` for the shape. You can reuse `mix.shape` directly.
Values are flat `Float32Array` views; subarrays need no manual slicing:

```js
const mix = new M.ProjectedQueryMixture(
    [1, 2, 2, 1, 2],
    Float32Array.of(0, 2, 0, 4, 0, 8, 0, 16),
    new Float32Array(8),
);
try {
    const grads = mix.backward(new Float32Array(4).fill(1));
    try {
        console.log(mix.output, grads.projection);
    } finally {
        grads.free();
    }
} finally {
    mix.free();
}
```

The same `mix.causal_attention(q, k, v, head_dim, query_offset, key_lag)`,
`read.backward_router(seed)` and `grad.sgd_shared_logits(rate)` methods
take typed arrays for buffers and JS numbers for scalars. Free the read and
gradient handles separately. The read survives `mix.free()` and the gradient
survives `read.free()`.

## Layout and ownership

| Flat buffer | Row-major shape |
| --- | --- |
| `components`, `grads.components` | `[B,H,Q,S,K]` |
| `projection`, `grads.projection` | `[B,Q,H*K]`, components fastest |
| `shared_logits`, `grads.sum_for_shared_logits()` | `[H,K]` |
| `mix.weights` | `[B,H,Q,K]` |
| `mix.output`, seed passed to `backward` | `[B,H,Q,S]` |

B, H, Q, S and K are batch, heads, queries, keys and components. On WASM,
pass the shared table as a fourth `Float32Array` (or omit it) and use the
same `grads.sum_for_shared_logits()` method. The two
router layouts have the same element count: passing one instead of the
other cannot be detected from a flat array. Use `mix.projection_shape` to
reshape the projection gradient. Key contributions are summed, not averaged.

Both clients use the same Rust reference (`execution_backend == "rust_f32_cpu"`),
including in WebGPU-enabled packages. They copy inputs and return independent
arrays. All axes must be positive, K must be 2 through 8 and the component
input may have at most 1,048,576 values. Repeated backward calls use the same
saved input without accumulating gradients. In Python, supply indexed sequences,
not mappings. A mapping can silently substitute defaults for missing positions.
On WASM, the limit applies to the view, not the offset into its backing buffer.

In Rust use `st_nn::query_mixture::ProjectedRouter::new(spec, &scores, projection, Some(table))`,
then `router.causal_plan(head_dim, query_offset, key_lag)?.forward(q, k, v)?`.
The read owns the three vectors. Pass `&seed` to `backward_router`.
For raw scores, `st_nn::query_mixture::projected_mixture(spec, &scores, projection, Some(&table))`
consumes the projection vector. Call `backward_projection(&seed)` and pass
its `projection` slice to `st_nn::query_mixture::sum_for_shared_logits(spec, &grad.projection)`.
`QuerywiseMixtureForward::from_projection` still accepts precombined logits
by reference. For resident WGPU tensors, `ResidentTensor::querywise_mixture`
instead accepts logical logits in `[B,H,Q,K]` order. Its `backward` result
exposes `logits()` in that same order. Reorder the projection axes explicitly
before using this interface; reshaping alone does not swap H and Q.

## Train from native language-model loss

Use `NativeCausalLm` to supply Q/K/V and compute the loss instead of
constructing a read seed. A route is local to **one call at one layer**.
It does not change subsequent ordinary logits, checkpoints or KV caches.
For example, from the repository root with the synthetic two-block model:

```python
import base64
import json
from pathlib import Path
import spiraltorch as st

root = Path("bindings")
weights = json.loads((root / "st-wasm/tests/native_causal_lm_cache_fixture.json").read_text())
model = st.NativeCausalLm.from_gpt2(
    weights["cases"][0]["config"],
    st.SafeTensorArchive.from_bytes(base64.b64decode(weights["weights"])),
)
case = json.loads((root / "fixtures/lm_metric_pair.json").read_text())

def route(table=None):
    return st.nn.ProjectedQueryMixture.from_metric_pair(
        case["shape"], case["coordinates"], case["raw_gain"],
        case["curvature"], case["projection"], table,
    )

layer, ids, labels = case["layer"], case["windows"], case["labels"]
loss, n, grad = model.router_loss_gradients(layer, route(), ids, labels=labels)
table = grad.sgd_shared_logits(case["rate"])
updated = route(table)
after, _, _ = model.router_loss_gradients(layer, updated, ids, labels=labels)
assert n == 2 and after < loss  # This fixture only, not a step guarantee.
last = model.router_logits(layer, updated, ids[:-1])
assert len(last) == 11

# Reuse the learned offsets. The cache owns them; do not add them again.
x, p = case["coordinates"], case["projection"]
prefix = st.nn.ProjectedQueryMixture.from_metric_pair(
    [1, 3, 2, 1], x[:2], case["raw_gain"], case["curvature"], p[:12], table,
)
root = model.router_prefill(layer, prefix, ids[:2], max_cache_values=68)
child = root.with_metric_suffix(ids[2:-1], x[2:], p[12:])
assert root.token_count == 2 and child.token_count == 4
assert len(child.last_weights) == 6  # H*K mixture probabilities, not key attention
assert max(abs(a-b) for a,b in zip(child.next_logits(), last, strict=True)) < 2e-6
```

The metric constructor accepts dimensions `[B,H,T,D]`, coordinates
`[B,T,D]` inside the open ball, one raw gain per head, negative curvature,
projection logits `[B,T,H*2]` and an optional `[H,2]` table. It builds
`[Poincare, Euclidean]` score channels with the same softplus gain.
The squared Euclidean distance is scaled by four to match the ball near
the origin. Coordinates and gains are frozen. Supply an ordinary
`ProjectedQueryMixture` for other geometries with 2 to 8 components.
Coordinates, scores and projections must depend only on the available prefix.

- A model route needs square `[B,H,T,T,K]` scores and the model's head count.
  The bias is added after the model's own QK scaling, including inverse-layer
  scaling. The decoder retains its key lag and causal mask during replay.
- Training uses flat `[B,T+1]` windows. Only the first T IDs **per row** are
  inputs. Labels have the same unshifted shape; -100 masks loss only.
  Without labels all T next tokens per row are scored. The objective is mean
  CE over selected tokens. Only the returned shared table is updated here.
- Inference uses flat `[B,T]` IDs. Output is flat `[B,V]` by default in Python,
  or `[B*T,V]` with `last_only=False`. This is the full-prefix reference.
- In Rust bind `let plan = model.router(layer, &router)?;` and call
  `plan.loss_gradients(&windows, Some(&labels))?` or `plan.logits(&ids, true)?`.
  Use `st_nn::query_mixture::MetricPairPlan::new(shape, curvature)?.project(...)`
  to construct the same pair. In addition to the read limits above, coordinate
  count is capped at 1,048,576 and B*T*T*D at 16,777,216.
- In WASM use `ProjectedQueryMixture.from_metric_pair` with Float32Array buffers.
  `model.routerLossGradients(layer, router, windows, labels)` takes Uint32Array
  windows and optional Int32Array labels. Read `loss` and `targetTokens` before
  `intoGradients()`, which consumes the loss handle. Call
  `model.routerLogits(layer, updated, ids, true)` for last-row inference.
  Free remaining handles, including gradients and routers, when done.

## Extend a routed KV cache

Prefill one sequence with a square router. The layer, component count and
optional shared table are fixed for the lifetime of the cache. Every append
returns an independent branch. To change the table, prefill again: later
layers' cached keys and values may already depend on it.

For Q new tokens and S total tokens (including the prefix):

- A metric pair takes only new coordinates `[Q,D]` and unshifted projection
  logits `[Q,H*2]`. It reuses the prefix coordinates, curvature and gains.
- An external router takes `with_score_suffix(ids, components, projection)`
  with scores `[H,Q,S,K]` including masked slots and logits `[Q,H*K]`.
  Keep component order and meaning consistent. The two modes cannot mix.

Only Q query rows are routed against S keys; the cache does not retain the
square score tape. Branching can still copy prefix buffers. `cache_values`
counts persistent f32 values in K/V, adapter history, last H*K probabilities,
an optional H*K table and, for a metric pair, S*D coordinates, H raw gains
and curvature. It is not a peak-memory limit: model, IDs, logits, caller
features, other live branches and temporaries are outside it.

In Rust use `NativeCausalLmRouterContext::new(&model, layer, &prefix, ids, budget)?`,
then `root.metric_suffix(q)?.forward(&new_ids, &coords, projection)?` or
`root.score_suffix(q)?` followed by the same forward call with scores.
In WASM use `model.routerPrefill(layer, prefix, ids, budget)`, then
`root.withMetricSuffix(newIds, coords, projection)` or `root.withScoreSuffix`.
Use Uint32Array IDs and flat Float32Array features. Read `child.nextLogits()`
and `child.lastWeights`; free every branch, including the parent.

## Route from the decoder's own queries

Use `model.query_geometry` when the text should determine both the geometry
coordinates and the mix. After binding a gate, the only sequence input is
token IDs. No externally predicted projection, tokenizer change or second
decoder pass is needed. This is an opt-in, CPU reference path.

For example, with the synthetic `model` from **Train from native language-model
loss** above:

```python
case = json.loads(Path("bindings/fixtures/query_geometry.json").read_text())
gate = model.query_geometry(
    case["layer"], case["parameters"], curvature=case["curvature"],
    radius=case["radius"], raw_gain=case["raw_gain"], decay=case["decay"],
)
step = gate.loss_gradients(case["windows"], [2, 5], labels=case["labels"])
assert step.target_tokens == 5
learned = step.sgd(case["rate"])  # returns a new gate; persist learned.parameters with the config
ids = case["windows"][:4]
logits, mix = learned.forward(ids, [1, 4])
root = learned.prefill(ids[:2], max_cache_values=79)
tail = root.with_suffix(ids[2:])
assert max(abs(a-b) for a,b in zip(logits, tail.next_logits(), strict=True)) < 2e-6
assert len(mix) == 24 and len(tail.last_weights) == 6
```

For each head of dimension D at one selected layer, use its actual query
vector q, **before** scaled dot-product attention. No K or V is replaced.

1. Bound the query as `u = q / sqrt(1 + dot(q,q))`. Its coordinate is
   `x = radius * u / sqrt(-curvature)`. Curvature is negative and
   `0 < radius <= 0.99`. Each head has its own trajectory.
2. Compare u to that head's **previous** exponentially weighted mean m.
   The innovation is `delta = u - m`, then `m = u - decay * delta`.
   The first position seeds m with u and has zero innovation. Decay is in
   `[0,1)`; nonzero values must stay nonzero and below 1 in f32. A decay
   of zero remembers just the previous query. Each batch row starts fresh.
3. The two logits are `[intercept + dot(slopes,delta), 0]`. A softmax mixes
   negative squared Poincare distance and its origin tangent counterpart
   `-4 * ||x_i - x_j||^2`, both with the same softplus gain. The mixed score
   is added to QK attention, preserving causal masking and any key lag.
   Positions are compared by their Q coordinates, not by a distance to K.

The flat parameter order is `[H,1+D]`, intercept first. Zero slopes give a
constant mixture, **not** ordinary attention. The coordinates still vary.
Only this gate is trained: all Q-producing parameters, base weights, other
adapters, curvature, radius, raw gain and decay stay frozen. The per-head
features do not depend on this gate, so the gradient terminates at the
selected layer. A proposed SGD step is not guaranteed to improve held-out loss.

Training uses `[B,T+1]` windows; labels are unshifted and -100 only masks
loss. The model checkpoint limit counts hidden-state replay and innovation,
not the separate router tape. Its two components, mixed scores and weights
retain `3*B*H*T*T + 2*B*H*T` elements, with the largest component buffer
independently limited to `2*B*H*T*T <= 1,048,576`.
Reads take `[B,T]`. Last-only limits logits to `[B,V]` but always
returns the full `[B,H,T,2]` mixture probabilities, not key weights.
The single-sequence cache retains K/V and adapter history plus
`(S+1)*H*D + H*(D+1) + 2*H + 4` f32 values (coordinates, means, parameters,
last probabilities, controls). An append computes only Q new rows against S
keys but may copy prefix storage. A new gate requires a new prefill.

Rust: `model.query_geometry(config, parameters)?` returns `QueryGeometryRouter`;
use `loss_gradients(&windows, [b,t+1], labels)?.sgd(rate)?`, then
`forward(&ids, [b,t], true)?` or `prefill(prompt, budget)?.with_suffix(&ids)?`.
WASM: `model.queryGeometry(layer, params, curvature, radius, rawGain, decay)`
returns a gate. Use `gate.lossGradients(windows, b, t+1, labels)`,
`loss.sgd(rate)`, `gate.forward(ids, b, t, true)` (read `logits` and `weights`),
or `gate.prefill(prompt, budget)` then `root.withSuffix(ids)`. Pass Uint32Array
IDs, Int32Array labels and Float32Array parameters. Free each handle.

## Cross-client fixture

From the repository root, with packages built from the same source:

```sh
python -I -B bindings/st-py/tests/test_nn_query_mixture.py -v
node bindings/st-wasm/tests/query_mixture.cjs /path/to/node/package.js
node bindings/st-wasm/tests/query_projection_memory.mjs /path/to/web/package.js
node bindings/st-wasm/tests/query_mixture_memory.mjs /path/to/web/package.js
```

The standalone Python command checks the installed package with foreign ML
imports blocked. Run the Node test against both the `nn` and `webgpu`
packages: the latter must still select CPU for this operator, with no device
request required. On hosts that support reserving a virtual ArrayBuffer
larger than 4 GiB, set `ST_TEST_WIDE_VIEW=1` for the optional offset test.

Both tests read `bindings/fixtures/projected_query_mixture.json`. Equal and
saturated logits give exact controls. A second case selects batch 1, head 0,
query 1 (zero-based): logical row 7, but projection row 8. Logits
`[0, log(2), log(5)]` give weights in the ratio 1:2:5. The seed `[2, -1]`
contracts the two score rows to `[4, -4, 8]`. Subtracting their weighted
mean 4.5 and multiplying by the weights gives the projection derivative
`[-0.0625, -2.125, 2.1875]`. Every other row must have exactly zero gradient.
