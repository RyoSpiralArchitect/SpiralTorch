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

For a trainable read, ask for **both** direct Q/K/V and routing derivatives
from the same seed. For example, on the second query above, all three values
are visible and equally weighted. Slots 0 and 1 use key 0; key 2 is unused.

```python
joint = read.backward([0.0, 1.0])
assert joint.key[0] == -joint.key[1] and joint.key[2] == 0.0
assert all(abs(dv - 1 / 3) < 1e-6 for dv in joint.value)
dq, dk, dv = joint.query, joint.key, joint.value
table = joint.router.sgd_shared_logits(0.125)
```

This pullback treats Q, K, V, component scores and projection logits as
independent inputs. If you computed scores or logits from Q yourself, also
propagate `joint.router.components` and `joint.router.projection` through
those functions and add their Q contributions. The native LM joint loss
does this for its built-in query geometries. For frozen Q/K/V,
`backward_router` avoids allocating or narrowing their derivatives.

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

For joint training use `const joint = read.backward(seed)`. Read the
`joint.query`, `joint.key` and `joint.value` arrays first. Then
`const grad = joint.intoRouter()` transfers the router gradients and
**consumes** the joint handle. Free `grad`, not the consumed handle.
If you do not transfer the gradients, call `joint.free()` instead.

## Layout and ownership

| Flat buffer | Row-major shape |
| --- | --- |
| `components`, `grads.components` | `[B,H,Q,S,K]` |
| `projection`, `grads.projection` | `[B,Q,H*K]`, components fastest |
| `shared_logits`, `grads.sum_for_shared_logits()` | `[H,K]` |
| `mix.weights` | `[B,H,Q,K]` |
| `mix.output`, seed passed to `mix.backward` | `[B,H,Q,S]` |
| `read.output`, read seed, `joint.query` | `[B,H,Q,D]` |
| `joint.key`, `joint.value` | `[B,H,S,D]` |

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
The read owns the three vectors. Use `read.backward(&seed)?` for
`CausalReadGradients` or `read.backward_router(&seed)?` for just the router.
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
the origin. The table-only example leaves both metrics fixed. Supply an ordinary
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

## Learn the metric from the same LM loss

For a router built by `from_metric_pair`, continue the score pullback into
the **shared coordinates**, **raw gains** and **negative curvature**. Using
the original `grad` and `case` above, take one metric-only step instead of
updating the table. The base decoder and projection stay fixed:

```python
metric = grad.metric_gradients()
candidate = metric.sgd(coordinate_rate=1.0, gain_rate=1.0, curvature_rate=1.0)
trained = st.nn.ProjectedQueryMixture.from_metric_pair(
    case["shape"], candidate.coordinates, candidate.raw_gain,
    candidate.curvature, case["projection"],
)
new_loss, _, _ = model.router_loss_gradients(layer, trained, ids, labels=labels)
assert new_loss < loss  # This synthetic fixture only.
next_logits = model.router_logits(layer, trained, ids[:-1])
```

In Rust use `let metric = loss.gradients.metric_gradients()?;` and
`let candidate = metric.sgd(1., 1., 1.)?;`. Construct a **new**
`MetricPairPlan` using the candidate curvature before projecting. In WASM use
`const metric = grad.metric_gradients(); const candidate = metric.sgd(1, 1, 1);`
and the same three fields as Python. Free both handles separately. Neither
operation consumes `grad`. The pullback also works on the gradients from
`mix.backward`, `read.backward_router` and the router part of `read.backward`.
Raw component tapes cannot recover metric inputs and reject this operation.

* Coordinates are independent inputs in `[B,T,D]`. Each receives both
  endpoint contributions, summed over heads and both channels. A coordinate
  can have a gradient even when its own target is ignored. Backpropagate
  these gradients yourself if another model produced the coordinates.
* `metric.raw_gain` is the derivative **before** softplus, one per head.
  `metric.curvature` is with respect to the signed value, not its magnitude.
  Only the Poincare channel depends on curvature. The pullback starts from
  the returned f32 component gradients and uses compensated host reductions.
* The gradient retains immutable metric inputs, not distance tapes. SGD is
  an ordinary coordinate step, not a Riemannian retraction. Rates are finite,
  nonnegative and must survive f32 conversion. Zero freezes a group. Invalid
  updates fail without clipping: curvature must stay negative, all coordinates
  must be inside the **new** ball and both score channels must remain finite.
* Reuse the original projection and any shared table explicitly. After any
  update, prefill a fresh cache from the updated prefix; old contexts keep
  their original metric. For a suffix, supply only its new coordinates.
  The example fits one window, not a coordinate generator for unseen tokens.

## Learn coordinates for new sequences

Use `metric_encoder` instead of learning one coordinate table per window.
The map shares a single affine transform across tokens, positions and heads.
By default it reads the frozen embedding of the current token plus its absolute
position, not a future target or a contextual hidden state. By default one
layer adds the equal-weight mean of the Poincare and origin-matched flat
score biases. This trains positions **in the metric**, not token embeddings
or decoder weights. To learn the mixing weights too, see the next section.

With the same synthetic `model` as above, but a fresh fixture:

```python
case = json.loads(Path("bindings/fixtures/lm_metric_encoder.json").read_text())
encoder = model.metric_encoder(
    case["layer"], case["dimension"], case["parameters"], case["raw_gain"],
    curvature=case["curvature"], radius=case["radius"],
)
loss = encoder.loss_gradients(case["windows"], [1, 5], labels=case["labels"])
trained = loss.sgd(case["rate"], 0, 0)  # affine only; freeze gains and curvature
ids = case["transfer"]  # different tokens, no targets or updates
points = trained.coordinates(ids, [1, 4])
positions = trained.with_chart_source("position")
assert positions.chart_source == "position" and trained.chart_source == "combined"
assert positions.coordinates(ids, [1, 4]) == positions.coordinates(ids[::-1], [1, 4])
logits = trained.logits(ids, [1, 4])
prefix = trained.prefill(ids[:2])
cached = prefix.with_suffix(ids[2:]).next_logits()
assert max(abs(x - y) for x, y in zip(cached, logits, strict=True)) < 2e-6
```

* Choose the inputs to the affine map with `encoder.with_chart_source(source)`.
  The default `"combined"` sums the two embeddings. `"token"` uses the
  token table alone; `"position"` uses only absolute positions, restarting
  at zero in each batch row. A suffix starts at the cached prefix length.
  The decoder still receives both embeddings, and an attached gate still
  reads decoder queries. Changing the source reuses the weights, not the
  previous cache or any learned calibration. Select it **before** fitting.
  Rust accepts `CausalEmbeddingSource::{Combined, Token, Position}`;
  WASM uses `encoder.withChartSource("position")` and `encoder.chartSource`.
  See the [joint learning control](metric_policy_selector.md#learn-the-chart-and-the-gate)
  for why the chart's input matters when interpreting a gate.
* Each of the D rows of `parameters` is an intercept followed by W weights
  for decoder width W. Given the affine output u, the coordinate is
  `r u / sqrt(1 - k ||u||^2)`, where `0 < r <= 0.99` and signed curvature
  `k < 0`. The bound keeps the point inside the open ball. This chart is
  not an exponential map. Both channels depend on these coordinates.
* `loss.gradients` follows the affine layout; `raw_gain_gradients` is per head.
  `curvature_gradient` includes the explicit distance derivative **and** the
  chart derivative. These are the three SGD rate groups in order. The
  proposal validates finite parameters and negative curvature, not that
  every future score is representable or that a step improves the loss.
* After an update start a new prefix. Appends encode only the new rows at
  their absolute offsets. Relative to the metric-pair KV budget below (no
  shared table), count another `D*(W+1)+1` words for the map and radius.
  Zero initialization collapses all pairs and gives zero distance gradients;
  start with a nonconstant map.
* Rust: bind `model.metric_encoder(config, parameters, raw_gain)?` using
  `st_nn::causal_lm::MetricEncoderConfig`. In WASM use
  `model.metricEncoder(layer, D, parameters, rawGain, k, r)` with two
  `Float32Array` inputs. Use `lossGradients(windows, B, T+1, labels)`,
  `logits(ids, B, T, true)`, and `prefill(prompt, budget).withSuffix(ids)`
  with unsigned 32-bit IDs and optional signed 32-bit labels. Keep and
  free each handle separately, including the prefix and its branch.

## Learn when to use the curved channel

`encoder.with_query_policy(router)` keeps the encoder's decoder, QKV,
layer, chart, gains and distances. From `query_geometry` or `query_energy`
it uses the intercepts, slopes, innovation feature mode and mean decay.
The layer, width and number of heads must match. This transfers a policy,
**not** the donor's QKV updates, score basis, optimizer or KV state.

The local decoder's actual Q rows determine the Poincare/flat mix in the
same pass that applies the score bias. Gradients flow through both the
coordinates and the policy, with the decoder frozen. Compare from one
common starting point using the synthetic `encoder` above, before any SGD:

```python
q = json.loads(Path("bindings/fixtures/query_geometry.json").read_text())
controls = {k: q[k] for k in ("curvature", "radius", "raw_gain", "decay")}

def attach(metric, rows):
    gate = model.query_geometry(q["layer"], rows, **controls)
    return metric.with_query_policy(gate)

def fit_loss(metric):
    return metric.loss_gradients(q["windows"], [2, 5], labels=q["labels"])

neutral = attach(encoder, [0.0] * len(q["parameters"]))
step = fit_loss(neutral)
assert step.loss == fit_loss(encoder).loss  # zero logits give 50/50
metric_only = step.sgd(1, 1, 1)
policy_only = step.sgd_joint(0, 0, 0, 16)
joint = step.sgd_joint(1, 1, 1, 16)

# Fit two controls from neutral, without moving the metric.
constant = step.sgd_policy(intercept_rate=16, slope_rate=0)
dynamic = step.sgd_policy(intercept_rate=0, slope_rate=16)
assert constant.policy_parameters[1::2] == [0.0] * 3
assert dynamic.policy_parameters[::2] == [0.0] * 3

# A different control: remove the learned slopes AFTER a joint update.
# The fixture has three heads and head width one: [intercept, slope].
static = joint.policy_parameters
static[1::2] = [0.0] * 3
intercepts = attach(joint, static)
for name, branch in [("metric", metric_only), ("policy", policy_only),
                     ("intercepts + metric", intercepts), ("joint", joint)]:
    print(name, fit_loss(branch).loss)  # training CE, not held-out quality

probe = [9, 0, 10, 8]  # no targets
logits, weights = joint.forward(probe, [1, 4])
tail = joint.prefill(probe[:2]).with_suffix(probe[2:])
assert max(abs(x - y) for x, y in zip(logits, tail.next_logits(), strict=True)) < 2e-6
assert len(weights) == 1 * 3 * 4 * 2 and len(tail.last_weights) == 3 * 2
```

* `sgd` freezes the policy. `sgd_joint` requires one and takes separate
  rates for the affine chart, raw gains, signed curvature and policy.
  `without_query_policy()` restores 50/50 **at the current metric**, not
  the initial model. Returned arrays are copies. The three policy getters
  and `policy_gradients` return None on the fixed path.
* Rust and Python `loss.sgd_policy(intercept_rate, slope_rate)` and WASM
  `loss.sgdPolicy(interceptRate, slopeRate)` require an attached gate and
  freeze the entire metric. The first rate applies to the log-odds offset
  in each head, the second to all its component slopes or its single energy
  slope. Zero freezes existing entries, including nonzero slopes. Equal
  rates `r` reproduce `sgd_joint(0,0,0,r)`. See the
  [two-slot retrieval control](metric_policy_selector.md) for a complete fit.
* `forward` returns logits and `[batch,heads,time,2]` mixture probabilities,
  even for last-only logits. These are not attention probabilities over keys.
  The first query uses its intercept alone. Each immutable KV fork retains
  the running mean, not a second Q history. Add W + 4 + policy parameter
  count to the fixed cache budget, independent of prefix length. Start a
  fresh prefix after an update. This is not a combined checkpoint format.
* Rust uses the same method names and returns `QueryGeometryRead`.
  WASM uses `encoder.withQueryPolicy(gate)`, `loss.sgdJoint(1,1,1,16)`,
  `encoder.withoutQueryPolicy()` and `context.lastWeights`. The handle from
  `forward(ids, B, T, true)` owns `logits` and `weights`; free it separately.

## Route between two learned charts

Use `left.with_query_policy(gate).product(right)` to route between two
charts. Each can select position, token or combined features and a
Poincare, categorical Fisher-Rao or complex projective chord distance.
See the [product example
and controlled retrieval task](metric_product.md) for masked training,
prefix reuse and a test for cues reaching the chart without the gate.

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
By default only this gate is trained: all Q-producing parameters, base weights, other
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
last probabilities, controls) for the default gate. A nonzero self bias
costs one extra value per gate. An append computes only Q new rows against S
keys but may copy prefix storage. A new gate requires a new prefill.

Rust: `model.query_geometry(config, parameters)?` returns `QueryGeometryRouter`;
use `loss_gradients(&windows, [b,t+1], labels)?.sgd(rate)?`, then
`forward(&ids, [b,t], true)?` or `prefill(prompt, budget)?.with_suffix(&ids)?`.
WASM: `model.queryGeometry(layer, params, curvature, radius, rawGain, decay)`
returns a gate. Use `gate.lossGradients(windows, b, t+1, labels)`,
`loss.sgd(rate)`, `gate.forward(ids, b, t, true)` (read `logits` and `weights`),
or `gate.prefill(prompt, budget)` then `root.withSuffix(ids)`. Pass Uint32Array
IDs, Int32Array labels and Float32Array parameters. Free each handle.

For a learned static control, initialize the slopes to zero and use
`loss.sgd_intercepts(rate)` in Rust or Python, or `loss.sgdIntercepts(rate)`
in WASM. This returns a new gate, changing only the first parameter per
head. Existing nonzero slopes stay nonzero: this is an update mask, not
a conversion to a static router. See the [cue switch](query_geometry_cue.md)
for a paired test against ordinary attention and shorter history.

### Signed source control

To keep the innovation gate while removing both distance channels, use
`gate.with_signed_source_axis(0)` (Rust: add `?`) or
`gate.withSignedSourceAxis(0)` (WASM). This returns another immutable gate.
The head-local axis must be an integer in `[0,D)`. For source position j,
take **its bounded query**, not its key, and set `s = softplus(raw_gain) * u[j,axis]`.
The two channels are now `[-s,+s]`, independent of the receiving position.
The position-specific mixture still uses the full innovation vector.
At probability 0.5 the bias cancels, unlike an equal mixture of distances.
No distance, curvature or radius enters this score. Existing config
validation, QK scoring, key lag and causal masking still apply.

Persist the score key (Rust `score_basis().key()`, Python `score_basis`,
JS `scoreBasis`) alongside parameters, config and the innovation energy
flag below. Axis zero is valid. Recreate the gate before prefilling;
a previous KV cache cannot be reused across modes. Both SGD methods retain
the selected features and score basis.

```python
control = gate.with_signed_source_axis(0)
trained = control.loss_gradients(windows, shape, labels=labels).sgd(0.25)
make = model.query_energy if trained.uses_innovation_energy else model.query_geometry
restored = make(layer, trained.parameters, **controls)
restored = restored.with_score_basis(trained.score_basis)
logits, channels = restored.forward(prompt, [1, len(prompt)])
```

The cache replaces `S*H*D` coordinates with `S*H` scalar features and
counts one extra control for the selected axis. The moving mean is still
`H*D`. This reduces persistent history for wide heads; it does not remove
the quadratic pair tape on full reads or imply a runtime speedup.

### Rotation-invariant features

There are two independent choices. Both default to off:

- **Gate**: `model.query_energy` (JS `queryEnergy`) takes the same arguments
  as `query_geometry`, but flat **[H,2]** parameters, intercept then slope.
  It scores `b + w * ||u - m_previous||^2`. The first feature is zero.
  The full running mean is still updated separately per head. Only one
  feature per query and head is saved for the slope gradient. The cache
  counts 2H parameters instead of H(D+1), plus one mode word.
- **Sources**: `gate.with_signed_source_energy()` (JS `withSignedSourceEnergy()`)
  returns a new gate. Replace both distances by `[-g*r, +g*r]`, where
  `r = min(1, ||u_source||^2)` uses the bounded query at the source, not
  K or its temporal innovation. The clamp handles roundoff at the unit
  boundary. Same cache cost as the signed axis, which it replaces.

Read `uses_innovation_energy` and `uses_source_energy` as methods in Rust,
properties in Python, or `usesInnovationEnergy` and `usesSourceEnergy`
in JS. No axis and no source energy no longer identifies metric routing. Do not infer
the gate mode from the parameter count: the layouts coincide when D=1.

Under a common orthogonal transform per head, bounded queries and their
running means transform together. Their squared norms and the two metric
distances are invariant in exact arithmetic. For unchanged QK scores,
rotate K with Q. A fixed axis or a fixed vector of component slopes does
not have this guarantee. See the [two-cue control](query_geometry_cue.md#two-cues-and-a-rotated-frame).

## Signed pair scores

Use `gate.with_score_basis(QueryScoreBasis::SignedCosine)?` in Rust
(`st_nn::causal_lm::QueryScoreBasis` also parses the keys below).
Python: `gate.with_score_basis("signed_cosine")`. WASM:
`gate.withScoreBasis("signed_cosine")`. All return new gates.

| Key | Pair of scores before multiplication by softplus(raw_gain) |
| --- | --- |
| `metric` (default) | -D^2, -4d^2 |
| `axis:0`, `axis:1`, ... | -u[j,axis], +u[j,axis] |
| `energy` | -r[j], +r[j] |
| `signed_cosine` | +cos(Q[i],Q[j]), -cos(Q[i],Q[j]) |
| `signed_tangent` | -4d^2, +4d^2 |
| `signed_poincare` | -D^2, +D^2 |
| `odd_poincare` | +S, -S |
| `odd_past` | +S, -S for j < i; zero on the diagonal |

D and d are respectively geodesic and Euclidean distances between
the two ball coordinates. Cosine uses raw query rows, not keys, and
returns zero if either is zero. Like axis and energy, it ignores
curvature and radius after config validation. The five signed pair
modes retain S*H*D source values (raw Q for cosine, ball coordinates
otherwise) and one more control word than metric. At equal gate weights
their bias is zero. Adjusting the mixture can reverse a preference,
not just change its strength. Gate-only updates leave the Q projection fixed.
See the [equal-radius control](query_geometry_cue.md#equal-radius-control).

For `QueryScoreBasis::OddPoincare`, let q and s be the projected read
and source in the ball. Use the part of the negative squared distance
that changes sign when reflecting the source through the origin:

```text
S(q,s) = (D(q,-s)^2 - D(q,s)^2) / 2
```

This preserves the score gap between s and -s and gives zero geometric
bias to an orthogonal cue, **not** zero attention. It does not subtract
the diagonal: `S(q,q) = D(q,-q)^2 / 2`. Joint QKV training differentiates
both arguments, including both contributions on the diagonal. See the
[antipodal comparison](query_geometry_cue.md#antipodal-contrast).

To keep ordinary QK on the diagonal while applying S only to earlier
tokens, use `gate.with_score_basis(QueryScoreBasis::OddPoincarePast)?`.
This is **not** a self-attention mask. It removes only the geometric
self score and its pullback, not the current token's value or the
gradient through ordinary attention. Two identical vectors at different
positions still interact. Cached suffixes use absolute token positions.
See the [diagonal comparison](query_geometry_cue.md#isolate-the-diagonal).

Python: `gate.with_score_basis("odd_past")`. WASM:
`gate.withScoreBasis("odd_past")`. Substitute `"odd_poincare"` for
the inclusive version. Start a fresh cache when switching bases. The
default is still `metric`. Older readers need an upgrade to load either
key; exhaustive Rust matches on `QueryScoreBasis` or `MetricChannels`
need arms for `OddPoincare` and `OddPoincarePast`.

## Separate current and past attention

Use `odd_past` to select between earlier items and a signed scalar to
control how much the current value competes with them. The scalar also
works with other score bases, **in addition to** any diagonal they supply.
For Q queries appended to S-Q cached keys, the attention score is

```text
ordinary_QK(i,j) + mixed_geometry(i,j) + self_bias * [j == S-Q+i]
```

At fixed gate, QKV and gain, this changes the odds of the current slot
against every earlier slot by the same factor `exp(self_bias)`. It cannot
reorder the earlier slots. It is not a mask or a change to the gate logits.
The scalar is shared across heads at the routed layer, not chosen per token.

```python
# Each pair of rows ends with two distinct answer IDs.
past = gate.with_score_basis("odd_past").with_self_bias(0.0)
loss = past.paired_loss_gradients(windows, [2, 5], pair_mix=0.5)
learned = loss.step_with_gain_and_self_at_distance(0.125)
print(loss.self_bias_gradient, learned.self_bias)
reset = learned.with_self_bias(0.0)  # same learned gate and gain, no refit
```

Rust uses `with_self_bias(bias)?`, `self_bias()`, `self_bias_gradient()` and
`step_with_gain_and_self_at_distance(distance)?`. WASM uses `withSelfBias`,
`selfBias`, `selfBiasGradient` and `stepWithGainAndSelfAtDistance`.
The pullback sums the current-slot score derivatives before f32 narrowing.
It excludes this offset from the component multiplier derivative. The new
step normalizes **one** vector containing gate, raw gain and self bias,
leaving QKV fixed. Other steps keep the self bias fixed. Losses from
different biases cannot be merged.

Zero is the default and is omitted from the checkpoint, preserving old
bytes. Nonzero values require an updated reader and cost one extra cache
value per affected expert, including in a blend. Start a fresh prefill
after changing a gate. A metric encoder importing only the gate policy
does not import the donor's score bias. Use `--paired-self` with the
[two-way transfer test](#transfer-a-trained-router) or see the
[controlled payload example](query_geometry_cue.md#learn-a-separate-current-slot-score).

## Centered gate updates

The ordinary gate logits are `b + w.x` for a component vector or scalar
innovation energy x. To reduce coupling between intercept and slope
updates, use SGD in coordinates `a = b + w.mu`, with centered features
`x - mu`. The forward pass, loss and reported gradients are unchanged.
The returned snapshot stores ordinary b and w. No center belongs in the
checkpoint, the next forward pass or the KV cache.

```python
loss = gate.loss_gradients(windows, shape, labels=labels)
centers = loss.feature_centers
updated = loss.sgd_centered(0.125)
```

In Rust use `loss.feature_centers()` and `loss.sgd_centered(0.125)?`.
WASM exposes `loss.featureCenters` and `loss.sgdCentered(0.125)`.
Feature centers are flat, head-major [H,D] for component gates or
[H,1] for energy gates. Each target token contributes once, not each
sequence. Only query positions with active **shifted** targets enter
the mean. An unscored query may still affect subsequent predictions:
its contribution to the original loss gradient is **not** removed.

For a fixed batch mean mu, the stored slope direction becomes
`d = g_w - mu * g_b`, the intercept direction `g_b - mu.d`. The transform
uses the f64 sums before rounding, not the reported f32 gradients.
Rate-based centered SGD keeps its original f32 mean and direction
rounding. The loss retains the f64 gradient sums and means alongside
their f32 views, not a copy of the full activation tape. The same
learning rate need not give the same parameter travel. In particular,
with just one direct observation, centering can remove the slope
signal. Ordinary SGD remains available and no batch-dependent state
persists. See the [matched control](query_geometry_cue.md#batch-composition-and-centering).

## Compare gate updates at fixed distance

Use one loss snapshot to vary direction without silently changing the
Euclidean step budget. Each call returns an independent gate; it does
not advance another branch or mutate the inference cache.

```python
loss = gate.loss_gradients(windows, shape, labels=labels)
v = loss.feature_variances
plain = loss.step_at_distance(1 / 32)
centered = loss.step_centered_at_distance(1 / 32)
local = loss.step_variance_at_distance(1 / 32, damping=1 / 64)
fixed = loss.step_variance_at_distance(1 / 32, 1 / 64, reference_variance=0.01)
```

Rust uses the same methods (call `feature_variances()`, pass `None`
or `Some(value)` as the third argument). WASM exposes
`featureVariances` (Float64Array), `stepAtDistance`,
`stepCenteredAtDistance` and `stepVarianceAtDistance` (omit or pass
null for local variance). The ordinary SGD methods still take rates.

For each head, v is the population mean squared distance from its mean
feature over active shifted target positions. This is a scalar covariance
trace, not a per-axis variance or full whitening. It is computed in f64
from the existing feature tape, with one extra stored scalar per head.
All distance methods use the f64 sums. Centered and variance steps also
use the **unrounded** f64 mean through normalization: inverse variance
can amplify even half an f32 spacing of error in the mean. Reconstructing
the step from the displayed f32 views is therefore approximate. The variance
step uses h = g_w - mu * g_b, d = h / (damping + v) and the stored-coordinate direction
(g_b - mu.d, d). A reference replaces v for every head. Positive damping
must be in the normal f32 range; reference variance must be finite in
[0, f32::MAX]. A one-target batch has zero dispersion; damping still
matters if indirect gradients move slopes.

Normalize the negative direction once across **all** heads. Zero distance
keeps the original parameters after validating any damping and reference.
A positive step needs a finite nonzero
direction, representable f32 motion (relative vector and length error
at most 1e-4), and a strictly negative raw gradient dot realized step
for both the internal sums and the reported f32 gradients.
This is a first-order check, not a guarantee of lower loss. A fixed
distance can amplify tiny gradients. Rebuild the routed cache after an
update. See the [timing control](query_geometry_cue.md#equal-travel-updates).

## Train the gate and its QKV projection

Use the opt-in joint loss when the geometry should change what the
decoder projects. The default loss still computes gate gradients only.
Rust owns both paths; Python and WASM copy flat buffers across the boundary.

```python
# windows and labels are flat [batch, length], before shifting.
step = gate.qkv_loss_gradients(windows, [batch, length], labels=labels)
updated = step.sgd_joint(gate_rate=0.01, qkv_rate=0.001)
logits, weights = updated.forward(prompt, [1, len(prompt)], last_only=True)
cache = updated.prefill(prompt)
```

Rust: `gate.qkv_loss_gradients(&windows, [batch, length], Some(&labels))?`
then `step.sgd_joint(gate_rate, qkv_rate)?`. WASM:
`gate.qkvLossGradients(windows, batch, length, labels)`, then
`step.sgdJoint(gateRate, qkvRate)`. Free WASM handles when finished.

* Q, K and V weights of **one** routed block are trainable. The bias,
  layer norms, other projections, adapters, score controls and all other
  blocks stay fixed. The gate sees both component and energy features
  through their existing, separate constructors. All eight score bases work.
* The ordinary attention pullback uses the routed bias. Q additionally
  receives gradients from both endpoints of each geometry score and
  through the running mean, even at earlier positions without a scored
  label. Signed cosine uses a zero derivative for the neutral zero-row
  branch. The source energy clamp stops gradients on overshoot.
  The joint path computes direct Q/K/V and router derivatives in one
  attention score traversal. Unlike the independent-input read, it keeps
  a separate f64 score adjoint for the query feature path and contracts
  signed channel weights before narrowing. It uses host f64 reductions, not a GPU kernel
  or an end-to-end f64 decoder.
* The gate exposes `qkv_weights` and the loss exposes `qkv_gradients`
  (`qkvWeights`, `qkvGradients` in JS). These are flat output-major
  `[3 * width, width]` in Q, K, V order, transposed relative to HF
  Conv1D. The QKV gradient is absent on gate-only losses. Joint training
  enforces the native QKV limits (at most 2^22 weights and 2^30
  contraction terms per call) plus the query and checkpoint budgets.
* Merge joint losses only with joint losses from the same snapshot.
  Set either rate to zero to freeze that side. Existing gate-only steps
  such as `sgd` never update QKV. Both rates must be finite and
  nonnegative and nonzero rates must survive conversion to f32.
* Use the returned router for subsequent training or inference. Recompute
  prefix features and start a **new** cache after changing QKV. The old
  gate, base model and existing cache stay unchanged. Gate parameters alone
  are not a checkpoint for this path. This API does not write into a
  separate QKV AdamW trainer or export an HF model.

## Transfer a trained router

Use the same original GPT-2 archive and config on each side. Attach the same
LoRA and geometry artifacts and select the same readout accumulator first.
The base identity includes key lag. Model import and local resource limits
still apply: a native model need not fit in WASM.

```python
payload, pin = updated.checkpoint_with_id()  # bytes, "sha256:..."
# Transport the exact bytes and retain the expected ID separately.
restored = base.restore_query_geometry(payload, pin)
cache = restored.prefill(prompt)
next_step = restored.qkv_loss_gradients(windows, [batch, length], labels=labels)
continued = next_step.sgd_joint(gate_rate=0.01, qkv_rate=0.001)
```

Rust: `let (payload, pin) = updated.checkpoint()?;` then
`let restored = base.restore_query_geometry(&payload, &pin)?;`.
In WASM, pass a host `Uint8Array` and a string, not a list of numbers:

```js
const restored = base.restoreQueryGeometry(payload, pin);
try {
    const saved = restored.checkpoint();
    try {
        // Both properties are copies, valid after freeing the handle.
        const bytes = saved.payload;
        const expectedId = saved.id;
    } finally { saved.free(); }
} finally { restored.free(); }
```

The Rust format `spiraltorch.query_geometry_qkv.v1` stores a length-prefixed
header (including layer, feature kind, score key and f32 control bits), then
gate parameters and one full output-major QKV matrix as little-endian f32.
Even a gate-only snapshot includes that matrix and must fit the QKV limit.
Keep the expected digest in a trusted location: a digest sent alongside
untrusted bytes does not authenticate their origin.

This restores **model state** for inference and stateless SGD, not AdamW
moments, learning rates, data order, random state, pending gradients or KV
history. Rebuild the cache; do not merge gradients across restores. State
bytes round-trip exactly, but arithmetic can differ across host builds.

To test transfers in both directions with just the bundled synthetic
fixtures, install the native extension and build the Node-target WASM
package with `nn`. From the repository root:

```sh
python bindings/st-py/tests/query_geometry_transfer.py /path/to/spiraltorch_wasm.js
```

This checks all eight score bases with both feature modes, including
reserialization, the next SGD update and full versus cached reads.

## Resume joint AdamW

To continue training with the same moments, save the **optimizer** rather
than just its router. Start from a query gate, and always compute the next
joint loss on the optimizer's current router:

```python
opt = gate.adamw(0.9, 0.999, 1e-5)
loss = opt.router().qkv_loss_gradients(windows, [batch, length], labels=labels)
opt = opt.step(loss, 1 / 256, 1 / 512, 0.0, 0.01)
payload, pin = opt.checkpoint_with_id()
resumed = base.restore_query_adamw(payload, pin)
assert resumed.steps == (1, 1) and resumed.revision == 1
loss = resumed.router().qkv_loss_gradients(windows, [batch, length], labels=labels)
gate_only = resumed.step(loss, 1 / 256, 0.0, 0.0, 0.01)
assert gate_only.steps == (2, 1) and gate_only.revision == 2
```

In Python and WASM the four controls after the loss are gate rate, QKV
rate, gate weight decay and QKV weight decay. Supply all four every time.
The clients use the same Rust conversion to f32; a nonzero rate that
would round to zero is rejected. A zero rate freezes that block's weights,
moments and clock, including weight decay. Revision advances once if
either block advances. Steps return a new optimizer or fail without
changing the old one. Gate-only losses and stale losses are rejected.

Rust callers use `gate.adamw(config)?` with an `AdamWConfig`, then
`opt.step(&loss, gate_step, qkv_step)?` with two `AdamWStep` values.
Transfer `let (bytes, pin) = opt.checkpoint()?;` and restore with
`base.restore_query_adamw(&bytes, &pin)?`. WASM uses `gate.adamw`,
`opt.router()`, `opt.step`, `opt.checkpoint()` and
`base.restoreQueryAdamW(payload, pin)`. Free each returned WASM handle,
including routers and checkpoint handles, after use.

The separate `STQADW01` packet contains the v1 model, beta1, beta2,
epsilon, the two clocks, revision and both moment pairs. Use the same
base and a trusted digest as above. Recreate caches and recompute losses
after restore. You still own the schedule, data position and random state.
For a two-way transfer test with different gate and QKV clocks, append
`--adamw` to the command above. Exact re-export of the saved bytes does
not imply bitwise-identical floating-point updates on different targets.

## Learn to switch between two answers

Full-vocabulary CE can improve by putting more probability on **both**
mentioned items without selecting the right one when the question changes.
Use adjacent windows for two questions about the same assignment. Their
last IDs are distinct one-token answers; the caller owns the semantic
pairing. No alternate labels, padding or answer positions are inferred.

```python
# Two prefixes of length four followed by their answers (IDs 5 and 7).
windows = [1, 2, 3, 4, 5, 6, 2, 3, 4, 7]
loss = gate.paired_loss_gradients(windows, [2, 5], pair_mix=0.5)
next_gate = loss.step_at_distance(0.125)
```

In Rust use `gate.paired_loss_gradients(&windows, [2, 5], 0.5)?`.
In WASM use `gate.pairedLossGradients(Uint32Array.from(windows), 2, 5, 0.5)`
and free the loss and any new gate when done. QKV remains frozen.
The step above keeps the shared score gain fixed.

For each pair let a and b be each row's correct logit minus the logit
of the **other** row's answer. With m = `pair_mix` in [0,1], the loss is

```text
(1 - m) * mean_rows(full vocabulary CE) + m * mean_pairs(softplus(-min(a, b)))
```

Both predictions beat their rival only if min(a,b) > 0. The native
`WeakestLane` objective shares the pair derivative equally at an exact tie.
At m = 0 this is ordinary CE with every label except the final one masked.
At m = 1 there is no penalty for a third token outranking both answers;
evaluate full-vocabulary CE and accuracy separately. Each window contributes
one target to `target_tokens`. Keep pairs intact through shuffling and
microbatching; merging two losses cannot form a missing pair. The mix and
the dataset order are training inputs, not checkpoint state.

Append `--paired` to the transfer test above for two-way continuation with
a 50% mixture and frozen QKV. This synthetic check concerns the gradient
and continuation contract, not retrieval quality on a pretrained model.

## Learn an expert's score gain

The two-channel gate can change the sign of a signed score, but not
exceed the amplitude of its components. When that ceiling is too low
to counter QK, train the gain alongside the gate. Use the same loss
snapshot for a fixed-gain control:

```python
loss = gate.paired_loss_gradients(windows, [2, 5], pair_mix=0.5)
fixed = loss.step_at_distance(0.125)
learned = loss.step_with_gain_at_distance(0.125)
print(gate.raw_gain, loss.raw_gain_gradient, learned.raw_gain)

# Change amplitude alone on the control, without changing its gate or QKV.
transplant = fixed.with_raw_gain(learned.raw_gain)
```

In Rust use `gate.config().raw_gain`, `loss.raw_gain_gradient()`,
`loss.step_with_gain_at_distance(0.125)?` and
`fixed.with_raw_gain(f64::from(learned.config().raw_gain))?`.
In WASM use `gate.rawGain`, `loss.rawGainGradient`,
`loss.stepWithGainAtDistance(0.125)` and `fixed.withRawGain(learned.rawGain)`.

There is **one** raw gain r per router, shared across heads. It scales
both geometry channels by g = softplus(r), not the QK term or the gate
logits. The attention pullback differentiates a common multiplier at 1
on the stored components, before rounding their adjoints to f32. Multiply
this derivative by sigmoid(r)/g to obtain the raw-gain derivative; an
underflowed zero gain contributes zero. Equal weights on opposite channels
give zero gain gradient, even if the gate gradient is nonzero.

The new step normalizes the entire vector of gate derivatives plus this
one raw derivative **once**. Distance is in stored parameter coordinates,
not effective score units. CE, paired and QKV losses expose the derivative;
this step never updates QKV. Ordinary gate steps, joint SGD and AdamW
do not update the gain. Merge only losses from the same snapshot, including
the raw gain. Existing checkpoints already store its exact bits. Start a
fresh cache when changing it. Use `--paired-gain` in the transfer test to
check both directions. See the [fixed-selector comparison](query_geometry_cue.md#learn-the-amplitude-of-each-expert).

### Reserve separate gate and gain travel

The joint step lets the relative gradient norms decide how far each
block moves. To control this directly, reserve a fraction `s` of the
**squared** distance for the raw gain. For example:

```python
# On an initially neutral signed gate, take one gate-only step.
first = gate.paired_loss_gradients(windows, [2, 5], pair_mix=0.5)
warm = first.step_at_distance(0.125)
loss = warm.paired_loss_gradients(next_windows, [2, 5], pair_mix=0.5)
split = loss.step_split_gain_at_distance(0.125, gain_share=0.25)
```

In Rust use `loss.step_split_gain_at_distance(0.125, 0.25)?`, in WASM
`loss.stepSplitGainAtDistance(0.125, 0.25)`. For total distance `d`,
the gate moves along its negative gradient by `d sqrt(1-s)`, the raw
gain by `d sqrt(s)` against its gradient sign. At `s=0` only the gate
moves; at `s=1` only the gain moves. The example reserves 0.0625 of raw
gain travel, not 0.03125. QKV stays frozen even for a QKV loss.

Both gradients come from the same snapshot. For positive distance each
funded block must have a nonzero, resolvable descent direction and realize
its own step after rounding. Otherwise the call fails without moving
either block; it never reallocates the budget. This is not a noise filter:
a small resolved scalar gradient can still take the entire allocated step.
Use `--paired-split` in the transfer test. An equal split did **not**
improve [small-radius Poincare transfer](query_geometry_cue.md#split-the-step-budget).

## Blend three frozen query policies

When no single geometry covers every query, try a second, small selector.
It combines three **attention score biases**, not three sets of vocabulary
logits. The ordered experts see the same causal queries. The decoder runs
one attention read at that layer, but computes all three score fields.
Use the three-head fixture from [the query gate example](#route-from-the-decoders-own-queries):

```python
axis = gate.with_signed_source_axis(0)
tangent = gate.with_score_basis("signed_tangent")
ball = gate.with_score_basis("signed_poincare")
blend = axis.blend(tangent, ball, [0.0] * (3 * 6))
loss = blend.paired_loss_gradients(case["windows"], [2, 5], pair_mix=0.5)
updated = loss.step_at_distance(0.125)
static_control = loss.step_at_distance(0.125, intercepts_only=True)
payload, digest = updated.checkpoint_with_id()
restored = model.restore_query_blend(payload, digest)
prompt = case["windows"][:4]
logits, weights = restored.forward(prompt, [1, 4], last_only=True)
tail = restored.prefill(prompt[:2], max_cache_values=4096).with_suffix(prompt[2:])
assert len(weights) == 3 * 4 * 3 and len(tail.last_weights) == 3 * 3
assert max(abs(a - b) for a, b in zip(logits, tail.next_logits(), strict=True)) < 1e-5
```

In Rust use `axis.blend(&tangent, &ball, vec![0.; axis.blend_parameter_count()?])?`,
`loss.step_at_distance(0.125, false)?`, `updated.checkpoint()?` and
`model.restore_query_blend(&payload, &digest)?`. In WASM use
`axis.blend(tangent, ball, new Float32Array(6 * heads))`,
`pairedLossGradients`, `stepAtDistance(0.125, false)`, `checkpoint` and
`restoreQueryBlend`. Free WASM handles after use. For a Python to Node
and back training check, run
`python bindings/st-py/tests/query_blend_transfer.py /path/to/spiraltorch_wasm.js`
against matching Python and Node builds.

The initial blend uses flat `[head, expert, (intercept, slope)]` in call order.
By default, for raw query q in that head, set x = (dot(q,q) - 1) / (dot(q,q) + 1).
The weights are softmax over the three logits b + w*x. All-zero parameters
mean equal mixing, **not** ordinary attention. Weights cover every query
in `[batch, heads, steps, 3]` order even when only the last logits are
requested. The cache keeps one KV prefix and three query histories.

Only the selector learns, using ordinary `loss_gradients`, the paired
objective above, or [expert teaching](#teach-relative-expert-costs).
Intercepts-only updates preserve the current
slopes; start at zero for an input-independent control. Keep the same
decoder, adapters, projection, accumulation mode and layer across experts.
The checkpoint stores the ordered policies, one shared QKV projection and
the selector. Pin its digest separately when crossing a trust boundary.
See the [controlled comparison](query_geometry_cue.md#does-the-selector-learn-when-to-switch)
for a case where a learned selector barely changes with the input.

### Route on a signed query coordinate

Two instructions can have identical query norms but opposite signs.
For a known direction, replace the radial selector input by
`Q[axis] / sqrt(1 + dot(Q,Q))` **at the current position**. This is not
`gate.with_signed_source_axis`, which scores each source inside an expert.

```python
signed = blend.with_query_axis(0)
assert signed.feature_kind == "query_axis" and signed.query_axis == 0
loss = signed.paired_loss_gradients(case["windows"], [2, 5], pair_mix=0.5)
fitted = loss.step_at_distance(0.125)
```

Rust: `blend.with_query_axis(0)?`, `signed.query_axis() == Some(0)`.
WASM: `blend.withQueryAxis(0)`, `signed.queryAxis === 0`. Other selectors
report `None` (Rust/Python) or `undefined` (JS). Choose a zero-based index
below the per-head width, shared across heads. Each head keeps its own
coefficients. Start with a radial, key-tilt or signed scalar blend; remove
residual columns first. Changing the axis preserves coefficients, **not**
the function. Refit or recalibrate rather than reusing a radial slope.

Full reads, cached suffixes, training and calibration use the same input.
The cache accounts for one extra word, not a new per-token key history.
`STQBLD07` adds a little-endian u32 axis after the three policy lengths;
the checkpoint digest covers the axis. Existing formats are unchanged.
See the [paired switch control](query_geometry_cue.md#switch-the-bit-source-in-one-decoder)
for a matched irrelevant-axis comparison.

### Fit a direction from training pairs

If the relevant signal spans coordinates, use a **training-only** batch
of 4 to 2,048 adjacent pairs with distinct answers. Each row contains a
prompt followed by its target token. Start from a scalar blend. This is
supervised feature fitting; keep evaluation rows out of both stages.

```python
# windows: flat token IDs, shape: [even_number_of_rows, tokens_per_row]
projected = blend.fit_query_directions(windows, shape, pair_mix=0.5)
assert projected.feature_kind == "query_directions"
directions = projected.query_directions  # flat [heads, head_width]
loss = projected.paired_loss_gradients(windows, shape, pair_mix=0.5)
trained = loss.step_at_distance(0.125)
```

Rust: `blend.fit_query_directions(&windows, shape, 0.5)?` and
`projected.query_directions()`. WASM: `blend.fitQueryDirections(ids, rows,
windowLength, 0.5)` with a `Uint32Array`, then `projected.queryDirections`.
Release WASM handles after use.

The fit scores each prompt once per frozen expert, capturing final prompt
queries before the target. For each head, average the two bounded queries
`q / sqrt(1 + dot(q,q))` within each pair. Center these vectors and each
of the three pairwise differences in expert costs across pairs. Sum the
products of centered vectors and centered differences. Take the vector
with the largest resolved norm (first on ties) and normalize it. A head
with no resolved contrast gets a zero vector; an entirely unresolved fit
returns an error. Whole-expert losses are a proxy, not a head attribution.

The fitted blend starts with **zero** intercepts and slopes, hence uniform
mixing. Train those coefficients normally. Each head uses the dot product
of its fixed direction and the current bounded query. To supply directions
instead, `with_query_directions` (JS `withQueryDirections`, Float32Array)
preserves the coefficients. Use one unit vector or zero per head with at
least one active head. `STQBLD08` stores the head-major f32 vectors after
the policy lengths, before the policies. They count against the parameter
budget and add one decoder width to cache storage, independent of length.
See the [rotated control](query_geometry_cue.md#recover-a-rotated-direction).

### Condition the switch on value agreement

An instruction may request the current value, but a second part of the
answer can still depend on an earlier token. If the values already agree,
overweighting the current position can make that other part harder to read.
Give the selector a causal signal from V, without changing the experts:

```python
# projected is the scalar direction blend from the preceding example.
aligned = projected.with_value_alignment("signed")
loss = aligned.paired_loss_gradients(windows, shape, pair_mix=0.5)
trained = loss.step_at_distance(0.125)
ablation = trained.without_value_alignment()
```

Rust: `projected.with_value_alignment(QueryValueAlignment::Signed)?`.
WASM: `projected.withValueAlignment("signed")` and
`trained.withoutValueAlignment()`. The input must have one fixed query
direction per head. The new coefficients start at zero. Removing them
keeps the *current* intercepts and direction slopes, not their initial
values. To fit directions or calibrate a scalar, do so before expansion.

At position i, x is the bounded query projection. In the same batch row
and head compute `v = cosine(V[i], sum(V[j] for j < i))`, or zero for
an empty prefix or either zero vector. No label, future value, attention
weight or key lag enters this calculation. A high cosine does not by
itself imply semantic agreement.

|Mode|Per-expert logit|Checkpoint|
|---|---|---|
|`signed`|b + w x + u v + z x v|`STQBLD09`|
|`magnitude`|b + w x + u abs(v) + z x abs(v)|`STQBLD10`|
|`additive`|b + w x + u v|`STQBLD11`|
|`amplitude`|b + w x + u v + z r|`STQBLD12`|
|`competition`|b + w x + u v + z c|`STQBLD13`|
|`square`|b + w x + u v + z x^2|`STQBLD14`|
|`radial_odd`|b + w x + u v + z r + t x r|`STQBLD15`|
|`radial_even`|b + w x + u v + z r + t abs(x) r|`STQBLD16`|

The modes from `amplitude` onward keep the signed cosine but replace the interaction.
The amplitude control uses the existing bounded query radius
`r = (dot(Q,Q) - 1) / (dot(Q,Q) + 1)`. Competition compares raw key
scores **before** geometry or any self bias, independently for each head:

```text
K'[j] = K[max(0, j - lag)]
g = max over j < i of scale * dot(Q[i], K'[j] - K'[i])
c = g / sqrt(1 + g*g)
```

Set c to zero with no past key. A positive c means the strongest past
key outscores self, not that the past is the correct source. The selector
learns the sign of each expert's response. This is not key tilt: no
expectation over source radii is involved. In Rust choose
`QueryValueAlignment::Competition` or `::Amplitude`, in Python use
`projected.with_value_alignment("competition")`, in WASM use
`projected.withValueAlignment("competition")`.

All eight tags use the direction layout with the indicated coefficient
columns. Training only changes these coefficients. Full reads scan V
once. A suffix rebuilds the running sum from the existing KV cache in
the same order: no extra persistent history, but a prefix scan per
suffix call. Competition additionally scans past K for each queried row:
O(T^2 D) extra work per head for T positions of width D, O(T D) for
one cached token. See [value agreement](query_geometry_cue.md#value-agreement)
and [key competition](query_geometry_cue.md#key-competition).

### Separate projection curvature from query radius

```python
square = projected.with_value_alignment("square")  # fit from zero auxiliary slopes
amplitude = projected.with_value_alignment("amplitude")
trained = amplitude.paired_loss_gradients(windows, shape, pair_mix=0.5).step_at_distance(0.125)
proxy = trained.with_amplitude_proxy(offset=1.0, slope=-8.0)  # fixture-specific relation
```

Rust uses `QueryValueAlignment::Square` and
`trained.with_amplitude_proxy(1., -8.)?`; WASM uses
`withValueAlignment("square")` and `trained.withAmplitudeProxy(1, -8)`.
The conversion only accepts an amplitude blend. It substitutes
`r = offset + slope * x^2` in each expert logit and saves a regular
square selector with coefficients `[b + z*offset, w, u, z*slope]`.
It neither estimates that relation nor changes the parent. Nonfinite inputs
and overflow are rejected. No extra checkpoint metadata or optimizer state
is needed; record the parent and map separately for provenance.

The example constants follow from `abs(dot(Q,d)) = 0.5` on the training
reads of the [fixed-projection experiment](query_geometry_cue.md#fixed-projection).
They are not defaults. Two queries with the same projection can have
different radii. Even where the relation holds, independently training
the square selector need not reproduce the converted coefficients.

### Learn a direction-dependent radius response

Start from either a projected selector (`with_value_alignment("radial_odd")`)
or a trained amplitude blend:

```python
branch = trained.with_amplitude_interaction()  # trained has mode "amplitude"
control = trained.with_amplitude_interaction(magnitude_only=True)
loss = branch.paired_loss_gradients(windows, shape, pair_mix=0.5)
tuned = loss.step_amplitude_interaction_at_distance(0.125)
assert tuned.without_amplitude_interaction().checkpoint_with_id() == trained.checkpoint_with_id()
```

The last slope starts at zero. The default uses x*r. The matched control
uses abs(x)*r, **not** abs(x*r): r may be negative. Both keep signed x,
v and r. Only the last column changes in the restricted step. After a
joint `step_at_distance`, removing the interaction keeps the four **current**
coefficients, so it is an ablation, not a rollback. Rebuild caches after
changing a selector. The amplitude proxy requires stripping the interaction first.

In Rust use `with_amplitude_interaction(false)?`,
`step_amplitude_interaction_at_distance(0.125)?` and
`without_amplitude_interaction()?`. The WASM equivalents are
`withAmplitudeInteraction(false)`, `stepAmplitudeInteractionAtDistance(0.125)`
and `withoutAmplitudeInteraction()`. See the [matched comparison](query_geometry_cue.md#radial-parity).

### Preserve vocabulary pair mass

Use this when two token IDs represent variants of one underlying choice.
The frozen reference controls how much probability each pair receives;
the adapted blend controls the odds **within** the pair. For candidate
logits z, reference logits r and a disjoint pair G, the result for i in G
is `logsumexp(r[G]) + log_softmax(z[G])[i]`. Other logits are copied
from r. This preserves the reference partition function and group masses
up to f32 rounding. It does not guarantee the top token stays the same.

The vocabulary map and the adjacent training-row pairs are distinct.
Fix the map from a schema or training contrasts before reading any probe
answers. Use the same vocabulary and prompt order for both models. With the
[synthetic output schema](query_geometry_cue.md#pair-mass-transfer):

```python
pairs = [0, 4, 1, 5, 2, 6, 3, 7]  # flat disjoint token-ID pairs
batch, width = shape  # flat windows, even batch, last token is the answer
prompts = [t for i, t in enumerate(windows) if (i + 1) % width]
reference, _ = trained.forward(prompts, [batch, width - 1], last_only=True)
branch = trained.with_amplitude_interaction()
loss = branch.paired_mass_loss_gradients(
    windows, shape, pair_mix=0.5, reference=reference, pairs=pairs
)
tuned = loss.step_amplitude_interaction_at_distance(1 / 64)

base, _ = trained.forward(prompt, [1, len(prompt)], last_only=True)
raw, _ = tuned.forward(prompt, [1, len(prompt)], last_only=True)
logits = tuned.pair_mass_logits(base, raw, pairs)
```

The loss takes detached reference logits (flat batch by vocabulary).
The decoder backward pass receives the derivative through each two-way
log-softmax, zero elsewhere. The inference function consumes just **one**
row per model. For cached reads, pass the two contexts' `next_logits()`
and advance both with the same tokens. Store the reference checkpoint ID
and pair map with the candidate: the ordinary blend checkpoint and
`forward` alone do not apply this readout. Budget for the extra reference
forward or store precomputed logits for fixed training prompts.

Rust: `paired_mass_loss_gradients(&ids, shape, mix, &reference, &pairs)?`
and `pair_mass_logits(&base, &raw, &pairs)?`. WASM:
`pairedMassLossGradients(ids, batch, width, mix, reference, pairs)`
and `pairMassLogits(base, raw, pairs)` with Uint32Array IDs and pairs,
Float32Array logits.

### Compose and distill pair distributions

Keep the reference mass of each pair but take its within-pair odds from
the first candidate. Then do the same on **that result** with the second
map and candidate. Each flat map must contain disjoint token-ID pairs.
Maps may overlap one another, so their order matters. Unpaired entries
are untouched at each stage. The three inputs are finite, flat
`[batch, vocabulary]` raw logits for the **same** prompts and vocabulary.

```python
# P, X, Y are last-only logits. No answer column in prompts.
teacher = trained.compose_pair_mass_logits(batch, P, X, pairs_a, Y, pairs_c)
student = trained.with_amplitude_interaction()  # amplitude parent
loss = student.distill_loss_gradients(prompts, [batch, steps], teacher)
updated = loss.step_amplitude_interaction_at_distance(1 / 64)
raw, _ = updated.forward(prompts, [batch, steps], last_only=True)
```

Distillation also accepts detached logits from other sources. Use token
IDs of shape `[batch, steps]` including the last prompt token. The objective
is mean KL(teacher || student) over the full vocabulary at the last position
of each prompt, at temperature one. Only selector parameters receive
gradients. The maps and teacher are not part of the student checkpoint.
The single-pass student is an approximation, not a guarantee of either
pair-mass constraint. See the [synthetic comparison](query_geometry_cue.md#single-blend-distillation).

Rust: `compose_pair_mass_logits(batch, &p, &x, &a, &y, &c)?` and
`distill_loss_gradients(&prompts, [batch, steps], &teacher)?`.
WASM: `composePairMassLogits(batch, p, x, a, y, c)` and
`distillLossGradients(prompts, batch, steps, teacher)` with Uint32Array
IDs and pair maps, Float32Array logits.

### Calibrate two factors from a single read

When pairs represent two possible sources for the same symbol, changing
attention to the current token can sharpen source selection while hurting
symbol selection. Instead of running three decoders at inference, calibrate
two nonnegative inverse temperatures on detached logits. With raw pair log
masses `m[k] = logsumexp(z[i], z[j])` and total `M = logsumexp(m)`, the
new logit of token i in pair k is

```text
M + log_softmax(between * m)[k] + log_softmax(within * [z[i], z[j]])[0]
```

The first scale changes which pair wins; the second changes the odds
inside each pair. The total mass of the covered tokens stays fixed up to
rounding. Unpaired logits are unchanged, (1, 1) is the identity, and zero
flattens the corresponding distribution. The readout and gradient calls reject nonfinite
inputs, overlapping pairs and unrepresentable outputs (L1 probability
error over the selected tokens greater than 1e-5 relative to their original
total mass). Neither scale can change the
ranking **within its own factor** to a different strict winner. A new
pair map changes the meaning of the two axes.

```python
# Use only training prompts when fitting. Both inputs are flat [batch, vocab].
raw, _ = student.forward(prompts, [batch, steps], last_only=True)
between, within = 1.0, 1.0
loss, db, dw = student.pair_scale_gradients(batch, raw, teacher, pairs, between, within)
between = max(0.0, between - 0.1 * db)
within = max(0.0, within - 0.1 * dw)

# Only one student read is needed at inference, including cached reads.
logits = student.pair_scale_logits(1, context.next_logits(), pairs, between, within)
```

The derivatives are for mean full-vocabulary KL(teacher || scaled student)
with respect to the two scales, not the decoder or selector. Store the map,
scales and vocabulary identity separately. This does not reproduce an
arbitrary composed teacher or guarantee quality improvements.

For a frozen student, replace the gradient step above with a full-batch
fit on the entire calibration split. Supply the same prompts in the same
order on both sides, **not** evaluation rows. Do not average per-batch
optima.

```python
between, within = student.fit_pair_scales(batch, raw, teacher, pairs, tied=False)
# Control: one inverse temperature shared by both conditional distributions.
shared, _ = student.fit_pair_scales(batch, raw, teacher, pairs, tied=True)
```

The Rust solver bisects the derivatives of the continuous KL objective
on [0, 4], weighting each conditional term by the teacher's probability
mass. A flat direction keeps scale 1. The tied control uses the sum of
the derivatives and returns the same value twice. The solver checks that
the result can be applied to the supplied rows in f32. It does not update
the blend, the checkpoint or any cache. Apply the returned values explicitly
with `pair_scale_logits`. See the [synthetic comparison](query_geometry_cue.md#split-versus-tied-calibration).

Rust: `fit_pair_scales(batch, &raw, &teacher, &pairs, false)?` returns
`[f64; 2]`. WASM: `fitPairScales(batch, raw, teacher, pairs, false)` returns
a Float64Array in the same [between, within] order.

Rust: `pair_scale_logits(batch, &raw, &pairs, [between, within])?` and
`pair_scale_gradients(batch, &raw, &teacher, &pairs, [between, within])?`.
WASM: `pairScaleLogits(batch, raw, pairs, between, within)` and
`pairScaleGradients(batch, raw, teacher, pairs, between, within)`.
Use Float32Array logits and Uint32Array pairs; the gradient call returns
Float64Array in [loss, between derivative, within derivative] order.

### Route the scales with the last query

When a single pair of temperatures is too restrictive, split the same
calibration objective at zero on the blend's **first selector feature**.
`forward_pair_rows` returns the last raw logits and one scalar per prompt
in the same soft pass. This is the head mean at the last query, including
inactive heads. For an axis, direction or value-aligned selector, the
coordinate is the signed bounded Q projection. For tilt alone it is key
tilt; for the remaining selectors it is bounded query radius. It is not a
label or a probability. Opposing heads may cancel.

```python
# Calibration: teacher is a detached, aligned [batch, vocab] logit buffer.
raw, signals = student.forward_pair_rows(prompts, [batch, steps])
scales = student.fit_routed_pair_scales(batch, raw, teacher, pairs, signals)

# Inference: no teacher, no answer IDs, no second decoder pass.
context = student.prefill_pair(prompt_ids)
context = context.with_suffix(suffix_ids)
next_logits = student.routed_pair_logits(
    1, context.next_logits(), pairs, [context.pair_signal], scales
)
```

Batch inference can pass `raw` and `signals` directly to
`routed_pair_logits(batch, raw, pairs, signals, scales)`. The four f64
values are [negative between, negative within, nonnegative between,
nonnegative within], each in [0, 4]. Both sides need calibration examples;
zero, including negative zero, goes to the nonnegative side. Preserve
the four values with the blend ID, vocabulary and map. The detached calls
cannot check that a supplied signal came from the matching row.

Rust uses the same method names. In WASM, `forwardPairRows(ids, batch, steps)`
returns an owned `QueryPairRows` with Float32Array getters `logits` and
`signals`; call `free()` after extracting them. Pass the Float64Array
from `fitRoutedPairScales` to `routedPairLogits`. Only `prefillPair`
retains `pairSignal` (one extra cache value, replaced on each fork).
Ordinary caches have no signal. This changes confidence, **not** which
member of a pair can strictly beat its partner. See the
[controlled comparison](query_geometry_cue.md#query-routed-pair-scales).

### Correct the odds with a signed value residual

A nonnegative scale cannot turn a negative logit gap into a positive
one. To permit that change, give each disjoint ordered pair `(i,j)` a
local value contrast `v` and add `gain * signal * v` to its logit gap.
The two logits are recentered to keep their log-sum-exp fixed. Unpaired
tokens are unchanged. This adjusts **which member** gets the pair's
probability, not how much mass the pair receives.

```python
# Training rows only. pairs is flat: [i0, j0, i1, j1, ...].
raw, s, v = student.forward_pair_evidence(prompts, [batch, steps], pairs)
gain = student.fit_pair_residual(batch, raw, teacher, pairs, s, v)

# New prefix, same student, vocabulary, base readout and ordered pairs.
ctx = student.prefill_pair(prompt_ids)
logits = student.pair_residual_logits(
    1, ctx.next_logits(), pairs, [ctx.pair_signal],
    ctx.pair_value_contrasts(pairs), gain,
)
```

The soft pass returns last logits [batch, vocab], the first selector
feature averaged over heads [batch], and contrasts [batch, pair count],
all flattened in Python. At the selected layer let
`d(x) = dot(H_i - H_j, W_O x)`, where H denotes output token rows and
W_O is the attention output projection including any active LoRA delta
but no bias. With `sat(t) = t / sqrt(1 + t*t)`, use half the difference
between `sat(d(V_last))` and `sat(d(mean(V_strict_prefix)))`. Empty
history gives zero. This is a local read, not a reconstruction through
the remaining decoder or layer norms. Cache reads scan the existing
values without replaying the decoder or extending the KV history.

Rust fits one scalar in [-8, 8] by bisecting the derivative of detached
full-vocabulary teacher KL. It checks the f32 result can represent each
requested conditional distribution (L1 error at most 1e-5 relative to
the original pair mass). Save the gain separately: neither the checkpoint
nor the cache changes. If you calibrate on scaled logits, apply exactly
the same scaling before correction at inference. The detached calls
cannot verify row alignment. A radius-only selector has no sign switch.

Rust uses the same method names; the forward result is a tensor and two
vectors. WASM exposes `forwardPairEvidence(ids, batch, steps, pairs)`,
`fitPairResidual`, `pairResidualLogits`, and `ctx.pairValueContrasts(pairs)`.
Read `logits`, `signals` and `contrasts` from the returned `QueryPairRows`
before calling `free()`. See the [synthetic test and its limits](query_geometry_cue.md#signed-value-residual).

### Learn a prefix-dependent source rule

`fit_pair_coupling` uses next-token labels instead of teacher logits.
It trains four readout coefficients, not QKV, the selector, the experts,
or the output vocabulary matrix. Each label must be a member of one
of the ordered, disjoint pairs. No labels are needed after fitting.

```python
# Training: anchors[b] comes from an earlier causal prefix of prompts[b].
anchors = [student.prefill_pair(p).pair_signal for p in prefixes]
raw, s, v = student.forward_pair_evidence(prompts, [batch, steps], pairs)
w = student.fit_pair_coupling(batch, raw, targets, pairs, s, anchors, v, True)

# Keep the prefix scalar when branching the cache. Use it with later signals.
prefix = student.prefill_pair(prefix_ids)
tail = prefix.with_suffix(suffix_ids)
next_logits = student.coupled_pair_logits(
    1, tail.next_logits(), pairs, [tail.pair_signal], [prefix.pair_signal],
    tail.pair_value_contrasts(pairs), w, True,
)
```

With `lift(s) = s / sqrt(0.25^2 + s^2)`, set x = lift(last) and
y = lift(anchor). The four features are [1, x, y, x y] when the last
argument is true, or [1, x, y, (x^2 + y^2)/2] for the additive control.
The head is a dot product of these features and the four coefficients.
Its output times the local V contrast is added to each within-pair logit
gap; the same recentering and f32 checks apply as for the signed residual.
Because pair mass stays fixed, the derivative of full-vocabulary token
cross-entropy is exactly that of the binary loss inside the target pair.
The Rust implementation takes 128 full-batch projected gradient steps
of size one from zero, constraining the sum of absolute coefficients to
at most eight. This is a fixed budget, **not** a convergence guarantee.

Store the four f64 values with the interaction flag, anchor rule, pair
ordering, base readout and parent ID. The detached API cannot establish
that the prefix was causal or belonged to that example. The scalar must
be captured before advancing the cache. Zeroing all anchors makes the
control a last-only fit. Rust uses the same methods; WASM exposes
`fitPairCoupling` (Uint32Array targets, Float64Array coefficients)
and `coupledPairLogits`. In particular a wrong source gap larger than
eight times the absolute contrast cannot be reversed by this head.
See the [controlled test](query_geometry_cue.md#two-instruction-source-switch).

### Temper the prior before learning a source rule

When the original source gap is too large for a bounded correction,
use a separate, optional calibration **before** the coupled head. For
each ordered pair with log odds d and signed contrast v, retain
`(1 - alpha * v^2) * d`. Recenter to preserve that pair's log-sum-exp;
all unpaired IDs stay untouched. Large differences soften the prior,
not the V evidence used by the head. This cannot reverse a decision
on its own. Zero contrast or zero strength leaves the pair unchanged.
The f32 conversion checks probability L1 error relative to each pair's
original mass (limit 1e-5), even when the pair itself is rare.

```python
# Use training prefixes only. One label per row, in the supplied pair map.
anchors = [student.prefill_pair(p).pair_signal for p in prefixes]
raw, s, v = student.forward_pair_evidence(prompts, [batch, steps], pairs)
alpha = student.fit_pair_tempering(batch, raw, targets, pairs, v)
base = student.tempered_pair_logits(batch, raw, pairs, v, alpha)
w = student.fit_pair_coupling(batch, base, targets, pairs, s, anchors, v, True)

# At inference, restore alpha and w. Never refit on the continuation.
prefix = student.prefill_pair(prefix_ids)
tail = prefix.with_suffix(suffix_ids)
contrast = tail.pair_value_contrasts(pairs)
base = student.tempered_pair_logits(1, tail.next_logits(), pairs, contrast, alpha)
next_logits = student.coupled_pair_logits(
    1, base, pairs, [tail.pair_signal], [prefix.pair_signal], contrast, w, True,
)
```

Rust fits one shared f64 strength in [0,1] by bisecting the derivative
of token cross-entropy, **not** jointly with the four coefficients. For
correct-minus-alternative margin m and e = v squared, the derivative
per row is `e*m / (1 + exp((1-alpha*e)*m))`. It is nondecreasing. Flat
evidence returns zero. This uses the same Rust methods from Python;
WASM has `fitPairTempering` and `temperedPairLogits`, using Uint32Array
targets/pairs, Float32Array logits/contrasts, and a numeric strength.
For a matched uniform control, pass ones instead of contrasts to **both**
tempering calls at training and inference, but pass the actual signed
contrasts to the coupled head. Store that choice with the head's
coefficients and parent ID. See the [synthetic comparison](query_geometry_cue.md#tempering-the-source-prior).

### Bind a cue to two candidate slots

Source correction cannot rescue an item with too little mass. If each
vocabulary pair encodes one item from two possible sources, use a second
readout **between** pairs. It requires a known cue position and two
candidate positions, not token IDs for the answer or a winning slot.

```python
# Flat IDs, three distinct zero-based positions shared by the batch.
positions = [1, 2, 3]
z, s, v, features = student.forward_pair_binding(ids, [batch, steps], pairs, positions)
# Optionally apply a frozen source head to z here and at inference.
weights = student.fit_pair_binding(batch, z, targets, pairs, features)

# A new prompt. Reuse an existing context, including a branched suffix.
tail = student.prefill_pair(prompt[:2]).with_suffix(prompt[2:])
f = tail.pair_binding_features(pairs, positions)
out = student.binding_pair_logits(1, tail.next_logits(), pairs, f, weights)
```

The first three outputs match `forward_pair_evidence`. The fourth packs
each row as `[x, y, e]` of length twice the model width plus the number
of pairs. Use the first expert that retains full Q coordinates (not an
axis or energy scalar). Normalize its cue vector x and its left-minus-right
vector y separately across all heads, retaining exact zeros. These are
the expert's stored coordinates, not necessarily raw Q. For each pair,
project the left-minus-right V through the attention output weights
(including output LoRA, no bias) and dot with the two vocabulary rows'
centroid. The support e is this dot d divided by sqrt(1 + d²).

For each head learn a matrix B. Multiply each e by the sum of
`x_h^T B_h y_h` over heads. Add this shift to both logits of its pair
and renormalize across the paired subset only. Swapping the two slots
negates both y and e, not the result. Unpaired logits are untouched.
The f32 read rejects unrepresentable shifts rather than silently losing
the within-pair log odds. This is a local read, not a decoder replay.

The fit takes a single negative token-CE gradient direction at zero,
with the evidence for the target pair centered by the predicted mean
over pairs. A bounded scalar line search along it sets the map's
Frobenius norm (maximum 8). Cancellation or flat data yields the identity.
This is not a full matrix optimum. Keep the flat f32 map in
`[heads, head_width, head_width]` order with the parent ID, expert order,
positions, pair order and any source head. It is not in the parent
checkpoint. Fitting and applying use bounded batches; chunk inference
but do not average independently fitted maps.

WASM: `forwardPairBinding` returns `QueryPairRows.bindingFeatures`;
`pairBindingFeatures` reads a context. Use `fitPairBinding` and
`bindingPairLogits` with Uint32Array IDs/positions and Float32Array
logits, features and weights. See the [synthetic test](query_geometry_cue.md#binding-items-after-source-correction).

### Change the query frame

When two representations differ by a **known** orthogonal frame R,
carry the fitted map along with the decoder instead of fitting it again.
Supply one row-major square block per head, concatenated in head order,
with the convention `x_new = R x_old` for column vectors.

```python
# One 2-dimensional head, 90-degree turn. Use a matching block per head.
frame = [0., -1., 1., 0.]
rotated = student.with_query_frame(frame)
moved = student.transport_pair_binding(weights, frame)
payload, pin = rotated.checkpoint_with_id()
restored = model.restore_query_blend(payload, pin)
tail = restored.prefill_pair(prompt[:2]).with_suffix(prompt[2:])
features = tail.pair_binding_features(pairs, positions)
out = restored.binding_pair_logits(1, tail.next_logits(), pairs, features, moved)
```

In Rust use `with_query_frame`, `transport_pair_binding` and `checkpoint`;
in WASM use `withQueryFrame` and `transportPairBinding` with Float32Array
arguments. This is a new immutable blend, not a feature-only transform.
It rotates the selected layer's packed Q and K output rows, the experts'
component slopes, and the selector directions. V, intercepts and energy
coefficients are unchanged. A moved selector axis becomes a direction.
The continuous QK scores, distances and selector inputs are invariant
in exact arithmetic; f32 rounding can still change a near tie.

The map moves separately as `R B R^T` per head. This keeps the bilinear
score because both the cue and the slot difference move by R. Store
the transported map with the new checkpoint ID and start a fresh cache.
Neither method infers a frame from examples or migrates optimizer state.
An independent map conversion alone does not establish model compatibility.

Each frame block must have Frobenius error at most 1e-6 from identity
for its row Gram matrix. A blend conversion rejects a moved expert
source axis or a change to the frozen Q/K biases (the checkpoint stores
weights but not new biases). Work and parameter limits apply before the
matrix products. See the [synthetic frame test](query_geometry_cue.md#transporting-the-item-map).

### Align a readout from paired queries

When the rotation is **unknown**, collect matched observations from
both blends. Use identical prompt rows, token semantics, cue/left/right
positions, head order, width and pair order. Keep the two sets of
features separate. Only Q (cue and left minus right) participates in
alignment. The V columns are checked for valid input but not fitted.

```python
_, _, _, source = student.forward_pair_binding(ids, [batch, length], pairs, positions)
_, _, _, target = other.forward_pair_binding(ids, [batch, length], pairs, positions)
alignment = student.fit_pair_alignment(batch, pairs, source, target)
print(alignment.ranks, alignment.max_relative_errors)
moved = alignment.transport_pair_binding(weights)
# Use moved with the target blend and its own features.
```

Rust uses the same method names and accessors `ranks()`,
`max_relative_errors()` and `frame()`. WASM uses `fitPairAlignment`
with a Uint32Array of token pairs and two Float32Arrays of features.
The result has `ranks`, `maxRelativeErrors`, `frame` and
`transportPairBinding(weights)`. Free the WASM result when done.

For each head, form the cross moment of matched vectors, target times
source transpose. Take its SVD in f64 and retain singular values strictly
above 1e-6 times the largest. The partial isometry T = U_r V_r^T does
not invent a basis for unseen directions. Reject an entirely empty
alignment or any vector whose residual exceeds 1e-4 times the larger
of its source and target norms. The full frame is absent (Python
`None`, JS `undefined`) unless every head has full rank.

Even without a full frame, T B T^T can be identified if both sides of
B are supported. Transport checks the actual f32 round trip per head:
the Frobenius error of T^T (T B T^T) T must not exceed 1e-5 times the
norm of B. A zero-rank head therefore requires a zero map.

**Correspondence is an input, not a conclusion.** A consistent swap
of the two cue identities can fit perfectly but reverse the answer.
Validate the pairing independently before using the transported map;
the solver cannot infer prompt identity, head permutations, source
odds or model compatibility from these feature buffers. See the
[matched and swapped controls](query_geometry_cue.md#recovering-only-the-observed-directions).

### Calibrate a transferred binding

A low alignment residual cannot rule out a consistent reversal of
the cue. With independent labeled **training** rows in the destination
frame, learn just the sign and strength of an existing map:

```python
fit = other.calibrate_pair_binding(n, train_logits, targets, pairs, train_features, moved)
print(fit.gain, fit.informative_rows)
out = other.binding_pair_logits(batch, logits, pairs, features, fit.weights)
```

Use the target blend's pre-binding logits and packed features for
each split, including the same upstream source corrections. A negative
gain reverses the association; zero disables it. The gain is shared
across heads, so it cannot fix a reversal confined to one head.
Rust and Python return `QueryBindingCalibration`; WASM exposes
`calibratePairBinding`, `gain`, `informativeRows` and `weights`.
See the [objective, controls and synthetic results](query_binding_orientation.md).

### Vary the gain per input

Instead of trusting the same correction everywhere, fit a low and high
gain on the same labels. The frozen decoder's distribution over the
answer pairs and their signed V support determine where each input sits
between those endpoints. This is a measure of **commitment**, not a
probability of correctness.

```python
baseline = other.calibrate_pair_binding(n, train_logits, targets, pairs, train_features, moved)
gains = other.fit_pair_binding_profile(n, train_logits, targets, pairs, train_features, moved)
x = other.binding_pair_commitments(batch, logits, pairs, features)
out = other.guarded_binding_logits(batch, logits, pairs, features, moved, gains, baseline.gain)
```

Pass the **original** map, not the already scaled `baseline.weights`.
The guard keeps the constant-gain readout's top token, including ties,
but can change other probabilities. Use `profiled_binding_logits` without
the last argument to let the winner change too. Both paths accept
the same cached features. See [training, limits and the failed unguarded
comparison](query_binding_commitment.md).

### Distinguish opposition from agreement

The same strength can mean that the frozen decoder favors the item
suggested by the map, or that it favors the other item. To distinguish
these cases, train the two endpoints on a **signed** coordinate:

```python
ends = other.fit_pair_binding_concordance(n, train_logits, targets, pairs, train_features, moved)
c = other.binding_pair_concordances(batch, logits, pairs, features, moved)
out = other.concordant_binding_logits(batch, logits, pairs, features, moved, ends)
safe = other.concordant_binding_logits(
    batch, logits, pairs, features, moved, ends, reference_gain=baseline.gain
)
```

The endpoints are ordered **opposition, agreement**, not low and high
absolute commitment. Do not mix the two fits. A negative coordinate
describes the initial disagreement; it does not prescribe a negative
gain. The last call retains the scalar reference's entire top-token set,
including wrong answers. See [derivation and comparison](query_binding_concordance.md).

### Change only opposing rows

The signed fit can lower the probability of a correct answer even when
the map already agrees with the decoder. To keep the calibrated scalar
readout on those rows, fit a reference and an opposition endpoint:

```python
gains = other.fit_pair_binding_opposition(n, train_logits, targets, pairs, train_features, moved)
out = other.opposition_binding_logits(batch, logits, pairs, features, moved, gains)
```

Save both gains with the **unscaled** map. The first is the fitted
scalar, the second is used at full opposition. A negative scalar
reverses the interpretation of agreement. A zero scalar abstains.
Unlike the winner guard, this can correct a wrong top token.
See [one-sided calibration](query_binding_opposition.md).

If training examples cover a range of opposition strengths, test a
[curved response](query_binding_curve.md) instead of a single endpoint:

```python
curve = other.fit_pair_binding_curve(n, train_logits, targets, pairs, train_features, moved)
out = other.curved_binding_logits(batch, logits, pairs, features, moved, curve)
```

Keep all three gains with the same unscaled map. This is opt-in: a
better fit on training rows does not guarantee better calibration on
another distribution.

For a limited labeling budget, [select complete groups](query_binding_design.md)
using pre-binding logits before adapting the controls at a fixed reference.
If equal opposition hides different source distributions, try a separate
[control coordinate](query_binding_coordinates.md) for design, fitting and inference.
To test this independently of item evidence, [vary only the within-pair
source odds](query_binding_crossed.md).
With two frozen curves and separate calibration labels, you can also
[learn their mixing weight](query_binding_mixture.md) without a new decoder pass.
To condition that weight on a separate input feature, compare against
the [two-endpoint router](query_binding_router.md) and its null control.
For uncertain labels, [fit directly from two target probabilities](query_binding_soft_targets.md)
without replicating the decoder outputs.
For a comparison of pooled and conditional fits under shifted coordinates,
see the [two-anchor support experiment](query_binding_support.md). Its
missed repair threshold is why attenuation remains opt-in.
With separate calibration labels, [fit the retained fraction](query_binding_retention.md)
instead of fixing it by distance.
For shifts between two known source modes, [anchor the correction](query_binding_anchored.md)
to keep unchanged rows on the original conditional router.

### Discover answer pairs

When training data varies one input token at a time, try discovering
the map instead of specifying it by hand. Use the full contrast set, not
the current minibatch. The last column is the supervised answer.

```python
pairs = trained.discover_mass_pairs(train_ids, [rows, width], min_contexts=8)
if not pairs:
    raise ValueError("no unique matching supported by the training contrasts")
# Reuse pairs for paired_mass_loss_gradients and pair_mass_logits above.
```

Rust: `blend.discover_mass_pairs(&train_ids, [rows, width], 8)?`. WASM:
`blend.discoverMassPairs(trainIds, rows, width, 8)` takes and returns a
Uint32Array. All three scan the same Rust implementation. No model forward
or weight update occurs. Windows must fit the model's prompt positions
and vocabulary. The minimum is two contexts. At most 65,536 IDs and
4,194,304 IDs times prompt positions are accepted.

Identical prompts count once; contradictory answers are errors. For each
prompt position, group prompts by all the other positions. Constant groups
give no evidence. A group with more than two answers disqualifies the site,
as do conflicting partners, uncovered observed labels or insufficient
distinct groups per edge. Choose the matching covering the most unique
prompts in two-answer groups. Return sorted flat pairs or an empty array
for no eligible site or a tie between different winning maps.

This discovers an association, not its meaning. Even a unique winner can
pair the wrong attributes when contrasts are missing. See the
[agreement-only counterexample](query_geometry_cue.md#pair-mass-transfer).
Validate the factor on controlled training contrasts and store the map
with the checkpoints; never refit it on evaluation inputs.

### Discover pairs with a negative control

If the training design identifies a switch and a nuisance factor, supply
this information rather than asking the largest contrast to pick the task.
Put four **labeled training windows** next to each other, in this order:

| Row | Switch | Nuisance | Required answer |
| --- | --- | --- | --- |
| 0 | off | A | a |
| 1 | on  | A | b |
| 2 | off | B | a |
| 3 | on  | B | b |

The four treatments must be distinct token IDs at one common prompt
position. All other prompt tokens match within a quartet. Reusing a
treatment requires consistent switch and nuisance neighbors. The answer
is the last column, not part of the prompt. The treatment IDs and answer
IDs need not have a particular numeric ordering.

```python
# Two independent contexts (0 and 1); the switch direction can reverse.
rows = [
    [0, 0, 2], [0, 1, 7], [0, 2, 2], [0, 3, 7],
    [1, 0, 7], [1, 1, 2], [1, 2, 7], [1, 3, 2],
]
flat = [token for row in rows for token in row]
pairs = trained.discover_controlled_mass_pairs(flat, [8, 3], min_contexts=2)
if not pairs:
    raise ValueError("intervention evidence is insufficient")
assert pairs == [2, 7]
```

Rust: `blend.discover_controlled_mass_pairs(&flat, [8, 3], 2)?`. WASM:
`blend.discoverControlledMassPairs(Uint32Array.from(flat), 8, 3, 2)`.
Input bounds and output format are the same as for ordinary discovery.
The batch dimension counts **rows**, not quartets. The model must have
the indicated IDs. Reorder for discovery only; preserve the intended
adjacent training pairs when computing gradients.

Malformed quartets or contradictory prompt labels are errors. A constant
response (a = b) contributes no vote, even if another quartet's constant
differs. Each outside prompt votes at most once. A nuisance effect, over
two answers per outside prompt, incomplete label coverage, inconsistent
partners or too few contexts yields an empty result. Stop before fitting;
do not substitute the uncontrolled map. The routine checks contrasts,
not the meaning of the treatment: a consistently mislabeled experiment
can still test the wrong attribute.

### Select one expert at inference

Use the **same checkpoint** to test whether a correct expert is losing
influence in the mixture. The selection is inside attention, not a vote
on vocabulary logits.

```python
logits, routes = restored.forward_top1(prompt, [1, 4], last_only=True)
prefix = restored.prefill_top1(prompt[:2], max_cache_values=4096)
tail = prefix.with_suffix(prompt[2:])
assert max(abs(a - b) for a, b in zip(logits, tail.next_logits(), strict=True)) < 1e-5
```

In Rust use `forward_top1(&prompt, [1, 4], true)?` and
`prefill_top1(prompt[..2].to_vec(), 4096)?`. In WASM use
`forwardTop1(ids, 1, 4, true)` and `prefillTop1(ids.slice(0, 2), 4096)`.
The result reports **effective** weights in [batch, head, query, expert]
order, even with last-only logits. A unique largest f32 weight becomes
one, with the others zero. A tie, including one caused by rounding, keeps
the entire original soft distribution rather than favoring expert zero.
This works with all six selector modes.

Each suffix inherits the mode of its prefix. To switch modes, prefill
again: downstream blocks may have cached different keys and values.
After restoring weights, choose the inference method again. Decoder
losses still use the soft mixture; no loss differentiates through top-1.
All three experts still compute scores. This is a decision rule, not a
sparse execution speedup. See the [fixed-weight replay](query_geometry_cue.md#select-or-mix-at-fixed-weights).

### Retain an attention margin without always picking one expert

When a soft blend buries the leading key of the selected expert, move
the blend toward that expert only as far as needed to protect its lead.
Use the same checkpoint and any of the six selectors:

```python
logits, effective = restored.forward_key_margin(prompt, [1, 4], retain=0.5, last_only=True)
prefix = restored.prefill_key_margin(prompt[:2], retain=0.5, max_cache_values=4096)
tail = prefix.with_suffix(prompt[2:])
assert max(abs(a - b) for a, b in zip(logits, tail.next_logits(), strict=True)) < 1e-5
```

In Rust, set `let mode = st_nn::causal_lm::QueryBlendMode::key_margin(0.5)?;`
and use `restored.forward_with_mode(&prompt, [1, 4], true, mode)?` or
`restored.prefill_with_mode(prompt[..2].to_vec(), 4096, mode)?`. In WASM use
`restored.forwardKeyMargin(ids, 1, 4, true, 0.5)` or
`restored.prefillKeyMargin(ids.slice(0, 2), 4096, 0.5)`.
The effective weights and cache inheritance follow the top-1 API above.

`retain` must be finite in (0, 1]. It specifies a **score gap**, not
a router weight. For each query and head, compare the soft scores S
and the unique winning expert's scores H, both including scaled QK and
key lag. Among visible slots let a be the leader under H. Set T to
`retain` times its lead over the runner-up. For every other slot j with
`s = S[a] - S[j] < T`, the required pull toward the winner is at least
`(T - s) / (H[a] - H[j] - s)`. Use the largest such bound, or zero
if none. A tied router, tied leading slots or a single slot stays soft.
Even at 1 the original mixture may already suffice.

The kernel rechecks the gap after f32 rounding, increasing the pull
slightly or falling back to the winner if needed. This costs an extra
visible QK pass and scratch space linear in key count. It changes neither
training nor checkpoint format. Protecting a slot does **not** guarantee
an answer; see the [one-head replay](query_geometry_cue.md#can-a-mixture-keep-the-selected-key).

### Read key strength relative to source radius

Two prompts can have identical final queries but different assignments
of strong keys to earlier source slots. To condition on this relation
instead of the current query radius, start with the same six coefficients
per head and change just the feature:

```python
tilt = blend.with_key_tilt()
assert tilt.uses_key_tilt and not blend.uses_key_tilt
loss = tilt.paired_loss_gradients(case["windows"], [2, 5], pair_mix=0.5)
trained = loss.step_at_distance(0.125)
payload, digest = trained.checkpoint_with_id()
assert model.restore_query_blend(payload, digest).uses_key_tilt
```

In Rust use `blend.with_key_tilt()` and `tilt.uses_key_tilt()`. In WASM use
`blend.withKeyTilt()` and the read-only `tilt.usesKeyTilt` property.
This returns a new blend and **does not refit** existing slopes. Train from
zero or use `tilt.calibrate_pairs(...)` on a separate calibration set.
Calibrated and stability-filtered selectors keep the feature. Radial
checkpoints keep their original bytes (`STQBLD01`). Key tilt uses
`STQBLD02`, so older readers reject it rather than silently using radius.

For position i, use only slots j < i in the same example and head.
Let r[j] be the default radial feature of the source query Q[j], and
s[j] = scale * dot(Q[i], K[max(0, j - lag)]), before any geometric bias.
The selector input is:

```text
x = (dot(softmax(2*s), r) - dot(softmax(s), r)) / 2
```

Positive x means sharpening the read favors larger-radius sources.
Fewer than two prior slots, equal scores or equal radii give zero.
This diagnostic read does **not** double the actual attention scores.
It adds a pass over prior keys (f64 dot products, one row of scratch
scores), not another decoder or value read. Cached decoding reuses keys
and charges one extra scalar per head and source slot. Experts and QKV
stay frozen. The [fixed-query test](../crates/st-nn/examples/query_geometry_cue/paired/blend/assignment.rs)
checks source-strength discrimination, not an improvement in answer quality.

### Keep radius and add a key residual

To keep a trained radial policy while adding information about the keys,
start from a **radial** blend. Supply one finite extra slope per head and
expert in the same order. Zero slopes preserve the starting mixture, not
its compute cost. Both variants still make the extra key pass above.

```python
extra = [0.0] * (3 * 3)  # three heads, three experts
joint = updated.with_key_residual(extra)
control = updated.with_key_residual(extra, magnitude_only=True)
assert joint.feature_kind == "radial_key_tilt"
assert control.feature_kind == "radial_key_magnitude"
fit = joint.paired_loss_gradients(case["windows"], [2, 5], pair_mix=0.5)
next_blend = fit.step_at_distance(0.125)
payload, digest = next_blend.checkpoint_with_id()
assert model.restore_query_blend(payload, digest).feature_kind == joint.feature_kind
```

In Rust use `updated.with_key_residual(&extra, false)?` with
`updated.key_residual_count()?` values. In WASM use
`updated.withKeyResidual(new Float32Array(3 * heads), false)`. The boolean
selects magnitude only when true. Read `feature_kind()` in Rust or
`featureKind` in WASM to distinguish the modes. The older boolean
`uses_key_tilt` is true for every key-aware mode; calling
`with_key_tilt()` on those modes does not replace the selector.

Parameters and gradients now contain nine values per head. Each expert
has a triplet `[b, u, v]` with logit `b + u * radius + v * tilt` or
`b + u * radius + v * abs(tilt)`. The magnitude control keeps the same
parameter count but removes the sign of the tilt feature. Intercepts-only
updates lock both slopes. The one-dimensional calibration below must run
**before** adding a residual; the two-feature selector rejects it. The
signed and magnitude checkpoint tags are `STQBLD03` and `STQBLD04`,
respectively. The cache shares the tilt pass's radii. See the
[paired comparison](query_geometry_cue.md#keep-radius-and-test-the-sign)
for a case where lower loss did not change which pairs were solved.

### Train only the key residual

Use the same loss as above to take a different step. This keeps the
learned radial policy recoverable, even across save and restore:

```python
adapted = fit.step_key_residual_at_distance(0.125)
payload, digest = adapted.checkpoint_with_id()
resumed = model.restore_query_blend(payload, digest)
radial = resumed.without_key_residual()
assert radial.checkpoint_with_id() == updated.checkpoint_with_id()
```

In Rust use `fit.step_key_residual_at_distance(0.125)?` and
`resumed.without_key_residual()?`. In WASM use
`fit.stepKeyResidualAtDistance(0.125)` and `resumed.withoutKeyResidual()`.
Both operations return new objects and require a signed or magnitude
residual. Rebuild the inference cache for the resulting blend.

The update keeps only the gradient of `v` in each triplet, then normalizes
once across all heads and experts. A key component within its reduction
error is treated as zero. If none remain, a positive step fails; distance
zero is a no-op. Use this method for **each** update intended to keep the
anchor fixed. Removing the key column retains the **current** `b` and `u`;
it cannot undo joint training. See the [matched continuation example](query_geometry_cue.md#branch-from-a-trained-radial-selector).

### Let radius modulate the key response

Start from the **signed** radial-plus-tilt blend `joint`, not the
magnitude control. Let r be the bounded query feature
`(norm(q)^2 - 1) / (norm(q)^2 + 1)` and t the signed key tilt.
Each expert in a head now has four coefficients, in this order:

|Mode|Selector logit|Checkpoint|
|---|---|---|
|`radial_key_interaction`|`b + u*r + v*t + w*r*t`|`STQBLD05`|
|`radial_key_radius_squared`|`b + u*r + v*t + w*r*r`|`STQBLD06`|

In the first mode the effective key slope is `v + w*r`, so it can
change sign with radius. At unit query norm the new term vanishes.
The second mode adds the same number of coefficients but keeps the key
slope constant. Zero initialization preserves the signed mixture.

```python
interaction = joint.with_quadratic_residual(extra)
square = joint.with_quadratic_residual(extra, radius_squared=True)
loss = interaction.paired_loss_gradients(case["windows"], [2, 5], pair_mix=0.5)
adapted = loss.step_quadratic_residual_at_distance(0.125)
saved = model.restore_query_blend(*adapted.checkpoint_with_id())
assert saved.without_quadratic_residual().checkpoint_with_id() == joint.checkpoint_with_id()
```

In Rust use `joint.with_quadratic_residual(&extra, false)?`, with
`joint.quadratic_residual_count()?` finite values, one per head and expert.
Use `loss.step_quadratic_residual_at_distance(0.125)?` and
`saved.without_quadratic_residual()?`. In WASM use
`joint.withQuadraticResidual(new Float32Array(3 * heads), false)`,
`loss.stepQuadraticResidualAtDistance(0.125)` and
`saved.withoutQuadraticResidual()`. Pass true for the squared-radius control.

The dedicated step changes only w. Positive distance requires a resolved
nonzero gradient on that column. Ordinary steps train all four columns;
removing w then keeps the **current** b, u and v. Remove w first to use
the two-feature key-only step or strip the key column. Rebuild the cache
for a changed blend. Both forms also support relative-cost teaching,
top-1 inference and cached suffixes. See the [matched experiment](query_geometry_cue.md#does-radius-change-the-key-response).

### Teach relative expert costs

Instead of backpropagating the mixed decoder loss, use the three frozen
experts as teachers. Pack each matched change as four windows in the order
`A0, A1, B0, B1`. Each window ends in an answer. The two answers must
differ within a pair and agree across the change, in order. The caller
must ensure the contexts really are matched. Supply 1 to 1,024 blocks,
each row at least two tokens long.

```python
# Two questions per context. Here B exchanges the positions of tokens 2 and 3.
windows = [1, 2, 3, 4, 5, 6, 2, 3, 4, 7,
           1, 3, 2, 4, 5, 6, 3, 2, 4, 7]
teach = joint.expert_contrast_gradients(
    windows, [4, 5], pair_mix=0.5, contrast_mix=0.5,
)
print(teach.expert_pair_risks)  # two triples in blend order
trained = teach.step_at_distance(0.125)
```

In Rust use `joint.expert_contrast_gradients(&windows, [4, 5], 0.5, 0.5)?`
and `teach.expert_pair_risks()`. In WASM use
`joint.expertContrastGradients(Uint32Array.from(windows), 4, 5, 0.5, 0.5)`
and `teach.expertPairRisks`. Risks are flat f64 values of shape
`[rows / 2, 3]`, absent on ordinary losses (None or undefined).

For each expert, risk R mixes mean full-vocabulary CE with the binary
loss of the weaker answer margin, weighted by `pair_mix`. Each head gets
the same whole-expert risks, not an estimate of that head's causal effect.
For each cue, head and unordered expert pair (i, j), the selector logits
z should satisfy `z_i - z_j = R_j - R_i`. Let e be left minus right.
Average the following over blocks, cues, heads and expert pairs:

```text
(1 - c) * (e_A^2 + e_B^2) / 4 + c * (e_A - e_B)^2 / 2
```

Both mixes are in [0, 1]. At `c = contrast_mix = 1` the intercept and
any unchanged features cancel exactly. No positive-length step is possible
if the entire gradient vanishes. This is a regression loss, **not NLL**.
It requires three separate expert passes per batch and differentiates only
the selector. Inference and checkpoint formats do not change. See the
[matched comparison](query_geometry_cue.md#teach-the-selector-on-matched-changes)
for a case where teaching increased error.

### Teach risk ratios instead of differences

When risks vary substantially across contexts, an absolute gap of one
can mean either a small or a large relative improvement. On the same
matched rows, change only the target for each expert logit gap:

```python
relative = joint.expert_log_risk_gradients(
    windows, [4, 5], pair_mix=0.5, contrast_mix=0.5, offset=1/256,
)
assert relative.expert_pair_risks == teach.expert_pair_risks
trained = relative.step_at_distance(0.125)
```

In Rust use `joint.expert_log_risk_gradients(&windows, [4, 5], 0.5, 0.5, 1. / 256.)?`.
In WASM use `joint.expertLogRiskGradients(Uint32Array.from(windows), 4, 5, 0.5, 0.5, 1/256)`.

The target for `z_i - z_j` is now `log((R_j + offset) / (R_i + offset))`.
Apply the offset **after** mixing the two costs, before taking the
contrast across contexts. It keeps zero risk finite and limits sensitivity
to small risks. Use a finite offset in `[f32::MIN_POSITIVE, f32::MAX]`.
Multiplying both risks and the offset by the same positive factor preserves
the target; multiplying only the risks generally does not. This option
does not change raw risk observations, checkpoint formats, or inference.
Measure soft and selected reads separately: in the [synthetic comparison](query_geometry_cue.md#does-relative-risk-change-the-midpoint)
the same change helped one and hurt the other.

### Inspect the scale of the selector inputs

The default step uses the raw gradient. To test whether a small feature is
limiting the response, compare two directions from the **same** loss:

```python
print(fit.feature_mean_squares)  # [radius^2, tilt^2] averaged per head
plain = fit.step_at_distance(0.125)
scaled = fit.step_rms_at_distance(0.125, damping=1/256)
```

In Rust use `fit.feature_mean_squares()` and
`fit.step_rms_at_distance(0.125, 1. / 256.)?`. In WASM use
`fit.featureMeanSquares` (a Float64Array) and
`fit.stepRmsAtDistance(0.125, 1/256)`. This works for all six feature
kinds. The flat array has one value per slope per head, **not** per expert.
Only queries with a supervised shifted label contribute to these uncentered
second moments. Paired training uses the last prompt position in each row.
The gradient still includes indirect paths through earlier queries.

The step divides each slope gradient by `mean(x*x) + damping` and the
intercept gradient by `1 + damping`. This is a diagonal change of
coordinates: dividing the feature by a damped RMS contributes one factor
and mapping the step back contributes another. Damping must be positive
and in the normal f32 range. The direction is then normalized across all
heads to the requested L2 distance in **stored coefficients**, not logits.
The optimizer uses the current batch, with no running state or inference
transform. Resume with the same batching and damping.

This is an experimental control, not a recommended replacement for the
default step. It can shift most of the update away from the intercepts.
See the [matched comparison](query_geometry_cue.md#does-rescaling-help-routing).

### Account for correlated selector inputs

Compare diagonal scaling with a full feature metric on the same batch:

```python
loss = interaction.paired_loss_gradients(case["windows"], [2, 5], pair_mix=0.5)
print(loss.feature_gram[:16])  # first head, [1, r, t, r*t] on both axes
diagonal = loss.step_rms_at_distance(0.125, damping=1/256)
full = loss.step_gram_at_distance(0.125, damping=1/256)
```

In Rust use `loss.feature_gram()` and
`loss.step_gram_at_distance(0.125, 1. / 256.)?`. In WASM use
`loss.featureGram` (Float64Array) and `loss.stepGramAtDistance(0.125, 1/256)`.
All modes return a flat, row-major matrix per head, with one row and
column per coefficient of **one** expert, including the intercept.
The radial odd and even selectors use 5 by 5 matrices.
The diagonal after the intercept is exactly `feature_mean_squares`.

For each head, G is the uncentered mean of `x x^T` over the supervised
queries above. Expert teaching uses the final prompt query in each row,
not differences between matched rows. This is neither a Fisher matrix
nor the decoder Hessian. Solve `(G + damping I) d = gradient` for each
expert with one Cholesky factor per head. The negative direction is
normalized once across all heads and experts to the requested distance.
Use finite damping in `[f32::EPSILON, f32::MAX]`, even for one-row batches.

Correlations can move a coefficient whose raw gradient was zero, including
the intercept under pure contrast. Do not use this step to freeze a column.
It returns a new blend with no running state. Rebuild any KV cache for
the changed blend. See the [fixed-distance comparison](query_geometry_cue.md#does-the-full-feature-metric-help).

### Preserve the slope budget

To redistribute the ordinary step among slopes without taking
distance from the intercepts, compare proposals on the **same** loss:

```python
plain = fit.step_at_distance(0.125)
balanced = fit.step_slope_rms_at_distance(0.125, damping=1/256)
assert balanced.parameters[::3] == plain.parameters[::3]  # dual-feature blend
```

In Rust use `fit.step_slope_rms_at_distance(0.125, 1. / 256.)?`; in WASM
use `fit.stepSlopeRmsAtDistance(0.125, 1/256)`. For each head, let g
contain all slope gradients across the three experts (six for a dual
blend, nine for a quadratic blend). Divide them by
their respective damped second moments as above to obtain v. Replace g
with `v * (norm(g) / norm(v))`, leaving the three intercepts alone.
Normalize the whole step with the **original** gradient norm. This keeps
each head's slope travel before f32 rounding and the stored intercepts
of the plain proposal. A zero block or a nonzero slope within the
reduction error bound leaves the head unchanged. A one-feature selector
takes the ordinary step; it needs no redistribution.

The constraint is local. Different slope updates can change subsequent
gradients, including those of the intercepts. The
[slope comparison](query_geometry_cue.md#preserve-intercepts-per-step)
shows why the final intercepts need not agree. This method does not
freeze parameters or require a second optimizer checkpoint.

### Calibrate on separate question pairs

Use a disjoint calibration set if the learned selector barely moves. No
answer tokens, routing hints or group IDs are needed at inference. The
following **interface example** uses the three-head fixture above. Its
made-up tokens do not constitute a language benchmark.

```python
# Eight adjacent pairs; each question ends with its own one-token answer.
windows = [t for i in range(8) for t in (1, 2, 3, i, i, 6, 2, 3, i, i + 1)]
fit = blend.calibrate_pairs(windows, [16, 5], pair_mix=0.5)
assert len(fit.features) == 16 * 3 and len(fit.risks) == 8 * 3
best_single = (axis, tangent, ball)[fit.best_expert]
selected = fit.selector()
swapped = fit.selector(swapped=True)
payload, digest = selected.checkpoint_with_id()
deployed = model.restore_query_blend(payload, digest)
```

In Rust use `let fit = blend.calibrate_pairs(&windows, [16, 5], 0.5)?;`
and `fit.selector(false)`. WASM exposes `calibratePairs(ids, 16, 5, 0.5)`,
`bestExpert`, `features`, `risks`, `choices` and `selector(false)`. Free
both the calibration handle and the selectors. Calibration replaces the
outer selector, ignoring its previous coefficients. It never updates the
experts. The checkpoint stores the resulting blend, not any labeled data.

- Provide 4 to 2,048 intact pairs in one rectangular batch (also subject
  to the decoder's existing limits). Adjacent targets must differ. All
  three experts score every prefix independently. Each target is stripped
  before running the decoder. Flat `features[rows, heads]` contains x at
  the last prompt position. Flat `risks[pairs, 3]` contains f64 costs
  using the same CE/weakest-lane mixture as the paired training objective.
- For each head, group questions by **pair-mean** x at the nearest gap
  to the median. Do not separate ties; retain at least two pairs and at
  least one quarter of all pairs per group. Choose the lowest-cost expert
  per side, breaking ties in call order. Flat `choices[heads, 2]` lists
  the low and high IDs. The split uses whole-expert costs as a proxy;
  it does not measure a head's isolated effect.
- Without a distinct, improving split, or if the two feature means differ
  by less than 1/4096, use the best single on both sides (constant logits
  +6 for that expert and -6 otherwise, not an exact one-hot routing).
  Otherwise the low and high logits cross at the gap midpoint with slopes
  of opposite sign and magnitude log(9) divided by the group-mean span.
  The remaining logit is -6. Swapping exchanges the two chosen experts.
- At inference each head uses its own query and, for key tilt, its
  strict prefix. No paired prompt or lookahead is required. Judge the soft
  selector against the actual best calibration single, learned selector
  and swapped control on a third, untouched split. A better calibration
  objective does not establish better held-out predictions.

### Keep only switches that survive every block omission

When related questions share a story, put them in consecutive blocks
**before** calibration. For example, two questions about an assignment
and two questions about its reversal form a single block of two pairs.
Choose the block layout before looking at the results. Using the eight
pairs in the API example above:

```python
support = fit.block_stability(pairs_per_block=2)
assert support.blocks == 4
print(support.agreements)  # matching refits per head, out of four
print(support.choices)     # effective low/high expert IDs
guarded = support.selector()
control = support.selector(swapped=True)
payload, digest = guarded.checkpoint_with_id()
deployed = model.restore_query_blend(payload, digest)
```

In Rust use `let support = fit.block_stability(2)?;` and
`support.selector(false)`. WASM exposes `fit.blockStability(2)`,
`support.blocks`, `support.agreements`, `support.choices` and
`support.selector(false)`. Free the stability handle and each returned
selector independently. The original `fit.selector()` is unchanged.

Rust reuses the saved features and risks, not another decoder pass.
For each omitted block it refits both the best single and each head's
cut. A head keeps its **full-data** switch and coefficients only when
every refit chooses the same ordered low/high IDs as the original.
Otherwise it uses the full-data best single with the constant logits
above. Swapping affects only surviving switches. The returned blend
supports the usual training, prefill and checkpoint paths; neither
omission counts nor calibration labels are needed for inference.
Further training can change those coefficients.

Block size is in **pairs**, not rows. It must be positive, divide the
pair count evenly and leave at least four pairs after each omission.
The work limit is `pairs * blocks * heads <= 2^24`. The agreement count
measures ID stability, not stability of the cut or accuracy. Compare
the guarded blend, original blend and best single on separate inputs.

## Accumulate query gradients across microbatches

Call `left.merge(right)` on losses from the same immutable query gate in
Rust (borrow `&right`), Python or WASM. For example, in Python:

```python
left = gate.loss_gradients(ids_a, shape_a, labels=labels_a)
right = gate.loss_gradients(ids_b, shape_b, labels=labels_b)
combined = left.merge(right)
next_gate = combined.sgd(rate)
```

Windows may differ in length. Each call needs at least one scored shifted
target. Join independent windows, not pieces of a single causal history.
The result weights CE, gradients and feature moments by active target
count, including the between-batch term in the per-head covariance trace.
No decoder tape is retained. Normalize or take a step **after** merging.

The two inputs stay valid. Identical windows count twice if supplied
twice. A clone sharing the same weights and score basis works; a newly
constructed gate (even with equal values), a changed basis or a new
parameter snapshot does not. Total active targets are capped at 2^32-1.
This preserves the objective, not bitwise identity: reductions and
rounding differ across batch sizes, especially near zero gradients.
Fixed-distance steps reject descent indistinguishable from accumulated
f64 reduction error. This bound does not cover upstream f32 model errors.
In WASM, free all returned handles, including intermediate losses.

## Inspect the gate input before pooling

Use `gate.prefix_features(ids, [batch, steps])` in Rust (borrow the ID
slice) or Python, and `gate.prefixFeatures(ids, batch, steps)` in WASM.
Supply unpadded prompts without answers. The flat f32 output has layout
[batch, heads, features] at the final position only. Each head has one
squared innovation norm on an energy gate, or the signed innovation
coordinates on a component gate. This is not the attention score, the
mixture probability or a vocabulary projection.

The feature matrix is capped at 1,048,576 values; split larger batches
by rows. The same activation and prompt limits as `prefix_energy` apply.
To avoid materializing the matrix, `prefix_pivot` reduces the batch axis
using f64 sums, whereas `prefix_energy` averages per-head energies for
each row, even when the gate uses components. Do not pool across heads
before applying their separate slopes.

## Separate slope from motion at a reference point

Choose a fixed point p in feature space, not a probability. For example,
calibrate once on an unpadded training batch of prompts (no answers,
padding, evaluation inputs or labels). Then reuse p across updates.

```python
p = gate.prefix_pivot(train_prompt_ids, [batch, prompt_length])
before = gate.pivot_logits(p)
loss = gate.loss_gradients(windows, shape, labels=labels)
next_gate = loss.step_pivot_at_distance(1 / 32, p, mobility=0.0)
after = next_gate.pivot_logits(p)
```

Rust uses the same methods with borrowed slices. WASM uses
`prefixPivot(ids, batch, steps)`, `pivotLogits(p)` and
`stepPivotAtDistance(distance, p, mobility)`. Pivot values are flat
head-major f64 (Float64Array), [H,1] for energy or [H,D] for components.
The prefix pass averages the final query's **actual gate features**
over prompts, not heads. It uses the same Q and causal running mean as
`prefix_energy` without reading answers or computing vocabulary logits.
For several chunks weight the means by prompt count. Only shape and
finite f32 range are checked on input, not the provenance of p. Keep
feature kind, head layout, layer, decay and model aligned.

For a head with parameters (b,w), the reported reference logit is
a = b + w.p, evaluated in f64 before the f32 routing softmax. Holding
p fixed, take a step in (a,w) coordinates with direction
`(mobility * g_b, d)` where `d = g_w - p * g_b`. Transform back to
`(mobility * g_b - p.d, d)`, then normalize the negative direction
once over all heads with the same distance and descent checks as above.

- Mobility 1 learns both coordinates; it need not match raw SGD.
- Mobility 0 holds a fixed up to f32 parameter rounding. Each step
  rejects a realized change in a exceeding 1e-4 times the requested
  distance, including a numerical allowance for summing the change.
  At zero
  initialization a scalar gate with nonzero slope then crosses probability
  0.5 at p. With nonzero a or multiple features this does **not** freeze
  the entire decision boundary. Repeated parameter rounding can drift.
- Intermediate mobility in [0,1] changes the relative direction, not
  the distance. A zero projected direction cannot take a positive step.

For pivot, centered and variance-scaled fixed-distance steps,
near-cancellation in the centered slope pullback is screened
before normalization. The loss retains one extra f64 error estimate
per gate parameter: sum of absolute contributions times (B*T+4) times
f64 epsilon, with T the number of input positions. A residual no larger
than the slope estimate plus the intercept estimate times the absolute
pivot coordinate (the active mean for non-pivot steps) is set to zero.
This can suppress real but unresolved
signals. It is not a bound on errors upstream of the gate pullback.
No pivot is added to the inference graph. Save p and mobility separately
to continue training. Start a fresh cache after changing parameters.
See the [calibration experiment](query_geometry_cue.md#fixed-pivot-control).

## Plan batches from prompts

For answer-only training, profile the prefix ending immediately before
the first answer. Pass **only** prompt IDs, without padding, in equal-length
chunks that fit the model. In Rust call `gate.prefix_energy(ids, [n, t])?`
and `QueryGeometryRouter::energy_batch_order(&scores, size)?`. In WASM use
`gate.prefixEnergy(ids, n, t)` and the static
`QueryGeometryRouter.energyBatchOrder(scores, size)`.

```python
from random import Random

# Example: flattened unpadded prompt rows in dataset order.
scores = gate.prefix_energy(prompt_ids, [n, t])
priority = list(range(n))
Random(43).shuffle(priority)
positions = gate.energy_batch_order([scores[j] for j in priority], 4)
rows = [priority[i] for i in positions]
# Gather both training windows and their labels with the SAME rows.
```

The score is the mean over heads of the squared norm of the **last**
bounded query innovation. The first query seeds the running mean, so a
one-token prefix scores zero. The frozen decoder executes earlier blocks
and the selected layer's normalized QKV projection, not that layer's
attention or the vocabulary head. Scores can be reused across gate-only
updates and score bases, but recompute if the prompts, QKV weights, base, layer or
decay change. This scalar is not a per-head center for multiple heads
or an average over several supervised positions.

The planner returns positions relative to its input, not dataset IDs.
For B examples per batch it ranks the full-batch portion by ascending
energy (input order breaks ties) and divides it into B equal-count
strata. Take one from each in input order, restoring input order within
each batch. Leave an incomplete tail untouched. One stratum, fewer than
two full batches or constant energy gives the identity. Use a fresh
shuffle per epoch if desired. This changes SGD history, not the sampling
frequency; it guarantees neither balanced labels nor better predictions.
See the [permuted control](query_geometry_cue.md#prefix-only-stratification).

For a custom sampler, Rust and Python also expose the static
`energy_strata(energies, batch_size)`; WASM calls it `energyStrata`
and returns a Uint32Array. The result is **not a permutation**. Entry
i is the rank bin of input i (zero is lowest). It excludes the partial
tail, even though bad values there still fail validation. The result
is empty when the planner skips stratification: a constant full-batch
portion, width one, or fewer than two full batches.

```python
values = [0, 1, 4, 5, 3, 2, 0]
assert gate.energy_strata(values, 3) == [0, 0, 2, 2, 1, 1]
assert gate.energy_batch_order(values, 3) == [0, 2, 4, 1, 3, 5, 6]
```

The [tilted control](query_geometry_cue.md#tilted-read) uses these
memberships to vary batch composition while holding three rows fixed.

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
