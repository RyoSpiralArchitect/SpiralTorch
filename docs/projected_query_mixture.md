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

D and d are respectively geodesic and Euclidean distances between
the two ball coordinates. Cosine uses raw query rows, not keys, and
returns zero if either is zero. Like axis and energy, it ignores
curvature and radius after config validation. The three signed pair
modes retain S*H*D source values (raw Q for cosine, ball coordinates
otherwise) and one more control word than metric. At equal gate weights
their bias is zero. Adjusting the mixture can reverse a preference,
not just change its strength. This trains the gate, not the Q projection.
See the [equal-radius control](query_geometry_cue.md#equal-radius-control).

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
  through their existing, separate constructors. All six score bases work.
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

This checks all six score bases with both feature modes, including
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
