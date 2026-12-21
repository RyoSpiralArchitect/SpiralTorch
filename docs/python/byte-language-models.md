# Geometric Byte Language Models From Python

Model-level API published in **0.4.30**. For the shared corpus runner and
complete experiment resume (**0.4.31** or a source build), see
[Paired Byte-Corpus Studies](byte-corpus-studies.md).
This is explicit full-window WGPU learning, not the ordinary host Tensor route,
HF fine-tuning, a streaming decoder or a KV cache.

## One Shared Model

Python handles call `st_nn::resident::ByteDecoderPlan` and
`ResidentByteDecoder` directly. The same Rust model and checkpoint schemas are
used by the native and WASM qualification examples. Python does not implement
another attention rule, geometric derivative, optimizer or resume validator.
The [packaged WASM client](../wasm_byte_language_mlops.md) exposes studies,
checkpoints, immutable artifacts, inference and measured serving. This does not
imply one-to-one JavaScript coverage of every low-level Python model class.

The nine new `spiraltorch.nn` exports are `ByteLmBatch`,
`ByteDecoderGeometryPlan`, `ByteDecoderPlan`, `ByteDecoderCheckpoint`,
`ByteDecoderCheckpointSnapshot`, `ResidentByteBatch`, `ResidentByteDecoder`,
`ByteDecoderForward` and `ByteDecoderGradients`. Existing `InferencePlan`,
`ResidualAttentionPlan`, `ResidentLoss`, `ResidentParameterUpdate` and
`WgpuTensor` handles compose with them.

The complete [runnable example](../../bindings/st-py/examples/resident_byte_geometry_lm.py)
constructs immutable CPU plans and then explicitly compiles the model:

```bash
python -I -m examples.resident_byte_geometry_lm --mode query_mixture --updates 16
```

That command runs the example included in the installed wheel. From a source
checkout, the equivalent script is
`bindings/st-py/examples/resident_byte_geometry_lm.py`.

No Torch, NumPy, tokenizer, model download or provider key is required. A
compatible WGPU device is required to execute; a CPU-only wheel can construct
and validate plans/checkpoints but rejects resident compilation explicitly.

## Training And Resume

Given a `ByteDecoderPlan` constructed as in the example:

```python
import spiraltorch as st

model = plan.compile_training_wgpu()
host_batch = st.nn.ByteLmBatch.from_documents(
    [b"SpiralTorch learns bytes.", b"Geometry changes attention."],
    [(0, 0), (1, 0)], 4,
)
batch = model.prepare_batch(host_batch)  # Explicit upload, reusable across steps.

forward = model.forward(batch)
loss = forward.next_byte_loss()
gradients = model.backward(forward, loss.prediction_gradient_tensor())
update = model.sgd(gradients, 0.125)
revision = update.read()  # A submitted update is not proof of acceptance.
print(loss.loss_tensor().snapshot().read_values())

capture = model.checkpoint_snapshot()  # Immutable capture, no implicit mapping.
checkpoint = capture.read()             # Single-use, explicit readback.
saved = checkpoint.to_json()
restored = st.nn.ByteDecoderCheckpoint.from_json(saved).restore_wgpu()
```

Each document selection is a byte offset and reads `T+1` bytes. Rows do not
attend to one another; no concatenation, padding, EOS, text normalization or
UTF-8 encoding is implicit. Pass `bytes`, not text. A byte window can cut a
UTF-8 code point; encoding/decoding policy belongs to the caller.

Restore preserves values and attempted update revision under a fresh owner.
Old forwards and gradients cannot update the restored model. By contrast,
`checkpoint.plan().compile_training_wgpu()` explicitly starts a new revision
zero from the saved values. Data cursor, learning schedule, external biases,
kernel options and query-stop policy are caller state. These are stateless-SGD
model checkpoints by default, not complete experiment checkpoints. The source
API also supports explicit AdamW history as described below.

The Rust JSON loader shared by the bindings rejects nonzero model weights
that would round to zero in float32, including in the geometry and routing
tables. Explicit signed zeros and representable subnormals are valid.
Pass the original JSON text: a caller that rounds a weight to zero before
serialization loses information that the loader cannot recover.

Study controls preserve the initial float32 words of every inherited case.
For rare decimals or large integers that would round differently through
float64, the checkpoint schema ends with `.direct_f32.v1` (for example
`spiraltorch.byte_corpus.checkpoint.v8.direct_f32.v1`). A legacy checkpoint
without this suffix for such a request cannot establish
which trainable values the run started from, even with an identical request
hash. Resume it with its original runtime instead. Unambiguous requests
retain the original checkpoint format.

The suffix covers **initial model parameters only**. AdamW slots have no
rounding-version field. Rust and the Python verifier reject a moment when
direct float32 conversion and conversion through float64 disagree. To move
such a checkpoint, export the actual float32 words from the originating
runtime as round-tripping numbers rather than guessing from the literal.

## Native Optimizers And Clipping

**The clipped methods below are source-only after 0.4.32.** They expose the
existing Rust/WGPU optimizer path; no Torch or host-gradient scaling is used.
Create a fresh resident model and enable AdamW once, before its first update:

```python
model = plan.compile_training_wgpu()
model.enable_adamw(beta1=0.9, beta2=0.999, epsilon=1e-8)
batch = model.prepare_batch(host_batch)
forward = model.forward(batch)
loss = forward.next_byte_loss()
gradients = model.backward(forward, loss.prediction_gradient_tensor())

layout = model.parameter_layout()
rates = [0.005] * layout["count"]
if layout["geometry"]:
    for start, end in layout["geometry"]["query_projections"]:
        rates[start:end] = [0.0] * (end - start)  # Freeze router projections only.
model.adamw_with_rates_clipped(gradients, rates, max_norm=0.01).read()
```

For a model without AdamW history, use
`model.sgd_with_rates_clipped(gradients, rates, max_norm=0.01)` instead.
`max_norm` is keyword-only, finite and positive in f32. A value that narrows to
zero or infinity is rejected; representable positive subnormal limits are
supported by the shared Rust contract. Clipping is applied globally over
**nonzero-rate** tensors before SGD arithmetic or AdamW moments, not separately
per tensor. The original VJP tensors remain unchanged. Zero rates freeze weight,
moment and clock bits but do not suppress invalid-gradient checks or disconnect
the geometric pullback. The shared Rust contract's near-zero norm and near-one
scale no-op rules still apply.

AdamW accepts an optional `weight_decays` list in the same owner order; it must
cover every parameter tensor and defaults to zero. Invalid controls, wrong
owners and stale gradients are rejected. A non-finite GPU derivative rejects
the entire update without partially changing weights or moments; read the
receipt rather than treating submission as acceptance.

An AdamW-enabled model checkpoint retains both moments and each accepted clock.
Use `checkpoint.restore_wgpu()` to restore that state; compiling its plan starts
a new optimizer-free owner. Do not call `enable_adamw()` again on a restored
AdamW model. Rates, decay, clipping, data cursor and query-stop policy are still
caller state and must be reapplied. For a complete pinned experiment recipe,
use the [shared study runner](byte-corpus-studies.md).

The packaged example accepts the same native choices:

```bash
python -I -m examples.resident_byte_geometry_lm --mode query_mixture \
  --optimizer adamw --rate 0.005 --max-norm 0.01 --updates 16
```

Direct-model continuation tests and local passes do not resolve the separately
recorded [contextual study CI discrepancy](byte-study-runs.md#exact-resume-qualification).
This API exposure is not a numerical repair or a new PyPI release.

### Where did the resumed study first differ?

With a source build, compare three **study** checkpoints on the CPU. Keep the
original request bytes and load the exact files retained by the split-resume
test. Do not parse and re-encode the inputs in Python or JavaScript.

```python
import json
from pathlib import Path
import spiraltorch as st

root = Path("byte-study-resume")
study = st.nn.ByteCorpusStudy.from_json((root / "request.json").read_bytes())

def load(arm):
    return study.checkpoint_from_json((root / f"{arm}-checkpoint.json").read_bytes())

diff = json.loads(study.compare_resume_checkpoints(load("first"), load("full"), load("resumed")))
print(diff["checkpoint_loss_history"]["after_cursor"]["first"])
print(diff["terminal"]["geometry"], diff["terminal"]["adamw_first"])
```

Rust's `compare_resume_checkpoints` and WASM's `compareResumeCheckpoints`
take the same three handles in that order. Only the first may be partial.
In `checkpoint_loss_history`, `saved_vs_full` checks the independent prefix,
`saved_vs_resumed` checks the copied prefix, and `after_cursor` compares new
losses. The first difference is by revision, training before validation,
then zero-based case and batch. A missing difference is JSON `null`.

`terminal` is the same binary32 state comparison as `compare_checkpoints`
on the two final handles. Equal losses do not establish that the two runs had
equal intermediate weights. Keep the original report and checkpoint byte
comparisons as separate gates.

If the saved checkpoint is already at the final update, resuming should not
change its model. Check `saved_vs_resumed_terminal` as well as `terminal`:
the two final handles can agree with each other while disagreeing with the
saved input. For earlier cursors this extra comparison is `null`.

The reader rejects ambiguous optimizer and clipping controls when the
previous float64-to-float32 conversion differs from direct float32 parsing.
Do not rewrite a saved request to bypass this check: it would no longer
identify the same run. For new requests, serialize the intended float32
control with a decimal spelling that round-trips through both readers.

## Geometry And Interventions

`ByteDecoderGeometryPlan` composes a tokenwise `InferencePlan` projection,
trainable causal-wave decay and phase, a bounded chart and per-block/head gains.
Curvature is fixed. A raw gain of zero is **not** geometry-off: omit geometry
from the decoder plan for the no-geometry control.
Projection width is `2 * complex_channels`; decay and phase each contain one
value per complex channel, not one per real coordinate. The gain grid contains
one vector of attention-head gains per block.

| Configuration | Builder |
| --- | --- |
| One metric | `with_pair_metric(name)` |
| Fixed metric per block/head | `with_head_pair_metrics(grid)` |
| Learned shared mixture | `with_mixture(metrics, raw_logits, scales)` |
| Position-conditioned mixture | `with_query_projections(plans)` after mixture |

The canonical Rust protocol names are `poincare_squared.v1`,
`euclidean_chord_squared.v1`, `categorical_fisher_rao_squared.v1` and
`complex_projective_chord_squared.v1`. The projective operator is squared
chord, not geodesic distance. Builders return new plans without mutating old
plans or compiled models. Mixture components must be distinct; scales are
fixed, finite and positive. Router parameters remain trainable.
Query projections reserve one graph stage and one parameter slot for the shared
logit table. Oversized augmented graphs are rejected during plan construction
and checkpoint import, before any device allocation.

The contextual router consumes causal geometry coordinates at the query
position, **not the transformer's Q tensor**. `backward(...,
query_pullback="stop_coordinates")` is an explicit ablation of the router-input
pullback, not a forward change or a freeze of router parameters. It requires
a contextual router and defaults to `"full"`.

`parameter_layout()` returns half-open parameter ranges. Use them to construct
one rate per tensor for `sgd_with_rates(gradients, rates)`. Zero freezes values,
not derivatives: geometric influence can still reach the embedding, and
frozen derivatives still participate in finite-value validation.

The forward exposes `geometry_pair_bias_tensor(block)` and
`geometry_mixture_weights_tensor(block)` without mapping GPU memory.
Shared weights have shape `[heads, components]`; contextual weights have
`[batch, heads, query, components]`. Read them explicitly with snapshots.
Optional external `z_biases`/`pair_biases` must cover every block. A causal
attention mask cannot undo future information already encoded by their producer.

### Which token pairs receive a learning signal?

On a decoder with causal geometry, select one zero-based block in the same
backward pass that supplies your update. No external bias is required.

```python
forward = model.forward(batch)
loss = forward.next_byte_loss()
gradients = model.backward(
    forward, loss.prediction_gradient_tensor(), retain_geometry_pair_block=0,
)
pair = gradients.geometry_pair_bias_gradient_tensor(0)
print(pair.shape)  # [batch, heads, query, key]
values = pair.snapshot().read_values()  # Optional explicit transfer.
```

This is the derivative of the seeded loss with respect to the internal
additive score, **not** an attention probability, attribution or parameter
update. A positive derivative means lowering this score alone would locally
lower that loss. Future keys have zero derivative. The existing
`pair_bias_gradient_tensor(i)` still returns `None` without a caller-supplied
pair bias. If both are present at block `i`, the two inputs to the addition
share the same derivative. The internal getter returns `None` on an unselected
valid block. Requesting a nonexistent geometry block in backward is an error.

In Rust use `ResidentByteDecoder::backward_with_options` with
`ByteDecoderBackwardOptions { retain_geometry_pair_block: Some(0), ..Default::default() }`
and read `gradients.bias_gradients()[0].geometry_pair_bias()`. Selection is
independent of `retain_geometry_split` (embedding branches and wave drive).
It keeps a view of packed attention gradients alive, potentially more than
the quadratic pair tensor alone. Drop the gradients and any retained handles
when finished. Selection defaults to off and is not checkpointed.

### Which geometry is the loss pushing toward?

For a mixture, compare the probabilities used by the forward with the
gradient of the **logits before softmax** from that same pass:

```python
forward = model.forward(batch)
weights = forward.geometry_mixture_weights_tensor(0)
loss = forward.next_byte_loss()
grad = model.backward(
    forward, loss.prediction_gradient_tensor(), retain_geometry_router_block=0,
)
router = grad.geometry_router_logits_gradient_tensor(0)
assert router.shape == weights.shape
local = router.snapshot().read_values()  # Optional host transfer.
```

For this loss seed, a negative entry means that increasing just that logit
would locally lower the loss. It does not mean that metric is best overall.
With contextual routing, the axes are `[batch, heads, query, components]`.
Opposing signals at different positions can cancel: summing over batch and
query gives the block's shared logit parameter gradient (up to rounding).
A shared router already has just `[heads, components]` and reuses that
parameter gradient. Component order is the one supplied to `with_mixture`.

Rust callers set `ByteDecoderBackwardOptions::retain_geometry_router_block`
to `Some(0)` and read `grad.geometry_router_logits_gradient(0)`. This
selection is independent of the pair and split options; it does not change
optimizer slots, require a second backward, or persist across checkpoints.
It defaults to off. A valid unselected block returns `None`; requesting
retention on a fixed metric or missing block fails before backpropagation.
`stop_coordinates` cuts the router's input edge, not its logit gradient.

### Train only the routing decision

For a contextual mixture, adapt the matrices that map the causal wave
coordinates to routing logits, without changing the base decoder or the
shared logit table. The average mixture can still shift as the query
weights change:

```python
rates = model.router_only_rates(0, query_weight_rate=0.005)
forward = model.forward(batch)
loss = forward.next_byte_loss()
grad = model.backward(forward, loss.prediction_gradient_tensor())
revision = model.sgd_with_rates(grad, rates).read()
```

Use `logit_rate=0.005` instead to adapt just the shared table, or specify
both rates. Omitted rates are zero. At least one must be positive, and a
nonzero query rate requires actual query weight matrices. Projection biases,
gains and gates stay frozen. In particular a linear query bias cannot learn
the same offset a second time. Other blocks, embeddings, the wave encoder,
metric gains and the language head all receive zero rates.

The same method on `ByteDecoderPlan` works before GPU compilation. Rust
callers use `model.parameter_layout().router_only_rates(0, 0.0, 0.005)?`.
Recompute rates for the restored model; the vector is indexed by parameter
layout, not tied to a particular checkpoint. It also works with the existing
Python `adamw_with_rates` after AdamW is enabled. No gradient retention is
required. If you do retain a router gradient, do not apply it separately:
the same backward already propagated it into the selected parameters.

### When do query gradients cancel?

The [router contrast](../../bindings/st-py/examples/byte_router_contrast.py)
starts two identical attention heads at equal mixture weights. Their
difference predicts the final byte. Only the second window's last target
changes between tasks: `c+A, c-A` (aligned) versus `c+A, c-B` (opposed).
The contextual inputs have opposite signs. For aligned labels the shared
gradient survives while the query weight gradient cancels; for opposed
labels the reverse should happen.

```bash
# From the repository root. Standard library only, no model or device:
python -IS bindings/st-py/examples/byte_router_contrast.py --reference

# Installed native extension (CPU-only is enough): check Rust checkpoint wiring.
python -I bindings/st-py/tests/test_nn_byte_decoder.py \
    BytePortable.test_router_contrast_checkpoint_matches_the_two_head_fixture

# Explicit device run with this version of the native WGPU extension:
python -I bindings/st-py/examples/byte_router_contrast.py --run-wgpu
```

The device command compares four one-step arms from one initial checkpoint.
If the nonzero wave coordinate has magnitude `u`, the query weight step
changes the logit by a factor of `u^2` relative to the shared step. Dividing
its rate by `u^2` matches the active logit displacements in this fixture,
not parameter norms or model capacity. The run checks local and aggregated
gradients, frozen parameter bits, mean next-byte CE and final A/B margins.
`poincare` reports the second query's mixture probability in row-major
`[batch, head]` order. A mismatch stops the comparison. Only four
`mode="wgpu"` rows with the same starting hash constitute a complete
native run. This is a routing check, not an evaluation of language quality.

## Validation Scope

With the Python extension installed and the WASM `nn` package built from the
same revision, run the CPU-only bridge from the repository root (Node 24):

```bash
python -IB bindings/st-wasm/tests/byte_lm_checkpoint_bridge.py bindings/st-wasm/pkg/spiraltorch_wasm.js
```

The clients independently select checkpoints for plain and geometry cases.
The test compares their complete selection reports, serialized models and
five resume reports, including a one-bit change to each checkpoint in turn.
Inputs are synthetic. The test does not check build provenance, device
execution or model quality.

The installed-wheel learning-stack smoke covers CPU plan construction, all
eight example routes and exact checkpoint round-trips without dispatching a GPU.
The opt-in `test_nn_byte_decoder.py` exercises actual resident training,
retained ownership, query controls, atomic rejection, per-parameter rates and
checkpoint continuation. The separate matched-graph fixture checks Python
against the same six native/WASM cases. Its verifier requires `--wheel` and
rejects a checkout-shadowed or mismatched native extension; the receipt binds
the imported distribution to the wheel hash. It checks sixteen updates and
exact split-at-seven continuation, including full parameter derivatives,
embedding derivatives and mixture weights, not just the resumed loss.

Small repeated-window loss reduction and gradient agreement establish
mechanics, not a winning geometry or LLM-quality improvement. Compare held-out
byte losses with fixed seeds/data/budgets before selecting configurations.
Backend speed comparisons need equivalent mathematics and transfers.
