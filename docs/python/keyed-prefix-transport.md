# Read history with the current query

The ordinary damped transport weights earlier hidden rows by age. The
keyed version lets the current hidden row change **which earlier values
are read**. It does not need the question text, answer, label, or a
future token. A pair of hidden channels is a geometric plane, not a
known entity or decoded word. This is a source-build native CPU/WASM
feature, not a change to an existing published wheel or to GPT-2 attention.

```python
import json
from spiraltorch import NativeCausalLmContext, restore_native_geometry, save_native_geometry

# base is an already loaded NativeCausalLm. The base and its weights remain unchanged.
site = "transformer.h.1.mlp"  # use a placement present in your decoder
opts = json.dumps({"retention": 0.75, "rotation": "quarter_turn",
                   "initial_gate": 0.0, "learnable_retention": False})
shared = base.with_damped_prefix_transport(site, opts)
keyed = base.with_keyed_damped_prefix_transport(site, opts)
grad = keyed.geometry_token_menu_gradients(prompt_ids, sorted_choices, gold_index=gold, mix=1.)
trained = keyed.step_adaptation_sgd(grad, mode="geometry", learning_rate=1/32)
pin = save_native_geometry(trained, "keyed-step-1.json")  # new file; keep the returned ID
restored = restore_native_geometry(base, "keyed-step-1.json", expected_id=pin)
ctx = NativeCausalLmContext(restored, prompt_ids)
next_logits = ctx.logits().values()
```

Rust takes the same `DampedPrefixTransportConfig` with
`with_keyed_damped_prefix_transport`; WASM uses
`withKeyedDampedPrefixTransport(path, optionsJson?)`. The two recipes
start with equal trainable capacity: gate and bias per feature, plus a
scalar retention logit if trainable. A zero initial gate and bias make
the initial decoder outputs identical. They have different artifact
identities: do not reuse gradients, optimizer slots, or cache state
between them. Both use the same checkpoint helpers and
`damped_prefix_transport_retention` API. The file contains the Rust
geometry artifact, not the base weights, LoRA, optimizer slots, or KV
cache. Attach it to a geometry-free decoder with the original base
identity. Use the original LoRA separately if training used one. Keep the
returned ID independently: a changed file or wrong base fails on load.
Saving requires a filesystem with hard links. It publishes a complete
file without replacing an existing one, even with concurrent writers.
For stateless SGD or a fixed-length gradient step, the restored model can
take the next update directly; AdamW also needs its own optimizer state.

### Ask two questions of one prefix

After prefilling a keyed model, you can read the stored values without
appending a token or running the decoder again. Supply a **hidden-space
cue**, not a token ID, text string, or vocabulary vector:

```python
ctx = NativeCausalLmContext(restored, prompt_ids)
width = ctx.keyed_prefix_width(site)
cue = [0.0] * width
neutral = ctx.read_keyed_prefix(site, cue)
cue[0] = 1.0
positive = ctx.read_keyed_prefix(site, cue)
cue[0] = -1.0
negative = ctx.read_keyed_prefix(site, cue)
```

Rust uses the same method names; WASM uses `ctx.keyedPrefixWidth(site)`
and `ctx.readKeyedPrefix(site, new Float32Array(cue))`. A zero cue
reads the lag-weighted, rotated mean. A nonzero cue changes the match
weights over those **same** rows. There is no self-row, extra rotation,
time step or decay. The result is before gate, bias, strength and the
residual; a disabled intervention can still be read. Reads cost O(width),
do not copy or rescan the prefix, and do not change logits or branches.
The path must have a keyed history and the cue must be finite and exactly
the placement width. An ordinary or absent placement is an error, not a
fallback. Learned geometry files do not contain the cache: prefill again
after loading the model. A chosen coordinate is not intrinsically a word.

### Learn a cue without changing the decoder

If you have a target **hidden read** for a prefix, you do not have to guess
which way to move the cue. The same Rust read has a cue-only pullback:

```python
cue = [0.0] * ctx.keyed_prefix_width(site)
read = ctx.read_keyed_prefix(site, cue)
# loss = 0.5 * sum((read - target)**2); target is a hidden-width vector.
if len(read) != len(target):
    raise ValueError("target has the wrong hidden width")
upstream = [v - y for v, y in zip(read, target)]
grad = ctx.read_keyed_prefix_cue_vjp(site, cue, upstream)
next_cue = [q - learning_rate * d for q, d in zip(cue, grad)]
```

Supply any finite adjoint of the read instead of the squared-error example
above. The result is the gradient with respect to the **raw cue**, including
the disk chart and normalized match weights, before rounding the result to
f32. It is not a gradient of tokens,
the stored rows, the retention parameter or the decoder logits. Both inputs
must have exactly the site's width. The cost depends on that width, not the
prefix length. With a one-row history the read cannot select between rows,
so the cue gradient is zero. No history is replayed, no optimizer or extra
cache is created, and updating your own cue does not update the model.
Collinear writes retain their common key direction and track small differences
as keys approach either edge of the disk. The neutral read remains the ordinary
Cartesian mean. A noncollinear write switches to the full plane moments at the
same cache size. These are finite-precision calculations.
Rust uses the same method name; the WASM method is
`ctx.readKeyedPrefixCueVjp(site, cue, upstream)` with two `Float32Array`s.

Run `python -I -B examples/learn_cached_geometry_cue.py` from the checkout
with the development wheel. It learns **one shared cue**
on eight artificial histories, then uses it unchanged on eight disjoint
ones. An unchanged cue and four equal-length uphill steps are controls.
The targets themselves are reads made with a fixed teacher cue: the
example measures learning to retrieve those values, not language quality.
See the [per-prefix losses and compiled-client checks](../../benchmarks/damped-prefix-retention/keyed-read/frozen-cue-learning.json).

### Continue a Python update in WASM

From the checkout, with the development wheel and a built WASM package,
use a new local directory. On the shared artificial decoder, Python
trains once, WASM reads those exact bytes and trains once more, and
Python restores the WASM artifact for full and cached inference:

```sh
python -I -B bindings/st-py/examples/native_transport_exchange.py start "$NEW_DIR" --arm keyed
node bindings/st-wasm/tests/native_transport_exchange.mjs "$WASM_JS" "$NEW_DIR"
python -I -B bindings/st-py/examples/native_transport_exchange.py verify "$NEW_DIR"
```

Use `--arm uniform` in a **different new directory** for the ordinary
control. Point `WASM_JS` at the ES module from `wasm-bindgen --target web`;
keep its `_bg.wasm` **and the generated `snippets/` directory** alongside
it. The example checks an independent second Python update, reporting
weight identity separately from a 3e-6 logit tolerance. On this fixture
the keyed weights matched byte for byte on Linux and macOS, with zero
observed logit error on the round trip. [Package measurements and
versions](../../benchmarks/damped-prefix-retention/keyed-read/linked-clients.json).

To compare a browser with an installed Python wheel, emit its three
trained artificial reference artifacts into a local copy of the browser
test site:

```sh
python -I -B bindings/st-py/tests/test_native_damped_prefix_transport.py \
  --emit-keyed-bridge "$SITE/tests/native_keyed_python_bridge.json"
```

Serve the site's `tests/` and complete `pkg/` directories together. Open
`tests/native_causal_lm.html?keyed-bridge`: it reads the Python-trained
artifacts and compares three cues for each of three rotations. Without
the flag the demo needs no reference file; *with* the flag a missing or
invalid file fails the check instead of falling back to a WASM-only result.

## Use a cue to predict the next token

`ctx.read_keyed_prefix` only inspects history. For an intervention on actual
vocabulary logits, prepare a readout on a model with a keyed site:

```python
readout = keyed.prepare_keyed_readout(site, prompt_ids, max_cache_values=1 << 20)
cue = [0.0] * readout.width
gain = 1.0
before = readout.logits(cue, gain)  # ordinary next-token logits
step = readout.token_nll_gradient(cue, target_id, gain)
# Update only the external cue; target_id is a training label, not an inference input.
cue = [q - 0.1 * g for q, g in zip(cue, step["cue_gradient"])]
logits = readout.logits(cue, gain)
chosen = max(range(len(logits)), key=logits.__getitem__)
following = readout.with_suffix([chosen])  # parent is unchanged
next_logits = following.logits(cue, gain)
```

The selected site's cached history supplies `R(q)`. Rust applies
`h_last + gain * (R(q) - R(0))` **at the final residual**, followed by
the model's own final layer norm and vocabulary head. The offset comes
from the centered moments, not a subtraction of two rounded outputs.
The cue does not replace a historical activation, edit attention keys, or
change model weights. Only selected tokens enter the next context. A zero
cue gives the ordinary prediction at preparation time but can still learn;
a zero gain disables both the effect and its gradient. The readout holds
one additional hidden-width row, charged to the same cache budget. That
budget is for a single prefix's persistent state: it does not cover weights,
temporary vocabulary rows, or the model-wide head pack that the first
backward pass may allocate. Queries do not replay the prefix; they still
project and score the vocabulary. With just one stored row, changing its
match weight cannot change its normalized read or learn a cue.

`step["score"]` includes full-vocabulary NLL, target rank and greedy ID.
The gradient is with respect to the supplied cue only. Rust exposes the
same methods on `NativeCausalLmKeyedReadout`; WASM uses
`prepareKeyedReadout(site, ids, cap)`, `logits(cue, gain)`,
`tokenNllGradientJson(cue, targetId, gain)`, and `withSuffix(ids)`.
Release WASM handles with `.free()` when finished.

With the development wheel installed, run
`python -I -B examples/learn_keyed_next_token_cue.py` from the checkout.
It compares descent, an unchanged cue, and equal-length ascent on a public
synthetic decoder. Its labels are fixed by the first token, not by the
decoder's outputs. It measures token prediction, not natural-language quality.
In the [frozen synthetic comparison](../../benchmarks/damped-prefix-retention/keyed-read/cued-next-token.json),
descent lowered mean evaluation NLL from 2.53737 to 2.53544, but all four
token-7 targets improved and all four token-1 targets worsened. Top-1
remained 0/8 in all three arms. This is evidence of controllability, not
of learning the marker rule.

### Select a cue from the observed input

The shared readout uses the same vector for every input. To condition that
vector on an observed token, pick a zero-based position in the original
prefix and two distinct frozen **input** token embeddings:

```python
readout = keyed.prepare_token_routed_readout(
    site, prompt_ids, position=0, positive_id=3, negative_id=5,
    max_cache_values=1 << 20,
)
print(readout.cue_route)  # position, observed_id, positive_id, negative_id, scale
theta = [0.0] * readout.width
step = readout.token_nll_gradient(theta, target_id, gain=1.0)
theta = [x - 0.1 * g for x, g in zip(theta, step["cue_gradient"])]
logits = readout.logits(theta, gain=1.0)  # no target required for prediction
```

For observation `x` and anchors `a` (positive) and `b` (negative), the
multiplier is `s = clip((||x-b||² - ||x-a||²) / ||a-b||², -1, 1)`.
It is +1 at the positive anchor, -1 at the negative anchor, and zero on
the bisector. Coincident anchor embeddings are rejected, even for
different token IDs. The cue supplied to the nonlinear history read is
`s * theta`; it is **not** equivalent to multiplying the output gain by
`s`. The returned derivative already includes `s` and is with respect
to `theta`. Only the loss needs the target. A fork retains the original
observation and scale; it neither selects from the generated suffix nor
stores a second embedding table. A routed prefix uses one more f32 cache
word than a shared prefix (the frozen scale; indices are metadata).

Rust takes a `CausalLmTokenCueRoute` and returns the same prepared
readout type as before. WASM uses
`prepareTokenRoutedReadout(site, ids, cap, position, positiveId, negativeId)`
and `cueRouteJson()` (undefined on a shared readout). The selector is
given, not learned: it does not discover which token matters.
To reproduce the matched public-fixture comparison, run
`python -I -B examples/learn_token_routed_cue.py`; `--plan-only` emits
the fixed input splits without loading a model or importing SpiralTorch.

In the [matched comparison](../../benchmarks/damped-prefix-retention/keyed-read/token-route-results.json)
the marker route averaged 2.48595 NLL (15/96 top-1), vs 2.48776 (14/96)
with the shared cue and 2.48779 (14/96) with a distractor-position route.
It won on overall mean NLL on each split, but beat both controls on **each
label** in only one of three splits: the prespecified gate did not pass.
Those 96 prefixes share 24 held-out suffixes. Only the two anchor tokens
appear at the routed positions, so this study cannot distinguish their
signed embedding coordinate from a simple token-ID sign switch. Interior
coordinates are verified separately against their numerical definition.

### Use the side of the bisector without its magnitude

On the same routed prefix, set `polarity_radius` when distance is unreliable
but its sign is meaningful, or to test whether magnitudes help:

```python
s = readout.cue_route["scale"]  # frozen coordinate; unchanged by either call
distance_logits = readout.logits(theta, gain=16.0)
sign_logits = readout.logits(theta, gain=16.0, polarity_radius=1.0)
step = readout.token_nll_gradient(theta, target_id, gain=16.0, polarity_radius=1.0)
```

Omitting the radius (or passing `None`) preserves continuous routing. A
finite radius in [0, 1] replaces the magnitude with that radius, retaining
the sign of the **stored f32** coordinate; both signed zeros stay neutral.
This is applied **before** the nonlinear history read, not to its output.
The gradient is still with respect to `theta`; neither the radius nor the
input embeddings are trained. No re-prefill or extra cache capacity is
needed. Non-routed readouts reject an explicit radius, including zero.
WASM takes the optional radius last on `logits` and `tokenNllGradientJson`;
Rust uses `CausalLmCueResponse::Polarity { radius }` on the corresponding
`*_with_response` methods.

The [independent-label comparison](../../examples/compare_token_cue_magnitude.py)
withholds three of nine non-anchor tokens from every training input in
each fold and compares the coordinate against unit and training-RMS
polarity. The latter matches training mean squared magnitude separately on
each side of the bisector, up to the radius rounding to f32; it never uses
held-out tokens to set that radius. Run with `--plan-only` for the inputs
(no native module needed).

On the [fixed synthetic decoder](../../benchmarks/damped-prefix-retention/keyed-read/cue-magnitude-results.json),
mean unseen-marker NLL was **2.38241** continuous, **2.38337** unit
polarity, **2.38177** training-RMS polarity, and **2.37948** without a
cue (lower is better). Continuous beat both polarity controls together in
only **one of three folds**, and on only one of three pooled targets.
It did not beat the no-cue baseline in any fold. These 72 primary inputs
reuse 24 tails and nine withheld markers; 144 seen-marker inputs were
scored separately. This does not establish a distance advantage or
natural-language quality. The full per-prefix scores, including the failed
gate, can be checked without running the decoder using
`python -I -S -B benchmarks/damped-prefix-retention/keyed-read/test_cue_magnitude.py`.

### Choose a cue axis from labeled training prefixes

Instead of choosing anchor IDs by hand, supply ragged training prefixes and
one next-token target per prefix. Only training needs labels:

```python
fit = keyed.fit_token_cue_axis(
    site, [2, 1, 4, 5, 3, 4, 3, 0, 1, 6], [3, 3, 4], [6, 7, 2],
    position=0, gain=16.0, max_cache_values=256,
)
if fit["route"] is not None:
    read = keyed.prepare_token_routed_readout(site, prompt_ids, **fit["route"])
    logits = read.logits(theta, gain=16.0)
```

Fit takes one shared-cue gradient at zero per training prefix, using the
original packed forward traversal throughout. For each unordered pair of
observed marker IDs with different embeddings, it estimates the best local loss
decrease per unit cue step: the L2 norm of `mean(s_i * g_i)`, where `s_i`
is that pair's signed coordinate and `g_i` is the emitted f32 shared-cue
gradient. Ranking uses compensated f64 sums; it need not be bit-identical
to separately rounding every routed gradient. Repeated prefixes count as
repeated examples. The smaller ID is the positive pole; ties retain the
lexicographically first pair. All-zero slopes return a null route, and an
all-coincident bank is rejected. A non-null winner need not beat the
reported shared-cue slope, much less reduce held-out loss.

Fit selects **two token IDs**, not new embedding values, a cue vector or a
model checkpoint. `theta` is still trained separately. The route is plain
data; keep the model, vocabulary and site with it. Rust exposes
`fit_token_cue_axis`; WASM exposes `fitTokenCueAxisJson` with the same
scores, candidate order and route. Per fit: 2..256 rows, at most 16,384
input IDs, 2..16 distinct markers, with bounded attention and candidate
work. The per-prefix cache budget reserves enough space to use the route.

In the [registered retrieval comparison](../../benchmarks/damped-prefix-retention/keyed-read/axis-retrieval-plan.json),
train-only selection was compared with a fixed axis, an equally costly fit on
scrambled labels, a learned shared cue, and no cue. Across 108 inputs with
unseen selector tokens, mean next-token NLL was **2.45475 fitted, 2.45218
fixed, 2.45255 scrambled, 2.44889 shared, and 2.45335 neutral**. None of
the five arms answered both opposite instructions in any of the 54 matched
pairs. A post-hoc check of the saved gold-over-foil margins found that
all 54 pairs picked the same payload for both instructions (no ties). This
is a next-token synthetic result, not a language or generation benchmark.
[Full results and margin decomposition](../../benchmarks/damped-prefix-retention/keyed-read/axis-retrieval-summary.json).
Reproduce the fixed inputs with `python -I -S -B examples/learn_token_cue_axis.py --plan-only`;
without the flag the example fits and scores the local public fixture using
an installed development wheel. Checking the saved scores with
`python -I -S -B benchmarks/damped-prefix-retention/keyed-read/audit_axis_retrieval.py`
needs no model or ML package.

### Train a shared cue and an instruction residual

In the development build, a token-routed readout can query its frozen history
with `q = shared + s * role`. The coordinate `s` comes only from the named
input token. Setting `shared=0` recovers the earlier routed cue; setting
`role=0` recovers an ordinary shared query. The two vectors are external:
neither the base model nor its geometry checkpoint changes.

```python
# keyed is the NativeCausalLm with keyed transport from the examples above.
m = keyed.with_forward_readout_storage("original_packed")
route = dict(position=0, positive_id=2, negative_id=5)
def read(ids):
    return m.prepare_token_routed_readout(site, ids, **route)

left, right = read([2, 9, 7, 1, 4]), read([5, 9, 7, 1, 4])
b, d = [0.0] * left.width, [0.0] * left.width
step = left.paired_role_cue_gradient(right, b, d, 7, 4, 16.0, "weakest_lane")
# One illustrative SGD update of d only; b could use step["shared_gradient"].
d = [x - 0.1 * g for x, g in zip(d, step["role_gradient"])]
logits = read([2, 3, 4, 7]).role_cue_logits(b, d, 16.0)  # no target, foil or second prefix
```

The first training prefix favors the first candidate and the second favors
the second candidate. Supply genuinely matched instructions: the runtime
checks the model/adapter identities, arithmetic, site and route, not the
meaning of your prompts. Prepare both before taking gradients or select
`original_packed` to avoid mixing cold and warm head traversal. `binary`
averages the two conditional losses; `rank` trains their contrast;
`weakest_lane` trains the worse signed margin, splitting ties. `anchored_rank`
also takes `reference_center` and positive `stiffness`. All return
`score`, `shared_gradient` and `role_gradient`; use `role_cue_nll_gradient`
for full-vocabulary CE on one prefix instead. Rust owns the objectives and
pullbacks; WASM exposes `roleCueLogits`, `roleCueNllGradientJson` and
`pairedRoleCueGradientJson` on the same prepared readout.

The [registered synthetic comparison](../../benchmarks/damped-prefix-retention/keyed-read/paired-role-plan.json)
froze the shared vector before training its role residual. All six arms picked
the same payload for the two opposite instructions in all 54 unseen frames.
Mean full-vocabulary NLL was 2.48662 with only the shared cue, 2.48880 with
a CE-trained residual, and 2.48904 with the weakest-lane residual. Neither
registered gate passed. [Scores and model-free replay](../../benchmarks/damped-prefix-retention/keyed-read/README.md#paired-role-retrieval).

### Propose a bounded correction for a token margin

Given a **labeled training prefix**, ask how far its role cue would have to move
to favor one vocabulary token over another. The shared cue stays fixed:

```python
trial = left.propose_role_cue_margin(
    b, d, 7, 4, 16.0, target_margin=0.02, max_distance=0.0625,
)
if trial["measured_gain"] > 0:
    candidate = trial["candidate_role"]  # optional: check other training prefixes before adopting
    next_logits = read([2, 3, 4, 7]).role_cue_logits(b, candidate, 16.0)
```

Rust differentiates the raw preferred-minus-alternative logit margin, without
dividing out a possibly saturated softmax derivative. In the local linear
model, the shortest move points along the role gradient and has length
`max(0, target - margin) / ||gradient||`, capped at `max_distance`.
A satisfied target, zero sensitivity or zero radius gives no change.
The runtime checks the **actual f32 vector** against the radius and rescores it
with the nonlinear readout. Neither the caller's cue nor the model is mutated.
`linear_budget_gain` describes first-order headroom; `measured_gain` is the
change actually observed, which need not meet the target or even be positive.
You still need a separate check before sharing a per-example update across
prefixes. Inference itself needs no labels. WASM exposes
`proposeRoleCueMarginJson`; Rust exposes `propose_role_cue_margin`.

In a [train-only comparison on 108 synthetic frames](../../benchmarks/damped-prefix-retention/keyed-read/README.md#direction-versus-reach),
the label-informed step improved all 108 failing margins, but none became
positive. The learned direction improved 57 and worsened 51.
This diagnoses the particular frozen readout at that distance, not a universal
limit on Z-Space or a result on natural language.

## Move the role from memory to the readout

On a token-routed prefix, the marker determines a signed scale `s`. Use
the same shared cue `b` and role vector `d` at three different sites:

| `site` | Where the role enters |
| --- | --- |
| `history` | Query history with `b + s*d`. Same as `role_cue_logits`. |
| `residual` | Query history with `b`; add `s*d` just before final LayerNorm. |
| `normalized` | Query history with `b`; add `s*d` **after** final LayerNorm, before vocabulary projection. |

All three retain the same cache and vocabulary head. `gain` scales only the
centered history read, not the direct shift. Zero role restores the common
prediction; zero gain does *not* disable the two direct shifts. A fixed L2
step at different sites is not the same change to the hidden state.

```python
# p is a NativeCausalLmKeyedReadout from model.prepare_token_routed_readout(...).
b, d = [0.0] * p.width, [0.0] * p.width
g = p.role_cue_margin_gradient_at(b, d, 7, 4, 16.0, site="residual")
# One external ascent step on logit[7] - logit[4]; model and cache stay frozen.
d = [x + 0.01 * dx for x, dx in zip(d, g["role_gradient"])]
logits = p.role_cue_logits_at(b, d, 16.0, site="residual")  # no label required
```

The labeled call also returns `shared_gradient`, both selected logits, and
their raw margin. It is not a cross-entropy gradient or an optimizer commit.
Rust uses `CausalLmRoleSite` with the same two method names; WASM exposes
`roleCueLogitsAt` and `roleCueMarginGradientAtJson`. Python and WASM call
the Rust implementation, without a torch or NumPy fallback.

### Which direction moves two tokens apart?

At the `normalized` site only, a change `delta` in the role vector enters
*after* the last normalization. For a frozen prefix multiplier `s` and output
weight rows `W[i]`, `W[j]`, the ideal change in `logit[i] - logit[j]` is
`s * dot(W[i] - W[j], delta)`. No shared cue, gain or target logit is needed:

```python
# Example for a prepared readout with hidden width 3.
delta = [-0.125, 0.0625, 0.375]
r = p.normalized_role_contrast(delta, preferred_id=7, alternative_id=4)
print(r["predicted_margin_change"], r["max_gain_at_same_l2"])
# To measure the actual change from zero, reuse the same prefix, shared cue and gain.
neutral, shifted = (p.role_cue_logits_at(b, v, 16.0, site="normalized")
                    for v in ([0.] * p.width, delta))
measured = (shifted[7] - shifted[4]) - (neutral[7] - neutral[4])
```

`axis` is the signed steepest-ascent direction (not unit length);
`axis_l2 * displacement_l2` is the largest gain at that length in the
real-arithmetic linear map. The calculation uses two **output** rows even for
an untied head. It takes work proportional to hidden width, without creating
a vocabulary-sized backward cache or running inference. Returned values are
f64 estimates: rounded f32 inference can differ. This is not a probability,
a guarantee about the generated token, or a prediction for the nonlinear
`history` and `residual` sites. Rust exposes `normalized_role_contrast`;
WASM exposes `normalizedRoleContrastJson(delta, i, j)`.

For opposite instructions, check both margins: a shift that improves the
weaker side may only favor a fixed token. The [paired token-bias control](../../benchmarks/damped-prefix-retention/keyed-read/README.md#can-a-vocabulary-bias-stand-in-for-the-instruction)
shows exactly when one output bias cannot make both sides win.
For a pair that swaps the preferred token, use the native score's
`half_difference` before and after the intervention as well as counting
actual wins on both sides. The learned
history cue [improved the initially weak side on 57 recorded training pairs](../../benchmarks/damped-prefix-retention/keyed-read/README.md#did-the-history-cue-change-the-instruction-contrast),
but on 13 of those the signed contrast moved *away* from the intended ordering.

### Use a WASM role gradient in Python

The native Python result from `left.paired_role_cue_gradient(...)` is a
typed dictionary. A browser can send the JSON string from
`left.pairedRoleCueGradientJson(...)` unchanged. Read it without loading a
decoder or installing torch or NumPy on the receiving side:

```python
from spiraltorch import decode_paired_role_gradient

step = decode_paired_role_gradient(wasm_json, expected_tokens=(7, 4), expected_width=3)
score = step["score"]
# Both rows use token order (7, 4). The second instruction prefers 4.
both_correct = score["gaps"][0] > 0 and score["gaps"][1] < 0
instruction_contrast = score["half_difference"]
role_gradient = step["role_gradient"]  # d(loss)/d(external role), not an update
```

WASM can print an f32 as a shorter decimal than the native Python result.
The reader restores only the f32 logits and cue gradients to binary32;
Rust's f64 losses, rank, and derivative seeds are not narrowed or recomputed.
Pin the expected hidden width and ordered tokens yourself. Those checks do
not identify the model, geometry, prefix, gain or parameter state: match
those separately before reusing a gradient for learning. This is not a
checkpoint and decoding it neither runs the model nor applies an update.
Forward the original JSON: if an intermediary discards precision or the
sign of zero, a reader cannot recover it. On the saved synthetic
three-channel Python and browser example, all 40 f32 entries (four
objectives, ten values each) matched the native Python values bit for bit
after decoding; the f64 fields already agreed. This checks the handoff,
not training quality or a fresh native build.

## How the keyed read works

For each plane let `k(x)=x/sqrt(1+dot(x,x))` and let the current query
be `q=k(x_t)`. A row at lag `l` has weight
`r^l * (1 + 0.75 * dot(q, k(x_{t-l})))`. Normalize by the sum of these
weights and read the rotated value `R^l x_{t-l}`; the gate scales this
read, not the query or the residual connection. Keys do not rotate with
lag. An odd final channel uses a one-dimensional chart and no rotation.
Scores before damping lie in [0.25, 1.75]. This is a positive linear
kernel on disk coordinates, **not** a softmax or a claim about geodesic distance.

The computation is causal and linear in sequence length. Streaming
retains the mean rotated value, the mean key, their centered covariance,
and a mass, rather than old tokens or a quadratic matrix. Per placement,
it uses `2*(8*ceil(width/2)+1)` f32-sized cache words, compared with
`2*(width+1)` for the ordinary damped read. This is equal parameter
count, **not** equal compute or cache cost. Training differentiates
the query, key, value, normalization and retention paths. Documents in
a batch never share history.

## Try a controlled learning example

Run `python -I -B bindings/st-py/examples/native_keyed_prefix_recall.py`
from the checkout with the development wheel installed. Use
`--reference-only` for an independent standard-library calculation that
enumerates every earlier row; it does **not** run the Rust extension.

In this deliberately constructed example, two opposite facts cancel in
the ordinary value channel at retention 0.5. The keyed read can retrieve
a signed value from the same history. Both arms start tied, have four
trainable scalars, and get a single full-batch SGD step on 16 sequences.
The 16 test sequences use different amplitudes. The report separates
strict answers from ties and counts pairs in which **both** queries
are correct. With the installed Linux and macOS wheels, the ordinary
read tied all 16 times; the keyed read answered all 8 pairs correctly.
This tests representational capability, not natural-language
quality. The [preceding frozen-model study](../../benchmarks/damped-prefix-retention/objective/cue-directions/RESULTS.md)
explains why a matched real-language comparison is worth doing.
The [offline runner](../../benchmarks/damped-prefix-retention/keyed-read/README.md#run-and-replay)
checks both native methods before opening GPT-2: no fallback to the ordinary read.
