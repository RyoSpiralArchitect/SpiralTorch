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

### Continue a Python update in WASM

From the checkout, with the development wheel and a built WASM package,
use a new local directory. On the shared artificial decoder, Python
trains once, WASM reads those exact bytes and trains once more, and
Python restores the WASM artifact for full and cached inference:

```sh
python -I -B bindings/st-py/examples/native_transport_exchange.py start "$NEW_DIR" --arm uniform
node bindings/st-wasm/tests/native_transport_exchange.mjs "$WASM_JS" "$NEW_DIR"
python -I -B bindings/st-py/examples/native_transport_exchange.py verify "$NEW_DIR"
```

Use `--arm keyed` in a **different new directory** once both clients
support that recipe. The example checks against an independent second
Python update and reports whether the learned bytes are identical,
separately from a 3e-6 logit tolerance. The [measured ordinary-arm
result](../../benchmarks/damped-prefix-retention/keyed-read/checkpoint-exchange-uniform.json)
does not establish keyed-package parity or pretrained quality.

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
are correct. This tests representational capability, not natural-language
quality. The [preceding frozen-model study](../../benchmarks/damped-prefix-retention/objective/cue-directions/RESULTS.md)
explains why a matched real-language comparison is worth doing.
The [offline runner](../../benchmarks/damped-prefix-retention/keyed-read/README.md#run-and-replay)
checks both native methods before opening GPT-2: no fallback to the ordinary read.
