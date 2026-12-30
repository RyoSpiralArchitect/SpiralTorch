# Generate From The Selected Byte Model

**Source-only after 0.4.31.** Rust, Python and the standalone browser example use
the same bounded greedy loop. It uses the selected model's learned backbone,
geometry and routers without updating them or injecting an external score bias.
This is fixed-window byte generation, not an HF executor, sampling policy,
KV cache, network service or language-quality guarantee.

## Python

Start with a validated [artifact](byte-model-artifacts.md) or an active
[serving slot](byte-serving-gates.md). Each prompt must be exactly **T bytes**,
and there must be exactly **B prompts**, matching that model's compiled window.
There is no implicit padding, text encoding, truncation or EOS. For longer text,
the caller explicitly selects the initial T-byte window and records that choice.

```python
import json

# A model compiled for B=2, T=32. Encoding and window selection are explicit.
prompts = [b"SpiralTorch uses learned models.",
           b"Geometry shapes causal attention"]
assert all(len(p) == 32 for p in prompts)
result = json.loads(slot.generate_greedy(
    prompts, max_new_bytes=32, expected_generation=slot.generation,
))
assert result["artifact_id"] == slot.artifact_id
continuations = [bytes(row) for row in result["generated_bytes"]]
# Presentation only: replacement is not part of model decoding or stored bytes.
print(continuations[0].decode("utf-8", errors="replace"))

# The inference-only artifact owner exposes the same loop without a serving gate.
owner = artifact.restore_wgpu()
standalone = json.loads(owner.generate_greedy(prompts, max_new_bytes=32))
assert standalone["serving"] is None
```

Bounds are B=1..32, T=1..512 and 1..256 new bytes per row. Each step selects the
highest finite logit from the **last input position**, breaking exact ties with
the lowest byte ID, then shifts the context left and appends that byte. All
256 byte values are ordinary output, including NUL and invalid UTF-8 sequences.
There is no early stopping; `max_new_bytes` is the exact output length on success.

The loop recomputes the full causal window with positions and geometry reset to
zero at each step, as required by `fixed_window_frozen.v1`. It reuses the existing
forward/backward-tape infrastructure, but maps only B*256 next-byte logits per
step, rather than the full B*T*256 prediction. It still performs a GPU-to-host
readback and a new input upload per step. This is not a throughput improvement
claim or an optimized streaming decoder. A synthetic target byte supports the
existing batch layout; it is never used to select output or to report a loss.

## Optional Byte Council (source build)

The original greedy policy above is unchanged. For a separate, trainable
last-byte correction, use `st.nn.ByteCouncil` (native `nn`, no GPU required).
You can inspect it with fixed logits before connecting a decoder:

```python
import spiraltorch as st

# The linear control keeps a trainable suffix voter. It is not raw greedy.
c = st.nn.ByteCouncil(
    roundtable=False, golden=False, desire=False, topos=False, blackcat=False,
)
history = b"log#a:0;log#b:0;put#a:1;skip#a:0;"
changed, kept = history + b"ask#a:", history + b"ask#b:"
row = [-16.0] * 256
row[ord("0")], row[ord("1")] = 0.0, 0.001

def answers(policy):
    return bytes(policy.predict(p, row)["selected_byte"] for p in (changed, kept))

assert answers(c) == b"00"
report = c.observe(changed, row, ord("1"))  # one labelled update
assert report["observations"] == 1
saved = c.to_bytes()
restored = st.nn.ByteCouncil.from_bytes(saved)
assert answers(restored) == b"10"
assert restored.to_bytes() == saved  # no feedback from predictions
```

In this constructed example, the visible suffix `#a:` has three completed
continuations. Their preceding bytes (`g`, `t`, `p`) select shared weights.
One label changes the vote for `#a:` while the single vote for `#b:` still wins.
This tests mechanics, not language understanding or general retention. A
different context can reuse a weight; there is no isolation guarantee.

With defaults enabled, **Topos** transforms each gate, **Golden** blends the
longest matches with one-byte transitions, and **Desire** penalizes frequent
bytes. **BlackCat** chooses a correction gain (1, 0 or 2) by posterior mean,
without sampling. Only `observe` updates the three arms, using the same
pre-update evidence at every gain. Rewards use the log probability change
directly: two huge reported losses can round to the same value and still
produce different rewards. Rust uses the same pinned math functions and
compensated sums for the reward and cross-entropy reductions on native and
WASM. Restoring a saved posterior does not recompute the original reward.
The gates always train at unit gain;
**Roundtable** scales the above/here/beneath gradient bands before their
shared update. Flags remove individual mechanisms, not the suffix voter.
For example, switching off Golden disables blending but not the local
transition feature used by BlackCat. Switching off Roundtable disables
band weighting, not the rank plan for Golden. The council uses CPU baseline
plans without global gradient, cached or environment DSL choices or
external latency hints. A different saved rank-plan digest is rejected,
not silently replaced. See [the WASM client](../wasm_byte_language_mlops.md#bounded-byte-correction)
for moving the same adapter between Python and JavaScript.

`predict` and `observe` consume one nonempty window of at most 512 bytes
and a list or tuple of 256 finite raw logits. Targets are integer byte IDs,
not decoded strings. Reports describe the decision **before** an update.
The fixed-size v1 snapshot (1,429 bytes) records flags, the rank-plan digest,
count, 257 gates, posterior statistics and a checksum. No raw examples or
decoder weights are stored. Treat learned state as private; the checksum is
not authentication. A mismatched rank plan is rejected, not silently rebuilt.
When BlackCat is enabled, restoration also checks gate support, feature
moments and reward consistency. These are necessary conditions with rounding
allowances, not a reconstruction of the training history. Use checkpoints
from a trusted source.

For a WGPU artifact owner, use separate calibration and inference windows:

```python
import hashlib
import json

council = st.nn.ByteCouncil()
rows = owner.next_byte_logits(calibration_prompts)  # one forward, B rows
assert len(calibration_prompts) == len(labels) == len(rows)
for prompt, logits, label in zip(calibration_prompts, rows, labels):
    council.observe(prompt, logits, label)

frozen = council.to_bytes()
run = json.loads(owner.generate_with_council(prompts, council, max_new_bytes=8))
assert run["council"]["adapter_sha256"] == hashlib.sha256(frozen).hexdigest()
assert council.to_bytes() == frozen
```

The Rust equivalents are `ByteCouncil::{new,predict,observe,to_bytes,from_bytes}`
and the async owner methods `next_byte_logits` (flat B*256) and
`generate_with_council`. The latter returns
`spiraltorch.byte_corpus.council_generation.v1`, including raw and corrected
logit hashes, raw argmax and gain for each step. The raw logits follow the
**corrected** prefix after a choice changes. For an independent uncorrected
trajectory call `generate_greedy` separately. The adapter runs on the host;
it has no serving-slot permit and is not part of the decoder checkpoint.

## Ownership And Output

`spiraltorch.byte_corpus.generation.v1` includes the artifact ID, decimal revision,
inference policy, decoding policy, window shape, ordered prompt SHA256s, generated
byte rows and a SHA256 of each step's B*256 f32 little-endian next-logit values.
Serving calls additionally include the gate hash and decimal serving generation.
The JSON contains no prompts, weights, fake target CE or acceptance decision.
Generated bytes can still reveal private material; do not publish these results
automatically. A hash is not authentication or evidence of language quality.

A serving call requires the expected generation and rejects stale dispatches
before a forward. Its exclusive owner borrow prevents activation/rollback during
decoding. It does not consume candidate permits, alter rollback history or update
weights. An invalid input or failed decode returns an error, not a partial result.
Already-completed GPU work is not undone. Rolling back restores the prior model;
repeating an identical prompt is tested for identical bytes and logit hashes on
the same runtime. Different hardware/backends can change logits and greedy paths.
Admission on teacher-forced evaluation windows does **not** qualify free-running
generation quality or bound geometry/router health on every generated context.

## Rust And Browser

Rust calls `ResidentByteInference::generate_greedy(&prompts, count).await`, or
`ResidentByteServing::generate_greedy(&prompts, count, expected_generation).await`.
The returned `ByteCorpusGeneration` exposes `generated_bytes`, `artifact_id` and
`to_json`; it cannot be imported as a permit.

The standalone `resident_byte_learning_browser` client exposes
`await slot.generate_greedy(flatPrompts, count, generation)`, with a `Uint8Array`
of B*T bytes and a canonical decimal generation string. The Rust core owns byte
selection and window updates. `byte_generation_browser.html` checks actual
generation against a separate JS full-forward oracle before/after activation
and after rollback, using the same private `serving-input.json` as the
[serving qualification](byte-serving-gates.md). These are not yet packaged
`st-wasm` exports. CPU-only builds do not silently execute a CPU decoder.
