# Geometric Language MLOps In WASM

Source-build API; this change is not an npm or PyPI release.

The packaged `spiraltorch-wasm` client now connects Rust-owned language studies,
exact resume, immutable model artifacts, inference and measured serving switches.
Geometry is part of the model being operated, not a separate dashboard: artifacts
retain ordinary weights, geometric encoders and learned head/query routers.
Serving gates measure language CE, causal geometry RMS and router mass/entropy
on explicitly named cohorts. Each cohort must pass its own declared limits.

This is a bounded, fixed-window byte-LM stack. It is **not** an HF adapter format,
distributed deployment service, streaming decoder or KV cache. The owner reuses
the resident training forward, including retained tapes. No throughput or model
quality improvement follows from these bindings.

## Build And Import

```sh
RUSTUP_TOOLCHAIN=1.99.0 wasm-pack build bindings/st-wasm --target web \
  --out-dir ../../target/language-package --release -- --locked --features webgpu
```

Import the resulting `spiraltorch_wasm.js` and initialize its WASM module.
`webgpu` includes `nn`. With `nn` alone, study/checkpoint/artifact/gate transport
and saved-checkpoint selection are available without a device; GPU methods and
resident owner classes are absent. The bundled handwritten TypeScript declarations describe the feature
superset; generated declarations describe the actual build. No CPU fallback is
used for the resident path. All GPU clients reuse the package's installed runtime.

## Train And Retain Geometry

Use the same bounded request JSON as [Python](python/byte-corpus-studies.md),
including [v9 optimizer and v10 clipping recipes](byte_corpus_optimizers.md) when appropriate.
Keep exact request bytes, not a JS-parsed/re-serialized reconstruction.

```js
import init, {ByteCorpusStudy} from './spiraltorch_wasm.js';
await init();
const study = ByteCorpusStudy.fromJson(requestJson);
console.log(study.gradientClipRecipeJson);   // Rust metadata; legacy: disabled.v1
const segment = await study.advanceWebGpu(5); // Absolute accepted-update boundary.
const saved = segment.checkpoint;
const checkpointJson = saved.toJson();       // Persist privately, unchanged.
segment.free();

// A fresh page/process can read requestJson and checkpointJson in the same way.
const restored = study.checkpointFromJson(checkpointJson);
const final = await study.resumeWebGpu(restored, study.totalUpdates);
const finalCheckpoint = final.checkpoint;
const artifact = study.caseArtifact(finalCheckpoint, caseName, 'fixed_window_frozen.v1');
study.validateArtifact(finalCheckpoint, artifact);
const artifactJson = artifact.toJson();
const artifactId = artifact.artifactId;
// Store the trusted selection's ID separately from the downloadable artifact.
artifact.free();
restored.free(); saved.free(); finalCheckpoint.free(); final.free(); study.free();
```

Checkpoint getters return independently owned handles. Resume validation checks
every case and its original request, optimizer history and frozen geometry
policy, including the exact request-bound clipping recipe, before acquiring a
device. Calling `advanceWebGpu` again starts fresh;
only `resumeWebGpu` continues a checkpoint. Partial artifacts are allowed but not
automatically selected or promoted. Geometry calibration/preparation remains in
Rust/Python and standalone qualification APIs; it is not an additional packaged
method in this slice.

## Select Actual Saved Checkpoints

Retain evaluation-boundary checkpoints before inspecting their losses. The
packaged selector calls the same Rust contract as
[Python/native selection](byte_corpus_checkpoint_selection.md): minimum
development CE, earliest supplied cursor on an exact tie, and no unsaved minimum.

```js
const candidates = study.checkpointCandidates();
for (const json of savedCheckpointJsonStrings) {
  candidates.appendJson(json); // Import the exact stored string, without JS reconstruction.
}
const selected = candidates.selectCheckpoint(caseName, 'fixed_window_frozen.v1');
const decision = JSON.parse(selected.reportJson); // Metrics and identities, not weights.
const selectedArtifact = selected.artifact;
selected.free(); candidates.free();
// selectedArtifact remains valid, with the original geometry and optimizer history.
const inference = await selectedArtifact.restoreWebGpu(); // Optional; requires webgpu.
selectedArtifact.free();
```

The collection owns its study and accepts at most 32 opaque checkpoint strings,
without converting an arbitrary JS array/iterator. Imports validate request and
checkpoint state, and enforce the combined canonical byte budget; selection validates
1..32 increasing evaluation cursors, exact request identity, every case's
history prefixes and a 64 MiB combined canonical JSON budget in Rust. Empty,
foreign, duplicate, reversed or forked sequences reject. A failed append leaves
the collection unchanged. None of these new selection methods borrows two
exported Rust handles in one WASM ABI call, so a disposed input cannot poison another owner's generated
borrow. Selection does not request an adapter, even in a
`webgpu` build, and is not early stopping or serving admission.

Persist original request/checkpoint strings privately. The returned artifact is
byte-identical to direct extraction of the winning saved model. Each artifact
getter returns an independent handle; release it with `free()` when finished.

## Run And Switch Real Models

```js
import {ByteCorpusModelArtifact, ByteCorpusServingGate} from './spiraltorch_wasm.js';
const initial = ByteCorpusModelArtifact.fromJson(artifactJson, trustedArtifactId);
const gate = ByteCorpusServingGate.fromJson(gateJson);
const slot = await gate.bootstrapWebGpu(initial);
const output = JSON.parse(await slot.forward(windows)); // Uint8Array, B*(T+1) bytes.

const next = ByteCorpusModelArtifact.fromJson(candidateJson, trustedCandidateId);
const permit = await slot.prepareCandidate(next);       // Real same-window measurements.
const assessment = JSON.parse(permit.toJson());
if (permit.accepted) {
  const transition = JSON.parse(slot.activate(permit));
  const generated = JSON.parse(await slot.generateGreedy(prompts, 16, slot.generation));
  // prompts is Uint8Array of exact B*T bytes, no padding/truncation/tokenizer.
  const rollback = JSON.parse(slot.rollback(slot.generation)); // One previous owner.
}
permit.free(); next.free(); slot.free(); gate.free(); initial.free();
```

See [serving gates](python/byte-serving-gates.md) for both v1 and named-cohort v2
schemas and all six required limits. Threshold choice and data provenance remain
the caller's responsibility. Successful permissive mechanics limits are not a
production endorsement. Candidate JSON is evidence only, never an activation
permit. Foreign, stale, already-consumed and rejected permits cannot switch the
live owner. Rollback restores the exact prior owner rather than retraining it.

`artifact.restoreWebGpu()` also returns `ResidentByteInference`, without serving
admission or parameter updates. `forward` returns a JSON string
with artifact ID, decimal revision, flat logits and scalar mean CE. A serving
forward additionally carries the decimal generation (`null` for bare inference).
`generateGreedy` uses Rust's full-window byte selection and sliding-window policy;
generated bytes may be non-UTF-8 or private. Prompt hashes are not anonymization.

## Bounded Byte Correction

`ByteCouncil` uses the [same Rust voting, credit and checkpoint rules as
Python](python/byte-generation.md). It is available with just `nn`. This small
example uses invented logits, not a trained model:

```js
// M is the initialized package.
const council = new M.ByteCouncil();
const windowBytes = Uint8Array.of(0, 255, 0);
const logits = new Float32Array(256).fill(-20);
logits[0] = logits[255] = 0;
try {
  const vote = JSON.parse(council.predictJson(windowBytes, logits));
  console.log(vote.raw_byte, vote.selected_byte); // 0, 255; no update
  const metrics = JSON.parse(council.observeJson(windowBytes, logits, 255));
  const saved = council.toBytes(); // adapter only; no prompts or model
  const resumed = M.ByteCouncil.fromBytes(saved);
  try {
    console.log(resumed.observations, metrics.observations); // 1, 1
  } finally { resumed.free(); }
} finally { council.free(); }
```

Pass a non-shared `Uint8Array` (1..512 bytes), a non-shared `Float32Array`
(256 finite logits), and for updates only, a target ID from 0 to 255. To
switch off a mechanism, parse `council.configJson()`, change a flag and
create a **new, untrained** adapter with
`M.ByteCouncil.fromConfigJson(JSON.stringify(config))`. The JSON object
must contain all five boolean flags and fit in 256 UTF-8 bytes.

With `webgpu`, a bare `ResidentByteInference` accepts its exact, flattened
`B*T` prompt bytes. `await owner.nextByteLogits(prompts)` returns a flat
`Float32Array` of `B*256` raw scores. To label row `i`, use the corresponding
`T` prompt bytes and `scores.subarray(i * 256, (i + 1) * 256)`. Do not update
on held-out examples. `JSON.parse(await owner.generateWithCouncil(prompts, 8,
council))` uses a copy of the adapter taken when the call starts and reports
both raw and corrected decisions. The decoder and caller's adapter stay
unchanged. This option is **not** available on `ResidentByteServing`.

For a CPU-only Python/WASM round trip across all 32 flag combinations,
run `python bindings/st-wasm/tests/byte_lm_council_bridge.py path/to/spiraltorch_wasm.js`
with matching native and WASM builds and Node available. The fixture checks
transport against the exact labelled state sent, then restores that same
state on both sides. For this fixed probe it requires a byte-identical next
update too. This is not a guarantee for arbitrary hosts or workloads.
Two browser checks are opt-in. Serve the WebGPU package as `/package/`,
the test directory as `/tests/`, and stdout from
`python3 -ISB bindings/st-wasm/tests/byte_lm_fixture.py` as `/fixtures/input.json`.
These phases accept the pinned public synthetic models, not your study
checkpoint. Neither runs the decoder training loop or activates serving.

- `/tests/byte_lm_browser.html?phase=council`: two rows, two time steps.
  Compare one full forward with a last-step read and one generated byte per
  row. The four time cells have different expected values. During generation,
  update the caller's non-default, already labelled adapter and free the
  handles. The trace must still identify the adapter at call time. In the
  second row, the synthetic raw tie selects 1; Desire suppresses the visible
  bytes 1 and 3, so the corrected decision must select 2.
- `/tests/byte_lm_browser.html?phase=council-limit`: restore a separate
  33-row model. Generation must reject the layout before touching the
  invalid prompt. The check asserts rejection order, not device activity.

The Node checks parse both models and challenge the row comparison with
synthetic scores. They are not evidence of a WebGPU run.

## Boundary And Lifetime Rules

- Opaque JSON is bounded to 64 MiB in UTF-8 **before the Rust copy**. Only primitive
  strings are accepted; lone UTF-16 surrogates fail rather than changing identity.
- Counts require primitive finite integer numbers. Generation identities require
  canonical decimal `u64` strings, not rounded JS numbers.
- Model byte inputs require genuine, exact-size `Uint8Array` views, including cross-realm
  views. Arrays, coercible objects, other typed arrays, shared and detached
  storage are rejected. Ordinary inputs are snapshotted before returning a promise.
- A pending owner operation holds an exclusive lease. Overlapping work and live
  state getters fail with `operation in progress`; immutable `windowShape` remains
  available. Retry after awaiting the original promise. A busy activation leaves
  the permit unconsumed; a core admission attempt consumes it even if rejected.
- Calling `free()` releases that JS handle; it does **not** cancel work already
  started. Pending promises own their inputs/state. Success and ordinary rejection
  restore the owner lease. A WASM trap/device loss is not a cancellation guarantee.

The [package qualification](../benchmarks/results/2026-10-18-packaged-language-mlops/README.md)
uses actual trained artifacts, AdamW pause/resume, real browser WebGPU and negative
ownership/ingress tests. Integrity, runtime correctness and language-quality
evidence are deliberately separate. CPU transport is not GPU execution evidence.
