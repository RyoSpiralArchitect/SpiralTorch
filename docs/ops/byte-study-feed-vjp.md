# Capturing a feed projection's actual gradient (unreleased)

Use this diagnostic to distinguish a change to the input of a feed projection from a change
to the gradient reaching it. A completed report, a forward-only graph capture, and an
optimizer checkpoint do not contain the actual per-position gradient. This observation
copies it from a selected, **instrumented** run. It never starts automatically on failure.

## Select without running

```python
# study is already parsed. No runtime acquisition or training in this call.
study.validate_feed_vjp_diagnostic(
    "mixture-11-3-train-query-train", 2, block=0, max_bytes=924
)
```

The example budget is exact for batch 1, four positions, width 4, hidden width 8 and
a three-stage feed graph. A Topos stage adds two guard words (932 bytes for that shape).
Other shapes need their own budget. The default ceiling is
`spiraltorch.nn.BYTE_CORPUS_FEED_VJP_MAX_BYTES` (1 MiB total staging, not peak memory).
The case must exist, the zero-based block must exist, and the absolute one-based update must
follow the saved cursor. Both validation and execution take an optional all-case `resume`.

Only for a separately authorized run, `study.run_wgpu_with_feed_vjp_diagnostic(...)` takes
the same arguments and executes the whole study or its remaining updates in the original
order. Save the observation's `run_outcome_json` first. `report_json` holds the completed
instrumented report, if available. `read_diagnostic_json()` consumes the copy handles
once; save its raw string to a new file. The wheel used in an earlier run does **not**
gain these methods retroactively.

Rust: `ByteCorpusStudy::{validate_feed_vjp_diagnostic,run_with_feed_vjp_diagnostic}`.
The typed readback provides native `read_json()` and WASM Rust `read_json_async().await`.
There is no automatic fallback or retry. JavaScript accesses the readback through the
observation described below, not the raw Rust handle.

## What the two phases mean

The capture wraps the selected block's **actual** feed graph VJP. Other blocks, losses and
parameter updates follow their existing paths. Stage 0 must be LayerNorm; stage 1 must be
Linear with fused GELU. Later stages may include Topos. Buffers are copied on the same queue
before this graph backward and immediately after its submission, *before* model-wide
gradient clipping, parameter updates or evaluation. No mapping occurs between phases.

| Phase | Words copied |
| --- | --- |
| Before the selected graph backward | Feed graph's bound residual input, normalized input to the up projection, bound normalization gain/bias, up weight/bias, pre-GELU activation, all forward validation words. |
| After the same graph backward | Incoming cotangent of the fused stage, post-GELU-pullback affine `delta`, the owning weight and bias gradient outputs, all backward validation words and the whole-graph VJP guard. |

For positions flattened across batch and time, the linear reduction uses
`dW = X^T * delta` and `db = sum_rows(delta)`. It does **not** use the incoming
cotangent directly. Neither the norm bias nor the raw up-bias gradient is a substitute
for a measured normalized input. The snapshot preserves signed zeros, nonfinite words
and guards. It does not capture the physical shader reads or fix the historical incident.

The outcome distinguishes learning success/error, first-phase submission, and
`after_capture_status`. An earlier learning failure may leave the target unreached.
If the selected backward fails after the first copy, that first phase remains available.
Copy or map errors do not replace the original learning outcome. Inspect the *individual*
phase statuses in the payload; a successfully returned string need not contain two valid
phases. The graph record distinguishes planned and submitted raw bytes, so a rejected
post copy is not mistaken for a submitted copy whose map failed. Scope, request/checkpoint identity, case, update, block, model revision, graph
forward and actual backward counters are recorded. Graph and model revisions need not match.

## Browser client

With the WASM `nn` feature, `study.selectFeedVjpDiagnostic(caseName, update, block,
maxBytes?, resumeJson?)` checks the selection on the host; it never requests an adapter.
Pass the original checkpoint JSON or `checkpoint.toJson()` directly when resuming, not
a parsed JavaScript object. An omitted budget uses the same Rust 1 MiB ceiling as Python.
The update is absolute and one-based and the block is zero-based.

```js
const selection = study.selectFeedVjpDiagnostic("plain", 2, 0);
console.log(selection.caseName, selection.update, selection.startAfterUpdate);
selection.free(); // Stop here for preflight only.
```

Only a package built with `webgpu` exposes `selection.runWebGpu()`. An explicit call
starts the **entire original study or its remaining updates**, not just the selected
operation. Each selection can start once, even if acquiring the adapter fails. Its
promise owns the inputs; freeing the selection does not cancel it. On the returned
observation, save `runOutcomeJson` first (`reportJson` is undefined if no report
completed). `await observation.readDiagnosticJson()` consumes the copy handles once,
including on a map error. Inspect both phase statuses; a returned string can describe
a partial read. Release the observation with `free()`. This is not an automatic
device test or a release qualification.

To check a **web-target** package without starting a study, run the host-only browser
test from the repository root (Node, Playwright/Chromium and Python 3 required):

```sh
node bindings/st-wasm/tests/byte_lm_feed_vjp_browser.cjs path/to/web-package nn
```

Use `webgpu` in place of `nn` for a WebGPU-enabled package; neither mode executes on
a device. Set `CHROME_BIN` to use an installed Chromium executable. The test generates
the public synthetic fixture, loads the real local glue and WASM in an isolated offline
page, checks checkpoint cursors 0 and 2, then exercises selection and exact byte limits.
It fails if selection requests an adapter, if a required export is missing, or if the
page requests an unlisted asset. The JSON output distinguishes the checkpoint controls
from successful selection and records the hashes of the bytes actually served. A pass
does not verify GPU execution or numerical agreement.
The fixture and refusal checks alone need neither Chromium nor a package:
`node --test bindings/st-wasm/tests/byte_lm_feed_vjp_pin.test.mjs`.

## Inspect a saved capture

```sh
python3 -ISB tools/inspect_byte_feed_vjp.py capture.json
python3 -ISB tools/inspect_byte_feed_vjp.py capture.json --cell 0 3 --expect-sha256 DIGEST
```

This stdlib-only reader compares normalized inputs with the saved normalization bias,
incoming cotangents with the actual delta, and the recorded raw gradients with position-wise
reductions. Its binary64 sums are references, not a GPU accumulation emulator, acceptance
tolerance or causal verdict. Partial readbacks retain their available phase, and guarded
or nonfinite data cannot yield an arithmetic result. A single-cell option bounds inspection
cost for large graphs. Old forward-only and residual-only artifacts are rejected rather
than inventing a backward phase. A matching instrumented run does not reconstruct a past
failure. This contract has not been qualified for release.

## When only two terminal reports survive

For a two-update byte study with zero initial AdamW moments, compare two channels
without a device, model weights, or a first-step checkpoint:

```sh
python3 -ISB tools/inspect_byte_bias_scale.py request.json full.json resumed.json \
  --case-index 0 --block 0 --edge block-output --channels 0 1
```

`block-output` reads the final feed linear's `down.bias`: its raw derivative is
the sum over batch and positions of the cotangent entering the block from above
(from the head for the last block). `after-feed-add` reads attention's
`output.bias`, which sees that cotangent after the feed input VJP is added.
Both interpretations require the byte decoder's ordinary non-GELU output linears.
The tool uses eight terminal moment words plus the two betas. It does not use
the other arm as a parent. It validates report/slot identities but does not
authenticate the producer or prove that the device followed the contract.

The checker encloses both possible time histories, using 256 first-gradient
intervals with rounding slack for the moment recurrence and global clipping.
It supports f32 betas in `[0.5,1)`. `excluded` applies only to the **already
reduced bias gradients**: no single positive multiplier can reconcile those
values under these assumptions. It says nothing about the exact sums before
reduction. For example, sequential f32 addition can round
`[1, 2^-24, -1, 0]` to zero but preserve `[2^-24, 0, 0, 0]`, despite equal sums.
The report therefore marks `exact_row_sum_decision` as `unidentified`.
`not_excluded` is inconclusive, not equality. Ratio bounds are left/right; a
zero lower bound is open and a null upper bound is unbounded. Cancellation can
hide individual-token differences. Neither result identifies a faulty kernel or
replaces the exact resume comparison.
