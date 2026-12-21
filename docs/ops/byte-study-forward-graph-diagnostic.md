# Selected forward graph diagnostic (unreleased)

This is opt-in instrumentation for a predeclared experiment, not a numerical
repair, ordinary replay qualification, or permission to publish a release.
Local feature checks, selected CPU tests and bounded macOS GPU checks have
passed for the exact artifacts described below. Preserve the first failure and use a
separately approved, process-owned deadline and one-attempt policy.
No automatic CI dispatch, experiment retry or runtime fallback is installed.

The [update-boundary probe](byte-study-boundary-probe.md) retains owner weights
and optimizer state after an update. This diagnostic instead copies actual
graph bindings and values **after a selected training forward and loss have
been submitted, before its backward**. Immediately after an optimizer update,
graph bindings can legitimately still contain the preceding revision; rebinding
occurs inside the next forward.

For the normalized input **and** the actual cotangent and affine delta used by
one feed projection, see [the two-phase feed VJP diagnostic](byte-study-feed-vjp.md).
A saved forward-only capture cannot supply these backward values.

Before requesting another capture, two completed AdamW updates can also be
compared offline from the original request and the two terminal reports:

```sh
python3 -ISB tools/inspect_byte_embedding_support.py request.json full-report.json resumed-report.json --case-index 0
```

The counts separate token table rows used in the first update only, the second
only, both, or neither. Only input bytes are counted, not the trailing prediction
target. The tool compares stored binary32 moment words (including signed zero)
without reconstructing a gradient or assuming an identical first checkpoint.
It counts opposite nonzero first-moment signs separately from signed-zero changes.
For a second-update-only row starting from zero AdamW moments, a nonzero terminal
first moment has the sign of that update's applied row gradient. This shortcut
does not hold for rows used in both updates.
An unused row need not retain its initial *weight* under AdamW decay. Neither
equal moments nor a matching support pattern qualifies a resume or identifies
which kernel caused a mismatch.

## Python client

The following assumes an already parsed `study`, an existing checkpoint if
resuming, a private parent directory with a **new** child path `new_output_dir`,
and the repository's `tools` directory on the import path. Running this snippet starts the
whole study or its remaining updates. It is not a harmless read-only probe.

```python
from byte_forward_observation import save_observation

case_name = "mixture-11-3-train-query-train"  # must exist in this exact request
resume = None  # or an already saved, all-case checkpoint for this request
study.validate_forward_diagnostic(case_name, 2, resume=resume)

# Only after authorizing this bounded instrumented run:
observed = study.run_wgpu_with_forward_diagnostic(
    case_name, 2, resume=resume, max_bytes=64 * 1024 * 1024
)
pin = save_observation(observed, new_output_dir)
# Keep pin independently, together with the intended selection and run identity.
```

The optional helper writes the original `run-outcome.json` and any `report.json`
before consuming a submitted copy once. Missing copies and read failures raise;
preserve the directory and do not repeat the run. A read failure leaves a
generic marker, not a copy of the exception text. A successful read writes
`capture.json` and finally `observation.json`, which hashes the original files.
The returned pin is the SHA-256 of this last file, **not** a validation verdict.
These files can contain model state and errors; keep them private.

Parsing and `validate_forward_diagnostic` do not select a runtime. The update
number is absolute and one-based, and must be after the saved cursor. Both
methods reject bool, floats, strings and coercible non-integer objects for the
update/budget. A CPU-only wheel exposes validation and constants, but valid GPU
execution requests raise `NotImplementedError` rather than falling back.
Actual graph sizes/tokens are checked at the chosen boundary before any copy.

All cases retain their original request order. `resume=None` starts from the
request's initialization; providing a checkpoint restores all cases. The outcome
binds the request digest, starting cursor, and SHA-256 of the checkpoint's Rust
`to_json()` representation (null for a fresh start). This is not a hash of
arbitrary original JSON whitespace. Capture occurs once for the chosen pair.

### One residual block instead of all graphs

Pass the same keyword-only `residual_block=0` to validation and execution to
select the first block; omit it to keep the existing graph diagnostic. The
Rust equivalents are `validate_residual_diagnostic` and
`run_with_residual_diagnostic`. In this mode, validation also checks the block
and the exact raw payload: `7 * (batch * steps * width + 1) * 4` bytes, at most
`spiraltorch.nn.BYTE_DECODER_RESIDUAL_EDGE_MAX_BYTES` (1 MiB). This is not a
peak-memory limit. As above, save the outcome before the one-shot read.

The outcome schema is `spiraltorch.byte_residual_edge_observation.v1`. The
payload (`spiraltorch.byte_residual_edges.v1`) contains seven ordered sites,
each with raw f32 bit patterns and its own validation word:

| What can be checked | Sites |
| --- | --- |
| Did the actual first add produce the expected sum? | `block_input`, `projected_attention`, `first_add_output` |
| Did feed-forward bind that output, and what did it return? | `feed_bound_input`, `feed_output` |
| Did the skip add agree with its operands, and did its successor bind it? | `second_add_output`, `successor_bound_input` |

The last site is the next block's pre-graph input, or the head's input in the
last block. Bound inputs come from the compiled graph's activation buffer, not
from reading the producer handle a second time. All sites are copied in one
queue submission after the loss submission and before backward. They are **not**
shader-lane reads or timestamps; making copies may change scheduling.
Both residual modes use the ordinary model forward. For this decoder, each
add returns a contiguous tensor at offset zero. The graph already retains that
tensor as the input copy source separately from its bound activation. The
reader checks the current graph token before copying either. A zero alone
is not an error. A matching instrumented run
cannot retroactively identify a failure on the ordinary path.

### After the update receipt

The separate, opt-in Rust method `run_with_accepted_residual_diagnostic`
(Python: `study.run_wgpu_with_accepted_residual_diagnostic(case_name, 2, block=0)`)
selects the same seven sites, but submits **no diagnostic copies until the
selected step's existing optimizer and loss receipt has been accepted**.
Use the same preflight (`validate_forward_diagnostic` with `residual_block=0`
in Python). This is an alternative full study invocation, not a second read
of a previous run. It is not enabled by the ordinary resume test.

The copy is submitted before the next evaluation or training forward can
replace the graph inputs. It describes what remained in those buffers after
backward and the optimizer, not what a shader saw before backward. It does
not re-enable backward on a stale tape. A rejected update gives no such
capture. A later learning failure does not erase an earlier submitted copy.
The additional submission can affect subsequent work.

The outcome (`spiraltorch.byte_accepted_residual_edge_observation.v1`) uses
`selected_update` and boundary `after_accepted_update_before_evaluation`.
The payload (`spiraltorch.byte_accepted_residual_edges.v1`) retains the
**forward** parameter revision (1 for update 2). The saved-file reader checks
the receipt's `accepted_ce_f32_bits` against the payload and, when complete,
the selected training point, including the sign of zero. This binds the
loss to the observed run, not to a historical failure or a different run.
The implementation is not covered by the historical wheel checks below.

### Observing an advance with its output checkpoint

For a failure on the checkpoint-producing path, use Rust
`advance_with_accepted_residual_diagnostic` instead of the report-only method.
Both run the same training loop. AdamW already reads a model snapshot to
report optimizer state in both modes. Only an advance also serializes each
case's model and keeps its history for the study checkpoint. That host work
can affect subsequent cases. The extra residual copy is still instrumentation,
not proof of identical timing or a substitute for the ordinary resume test.

The Python equivalent below starts **one** instrumented segment. It is not
enabled by default. Use only with a separately authorized runtime and a new
private output directory. Checkpoints include weights and optimizer state.

```python
from byte_forward_observation import save_observation

observed = study.advance_wgpu_with_accepted_residual_diagnostic(
    case_name, 2, block=0, stop_after=2, resume=resume,
)
pin = save_observation(observed, new_output_dir)
```

The saved cursor must be strictly below the selected update, and the
selected update cannot exceed `stop_after` (default: the study's final
update). Both indices are absolute. All cases advance to that cursor in
the original order. In `spiraltorch.byte_accepted_residual_segment.v1`,
`all_cases_completed` refers to the requested segment, not necessarily
to the full study. Compare `stop_after` with `total_updates`.

- On success, `observed.checkpoint` is the same type as for `advance_wgpu`.
  Its exact `to_json()` digest is `output_checkpoint_json_sha256`, distinct
  from the optional input checkpoint digest. The reader checks both the file
  pin and output digest, the request identity, cursor, case order, and every
  training and validation revision and f32 loss word, including individual
  validation batches. All cases must share evaluation revisions and batch
  counts. Revision zero is always evaluated; a partial stop does not itself
  require an evaluation. The reader does not have the request's evaluation
  interval, validate model contents, or prove reproducibility. Use
  `study.checkpoint_from_json` for Rust validation against the request.
- On learning failure, the output checkpoint and its digest are absent
  (`None` / JSON null). An earlier submitted copy can still be read.
- A diagnostic copy or mapping failure does not erase a completed checkpoint.
  The helper saves the available outcome, report and `checkpoint.json`
  before consuming the copy. An incomplete collection has no final
  `observation.json`; do not retry the study or pass it off as a complete set.

## Reading the evidence

For a set saved together from one graph or residual observation, use the
separately recorded pin, not a digest recomputed from the directory:

```sh
python3 -ISB tools/byte_forward_observation.py private/run --expect-sha256 "$OBSERVATION_SHA256" --block 0
```

This checks all recorded digests, the v1 compact Rust report bytes, selection,
model revision before the update, and the residual block when applicable.
It returns the selected row and its study origin. Check these against the
planned request, case, update and checkpoint. A study that failed after making
the copy can still have a readable capture, with status `error` and no report
case index. Model revision is not a graph counter. The helper accepts up to
64 MiB each for the outcome and report; the row reader's 16 MiB capture limit
still applies. These hashes detect file swaps after collection, not a false
origin at collection. Never attach a later capture to a historical failure.

For additional row analyses, pass the verified `input_sha256` as the capture
pin to the existing reader, or use `inspect_observation(directory, pin,
check_residual_adds=True)` for a residual capture.

To inspect an already saved payload without starting a model or a GPU:

```sh
python3 -ISB tools/inspect_byte_residual_rows.py capture.json --block 0 --batch 0 --position 0
```

The tool reads up to 16 MiB of JSON; `--expect-sha256` optionally pins its
exact bytes. For each named site it distinguishes all-zero, constant nonzero,
varying and nonfinite rows. It reports the first minus last component, half
the channel range (distance to the nearest constant row), and the original
guards. Producer-to-consumer copy comparisons use raw bits, including signed
zeros. A constant row is not, by itself, an error. In the older graph format
only the feed graph's bound input is read, with graph-wide guards. The direct
add result and copy comparisons are `null`, not inferred from the bound input.

For an edge capture, check the sums separately from the two copies:

```sh
python3 -ISB tools/inspect_byte_residual_rows.py edges.json --batch 0 --check-residual-adds
```

`residual_checks` covers **all positions of the selected batch**. The ordinary
row summary and its copy counts still cover only `--position`. The second sum
uses the recorded `first_add_output` and `feed_output`, not the feed input copy
or the recomputed first sum. A bad sum can be copied faithfully. Conversely,
a mismatched copy need not make either local sum inconsistent.

For each sum the reader adds the finite operands exactly and rounds once to
binary32 (nearest, ties to even). It counts matching words and gives the first
position, channel and raw words for each kind of difference: zero sign only,
a match after replacing subnormal inputs or output with same-sign zeros,
reference overflow, or other finite differences. These categories describe
the saved values, **not** device conformance or the cause of a mismatch.
A nonzero site guard or nonfinite selected word in either operand or the
result makes that sum `null`. Raw copy counts, guards and nonfinite counts
remain available. Full graph captures lack the direct sums and are rejected
for this option.

A full graph capture also retains stage outputs and bound parameters. To
compare one activation to one channel vector at **every time position in
one batch**, use their zero-based indices in that feed graph:

```sh
python3 -ISB tools/inspect_byte_residual_rows.py graph.json --block 0 --batch 0 --compare-feed-channels 1 1
```

In a feed plan starting with `LayerNorm(gain=0, bias=1)`, these indices
compare the first stage's output with its own recorded bias. Check the
plan: shapes alone do not identify an operation. The comparison reports
bit differences separately from unequal finite values, preserves graph-wide
guards, and returns no numerical equality verdict if either value is
nonfinite. The graph's revision can differ from the model's revision.
Equal outputs do not prove equal inputs or a runtime fault. Edge-only
captures lack these tensors and are rejected for this option.

To inspect the attention boundary in an existing full graph, use either
the raw capture or the directory with its separately retained receipt digest:

```sh
python3 -ISB tools/inspect_byte_residual_rows.py graph.json --block 0 --batch 0 --check-attention-values
python3 -ISB tools/byte_forward_observation.py "$dir" --expect-sha256 "$pin" --block 0 --batch 0 --check-attention-values
```

`attention_values` pairs the fused QKV prediction (stage 1) with the **bound
input** to the same block's output projection (stage 0), not the projected
residual or a separately captured copy source. The full-sequence byte decoder
uses causal offset zero. For each channel, take V from the last third of
each packed row. The first query sees only its own V, irrespective of finite
score biases. Later weighted averages lie in the per-channel range of V up
to and including that position in exact arithmetic.

`comparison` covers all positions in the selected batch. It distinguishes
first-query bit differences from numeric differences (signed zeros), counts
values outside their prefix range, and gives the first location and maximum
distance in binary32 steps. There is no tolerance or pass threshold. Either
graph's nonzero guard or a nonfinite word in either selected activation for
that batch makes the comparison `null`. Edge-only captures are insufficient.
Rounding and subnormal handling can affect boundary values. A violation
alone cannot separate attention arithmetic from the projection input copy;
values inside the ranges do not prove correct weights or causal masking.

To check whether the head still distinguishes time positions, read a saved
head activation. Index 0 is its input; index 1 is its first stage's output.

```sh
python3 -ISB tools/inspect_byte_residual_rows.py graph.json --batch 0 --head-position-spans 1
```

`head_position_spans.span_by_channel` is max minus min over **all positions
of that batch**, independently for each feature; `--position` still selects
only the ordinary row summary. Opposite signed zeros have zero numerical span.
The tool returns `null` rather than a range if any selected word is nonfinite
or any head graph guard is set. It rejects edge-only captures and widths over
4096. Use the saved model plan to identify the operation at that index.
A small span after normalization need not imply a small span at its input.

To inspect the input and first stage together, use:

```sh
python3 -ISB tools/inspect_byte_residual_rows.py graph.json --batch 0 --head-input-rms --head-position-spans 1
```

`head_input_rms.centered_rms` measures variation **across channels within
each head input row**, before any normalization or epsilon. It reports the
minimum and maximum population standard deviation and their first positions,
plus the number of constant rows. It covers the whole selected batch, not
just `--position`. The extrema use exact integer variance comparisons on the
saved f32 words. Each `rms` is approximate; for a threshold comparison use
the decimal-string `variance_numerator` divided by the shared
`variance_denominator` and compare it with the squared threshold.
Nonfinite selected inputs or any captured head guard yield `null` instead of extrema.
For a final-block edge capture (`successor: "head"`), `--head-input-rms` also
works alongside `--check-residual-adds`. It reads `successor_bound_input`,
not `second_add_output`. Its `bound_input` guard covers only that binding,
unlike the `whole_head_graph` guards in a graph capture. An intermediate
block's successor cannot stand in for the head input.
These are observations of the captured binding, not a reconstruction of a
different invocation or a test of the normalization shader.

To check whether **both** the last feed and head normalizations have small
denominators at the **same** time position, use the two epsilons from the
model plan, in feed then head order. For example, for a one-block decoder:

```sh
python3 -ISB tools/inspect_byte_residual_rows.py capture.json --block 0 --batch 0 --paired-input-scales 1e-5 1e-5
```

The reader uses the two bound inputs, not the residual producers. A graph
capture must end in the selected feed graph followed by the head. An edge
capture must name the head as successor. Verify that both plans actually
start with LayerNorm: the capture alone does not establish this. Each
epsilon must round to a positive finite f32; the output records its bits.

For each position in the batch the tool multiplies
`sqrt(feed_variance + feed_eps)` by `sqrt(head_variance + head_eps)`,
using population variances across channels. Multiplying the separate
minima could combine unrelated rows. Instead `paired_input_scales.minimum`
reports the first position minimizing this product, both centered RMS
values there, and the approximate product. For exact comparisons divide
`squared_product_numerator` by `squared_product_denominator` and compare
with the **squared** threshold. The minimum is `null` if either selected
input contains a nonfinite word or its applicable guards are set (whole
graphs or just the two bound inputs, respectively). A small product is
not a measured gradient, evidence of a failed add, or a resume verdict.

`ByteCorpusForwardDiagnosticObservation` is opaque and immutable. Its
`run_outcome_json` keeps the observed study report or error independently of
capture status: `not_reached`, `copies_submitted`, or `error`. A capture error
does not replace the learning outcome or cause a retry. Device failure can leave
earlier copies already submitted. Reading consumes the saved handle even if
mapping or encoding fails; concurrent readers cannot consume it twice. Reading
uses that handle's context and does not request another runtime.

`report_json` is Rust's exact serialization of the completed, instrumented report,
or None for a failed run. Do not rebuild it through a Python float/JSON round trip
for exact-byte comparisons. Save the original outcome before any diagnostic read
and retain read errors separately.

The graph JSON schema is `spiraltorch.byte_decoder_graph_diagnostic.v1`:

- `parameter_bits` and `activation_bits` are integer u32 f32 bit patterns, not
  normalized floats. NaN payloads, infinities and signed zero remain intact.
- Guards are raw integer fields; nonzero guards are evidence, not discarded data.
- All u64 counters/revisions are decimal strings so browser JSON cannot round
  them. Model revision and each graph's rebinding counter are distinct fields.
- Each named graph lists its absolute `model_slots` in graph order. A contextual
  query appends its flattened router table after projection parameters.
- `direct_model_slots` are explicitly excluded values: embeddings, wave controls,
  gains and non-contextual shared router tables. Full wave/attention tapes,
  optimizer state, targets and loss are not included. Some wave features appear
  as query graph inputs. This is not a full checkpoint or a replayable tape.

Rust owns the same contract through `run_with_forward_diagnostic` and
`ByteDecoderGraphDiagnostic::to_json`. Native callers use `read`; WASM Rust
callers use `read_async().await`. No new JavaScript binding is introduced here.

The exported limits are 256 graphs, 64 MiB aggregate staging payload (16 MiB per
graph), and 256 MiB encoded JSON. The encoder checks bytes while streaming and
does not build a second value tree. These limits are **not** peak host-memory
limits; reading and JSON decoding require additional memory. Rust callers may
choose a smaller encoding cap with `to_json_with_limit`.

Copies change scheduling and resource lifetimes. A successful read, matching
bits or a passing instrumented run does not diagnose the historical failure,
prove the ordinary path deterministic, or relax publication gates. Every outcome
and graph payload retains `release_ready=false`.

## Validation scope (2026-10-25)

These are separate artifact-bound results, not interchangeable release gates.
The historical numerical mismatch remains unresolved. Passing local checks
does not authorize another experiment, CI dispatch or publication.

### Host-only checks

On native macOS arm64, Rust 1.97.0 and CPython 3.12.6:

- WGPU-feature type checks passed for `st-nn` (library and tests) and the Python
  binding. These were compilation checks, not GPU runtime tests.
- 22 selected Rust host-only diagnostic/observer tests passed with WGPU compiled
  in. Separately, 82 study tests passed with WGPU disabled. Counts are per feature
  configuration and include six selection tests exercised in both builds.
- A local CPU-only wheel built with `--no-default-features --features
  python-default,cpu` passed 21 portable Python tests without Torch or NumPy.
  Installed package/native bytes and import origins were verified against that
  wheel; there were no skipped tests. This development wheel was not published.

Those host-only checks did not acquire a GPU. The portable Python client suite
is also selected explicitly in the ordinary CI client lane. Its CPU-artifact
execution-refusal case skips on a WGPU-enabled wheel; the four export and
preflight cases still run. The separate real-GPU diagnostic suite remains a
two-opt-in, explicitly authorized experiment, not an automatic CI addition.

### Development-artifact diagnostic checks

The development-profile macOS arm64 wheel had SHA-256
`d9414031fa4ab10ff18a9fcc8e1428140e8ba2b936e7308ea92655d0a65256bf`;
its native extension had SHA-256
`e2d787fb5e1ddb7a8a69baa1f4d945a6ac361c8678ba289680308d9642cda2c7`.
Two predeclared `ForwardDiagnosticGpu` tests ran once and passed. They exercised
graph copying/readback, model-drop ownership, two competing consumers with
exactly one successful read, immutable outcome/report access, and one-byte
capture-budget failure without replacing the completed learning outcome.
The budget rejection is not a device-loss or mapping-failure simulation.

A later bounded localization used the same artifact and retained both ordinary
and instrumented full/resumed reports. All four reports were byte-identical
across 25 cases (3,220,433 bytes each; SHA-256
`825a442c8c25680c9fa31196d6dd8e3c719c7c628f842a83e8695e616f006aa6`).
At the selected second-update boundary, seven named graphs covered 21 parameter
tensors and 18 activation tensors with equal raw bits and zero guards. An
independent coverage check required every expected graph, shape and slot;
matching two incomplete captures alone was not accepted. Direct values and
non-graph tapes remain outside this diagnostic's scope.

### Release-profile ordinary-path checks

A different, local release-profile universal2 wheel had SHA-256
`86a928cc71f83231af4e920bbcdcec218668633f8d6428ff5db36bad37a8dd98`;
its native extension had SHA-256
`509a7a7b6fb33f622bc0f74ae1a976684a89c19d3ba473f39a8664e86f3de369`.
On Apple M4 Metal with CPython 3.12.6, it passed the six unchanged `StudyGpu`
tests and three `ByteGpu` clipping tests once, including four fresh-process
inference handoffs. There were no failed, errored or skipped GPU tests.
The same installed wheel passed the official inline smoke and 21 standalone
release checks: 97 unittest successes and one documented recursion-wrapper
sentinel skip. Torch and NumPy were absent.

These are ordinary learning/resume checks, not evidence that the diagnostic
GPU tests ran against this release-profile binary. The native bytes differ;
development-artifact diagnostic results cannot be transferred to this wheel.
The source is still an unmerged diagnostic candidate and the local 0.4.32
version label must not be uploaded or used to replace the published release.
Neither Intel execution, other platforms, WASM/browser behavior nor actual
device/mapping-error behavior was qualified here. No numerical repair,
cross-runtime determinism or general LLM-quality improvement is established.
