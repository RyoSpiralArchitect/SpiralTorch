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

## Keep an owner from the same uninterrupted advance

To compare an earlier owner with a split reference **without running the split
first**, use `ByteCorpusStudy::advance_with_retained_boundary(runtime, case, N)`.
This opt-in mode follows a fresh `advance(None, total_updates)`, not the
report-only runner. Select one case and an absolute update from 2 through
`total_updates`. After submitting that forward and loss but before backward,
Rust retains immutable handles to the weights and optimizer at **N-1**.
No diagnostic copy or map is submitted in the loop. Training still uses its
ordinary readbacks. Retention changes host work and resource lifetimes.
It is not an uninstrumented control, or evidence of which bindings a shader read.

The example below **starts one complete GPU study**. Use only with an
independently authorized budget and a new private directory. It does not
start a reference, resume, retry or any other study.

```python
import json
from pathlib import Path

study.validate_retained_advance(case_name, 2)  # host only
root = Path(new_output_dir)
root.mkdir(mode=0o700, exist_ok=False)

def save_raw(name, text):
    with (root / name).open("xb") as out:
        out.write(text.encode("utf-8"))

run = study.advance_wgpu_with_retained_boundary(case_name, 2)
save_raw("outcome.json", run.run_outcome_json)
if run.report_json is not None:
    save_raw("report.json", run.report_json)
if run.checkpoint is not None:
    save_raw("terminal.json", run.checkpoint.to_json())
if json.loads(run.run_outcome_json)["boundary_captured"]:
    save_raw("owner.json", run.read_boundary().to_json())  # one attempt
```

In WASM, `study.validateRetainedAdvance(caseName, 2)` also works without
WebGPU. With WebGPU, await `study.advanceWebGpuWithRetainedBoundary(caseName, 2)`.
Preserve `runOutcomeJson`, optional `reportJson` and `checkpoint?.toJson()`
before awaiting `readBoundaryJson()` once. Do not parse and re-encode JSON.

In `spiraltorch.byte_retained_advance.v1`, `status` describes learning,
`capture_status` describes retention (`not_reached`, `retained`, `error`).
A later study failure can leave a readable owner but no terminal checkpoint.
A retention failure does not discard a successful advance. A map failure
consumes the handle, not the saved outcome. The output checkpoint digest
refers to the **all-case terminal** JSON, never to the earlier single model.
Only compare the earlier model to a separately validated split checkpoint
at N-1 for the same request and case. Compare original UTF-8 bytes against
`study.case_checkpoint(split, case_name).to_json()` in Python or
`study.caseCheckpointJson(split, caseName)` in WASM. Check both final
reports and checkpoints independently; equality at N-1 does not imply either.
The earlier report-only retained-boundary API and its schema are unchanged.

## Python client

The following assumes an already parsed `study`, an existing checkpoint if
resuming, a private parent directory with a **new** child path `new_output_dir`,
and the repository's `tools` directory on the import path. Running this snippet starts the
whole study or its remaining updates. It is not a harmless read-only probe.

```python
from byte_forward_observation import save_observation

case_name = "mixture-11-3-train-query-train"  # must exist in this exact request
resume = None  # or an already saved, all-case checkpoint for this request
budget = study.forward_comparison_capture_bytes(case_name)
study.validate_forward_diagnostic(case_name, 2, resume=resume, max_bytes=budget)

# Only after authorizing this bounded instrumented run:
observed = study.run_wgpu_with_forward_diagnostic(
    case_name, 2, resume=resume, max_bytes=budget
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

For a later parameter comparison, use the host-only sizing call above (same
name in Rust, `forwardComparisonCaptureBytes` in WASM). It returns **raw staging
bytes**, not a JSON length. It rejects cases where the compact v1 graph capture
could exceed the reader's 16 MiB limit even if some values would encode more
compactly. This does not bound the outcome, checkpoint or peak memory. It is
not a residual-copy budget. Existing files are still checked by actual size;
larger capture-only diagnostics remain available without this optional check.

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
last block. Bound inputs come from the storage actually used by the compiled
graph. A direct binding can share the producer's values; check
`shared_value_spans` before treating the two reads as independent. Input
guard words are recorded separately. All sites are copied in one
queue submission after the loss submission and before backward. They are **not**
shader-lane reads or timestamps; making copies may change scheduling.
Both residual modes use the ordinary model forward. For this decoder, each
add returns a contiguous tensor at offset zero. The graph retains that
tensor for direct access. The reader checks the current graph token before
copying either observation. A zero alone
is not an error. A matching instrumented run
cannot retroactively identify a failure on the ordinary path.

`submitted_forward` is a logical forward counter, **not** a GPU queue
submission count. After parameter binding the training block records pre,
QKV, masked attention, output projection, first add, feed and second add in
**one** command buffer. The previous route submitted pre, QKV and attention
separately before a joined projection and residual pair.
The first sum supplies both the feed input and the skip. Both additions
remain separate f32 operations. Each graph keeps its own tape and guards.
When parameters are unchanged, a preparation error in a standalone block
preserves all four prior graph tapes. This does not roll back an earlier
parameter rebind, previous blocks of a decoder, or submitted GPU work.
Tensor validity and optimizer acceptance still require their own checks.
Standalone attention still submits its projection independently. Preserve
the build identity when comparing captures, even if logical counters match.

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
Both run the same training loop. AdamW already reads a final model snapshot
to report optimizer state in both modes. Before returning a case, Rust checks
the snapshot revision against the study cursor, the optimizer controls and
the accepted clock of every slot (zero for frozen slots). It compares each
parameter's binary32 words with the independent final report readback in
owner order, including signed zeros. A mismatch fails the study, not an
earlier update: this check does not roll back submitted work or prove that
two separate runs agree. Report-only SGD still needs no second readback.

Only an advance also serializes each case's model and keeps its history
for the study checkpoint. That host work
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

### Does the saved head output explain the reported loss?

For a **full graph** observation, compare the saved vocabulary logits to
the loss in that run's embedded training history. This offline check needs
the original study request, not a checkpoint, a device or another forward.
Verify the file set first as above. Keep the independent receipt pin.

```python
import json
from pathlib import Path
from spiraltorch import nn

root = Path("private/run")
study = nn.ByteCorpusStudy.from_json(Path("private/request.json").read_bytes())
result = json.loads(study.compare_forward_loss(
    observation_json=(root / "observation.json").read_bytes(),
    expected_sha256=pin,
    outcome_json=(root / "run-outcome.json").read_bytes(),
    capture_json=(root / "capture.json").read_bytes(),
))
print(result["case"], result["before_update"], result["comparison"])
```

Rust `ByteCorpusStudy::compare_forward_loss` and WASM
`study.compareForwardLoss(observationJson, pin, outcomeJson, captureJson)`
use the same four arguments in that order. The reader checks file hashes,
the selected request, counters, graph order, layouts and embedded report
as for the parameter comparison below. Without a checkpoint it cannot
authenticate the model owner or the stated resume digest.

The result (`spiraltorch.byte_forward_loss_comparison.v1`) uses the
request's training windows for that update, shifted by one byte. Rust
applies the ordinary CPU mean cross entropy to the last head activation,
not a new projection. A later run error without a complete report, any
guarded graph or any nonfinite graph word leaves `comparison` null.
Check `run_status`, `guarded_graphs` and `nonfinite_graph_words`.
Malformed files are errors, not null comparisons.

`reported_minus_cpu` subtracts the two binary32 values in f64;
`same_f32_bits` includes the sign of zero. Small differences may reflect
device arithmetic. This is not a tolerance gate and does not relax exact
resume. The device labels, scalar at submission, and per-lane reads are
not captured. A disagreement cannot by itself distinguish corrupted
logits, wrong labels, different loss arithmetic or a stale readback.

### Were the same weights bound before backward?

For a **full graph** observation before update N, use a reference checkpoint
at N-1 from the same request. This is an offline comparison. It does not start
a study, acquire a device or consume a diagnostic handle. First verify the
complete file set as above. Retain the reference checkpoint's provenance
separately. Do not re-encode any JSON.

```python
import json
from pathlib import Path
from spiraltorch import nn

root = Path("private/run")
study = nn.ByteCorpusStudy.from_json(Path("private/request.json").read_bytes())
ref = study.checkpoint_from_json(Path("private/reference.json").read_bytes())
result = json.loads(study.compare_forward_parameters(
    ref, observation_json=(root / "observation.json").read_bytes(),
    expected_sha256=observation_sha256,  # separately retained at collection
    outcome_json=(root / "run-outcome.json").read_bytes(),
    capture_json=(root / "capture.json").read_bytes(),
))
print(result["reference_relation"], result["guarded_graphs"], result["mismatches"])
```

Rust `ByteCorpusStudy::compare_forward_parameters` takes the same five
arguments in that order. In WASM use
`study.compareForwardParameters(ref, observationJson, pin, outcomeJson, captureJson)`
with the original UTF-8 strings. All three return the same JSON string format.
The comparison checks the receipt pin, the two consumed file hashes, selection,
owner revision, graph order and slot layout. Rust also checks every activation
shape and array length in lowered stage order, the guard counts and the full
staging byte count. Exchanging batch and sequence axes is invalid even with
the same number of words and a new receipt. Nonfinite activation bits remain
readable evidence; the comparison does not certify their values.
A completed outcome must embed the
exact report bytes pinned by the receipt, with the expected request, case order
and training revisions. It does not open the separate report file or validate
final weights, activation semantics or the origin of a receipt. Limits are
1 KiB for the receipt, 64 MiB for the outcome and 16 MiB for the encoded capture.

`execution_counts` checks the v1 study schedule, not just the absolute model
revision. Before update 2 with one validation batch and no intermediate
evaluation, a fresh run has submitted three forwards and one backward.
Restoring revision 1 submits just one forward and no backward. Restoring
revision 0 skips the initial evaluation, so it submits two forwards and one
backward. Each graph binds parameters once per local training revision;
evaluation reuses that binding. These checks can reject a capture from a
different schedule, not distinguish two runs with identical counters.

- `immediate_resume_input`: the observed run started at N-1 and the input
  checkpoint digest matches the reference's Rust serialization. A different
  digest at this cursor is rejected.
- `same_cursor_reference`: the observed run started from initialization or
  an earlier cursor. Differences can already exist in the two trajectories.
  This does **not** recover the observed run's N-1 owner state.

The comparison counts raw f32 words, including zero signs, even on graphs
listed in `guarded_graphs`. Each differing tensor reports its owner slot and
first flat index, not the weight values. Contextual query tables are compared
in their flattened graph order. `direct_model_slots_not_compared` excludes
embeddings, direct geometry controls and any shared router. Equal words say
nothing about those slots, optimizer state, or values read by shader lanes.
An earlier submitted copy remains comparable after a later study error; check
`run_status` independently. This is not an exact-resume or release gate.

`initial_word_counts` has one row per bound `model_slot`, in graph order.
It compares the request's initial bits, the supplied checkpoint's reference
bits, and the captured graph's bound bits. Each word contributes exactly once:

| Count | Equal copies |
| --- | --- |
| `all_equal` | All three |
| `only_initial_differs` | Reference and bound |
| `only_reference_differs` | Initial and bound |
| `only_bound_differs` | Initial and reference |
| `all_distinct` | No pair |

The last three counts sum to the slot's `word_differences` (zero if omitted
from `mismatches`). For example, if every differing word in a projection
matches initialization, check `only_initial_differs` too: a nonzero count
rules out the **whole** projection matching initialization. Matching initial
bits is not proof of a missed copy. The request is not necessarily the
previous revision or the resume input. These counts include guarded graphs
and raw nonfinite payloads, not just usable numerical results.

### Additional row analyses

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

To check which copies of the **same tensor** agree in a single full graph:

```sh
python3 -ISB tools/byte_forward_observation.py "$dir" --expect-sha256 "$pin" --batch 0 --check-graph-copies
python3 -ISB tools/inspect_byte_residual_rows.py graph.json --batch 0 --check-graph-copies
```

With a pinned study observation, `--check-graph-copies` also checks each graph's
forward, input generation, local backward count and binding revision. A completed
report fixes the observed validation schedule. If a later error prevented a report,
the clock must fit at least one allowed schedule instead. A raw graph
file alone has no study cursor: its copy check compares values, not execution
identity. Only the Rust study can recompute the full validation schedule from
the request. Equal counters cannot distinguish separate runs on that schedule.

`graph_copies` covers every position of the selected batch in **all** blocks,
independently of the row selected by `--block` and `--position`. It checks
graph order and that the declared direct and graph-owned slots partition the
model parameter list. It does not authenticate the supplied model or check
the parameter values. The three comparisons have different meanings:

- `pre_to_qkv`: each block's final pre-graph prediction versus the input
  bound to its fused QKV projection. This is a producer and its consumer.
- `embedding_sum_consumers`: with geometry, the projection and first pre
  graph both bind the token-plus-position sum.
- `wave_consumers`: with contextual routing, each later query graph binds
  the same wave features as query graph zero. A single query graph has no
  peer. The geometry projection output **precedes** the wave transform and
  is not a reference for its values.

For each pair, `word_differences` includes signed-zero changes; `signed_zero_only`
counts that subset. The first difference gives a zero-based position and
channel. A nonzero whole-graph guard or a nonfinite endpoint in the selected
batch makes the affected comparison `null`, not a match. Agreement between
two consumers cannot detect identical corruption of both or establish what
either kernel read at dispatch time. No computation is replayed.

### Residual hypotheses without a direct edge capture

For a **full graph**, compare the two possible skip values at every position
of one block and batch. Both readers accept the same option:

```sh
python3 -ISB tools/inspect_byte_residual_rows.py graph.json --block 0 --batch 0 --check-graph-residuals
python3 -ISB tools/byte_forward_observation.py "$dir" --expect-sha256 "$pin" --block 0 --batch 0 --check-graph-residuals
```

In Rust, the first add feeds both the feed-forward input binding and the skip
around that graph. The full graph stores neither standalone sum. The reader
uses the input **bound** to the pre graph as a proxy for the block input,
not the pre graph's normalized output. It compares two hypotheses:

- `reference`: add the projected attention prediction to that pre input.
- `feed_input`: use the word actually bound as the feed graph's input.

Add the recorded final feed prediction to each candidate and compare with
the next block's pre input, or the head input for the last block. Round each
addition separately to binary32, nearest ties to even. This holds the feed
prediction fixed; it does **not** run the feed graph on a replacement input.

`graph_residuals.comparison.counts` partitions the selected batch's words:

| Count | Interpretation under that reference arithmetic |
| --- | --- |
| `same_both_match` | Same candidate word, matching successor. |
| `different_both_match` | Different candidates, indistinguishable after the second rounding. |
| `reference_only`, `feed_input_only` | Only the named candidate matches. |
| `neither_other_skip_possible` | Neither matches, but another finite binary32 skip would. |
| `no_finite_skip` | No finite skip added to the recorded feed output could round to this successor. |
| `first_sum_overflow` | The first reference addition overflowed; the two candidates are not compared. |

`first_by_kind` gives one witness per category except `same_both_match`.
`zero_skip` counts zero words in each candidate. `shared_matches` counts
positions/channels where the bound word is zero and that **same signed zero**
also explains the successor. Of these, `reference_disagrees` counts only those
where the finite reference skip would not. For example, adding either 9 or
0 to 2^30 gives the same binary32 result. A match does not prove a zero
producer. Signed zeros are distinguished and subnormals are not flushed.

A nonzero guard on any involved graph or a nonfinite selected endpoint
makes the comparison `null`. The raw sums and direct copy differences stay
`null` even when both candidates match. A discrepancy could involve a
binding, the arithmetic model, or a different operation. Use
`--check-residual-adds` for direct edge captures instead.

### Distinguishing missing attention from a zero skip

For one row of an existing full graph or edge capture, compare the raw
bindings **before** normalization. A final logit alone cannot tell whether
an entire skip vanished or the input survived without an attention term.

```sh
python3 -ISB tools/inspect_byte_residual_rows.py capture.json --batch 0 --position 0 --residual-contrasts
python3 -ISB tools/byte_forward_observation.py "$dir" --expect-sha256 "$pin" --batch 0 --position 0 --residual-contrasts
```

Read `residual_contrasts.comparison[site][candidate]`. For example, compare
`feed_bound_input` and `successor_bound_input` independently against:

- `reference`: block input plus the captured projected attention.
- `block_input`: input without that term (the pre binding for a graph).
- `zero`: a positive zero skip, not a zero successor.

At the second addition each candidate includes the **same captured feed
output**. Also try the recorded feed binding as skip. Only edge captures
include the standalone first and second sums and can test the first producer
as another skip. No graph is rerun. Each addition rounds separately to
binary32, nearest ties to even. Multiple candidates can match after rounding.

`word_differences` distinguishes signed zeros. `linf` is the maximum absolute
error. `linf_mod_shift` is half the range of the signed channel errors,
the smallest possible maximum error after allowing one common offset per
row. Differences are taken exactly before conversion to a display number.
A nonzero `linf` with zero `linf_mod_shift` means a constant offset, **not**
equal words. Ideal LayerNorm removes such offsets; device rounding need not.
Check `projected_attention.zero` separately to see if the captured projection
itself was constant. None of these comparisons identifies a failing kernel.

Any involved guard or nonfinite endpoint in the selected batch makes the
comparison `null`; see `unavailable_sites`. A reference overflow makes only
the affected candidates `null`. Missing required endpoints reject the capture.

### Could a different bypass give the same sum?

Use the recorded feed **output**, not its input, to constrain the bypass.
This does not assume that the feed and the bypass saw the same first sum.

```sh
python3 -ISB tools/inspect_byte_residual_rows.py capture.json --batch 0 --position 0 --skip-constraints
python3 -ISB tools/byte_forward_observation.py "$dir" --expect-sha256 "$pin" --batch 0 --position 0 --skip-constraints
```

For each channel, the reader finds the entire interval of finite binary32
words that round to the recorded sum when added to the feed output. Addition
uses nearest ties to even, preserves subnormals and distinguishes signed
zeros. Edge captures report the direct `second_add_output` and the
`successor_bound_input` separately. A graph capture has only the latter:
interpreting it as the sum assumes the binding copied it faithfully.

- `possible: false` identifies the first channel with no such finite word.
- `zero_row_possible` means every channel admits a zero. Only
  `zero_row_required` rules out every nonzero alternative. For example,
  adding either zero or one to 2^30 yields the same binary32 word.
- `constant_row_possible` allows any common numeric value, including mixed
  zero signs. `min_channel_range` is the smallest possible maximum minus
  minimum across the bypass channels. It is the positive gap, if any,
  between the largest lower endpoint and smallest upper endpoint.

These are constraints on one row, not recovered activations. A guard or
nonfinite value in the selected batch of either operand makes that comparison
`null`. Width is limited to 4096. This check never changes training acceptance.

### Attention and downstream inputs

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
