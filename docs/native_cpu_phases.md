# Native CPU call boundaries

[PhaseJournal](../tools/native_cpu_phases.py) is an opt-in diagnostic for a
single synchronous worker. It records call boundaries without changing the
extension or choosing an optimizer. It is not a training checkpoint.

For a paired query gate, use a unique operation tag per step, generated from
a **fixed** plan before starting the worker. Include the order, arm, step and
block, not a prompt, token sequence or file path. The file contains those
labels in clear text. The header pins their order, not the model, inputs,
settings or implementation. Pin those independently.

Example with `tools` on the Python import path and an existing query router:

```python
import math
import os
from native_cpu_phases import PhaseJournal, paired_labels, paired_step

tag = "order1.tangent.1.0"
plan = [*paired_labels(tag), "save.tangent"]
distance = 0.125

def verify(before, loss, after):
    norm = math.hypot(*loss.gradients)
    travel = math.dist(before.parameters, after.parameters)
    return (0 < norm < math.inf and abs(travel - distance) < 2e-6
            and before.score_basis == after.score_basis)

# Exclusive creation is important: never resume a partially written journal.
fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_APPEND | os.O_RDWR, 0o600)
try:
    log = PhaseJournal(fd, plan, monitored=False)
    updated = paired_step(log, tag, gate, windows, shape, pair_mix=0.5,
                          distance=distance, check=verify)
    log.call("save.tangent", save_and_verify_checkpoint, updated)
    log.finish()
    os.fsync(fd)
finally:
    os.close(fd)
```

The example expects a caller-supplied checkpoint writer that **raises** on
failure. For a blend pass `intercepts_only=True` for static or `False` for
dynamic mixing and use a check appropriate to that selector. A step records:

- `.paired`: the Python binding and its Rust forward **and** backward call.
- `.loss`: finite loss and one target per row, then the optional prefix check.
- `.update`: the existing Rust `step_at_distance` method.
- `.check`: the supplied validation must explicitly return `True`.

Arguments are evaluated **before** the boundary. An open record bounds an
interval, not a particular native instruction. For example, a process can die
between returning from Rust and writing the return record. The final state is
only handed back to the caller after validation. If a call, validation or log
write fails, stop; do not retry an update from this file.

### Checking an earlier run

For a step with an existing completion record, pass
`reference=StepReference(tag, loss, gradient_norm, travel)` to `paired_step`.
Import `StepReference` from `native_cpu_phases`. Derive the reference tag from
the **recorded** order, arm, step and block, independently of the current
worker. Validate the reference file's digest and sequence before the worker
starts. A missing row inside the known prefix is an error, not permission to
disable checking. Do not invent a reference for an unobserved step.

The comparison uses exact numerical equality to unrounded values, not a
tolerance. Loss and `math.hypot(*loss.gradients)` must match before the update.
This is the full norm, even for an intercept-only step. The Euclidean distance
between old and new parameter arrays must then match the *realized* travel,
not the requested step size. A mismatch prevents the caller from receiving
the new state. The ordinary `check` callback is still required. Equal scalars
do not establish equal gradient directions or checkpoints; verify the latter
separately. Accessing gradients before stepping can change allocation and timing.

### Checking a saved gate or paired calibration

For a replay with independent artifact IDs, replace the custom checkpoint
writer with `checked_checkpoint`. Pass a zero-argument producer so constructing
a blend or selecting the calibrated policy is inside the recorded interval:

```python
from native_cpu_phases import checked_calibration, checked_checkpoint

# These are additional journal operations, in the order declared in the plan.
fit = checked_calibration(
    log, "calibrate.order1",
    lambda: blend.calibrate_pairs(cal_windows, cal_shape, pair_mix=1.0),
    seed="order1", expected_id=record_id,
)
selector = checked_checkpoint(
    log, "save.calibrated", lambda: fit.selector(),
    expected_id=selector_id, destination=new_checkpoint,
)
```

Declare both labels in the plan and run these calls **before** `log.finish()`.
The IDs must be fixed in advance as `sha256:` followed by 64 lowercase hex
digits. A checkpoint must match both its native ID and the digest of the bytes.
The calibration ID covers one JSON line with keys `seed`, `features`, `risks`,
`best` (the best expert) and `choices`. The seed retains its type. Use Python
`json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))`
followed by one LF, encoded as UTF-8. A change to a nonwinning risk still fails.
For a multi-order log, take the digest of the relevant line, not the whole log.

Omitting `destination` checks in memory only. If supplied, use a fresh path
in a private directory. The operation must write, flush, sync and read back
the bytes before returning. A failed write can leave a partial file: preserve
it for diagnosis, never treat its existence as completion. On mismatch, no
policy is returned and no subsequent journal operation is allowed. Comparing
previously saved bytes alone checks storage, not numerical reproducibility.

### Reading a finished worker's log

In the parent, after the worker has exited:

```python
from pathlib import Path
from native_cpu_phases import inspect

report = inspect(Path(path).read_bytes(), plan, monitored=False)
calls_completed = worker.returncode == 0 and report["status"] == "sealed"
```

A missing or partial footer, outstanding call, exception, native signal, or
malformed log is not success. Reject decoder exceptions. `last_returned`
is not necessarily the last validated update; `active=None` between calls
must not be interpreted as the next planned call. Even a sealed log and
zero exit status do not prove checkpoint validity or model quality.
A single unbuffered write per record avoids a Python flush on process exit;
it does not guarantee persistence through a machine failure.

## Optional Linux signal recorder

`monitored=True` is for an external Linux x86-64 observer in a dedicated
single-threaded process only. The tool does not supply a signal handler.
Use a new regular file opened with `O_RDWR | O_APPEND | O_CREAT | O_EXCL`.
An older write-only signal log cannot be used: the self-test must be read
back from that same descriptor. Do not close the descriptor in a `finally`
block like the unmonitored example. Keep the descriptor, library and handler
alive **until process exit**, including after an installation error.

With the already verified observer and client loaded, construct
`PhaseJournal(fd, plan, monitored=True, install=install)`. The callback
`install(fd)` runs once after file checks and must return the integer status
zero and leave exactly one self-test record. A nonzero status, a boolean
or a missing self-test stops the worker. If the external observer has already
written its self-test, omit `install`; do not install twice. Read the log with
`inspect(data, plan, monitored=True)`. No monitor is needed for ordinary use.

The observer writes one 72-byte self-test before the header. Its nine
little-endian signed 64-bit fields are version (1), signal, code, trap,
extension-relative PC (-1 outside), SP modulo 16, in main stack, SP equals
the mask sentinel, and handler on alternate stack. The expected self-test
is Linux SIGUSR1 via raise, not a fatal signal. A further native record may
terminate the log, even after its seal. Missing signal data does not rule
out a fault. Do not mix other writers or buffered streams into this file.

Run the model-free tests with `python3 -ISB tools/test_native_cpu_phases.py -vf`.
