"""Offline, single-writer diagnostics for a fixed sequence of native CPU calls.

A dedicated worker owns one new O_APPEND file until process exit. The optional
Linux x86-64 signal recorder writes its self-test before the journal header and
uses the same fd. This module neither installs handlers nor loads any model.
Labels are public operation identifiers, never prompts or function arguments.
"""
import hashlib
import json
import math
import os
import re
import stat
import struct
from typing import NamedTuple

# Match the 9 int64s emitted by the existing signal recorder. Emit each record
# with one unbuffered write so a native fault can be ordered against Python.
_SIGNAL = struct.Struct("<9q")
_FRAME = struct.Struct("<8sQ56s")
assert _SIGNAL.size == _FRAME.size
_HEADER = b"STPHASE1"
_BEGIN = b"STBEGIN1"
_RETURN = b"STRETURN"
_ERROR = b"STERROR1"
_FINISH = b"STFINIS1"
_LABEL = re.compile(r"[A-Za-z0-9_.:-]{1,56}")


def _plan(labels):
    if isinstance(labels, (str, bytes)):
        raise ValueError("expected an ordered list of operations")
    names = tuple(labels)
    if not names or not all(isinstance(s, str) and _LABEL.fullmatch(s) for s in names):
        raise ValueError("invalid operation labels")
    digest = hashlib.sha256("\n".join(names).encode("ascii")).digest()
    return names, _FRAME.pack(_HEADER, len(names), digest)


class PhaseJournal:
    """Use call() around a single operation, and finish() after the final check."""

    def __init__(self, fd, labels, *, monitored, install=None):
        self._fd = fd
        self._labels, header = _plan(labels)
        if install is not None and not monitored:
            raise ValueError("installation requires monitored mode")
        expected = _FRAME.size if monitored and install is None else 0
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != expected:
            raise ValueError("expected a fresh journal")
        if monitored:
            import fcntl
            flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            if flags & os.O_ACCMODE != os.O_RDWR or not flags & os.O_APPEND:
                raise ValueError("native monitoring requires O_RDWR and O_APPEND")
            if install is not None:
                # Check the fd before the installer changes signal handlers.
                status = install(fd)
                if type(status) is not int or status != 0:
                    raise RuntimeError("native monitor installation failed")
                if os.fstat(fd).st_size != _FRAME.size:
                    raise ValueError("expected exactly one monitor self-test")
            _check_selftest(os.pread(fd, _FRAME.size, 0))
        self._next = 0
        self._ready = False
        self._write(header)
        self._ready = True

    def _write(self, record):
        if os.write(self._fd, record) != len(record):
            raise OSError("short phase journal write")

    def call(self, label, fn, /, *args, **kwargs):
        if not self._ready:
            raise RuntimeError("phase journal is busy or closed")
        self._ready = False
        if self._next >= len(self._labels) or self._labels[self._next] != label:
            raise ValueError("unexpected operation")
        serial = self._next + 1
        name = label.encode("ascii")
        self._write(_FRAME.pack(_BEGIN, serial, name))
        try:
            result = fn(*args, **kwargs)
        except BaseException:
            self._write(_FRAME.pack(_ERROR, serial, name))
            raise
        self._write(_FRAME.pack(_RETURN, serial, name))
        self._next = serial
        self._ready = True
        return result

    def finish(self):
        if not self._ready or self._next != len(self._labels):
            self._ready = False
            raise RuntimeError("not a complete phase sequence")
        self._ready = False
        self._write(_FRAME.pack(_FINISH, self._next, b""))


def paired_labels(tag):
    return tuple(f"{tag}.{phase}" for phase in ("paired", "loss", "update", "check"))


class StepReference(NamedTuple):
    """Scalar observations from a completed step of the same frozen workload."""

    tag: str
    loss: float
    gradient_norm: float
    travel: float


def paired_step(journal, tag, state, windows, shape, *, pair_mix, distance, check,
                intercepts_only=None, reference=None):
    """Observe the ordinary Rust calls, including a caller-supplied final check.

    Leave intercepts_only unset for a single expert. For blends pass False
    (dynamic) or True (static). The check receives (before, loss, after) and
    must explicitly return True. The new state is not returned until it succeeds.
    A StepReference additionally requires exact numeric equality to a saved
    prefix. It does not imply equality of gradient directions or weights.
    """
    def check_loss(loss):
        if loss.target_tokens != shape[0] or not math.isfinite(loss.loss):
            raise ValueError("invalid paired loss")
        if reference is not None:
            if reference.tag != tag or not all(map(math.isfinite, reference[1:])):
                raise ValueError("invalid paired step reference")
            if loss.loss != reference.loss:
                raise ValueError("paired loss differs from reference")
            if math.hypot(*loss.gradients) != reference.gradient_norm:
                raise ValueError("paired gradient norm differs from reference")

    def check_step(before, loss, after):
        if reference is not None and math.dist(before.parameters, after.parameters) != reference.travel:
            raise ValueError("paired travel differs from reference")
        if check(before, loss, after) is not True:
            raise ValueError("unverified paired step")

    paired, validate, update, verify = paired_labels(tag)
    loss = journal.call(paired, state.paired_loss_gradients, windows, shape, pair_mix=pair_mix)
    journal.call(validate, check_loss, loss)
    kwargs = {} if intercepts_only is None else {"intercepts_only": intercepts_only}
    after = journal.call(update, loss.step_at_distance, distance, **kwargs)
    journal.call(verify, check_step, state, loss, after)
    return after


def _checked_artifact(journal, label, produce, encode, expected_id, destination):
    def checked():
        if not isinstance(expected_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", expected_id):
            raise ValueError("expected an independent SHA-256 reference")
        if destination is not None and os.path.lexists(destination):
            raise FileExistsError("expected a fresh artifact path")
        state = produce()
        payload = encode(state)
        if not isinstance(payload, bytes) or not payload:
            raise ValueError("missing artifact bytes")
        if "sha256:" + hashlib.sha256(payload).hexdigest() != expected_id:
            raise ValueError("artifact differs from reference")
        if destination is not None:
            # Exclusive create still guards against a collision after preflight.
            with open(destination, "x+b", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
                if stream.write(payload) != len(payload):
                    raise OSError("short artifact write")
                stream.flush()
                os.fsync(stream.fileno())
                stream.seek(0)
                view = memoryview(payload)
                chunk = 1 << 20
                for start in range(0, len(view), chunk):
                    if stream.read(chunk) != view[start:start + chunk]:
                        raise OSError("artifact readback mismatch")
                if stream.read(1):
                    raise OSError("unexpected artifact suffix")
        return state

    return journal.call(label, checked)


def checked_checkpoint(journal, label, produce, *, expected_id, destination=None):
    """Verify a query gate or blend before making it available to the next phase.

    Use a zero-argument producer so constructing a blend or selector is also
    covered by this phase. Omit destination to compare without saving a copy.
    """
    def encode(state):
        payload, native_id = state.checkpoint_with_id()
        if native_id != expected_id:
            raise ValueError("checkpoint ID differs from reference")
        return payload

    return _checked_artifact(journal, label, produce, encode, expected_id, destination)


def checked_calibration(journal, label, fit, *, seed, expected_id, destination=None):
    """Verify one paired calibration record, not just its winning expert."""
    def encode(result):
        record = dict(seed=seed, features=result.features, risks=result.risks,
                      best=result.best_expert, choices=result.choices)
        line = json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))
        return (line + "\n").encode("utf-8")

    return _checked_artifact(journal, label, fit, encode, expected_id, destination)


def _signal(raw):
    version, sig, code, trap, pc, mod, inside, mask, alt = _SIGNAL.unpack(raw)
    if (version != 1 or sig not in (4, 6, 7, 8, 10, 11) or pc < -1
            or not 0 <= mod < 16 or {inside, mask, alt} - {0, 1}):
        raise ValueError("invalid signal record")
    return dict(signal=sig, code=code, trap=trap, extension_offset=None if pc < 0 else pc,
                sp_mod16=mod, sp_in_main_stack=bool(inside), sp_is_mask=bool(mask),
                alternate_stack=bool(alt))


def _check_selftest(raw):
    s = _signal(raw)
    if (s["signal"] != 10 or s["code"] != -6 or s["trap"] != -1
            or s["extension_offset"] is not None or not s["sp_in_main_stack"]
            or s["sp_is_mask"] or not s["alternate_stack"]):
        raise ValueError("expected alternate-stack self-test")


def inspect(data, labels, *, monitored):
    """Report only the verified prefix. A seal alone is not a process exit code."""
    names, header = _plan(labels)
    count, partial = divmod(len(data), _FRAME.size)
    returned = 0
    active = failed = fault = None
    sealed = started = tested = False
    for i in range(count):
        raw = data[i * _FRAME.size:(i + 1) * _FRAME.size]
        if fault is not None:
            raise ValueError("data after fatal signal")
        if monitored and not tested:
            _check_selftest(raw)
            tested = True
            continue
        if monitored and _SIGNAL.unpack(raw)[0] == 1:
            fault = _signal(raw)
            if fault["signal"] == 10:
                raise ValueError("duplicate signal self-test")
            continue
        if not started:
            if raw != header:
                raise ValueError("wrong phase plan")
            started = True
            continue
        if sealed or failed:
            raise ValueError("unexpected operation after termination")
        if returned == len(names):
            if raw != _FRAME.pack(_FINISH, returned, b""):
                raise ValueError("invalid end of phase plan")
            sealed = True
            continue
        kind, _, _ = _FRAME.unpack(raw)
        expected = names[returned]
        if raw != _FRAME.pack(kind, returned + 1, expected.encode("ascii")):
            raise ValueError("operation out of order")
        if active is None and kind == _BEGIN:
            active = expected
        elif active is not None and kind == _RETURN:
            returned += 1
            active = None
        elif active is not None and kind == _ERROR:
            failed, active = active, None
        else:
            raise ValueError("invalid operation boundary")
    # A missing footer, partial write or late signal never means success. If a
    # signal lands between calls, do not attribute it to the next planned call.
    if fault:
        status = "native_signal"
    elif partial:
        status = "truncated"
    elif failed:
        status = "exception"
    elif sealed:
        status = "sealed"
    else:
        status = "incomplete"
    return dict(status=status, returned=returned, total=len(names), active=active,
                last_returned=names[returned - 1] if returned else None,
                failed=failed, fault=fault, trailing_bytes=partial,
                signal_selftest=tested, plan_verified=started)
