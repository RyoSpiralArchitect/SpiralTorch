"""Bounded diagnostics for exact synthetic native-byte-study comparisons."""

from contextlib import contextmanager, nullcontext
import hashlib
import importlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import platform
import sys


def runtime_identity(st):
    """Post-failure identity only: no environment, host name or model payloads.

    The tensor device reuses the study's process-default runtime. This does not
    dispatch or read back tensors, and must not run before the comparison.
    """
    native = importlib.import_module("spiraltorch.spiraltorch")
    library = Path(native.__file__)
    digest = hashlib.sha256()
    with library.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "schema": "spiraltorch.synthetic_gpu_runtime.v1",
        "python": sys.version,
        "system": platform.system(), "release": platform.release(),
        "os_version": platform.version(), "machine": platform.machine(),
        "native_library": {"filename": library.name, "sha256": digest.hexdigest()},
        "adapter": st.wgpu.WgpuTensorDevice.create().adapter_info(),
    }


def _runtime_payload(collect):
    try:
        value = collect()
        if not isinstance(value, dict):
            raise ValueError("runtime context must be an object")
        raw = json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")
        if len(raw) > 16 * 1024:
            raise ValueError("runtime context exceeds 16 KiB")
        return raw
    except Exception as error:
        # Metadata failures must not discard the numerical failure evidence.
        return json.dumps({"status": "collection_failed", "error_type": type(error).__name__}).encode("utf-8")


def _difference_limit(limit):
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("difference limit must be in [1,64]")


def _unique_object(items):
    value = {}
    for key, item in items:
        if key in value:
            raise ValueError("duplicate JSON key")
        value[key] = item
    return value


def _reject_constant(_value):
    raise ValueError("non-finite JSON value")


def _finite_float(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON value")
    return value


def _case_field(parts):
    if len(parts) >= 3 and parts[0] == "cases" and type(parts[1]) is int:
        return parts[2]
    return None


def _report_differences(expected, actual, *, sample_terminal=False):
    if expected == actual:
        return
    try:
        left, right = (json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant,
                                 parse_float=_finite_float)
                       for raw in (expected, actual))
    except RecursionError:
        yield (), {"path": "$", "kind": "analysis_limit"}
        return
    except (ValueError, TypeError):
        yield (), {"path": "$", "kind": "invalid_json"}
        return

    def compare(a, b, path, parts):
        if len(parts) > 128:
            raise RecursionError("difference traversal depth exceeded")
        if type(a) is not type(b):
            yield parts, {"path": path, "kind": "type", "expected": type(a).__name__,
                          "actual": type(b).__name__}
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                missing, extra = sorted(a.keys() - b.keys()), sorted(b.keys() - a.keys())
                yield parts, {"path": path, "kind": "keys", "missing": missing[:16],
                              "extra": extra[:16], "missing_count": len(missing),
                              "extra_count": len(extra)}
            for key in sorted(a.keys() & b.keys()):
                child = (*parts, key)
                differences = compare(a[key], b[key], f"{path}.{key}", child)
                if sample_terminal and len(child) == 3 and _case_field(child) in ("final_parameters", "model_json"):
                    yield from itertools.islice(differences, 1)
                else:
                    yield from differences
        elif isinstance(a, list):
            if len(a) != len(b):
                yield parts, {"path": path, "kind": "length", "expected": len(a), "actual": len(b)}
            for index, (x, y) in enumerate(zip(a, b)):
                yield from compare(x, y, f"{path}[{index}]", (*parts, index))
        elif a != b or (isinstance(a, float) and math.copysign(1., a) != math.copysign(1., b)):
            yield parts, {"path": path, "kind": "value",
                          "expected": a[:160] if isinstance(a, str) else a,
                          "actual": b[:160] if isinstance(b, str) else b}

    found = False
    try:
        for item in compare(left, right, "$", ()):
            found = True
            yield item
    except RecursionError:
        yield (), {"path": "$", "kind": "analysis_limit"}
        return
    if not found:
        yield (), {"path": "$", "kind": "serialization_only"}


def _resume_log_differences(expected, actual):
    """Bound public examples independently of the raw first-16 receipt.

    Order by evidence type, not presumed causal order. Only numeric losses at
    known structural paths may carry values; JSON keys can imitate dotted paths.
    """
    groups = {name: [] for name in ("training", "validation", "terminal", "other")}
    fields = {"cases", "training", "validation", "ce", "batch_losses", "revision",
              "final_parameters", "model_json", "mean_ce", "bits_per_byte", "target_bytes"}
    for parts, item in _report_differences(expected, actual, sample_terminal=True):
        field = _case_field(parts)
        if field == "training" and len(parts) == 5 and type(parts[3]) is int and parts[4] == "ce":
            group = "training"
        elif (field == "validation" and len(parts) == 6 and type(parts[3]) is int
              and parts[4] == "batch_losses" and type(parts[5]) is int):
            group = "validation"
        elif field in ("final_parameters", "model_json"):
            group = "terminal"
        else:
            group = "other"
        if len(groups[group]) >= 4:
            continue
        path = "$"
        for part in parts[:6]:
            if type(part) is int:
                path += f"[{part}]"
            elif part in fields:
                path += f".{part}"
            else:
                path += ".<other>"
                break
        entry = {"path": path, "kind": item["kind"]}
        if group in ("training", "validation") and item["kind"] == "value":
            values = item["expected"], item["actual"]
            if all(type(v) is float or (type(v) is int and abs(v) < 2**32) for v in values):
                entry["expected"], entry["actual"] = values
        groups[group].append(entry)
    return [entry for group in groups.values() for entry in group]


def exact_report_differences(expected, actual, *, limit=16):
    """Describe differing paths without weakening the caller's byte equality."""
    _difference_limit(limit)
    return [item for _, item in itertools.islice(_report_differences(expected, actual), limit)]


def exact_report_difference_summary(expected, actual, *, limit=16):
    """Count the whole comparison with separate bounded parameter/other samples.

    Counts describe mismatch events: a missing subtree is one structural event,
    not a claim about its absent leaves. Unparseable inputs have unknown totals.
    This is post-failure analysis, never a replacement for exact raw equality.
    """
    _difference_limit(limit)
    groups = {name: {"count": 0, "examples": [], "truncated": False}
              for name in ("final_parameters", "other")}
    incomplete = None
    for parts, item in _report_differences(expected, actual):
        if item["kind"] in ("invalid_json", "analysis_limit"):
            incomplete = item["kind"]
        group = groups["final_parameters" if _case_field(parts) == "final_parameters" else "other"]
        group["count"] += 1
        if len(group["examples"]) < limit:
            group["examples"].append(item)
        else:
            group["truncated"] = True
    count = sum(group["count"] for group in groups.values()) if incomplete is None else None
    if incomplete is not None:
        for group in groups.values():
            group["count"] = None
    return {"schema": "spiraltorch.synthetic_exact_difference_summary.v1",
            "raw_equal": expected == actual, "complete": incomplete is None,
            "incomplete_reason": incomplete,
            "difference_count": count, "groups": groups}


def retain_detached_failure(directory, request, expected, actuals, round_index, *, runtime_context=None):
    """Retain a single bounded synthetic comparison only at an explicit path."""
    if type(round_index) is not int or not 0 <= round_index < 4 or len(actuals) != 2:
        raise ValueError("expected one of four declared two-worker comparisons")
    payloads = {"request.json": request, "expected.json": expected,
                **{f"actual-{index}.json": raw for index, raw in enumerate(actuals)}}
    target, ids = _write_resume_payloads(Path(directory) / f"round-{round_index}", payloads,
                                         runtime_context=runtime_context)
    report = {"schema": "spiraltorch.synthetic_detached_diagnostic.v1", "round": round_index,
              "comparison": "exact_json_bytes_no_tolerance", "files": ids,
              "differences": [exact_report_differences(expected, raw) for raw in actuals],
              "difference_summaries": [exact_report_difference_summary(expected, raw) for raw in actuals]}
    with (target / "summary.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def _write_resume_payloads(directory, payloads, *, runtime_context=None):
    payloads = {name: raw.encode("utf-8") if isinstance(raw, str) else raw
                for name, raw in payloads.items()}
    if any(type(raw) is not bytes or len(raw) > 64 * 1024 * 1024 for raw in payloads.values()):
        raise ValueError("diagnostic payload must be at most 64 MiB")
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=False)
    ids = {}

    def write(name, raw):
        with (target / name).open("xb") as stream:
            stream.write(raw)
        ids[name] = "sha256:" + hashlib.sha256(raw).hexdigest()

    for name, raw in payloads.items():
        write(name, raw)
    # Querying the failing runtime can itself stall. Close the numerical files first.
    if runtime_context is not None:
        write("runtime.json", _runtime_payload(runtime_context))
    return target, ids


def _try_retain(writer, *args, **kwargs):
    """A diagnostic failure must not replace the original exception or diff."""
    try:
        writer(*args, **kwargs)
    except Exception as error:
        try:
            print("study comparison retention failed:", type(error).__name__, file=sys.stderr)
        except Exception:
            pass  # Even stderr can be closed during failure handling.


def guard_prepared_chain(directory):
    """Reserve every version before a subtest can leave a selectable mismatch.

    Storage is optional when no directory is requested. An explicit diagnostics
    run requires writable reservations before starting any prepared device work.
    """
    if not directory:
        return lambda version: nullcontext()
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or any(root.iterdir()):
        raise FileExistsError("prepared diagnostics require an empty directory")
    pending = {}
    for version in range(4, 10):
        path = root / f"version-{version}.pending"
        with path.open("xb") as stream:
            stream.write(b"prepared comparison incomplete\n")
        pending[version] = path

    @contextmanager
    def guard(version):
        marker = pending.pop(version)
        try:
            yield
        except BaseException:
            # A terminal manifest transfers responsibility to the supervisor,
            # which checks the whole archive. No manifest, no permission to run.
            def finish_if_recorded():
                target = root / f"version-{version}"
                if any((target / name).is_file() for name in ("summary.json", "interrupted.json")):
                    marker.unlink()

            _try_retain(finish_if_recorded)
            raise
        else:
            marker.unlink()

    return guard


def _record_comparison(record, matched):
    # A required recording failure must still fail an otherwise passing run.
    if record is not None:
        if matched:
            record()
        else:
            _try_retain(record)


def _detached_log_summary(expected, actual):
    # Keep total counts, but never send raw examples or arbitrary keys to CI.
    summary = exact_report_difference_summary(expected, actual, limit=1)
    return {"raw_equal": summary["raw_equal"], "difference_count": summary["difference_count"],
            "counts": {name: group["count"] for name, group in summary["groups"].items()},
            "differences": _resume_log_differences(expected, actual)}


def assert_exact_detached(directory, request, expected, actuals, round_index, *,
                          record=None, runtime_context=None):
    matched = actuals == [expected, expected]
    _record_comparison(record, matched)
    if matched:
        return
    if directory:
        _try_retain(retain_detached_failure, directory, request, expected, actuals, round_index,
                    runtime_context=runtime_context)
    differences = [_detached_log_summary(expected, raw) for raw in actuals]
    raise AssertionError(f"exact detached comparison round {round_index}: {json.dumps(differences)}")


def _write_interruption(directory, request, stage, full, first, saved, resumed, full_checkpoint):
    # Reports are host strings. Never call to_json(), advance or device discovery
    # while handling an error, even if an earlier checkpoint is missing.
    payloads = {"request.json": request}
    for label, segment in (("full", full), ("first", first), ("resumed", resumed)):
        if segment is not None:
            # run_wgpu supplies a report string, not a segment or checkpoint.
            payloads[f"{label}-report.json"] = segment if isinstance(segment, str) else segment.report_json
    if saved is not None:
        payloads["first-checkpoint.json"] = saved
    if full_checkpoint is not None:
        payloads["full-checkpoint.json"] = full_checkpoint
    _write_interrupted_payloads(directory, payloads, stage)


def _write_interrupted_payloads(directory, payloads, stage):
    target, ids = _write_resume_payloads(directory, payloads)
    # No summary.json: this is not a pair of comparable terminal states.
    with (target / "interrupted.json").open("x") as stream:
        json.dump({"schema": "spiraltorch.synthetic_resume_interruption.v1",
                   "stage": stage, "files": ids}, stream, indent=2)
        stream.write("\n")


def retain_resume_interruption(directory, request, *, stage, full, first, saved, resumed, full_checkpoint):
    if directory:
        _try_retain(_write_interruption, directory, request, stage, full, first, saved, resumed, full_checkpoint)


def retain_resume_failure(directory, request, *, full_report, first_report, resumed_report,
                          full_checkpoint, first_checkpoint, resumed_checkpoint, runtime_context=None):
    """Keep the first synthetic resume mismatch, including the restart boundary.

    Independent full and partial runs do not isolate checkpoint restoration:
    preserve their histories and optimizer states, not just final weights.
    """
    payloads = {"request.json": request, "full-report.json": full_report,
                "first-report.json": first_report, "resumed-report.json": resumed_report,
                "full-checkpoint.json": full_checkpoint, "first-checkpoint.json": first_checkpoint,
                "resumed-checkpoint.json": resumed_checkpoint}
    target, ids = _write_resume_payloads(directory, payloads, runtime_context=runtime_context)
    report = {"schema": "spiraltorch.synthetic_resume_diagnostic.v1",
              "comparison": "exact_json_bytes_no_tolerance", "files": ids,
              "report_differences": exact_report_differences(full_report, resumed_report),
              "checkpoint_differences": exact_report_differences(full_checkpoint, resumed_checkpoint)}
    with (target / "summary.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def _checkpoint_loss_history(request, first, full, resumed):
    """Offline JSON-only fallback for callers without native checkpoint handles.

    The resumed prefix is copied history, not a second observation of those steps.
    Inspect only returned checkpoint strings, never the runtime or nested models.
    """
    def require(condition):
        if not condition:
            raise ValueError("incompatible checkpoint histories")

    def decode(raw):
        require(isinstance(raw, (str, bytes)) and len(raw) <= 64 * 1024 * 1024)
        return study.decode_json(raw)

    def compare(left, right):
        result = {"compared": 0, "different": 0, "first": None}
        for a, b in itertools.zip_longest(left, right):
            require(a is not None and b is not None and a[:-1] == b[:-1])
            result["compared"] += 1
            if study.loss_bits(a[-1]) != study.loss_bits(b[-1]):
                result["different"] += 1
                if result["first"] is None:
                    revision, case, batch, _ = a
                    position = dict(revision=revision, case=case, metric="training_ce")
                    if batch is not None:
                        position.update(metric="validation_ce", batch=batch)
                    result["first"] = position
        return result

    try:
        # Detached clients may lack the verifier. Never replace the original
        # failure with an import error or a lower-precision comparison.
        module = importlib.util.spec_from_file_location(
            "byte_corpus_study", Path(__file__).with_name("byte_corpus_study.py"))
        study = importlib.util.module_from_spec(module)
        module.loader.exec_module(study)
        raw = request.encode() if isinstance(request, str) else request
        spec = decode(raw)
        digest = hashlib.sha256(raw).hexdigest()
        require(spec["schema"] in {f"spiraltorch.byte_corpus.request.v{n}" for n in range(1, 11)})
        schema = study.checkpoint_schema(spec)
        require(all(type(spec[k]) is list for k in ("cases", "train_batches", "validation_batches")))
        names = [case["name"] for case in spec["cases"]]
        require(names and all(type(n) is str and n for n in names) and len(set(names)) == len(names))
        total, batches = len(spec["train_batches"]), len(spec["validation_batches"])
        every = spec["checkpoint_every"]
        require(total and batches and type(every) is int and every > 0)
        del spec

        saved, uninterrupted, restarted = map(decode, (first, full, resumed))
        cursor = saved["completed_updates"]
        require(type(cursor) is int and 0 <= cursor <= total)
        evaluations = [i for i in range(total + 1) if i % every == 0 or i == total]
        for checkpoint, stop in ((saved, cursor), (uninterrupted, total), (restarted, total)):
            require(checkpoint["request_sha256"] == digest and checkpoint["schema"] == schema)
            require(type(checkpoint["completed_updates"]) is int and checkpoint["completed_updates"] == stop)
            require(type(checkpoint["cases"]) is list and len(checkpoint["cases"]) == len(names))
            expected = [i for i in evaluations if i <= stop]
            for case, name in zip(checkpoint["cases"], names):
                require(case["name"] == name and type(case["model_json"]) is str)
                train, valid = case["training"], case["validation"]
                require(type(train) is list and len(train) == stop)
                require(type(valid) is list and len(valid) == len(expected))
                for i, point in enumerate(train, 1):
                    require(type(point["revision"]) is int and point["revision"] == i)
                    study.loss_bits(point["ce"])
                for revision, point in zip(expected, valid):
                    require(type(point["revision"]) is int and point["revision"] == revision)
                    losses = point["batch_losses"]
                    require(type(losses) is list and len(losses) == batches)
                    for value in losses:
                        study.loss_bits(value)

        evaluation_index = {revision: i for i, revision in enumerate(evaluations)}

        def losses_at(checkpoint, revisions):
            # Training CE is observed before the update; evaluation follows it.
            cases = checkpoint["cases"]
            for revision in revisions:
                if revision:
                    for i, case in enumerate(cases):
                        yield revision, i, None, case["training"][revision - 1]["ce"]
                if revision in evaluation_index:
                    for i, case in enumerate(cases):
                        point = case["validation"][evaluation_index[revision]]
                        for batch, value in enumerate(point["batch_losses"]):
                            yield revision, i, batch, value

        prefix, suffix = range(cursor + 1), range(cursor + 1, total + 1)
        return {"status": "compared", "cursor": cursor,
                "saved_vs_full": compare(losses_at(saved, prefix), losses_at(uninterrupted, prefix)),
                "saved_vs_resumed": compare(losses_at(saved, prefix), losses_at(restarted, prefix)),
                "after_cursor": compare(losses_at(uninterrupted, suffix), losses_at(restarted, suffix)),
                "terminal_model_json_differences": sum(
                    a["model_json"] != b["model_json"] for a, b in zip(uninterrupted["cases"], restarted["cases"]))}
    except (ImportError, OSError, KeyError, TypeError, ValueError, RecursionError, OverflowError, MemoryError):
        return {"status": "unavailable"}


def assert_exact_resume(directory, request, *, full_report, first_report, resumed_report,
                        full_checkpoint, first_checkpoint, resumed_checkpoint, runtime_context=None,
                        contextual=True, resume_comparison=None):
    """Fail either exact comparison, whether or not retention is enabled."""
    if full_report == resumed_report and full_checkpoint == resumed_checkpoint:
        return
    if directory:
        _try_retain(retain_resume_failure, directory, request, full_report=full_report,
                    first_report=first_report, resumed_report=resumed_report,
                    full_checkpoint=full_checkpoint, first_checkpoint=first_checkpoint,
                    resumed_checkpoint=resumed_checkpoint, runtime_context=runtime_context)
    # Inspect existing CPU handles only after attempting to retain the originals.
    # A rejected native record must not be reinterpreted by the offline reader.
    note = None
    if resume_comparison is None:
        history = _checkpoint_loss_history(request, first_checkpoint, full_checkpoint, resumed_checkpoint)
    else:
        try:
            comparison = json.loads(resume_comparison(), object_pairs_hook=_unique_object,
                                    parse_float=_finite_float, parse_constant=_reject_constant)
            if comparison["schema"] != "spiraltorch.byte_corpus.resume_comparison.v1":
                raise ValueError("unexpected resume comparison")
            history = comparison["checkpoint_loss_history"]
            terminal = comparison["terminal"]
            saved = comparison.get("saved_vs_resumed_terminal")
            # At a terminal cursor the saved model can disagree even when
            # the two complete runs agree. Keep the ordinary note otherwise.
            if saved is not None:
                terminal = {"terminal": terminal, "saved_vs_resumed_terminal": saved}
            note = json.dumps(terminal, allow_nan=False)
        except Exception:
            history = {"status": "unavailable"}
            note = "Checkpoint comparison unavailable; the exact resume check still failed."
    label = "contextual-mixture" if contextual else "baseline"
    error = AssertionError(f"exact {label} resume comparison: " + json.dumps({
        "reports": _resume_log_differences(full_report, resumed_report),
        "checkpoints": _resume_log_differences(full_checkpoint, resumed_checkpoint),
        "checkpoint_loss_history": history,
    }))
    if note is not None and hasattr(error, "add_note"):
        error.add_note(note)
    raise error


def retain_run_resume_failure(directory, request, full_report, resumed_report, *,
                              boundaries, runtime_context=None):
    """Strict writer for an uninterrupted/resumed mismatch, never a new run."""
    payloads = {"request.json": request, "full-report.json": full_report,
                "resumed-report.json": resumed_report}
    names = ("first-report.json", "first-checkpoint.json", "resumed-checkpoint.json")
    missing = object()
    try:
        # A later serialization failure must not discard earlier host results.
        for name, raw in itertools.zip_longest(names, boundaries(), fillvalue=missing):
            if name is missing or raw is missing:
                raise ValueError("expected three resume boundaries")
            payloads[name] = raw
    except KeyboardInterrupt:
        # A storage failure must not turn cancellation into a comparison error.
        _try_retain(_write_interrupted_payloads, directory, payloads, "collect_run_boundaries")
        raise
    except Exception:
        _write_interrupted_payloads(directory, payloads, "collect_run_boundaries")
        raise
    target, ids = _write_resume_payloads(directory, payloads, runtime_context=runtime_context)
    report = {"schema": "spiraltorch.synthetic_run_resume_diagnostic.v1", "files": ids,
              "comparison": "exact_report_bytes_no_tolerance",
              "report_differences": exact_report_differences(full_report, resumed_report),
              "full_checkpoint": "not_returned_by_run_api"}
    with (target / "summary.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def check_resume_reports(full_report, resumed_report):
    """Keep a known report mismatch primary even when a later host conversion fails."""
    if full_report != resumed_report:
        raise AssertionError("exact uninterrupted/resumed study comparison: " + json.dumps(
            _resume_log_differences(full_report, resumed_report))) from None


def assert_exact_run_resume(directory, request, full_report, resumed_report, *,
                            boundaries, record=None, runtime_context=None):
    """Compare the uninterrupted API without replacing it by checkpoint capture.

    `run_wgpu` deliberately returns no checkpoint. Collect only the already
    available partial/resumed boundaries, lazily after an actual mismatch.
    """
    matched = full_report == resumed_report
    _record_comparison(record, matched)
    if matched:
        return
    if directory:
        _try_retain(retain_run_resume_failure, directory, request, full_report, resumed_report,
                    boundaries=boundaries, runtime_context=runtime_context)
    check_resume_reports(full_report, resumed_report)
