#!/usr/bin/env python3
"""Orchestration tests use synthetic records and mocked Rust commands, not a GPU."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "boundary", Path(__file__).with_name("run_byte_study_boundary.py"))
API = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(API)
SOURCE_IDENTITY = API.source_identity


def encoded(value):
    return json.dumps(value, sort_keys=True).encode()


def fixture(root, version=6, *, differing=True):
    """Envelope fixture only; the real Rust CLI owns model/checkpoint validation."""
    folder = root / f"version-{version}"
    folder.mkdir(parents=True)
    names = ["first", "second"]
    request = {"schema": f"spiraltorch.byte_corpus.request.v{version}",
               "train_batches": [[], []], "cases": [{"name": name} for name in names]}
    raw = encoded(request)
    identity = API.digest(raw)
    full = {"schema": f"spiraltorch.byte_corpus.result.v{version}", "request_sha256": identity,
            "cases": [{"name": name, "training": [1.0, 2.0]} for name in names]}
    resumed = json.loads(json.dumps(full))
    if differing:
        resumed["cases"][1]["training"][1] = 3.0
    first = {"request_sha256": identity, "completed_updates": 1,
             "cases": [{"name": name} for name in names]}
    payloads = {"request.json": raw, "first-checkpoint.json": encoded(first),
                "full-report.json": encoded(full), "resumed-report.json": encoded(resumed),
                "first-report.json": b"{}", "resumed-checkpoint.json": b"{}",
                "runtime.json": b'{"synthetic":true}'}
    for name, value in payloads.items():
        (folder / name).write_bytes(value)
    manifest = {"schema": "spiraltorch.synthetic_run_resume_diagnostic.v1",
                "comparison": "exact_report_bytes_no_tolerance",
                "files": {name: "sha256:" + API.digest(raw) for name, raw in payloads.items()}}
    (folder / "summary.json").write_bytes(encoded(manifest))
    return folder


def rewrite(folder, name, mutate):
    value = json.loads((folder / name).read_bytes())
    mutate(value)
    raw = encoded(value)
    (folder / name).write_bytes(raw)
    manifest = json.loads((folder / "summary.json").read_bytes())
    manifest["files"][name] = "sha256:" + API.digest(raw)
    (folder / "summary.json").write_bytes(encoded(manifest))


def interrupted_fixture(folder, stage="run_full", *, checkpoint=b"not a restored model"):
    from byte_study_diagnostics import _write_interrupted_payloads
    payloads = {"request.json": b"{}", "first-report.json": b"{}",
                "first-checkpoint.json": checkpoint}
    if stage != "restore":
        payloads["resumed-report.json"] = b"{}"
    if stage == "collect_run_boundaries":
        payloads["full-report.json"] = b"{}"
    _write_interrupted_payloads(folder, payloads, stage)


class Selection(unittest.TestCase):
    def test_reserved_chain_allows_complete_comparisons_and_preserves_interruptions(self):
        from byte_study_diagnostics import guard_prepared_chain

        for outcome in ("clean", "comparison", "interrupted"):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "prepared"
                guard = guard_prepared_chain(root)
                self.assertEqual({p.name for p in root.iterdir()},
                                 {f"version-{v}.pending" for v in API.VERSIONS})
                for version in API.VERSIONS:
                    with self.assertRaisesRegex(ValueError, "prepared comparison incomplete"):
                        API.select(root)
                    if version == 4 and outcome != "clean":
                        with self.assertRaisesRegex(AssertionError, "comparison"), guard(version):
                            fixture(root, version)
                            raise AssertionError("comparison")
                    elif version == 9 and outcome == "interrupted":
                        with self.assertRaisesRegex(RuntimeError, "rejected"), guard(version):
                            interrupted_fixture(root / "version-9")
                            raise RuntimeError("rejected")
                    else:
                        with guard(version):
                            pass
                self.assertEqual(list(root.glob("*.pending")), [])
                if outcome == "interrupted":
                    with self.assertRaises(API.PreparedInterruption):
                        API.select(root)
                elif outcome == "comparison":
                    self.assertEqual(API.select(root)[0]["version"], 4)
                else:
                    self.assertEqual(API.select(root), (None, "no_prepared_failure"))

    def test_reservations_cannot_overwrite_evidence_or_hide_the_primary_error(self):
        from byte_study_diagnostics import guard_prepared_chain

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "prepared"
            with mock.patch.object(Path, "mkdir") as mkdir:
                with guard_prepared_chain(None)(4), guard_prepared_chain("")(4):
                    mkdir.assert_not_called()
            guard = guard_prepared_chain(root)
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            with self.assertRaises(FileExistsError):
                guard_prepared_chain(root)
            self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, before)
            problem = AssertionError("original")
            with mock.patch.object(Path, "unlink", side_effect=OSError("private")), \
                    mock.patch("sys.stderr"), self.assertRaises(AssertionError) as caught, guard(4):
                fixture(root, 4)
                raise problem
            self.assertIs(caught.exception, problem)
            self.assertTrue((root / "version-4.pending").is_file())
            with self.assertRaisesRegex(ValueError, "prepared comparison incomplete"):
                API.select(root)

    def test_interrupt_after_manifest_preserves_specific_interruption_evidence(self):
        from byte_study_diagnostics import guard_prepared_chain

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            guard = guard_prepared_chain(root)
            for version in API.VERSIONS[:-1]:
                with guard(version):
                    pass
            problem = KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt) as caught, guard(9):
                interrupted_fixture(root / "version-9", stage="restore")
                raise problem
            self.assertIs(caught.exception, problem)
            with self.assertRaises(API.PreparedInterruption) as retained:
                API.select(root)
            self.assertEqual(retained.exception.reported_stage, "restore")

    def test_explicit_reservation_failure_stops_before_entering_a_comparison(self):
        from byte_study_diagnostics import guard_prepared_chain

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            device = mock.Mock()
            with mock.patch.object(Path, "open", side_effect=PermissionError("read-only")):
                with self.assertRaises(PermissionError), guard_prepared_chain(root)(4):
                    device()
            device.assert_not_called()
            self.assertEqual(API.select(root), (None, "no_prepared_failure"))

    def test_every_partial_stage_is_failure_evidence_only(self):
        from byte_study_diagnostics import _write_interrupted_payloads
        prefix = ("request.json", "first-report.json", "first-checkpoint.json", "resumed-report.json")
        for stage, names in (
                ("advance_first", prefix[:1]), ("retain_first", prefix[:2]), ("encode_first", prefix[:2]),
                ("restore", prefix[:3]), ("advance_resumed", prefix[:3]), ("retain_resumed", prefix),
                ("run_full", prefix), *(("collect_run_boundaries", API.FILES[:n]) for n in range(3, 7))):
            with self.subTest(stage=stage, names=names), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_interrupted_payloads(root / "version-8", {n: b"{}" for n in names}, stage)
                with self.assertRaises(API.PreparedInterruption) as error:
                    API.select(root)
                self.assertEqual(error.exception.reported_stage, stage)

    def test_repinned_interruption_never_validates_payloads(self):
        for stage in ("restore", "run_full", "collect_run_boundaries"):
            for checkpoint in (b"{}", b'{"request_sha256":"foreign"}', "{}".encode("utf-16")):
                with self.subTest(stage=stage, raw=checkpoint), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    interrupted_fixture(root / "version-9", stage, checkpoint=checkpoint)
                    with self.assertRaises(API.PreparedInterruption) as error:
                        API.select(root)
                    self.assertEqual(error.exception.reported_stage, stage)

    def test_malformed_interruption_is_never_a_valid_nonselection(self):
        from byte_study_diagnostics import retain_resume_interruption
        for fault in ("summary", "digest", "encoding", "stage", "extra", "symlink"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "failures"
                folder = root / "version-9"
                retain_resume_interruption(folder, b"{}", stage="run_full" if fault == "stage" else "advance_first",
                                           full=None, first=None, saved=None, resumed=None, full_checkpoint=None)
                if fault == "summary":
                    (folder / "summary.json").write_bytes(b"{}")
                if fault == "extra":
                    (folder / "extra").write_bytes(b"{}")
                if fault == "digest":
                    (folder / "request.json").write_bytes(b"{} ")
                if fault == "encoding":
                    manifest = folder / "interrupted.json"
                    manifest.write_bytes(manifest.read_text().encode("utf-16"))
                if fault == "symlink":
                    request = folder / "request.json"
                    outside = request.rename(Path(tmp) / "outside")
                    request.symlink_to(outside)
                with self.assertRaises(OSError if fault == "symlink" else ValueError) as error:
                    API.select(root)
                self.assertNotIsInstance(error.exception, API.PreparedInterruption)

    def test_selects_first_retained_version_then_first_differing_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, 9)
            fixture(root, 6)
            chosen, reason = API.select(root)
            self.assertIsNone(reason)
            self.assertEqual((chosen["version"], chosen["case_index"], chosen["case"]),
                             (6, 1, "second"))

    def test_does_not_hunt_later_failures_after_serialization_only_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = fixture(root, 6, differing=False)
            raw = b"\n" + (folder / "resumed-report.json").read_bytes() + b"\n"
            (folder / "resumed-report.json").write_bytes(raw)
            manifest = json.loads((folder / "summary.json").read_bytes())
            manifest["files"]["resumed-report.json"] = "sha256:" + API.digest(raw)
            (folder / "summary.json").write_bytes(encoded(manifest))
            fixture(root, 9)
            chosen, reason = API.select(root)
            self.assertIsNone(chosen)
            self.assertEqual(reason, "no_canonical_case_difference_in_first_failure")

    def test_case_selection_does_not_conflate_booleans_integers_floats_or_signed_zero(self):
        for left, right in ((True, 1), (1, 1.0), (0.0, -0.0)):
            with self.subTest(left=left, right=right), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = fixture(root)
                rewrite(folder, "full-report.json",
                        lambda v: v["cases"][0].update(training=[left]))
                rewrite(folder, "resumed-report.json",
                        lambda v: v["cases"][0].update(training=[right]))
                selected, _ = API.select(root)
                self.assertEqual(selected["case_index"], 0)

    def test_hash_corruption_and_unknown_paths_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = fixture(root)
            (folder / "full-report.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "digest differs"):
                API.select(root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = fixture(root)
            manifest = json.loads((folder / "summary.json").read_bytes())
            manifest["files"]["../outside.json"] = "sha256:bad"
            (folder / "summary.json").write_bytes(encoded(manifest))
            with self.assertRaises(ValueError):
                API.select(root)

    def test_foreign_identity_order_or_cursor_is_rejected(self):
        variants = [
            ("first-checkpoint.json", lambda v: v.update(completed_updates=True)),
            ("first-checkpoint.json", lambda v: v.update(completed_updates=2)),
            ("first-checkpoint.json", lambda v: v.update(request_sha256="other")),
            ("full-report.json", lambda v: v.update(request_sha256="other")),
            ("resumed-report.json", lambda v: v["cases"].reverse()),
        ]
        for name, change in variants:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = fixture(root)
                rewrite(folder, name, change)
                with self.assertRaises(ValueError):
                    API.select(root)

    def test_links_nonregular_files_and_oversize_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real"
            fixture(real)
            alias = root / "alias"
            alias.symlink_to(real, target_is_directory=True)
            with self.assertRaises(ValueError):
                API.select(alias)
            with self.assertRaises(ValueError):
                API.read(real)
            pipe = root / "pipe"
            os.mkfifo(pipe)
            with self.assertRaises(ValueError):
                API.read(pipe)
            source = real / "version-6" / "request.json"
            alias.unlink()
            alias.symlink_to(source)
            with self.assertRaises(OSError):
                API.read(alias)
            with self.assertRaises(ValueError):
                API.read(source, 1)

    def test_strict_json_rejects_duplicate_members_and_nonfinite_values(self):
        for raw in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}', b'{"a":1e999}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                API.decode(raw)


class Supervision(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.failures = self.root / "failures"
        self.folder = fixture(self.failures)
        self.output = self.root / "out"
        self.executable = self.root / "target/release/examples" / API.EXAMPLE
        self.executable.parent.mkdir(parents=True)
        self.executable.write_bytes(b"mock executable; never launched")
        self.calls = []
        patch = mock.patch.object(API, "ROOT", self.root)
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(API, "source_identity", return_value={"mock": True})
        patch.start()
        self.addCleanup(patch.stop)

    def runner(self, command, *, stdout, timeout, cwd):
        self.calls.append((command, timeout))
        if command[0] == "git":
            stdout.write(b"0123456789012345678901234567890123456789\n")
        elif command[0] == "rustc":
            stdout.write(b"rustc synthetic metadata, not a real build\n")
        elif command[0] == "cargo":
            self.assertIn("--locked", command)
            self.assertIn("--target-dir", command)
            stdout.write(encoded({"reason": "compiler-artifact",
                                  "target": {"name": API.EXAMPLE, "kind": ["example"]},
                                  "executable": str(self.executable)}) + b"\n")
        else:
            attempt = Path(command[-1])
            attempt.mkdir()
            chosen, _ = API.select(self.failures)
            API.save(attempt / "invocation.json", {
                "schema": "spiraltorch.byte_boundary_invocation.v1",
                "request_sha256": chosen["request_sha256"], "case": chosen["case"],
                "requested_capture_after_update": 1, "all_cases_requested": True,
                "boundary_read_policy": "after_run_returns",
                "executable_sha256": API.digest(self.executable.read_bytes())})
            (attempt / "request.json").write_bytes(chosen["payloads"]["request.json"])
            (attempt / "reference-first-checkpoint.json").write_bytes(
                chosen["payloads"]["first-checkpoint.json"])
            (attempt / "observed-boundary.json").write_bytes(b"{}")
            (attempt / "reference-boundary.json").write_bytes(b"{}")
            API.save(attempt / "runtime.json", {"adapter": "mock adapter, not GPU evidence"})
            API.save(attempt / "run-outcome.json", {
                "status": "completed", "all_cases_completed": True, "report": chosen["resumed"]})
            API.save(attempt / "summary.json", {
                "schema": "spiraltorch.byte_boundary_probe.v1",
                "release_ready": False, "boundary_equal_to_reference": True,
                "observed_boundary_sha256": API.digest(b"{}"),
                "reference_boundary_sha256": API.digest(b"{}"),
                "run_error": None, "boundary_error": None})
        return subprocess.CompletedProcess(command, 0)

    def run_probe(self, runner=None):
        with mock.patch.object(API, "owned_run", side_effect=runner or self.runner):
            return API.supervise(self.failures, self.output, 41, 17)

    def test_one_build_one_probe_with_preserved_originals_and_no_release_claim(self):
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        self.assertEqual(self.run_probe(), 0)
        self.assertEqual([seconds for _, seconds in self.calls], [41, 17])
        self.assertEqual(len(self.calls), 2)
        result = json.loads((self.output / "result.json").read_bytes())
        self.assertEqual(result["status"], "observed")
        self.assertIs(result["release_ready"], False)
        comparisons = result["observation"]["selected_case"]
        self.assertEqual(comparisons["vs_original_resumed"], [])
        self.assertNotEqual(comparisons["vs_original_failed_full"], [])
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.iterdir()})
        for name, raw in before.items():
            self.assertEqual((self.output / "original" / name).read_bytes(), raw)
        with self.assertRaises(FileExistsError):
            self.run_probe()
        self.assertEqual(len(self.calls), 2)

    def test_missing_failure_does_not_build(self):
        with mock.patch.object(API, "owned_run") as run:
            code = API.supervise(self.root / "absent", self.output)
        self.assertEqual(code, 0)
        run.assert_not_called()
        self.assertEqual(json.loads((self.output / "result.json").read_bytes())["status"],
                         "not_selected")

    def test_first_interruption_never_launches_or_falls_through_to_a_later_mismatch(self):
        # setUp already supplied a real comparison mismatch at version 6.
        original = self.failures / "version-4"
        interrupted_fixture(original)
        before = {p.name: p.read_bytes() for p in original.iterdir()}
        with mock.patch.object(API, "owned_run") as run:
            self.assertEqual(API.supervise(self.failures, self.output), 2)
        run.assert_not_called()
        result = json.loads((self.output / "result.json").read_bytes())
        self.assertEqual(result["status"], "source_interrupted")
        self.assertEqual(result["source_directory"], "version-4")
        self.assertEqual(result["reported_stage"], "run_full")
        self.assertEqual(result["manifest_sha256"], API.digest(before["interrupted.json"]))
        self.assertIs(result["payloads_validated"], False)
        self.assertIs(result["release_ready"], False)
        self.assertEqual(before, {p.name: p.read_bytes() for p in original.iterdir()})
        self.assertFalse((self.output / "original").exists())
        self.assertFalse((original / "summary.json").exists())

    def test_later_interruption_blocks_an_earlier_comparison_or_nonselection(self):
        for differing in (True, False):
            with self.subTest(differing=differing):
                root = self.root / str(differing)
                fixture(root, version=4, differing=differing)
                interrupted_fixture(root / "version-9", stage="restore")
                output = self.root / f"result-{differing}"
                with mock.patch.object(API, "owned_run") as run:
                    self.assertEqual(API.supervise(root, output), 2)
                run.assert_not_called()
                result = json.loads((output / "result.json").read_bytes())
                self.assertEqual(result["status"], "source_interrupted")
                self.assertEqual(result["source_directory"], "version-9")
                self.assertIs(result["payloads_validated"], False)

    def test_death_between_interruption_manifest_and_marker_removal(self):
        from byte_study_diagnostics import guard_prepared_chain

        root = self.root / "terminated"
        guard_prepared_chain(root)
        fixture(root, version=4)
        interrupted_fixture(root / "version-9", stage="restore")
        # No context manager unwinds, just as on forced process termination.
        original = (root / "version-9" / "interrupted.json").read_bytes()
        with mock.patch.object(API, "owned_run") as run:
            self.assertEqual(API.supervise(root, self.output), 2)
        run.assert_not_called()
        result = json.loads((self.output / "result.json").read_bytes())
        self.assertEqual(result["status"], "source_interrupted")
        self.assertEqual(result["source_directory"], "version-9")
        self.assertEqual(result["reported_stage"], "restore")
        self.assertEqual(result["manifest_sha256"], API.digest(original))
        self.assertTrue((root / "version-9.pending").exists())

    def test_death_after_comparison_checks_bytes_but_never_authorizes_a_probe(self):
        from byte_study_diagnostics import guard_prepared_chain

        for outcome in ("serialization", "difference", "corrupt", "earlier"):
            with self.subTest(outcome=outcome):
                root = self.root / outcome
                guard = guard_prepared_chain(root)
                for version in API.VERSIONS[:-1]:
                    with guard(version):
                        pass
                if outcome == "earlier":
                    fixture(root, version=4)
                folder = fixture(root, version=9, differing=outcome == "difference")
                if outcome == "serialization":
                    report = folder / "resumed-report.json"
                    report.write_bytes(report.read_bytes() + b"\n")
                    summary = folder / "summary.json"
                    manifest = json.loads(summary.read_bytes())
                    manifest["files"][report.name] = "sha256:" + API.digest(report.read_bytes())
                    summary.write_bytes(encoded(manifest))
                if outcome == "corrupt":
                    (folder / "request.json").write_bytes(b"corrupt")
                output = self.root / f"{outcome}-attempt"
                with mock.patch.object(API, "owned_run") as run:
                    code = API.supervise(root, output)
                run.assert_not_called()
                record = json.loads((output / "result.json").read_bytes())
                self.assertTrue((root / "version-9.pending").is_file())
                if outcome == "serialization":
                    self.assertEqual(code, 0)
                    self.assertEqual(record["status"], "not_selected")
                    self.assertEqual(record["reason"], "no_canonical_case_difference_in_first_failure")
                else:
                    self.assertEqual(code, 2)
                    self.assertIn("digest differs" if outcome == "corrupt" else "incomplete",
                                  record["error"])

    def test_keyboard_interrupt_retains_returned_boundaries_when_storage_is_available(self):
        from test_byte_study_diagnostics import API as diagnostics, study_method

        root = self.root / "writable"
        guard = diagnostics["guard_prepared_chain"](root)
        for version in API.VERSIONS[:-1]:
            with guard(version):
                pass
        problem = KeyboardInterrupt()
        study, first, resumed = mock.Mock(), mock.Mock(), mock.Mock()
        first.report_json, resumed.report_json = '{"a":1}', '{"a":2}'
        first.checkpoint.to_json.return_value = '{"cursor":1}'
        study.advance_wgpu.side_effect = [first, resumed]
        study.run_wgpu.side_effect = problem
        ns = dict(diagnostics, os=os, retain_segment=mock.Mock())
        exec(study_method("prepared_pair"), ns)
        env = {"SPIRALTORCH_PREPARED_STUDY_DIAGNOSTICS": str(root)}
        with mock.patch.dict(os.environ, env), self.assertRaises(KeyboardInterrupt) as caught, guard(9):
            ns["prepared_pair"](self, 9, b"{}", study)
        self.assertIs(caught.exception, problem)
        self.assertEqual(study.advance_wgpu.call_count, 2)
        study.run_wgpu.assert_called_once_with()
        first.checkpoint.to_json.assert_called_once_with()
        resumed.checkpoint.to_json.assert_not_called()
        folder = root / "version-9"
        expected = {"request.json": b"{}", "first-report.json": b'{"a":1}',
                    "first-checkpoint.json": b'{"cursor":1}', "resumed-report.json": b'{"a":2}'}
        self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()
                          if p.name != "interrupted.json"}, expected)
        with mock.patch.object(API, "owned_run") as run:
            self.assertEqual(API.supervise(root, self.output), 2)
        run.assert_not_called()
        result = json.loads((self.output / "result.json").read_bytes())
        self.assertEqual(result["status"], "source_interrupted")
        self.assertEqual(result["reported_stage"], "run_full")

    def test_interrupted_boundary_collection_never_repeats_a_conversion(self):
        from byte_study_diagnostics import assert_exact_run_resume, guard_prepared_chain

        for writable in (True, False):
            with self.subTest(writable=writable):
                root = self.root / f"collect-{writable}"
                guard = guard_prepared_chain(root)
                for version in API.VERSIONS[:-1]:
                    with guard(version):
                        pass
                problem = KeyboardInterrupt()
                calls = []

                def boundaries():
                    calls.append("first")
                    yield b'{"a":1}'
                    calls.append("saved")
                    yield b'{"cursor":1}'
                    raise problem

                folder = root / "version-9"
                if not writable:
                    folder.write_bytes(b"untouched")
                runtime = mock.Mock()
                with mock.patch("sys.stderr"), self.assertRaises(KeyboardInterrupt) as caught, guard(9):
                    assert_exact_run_resume(folder, b"{}", '{"a":2}', '{"a":3}',
                                            boundaries=boundaries, runtime_context=runtime)
                self.assertIs(caught.exception, problem)
                self.assertEqual(calls, ["first", "saved"])
                runtime.assert_not_called()
                if writable:
                    expected = {"request.json": b"{}", "full-report.json": b'{"a":2}',
                                "resumed-report.json": b'{"a":3}', "first-report.json": b'{"a":1}',
                                "first-checkpoint.json": b'{"cursor":1}'}
                    self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()
                                      if p.name != "interrupted.json"}, expected)
                    with self.assertRaises(API.PreparedInterruption) as retained:
                        API.select(root)
                    self.assertEqual(retained.exception.reported_stage, "collect_run_boundaries")
                else:
                    self.assertEqual(folder.read_bytes(), b"untouched")
                    self.assertTrue((root / "version-9.pending").exists())
                    with self.assertRaises(ValueError):
                        API.select(root)

    def test_prepared_chain_without_a_final_archive_cannot_replay_an_earlier_version(self):
        from test_byte_study_diagnostics import API as diagnostics, study_method

        # Exercise the real unittest subtest control flow, replacing the device
        # and the numerical contents of the first mismatch with synthetic data.
        for failure in ("keyboard", "storage"):
            with self.subTest(failure=failure):
                root = self.root / failure
                env = {"SPIRALTORCH_PREPARED_STUDY_DIAGNOSTICS": str(root)}
                st, study, protocol = mock.Mock(), mock.Mock(), mock.Mock()
                protocol.decode_json.side_effect = json.loads
                protocol.encoded.side_effect = encoded
                controls = [mock.Mock(request_json=encoded({
                    "schema": f"spiraltorch.byte_corpus.request.v{v}"})) for v in range(4, 9)]
                st.nn.ByteCorpusBiasCalibration.from_json.return_value.prepare_wgpu.side_effect = controls[:2]
                st.nn.ByteCorpusHeadwiseControls.from_json.return_value.prepare_wgpu.return_value = controls[2]
                st.nn.ByteCorpusMixtureControls.from_json.return_value.prepare_wgpu.return_value = controls[3]
                st.nn.ByteCorpusQueryMixtureControls.from_json.return_value.prepare.return_value = controls[4]
                st.nn.ByteCorpusStudy.from_json.return_value = study
                study.advance_wgpu.return_value.report_json = "{}"
                study.advance_wgpu.return_value.checkpoint.to_json.return_value = "{}"
                problem = KeyboardInterrupt() if failure == "keyboard" else RuntimeError("original")
                study.run_wgpu.side_effect = problem
                ns = dict(diagnostics, os=os, st=st, protocol=protocol, two_head_source=lambda: b"{}",
                          retain=mock.Mock(), retain_segment=mock.Mock(), optimizer_request=lambda _: {})
                name = "test_preparation_chain_uses_one_shared_runner"
                exec(study_method(name), ns)
                exec(study_method("prepared_pair"), ns)
                case = unittest.TestCase()
                versions = []

                def pair(version, raw, client):
                    versions.append(version)
                    if version == 4:
                        fixture(root, version)
                        raise AssertionError("v4 mismatch")
                    if version == 9:
                        return ns["prepared_pair"](case, version, raw, client)
                    return mock.Mock()

                case.prepared_pair = pair
                case.check_fresh_case_inference = mock.Mock()
                case.runTest = lambda: ns[name](case)
                result = unittest.TestResult()
                with mock.patch.dict(os.environ, env), mock.patch.dict(
                        ns["retain_resume_interruption"].__globals__,
                        _write_resume_payloads=mock.Mock(side_effect=OSError("no space"))), \
                        mock.patch("sys.stderr"):
                    if failure == "keyboard":
                        with self.assertRaises(KeyboardInterrupt) as caught:
                            case.run(result)
                        self.assertIs(caught.exception, problem)
                    else:
                        case.run(result)
                        self.assertEqual(len(result.errors), 1)
                        self.assertIn("RuntimeError: original", result.errors[0][1])
                self.assertEqual(len(result.failures), 1)
                self.assertIn("v4 mismatch", result.failures[0][1])
                self.assertEqual(versions, list(API.VERSIONS))
                study.run_wgpu.assert_called_once_with()
                self.assertTrue((root / "version-4" / "summary.json").is_file())
                self.assertFalse((root / "version-9").exists())
                self.assertEqual([p.name for p in root.glob("*.pending")], ["version-9.pending"])
                output = self.root / f"{failure}-attempt"
                with mock.patch.object(API, "owned_run") as run:
                    code = API.supervise(root, output)
                run.assert_not_called()
                self.assertEqual(code, 2)
                self.assertFalse((output / "selection.json").exists())
                result = json.loads((output / "result.json").read_bytes())
                self.assertEqual(result["status"], "error")
                self.assertIn("prepared comparison incomplete", result["error"])

    def test_later_unfinished_archive_without_manifest_also_blocks_the_probe(self):
        (self.failures / "version-7").mkdir()
        with mock.patch.object(API, "owned_run") as run:
            self.assertEqual(API.supervise(self.failures, self.output), 2)
        run.assert_not_called()
        self.assertEqual(json.loads((self.output / "result.json").read_bytes())["status"], "error")

    def test_later_incomplete_comparison_cannot_authorize_an_earlier_probe(self):
        for fault in ("interruption", "truncated", "missing", "extra", "modified"):
            with self.subTest(fault=fault):
                root = self.root / fault
                fixture(root, version=4)
                folder = fixture(root, version=9)
                if fault == "interruption":
                    (folder / "summary.json").write_bytes(encoded({
                        "schema": "spiraltorch.synthetic_resume_interruption.v1", "stage": "restore", "files": {}}))
                elif fault == "truncated":
                    (folder / "summary.json").write_bytes(b"{")
                elif fault == "missing":
                    (folder / "first-report.json").unlink()
                elif fault == "extra":
                    (folder / "extra").write_bytes(b"{}")
                else:
                    (folder / "first-checkpoint.json").write_bytes(b"{}")
                output = self.root / f"result-{fault}"
                with mock.patch.object(API, "owned_run") as run:
                    self.assertEqual(API.supervise(root, output), 2)
                run.assert_not_called()
                self.assertEqual(json.loads((output / "result.json").read_bytes())["status"], "error")

    def test_build_failure_prevents_probe(self):
        with mock.patch.object(API, "owned_run", return_value=subprocess.CompletedProcess([], 1)) as run:
            self.assertEqual(API.supervise(self.failures, self.output), 1)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(json.loads((self.output / "result.json").read_bytes())["status"],
                         "build_failed")

    def test_metadata_commands_have_owned_deadlines_and_timeout_stops_before_build(self):
        for timed_out in ("git", "rustc"):
            with self.subTest(stage=timed_out):
                self.output = self.root / f"metadata-{timed_out}"
                self.calls.clear()
                def timeout(command, **kwargs):
                    completed = self.runner(command, **kwargs)
                    if command[0] == timed_out:
                        raise subprocess.TimeoutExpired(command, 10)
                    return completed
                with mock.patch.object(API, "source_identity", side_effect=SOURCE_IDENTITY):
                    self.assertEqual(self.run_probe(timeout), 2)
                self.assertTrue(all(seconds == 10 for _, seconds in self.calls))
                self.assertNotIn("cargo", [command[0] for command, _ in self.calls])
                terminal = json.loads((self.output / f"source-{timed_out}-terminal.json").read_bytes())
                self.assertEqual(terminal["status"], "timeout")
                self.assertFalse((self.output / "probe-start.json").exists())

    def test_build_timeout_prevents_probe(self):
        def timeout(command, **kwargs):
            self.calls.append((command, kwargs["timeout"]))
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        self.assertEqual(self.run_probe(timeout), 2)
        self.assertEqual(len(self.calls), 1)
        terminal = json.loads((self.output / "build-terminal.json").read_bytes())
        self.assertEqual((terminal["status"], terminal["timeout_seconds"]), ("timeout", 41))
        self.assertFalse((self.output / "probe-start.json").exists())

    def test_launch_failure_is_retained_without_retry(self):
        for stage in ("build", "probe"):
            with self.subTest(stage=stage):
                self.output = self.root / f"launch-{stage}"
                self.calls.clear()
                def fail(command, **kwargs):
                    if (command[0] == "cargo") == (stage == "build"):
                        self.calls.append((command, kwargs["timeout"]))
                        raise OSError("injected launch failure")
                    return self.runner(command, **kwargs)
                self.assertEqual(self.run_probe(fail), 2)
                self.assertEqual(len(self.calls), 1 if stage == "build" else 2)
                terminal = json.loads((self.output / f"{stage}-terminal.json").read_bytes())
                self.assertEqual(terminal["error_type"], "OSError")
                self.assertTrue((self.output / "original/full-report.json").is_file())

    def test_missing_cargo_artifact_never_uses_a_stale_executable(self):
        with mock.patch.object(API, "owned_run", return_value=subprocess.CompletedProcess([], 0)) as run:
            self.assertEqual(API.supervise(self.failures, self.output), 2)
        self.assertEqual(run.call_count, 1)
        self.assertTrue(self.executable.is_file())

    def test_timeout_retains_primary_outcome_and_terminal_without_retry(self):
        def timeout(command, **kwargs):
            completed = self.runner(command, **kwargs)
            if command[0] != "cargo":
                raise subprocess.TimeoutExpired(command, 17)
            return completed
        self.assertEqual(self.run_probe(timeout), 2)
        self.assertEqual(len(self.calls), 2)
        self.assertTrue((self.output / "attempt/run-outcome.json").is_file())
        terminal = json.loads((self.output / "probe-terminal.json").read_bytes())
        self.assertEqual(terminal["status"], "timeout")
        self.assertEqual(json.loads((self.output / "result.json").read_bytes())["status"], "timeout")

    def test_nonzero_probe_exit_is_preserved(self):
        def failed(command, **kwargs):
            completed = self.runner(command, **kwargs)
            if command[0] != "cargo":
                completed.returncode = 1
            return completed
        self.assertEqual(self.run_probe(failed), 1)
        self.assertEqual(json.loads((self.output / "result.json").read_bytes())["probe_returncode"], 1)
        self.assertEqual(len(self.calls), 2)

    def test_readback_failure_preserves_completed_report_and_nonzero_exit(self):
        def failed_read(command, **kwargs):
            completed = self.runner(command, **kwargs)
            if command[0] != "cargo":
                attempt = Path(command[-1])
                path = attempt / "summary.json"
                value = json.loads(path.read_bytes())
                value.update(boundary_error="readback failed", boundary_equal_to_reference=None,
                             observed_boundary_sha256=None)
                path.write_bytes(encoded(value))
                (attempt / "observed-boundary.json").unlink()
                completed.returncode = 1
            return completed
        self.assertEqual(self.run_probe(failed_read), 1)
        result = json.loads((self.output / "result.json").read_bytes())
        self.assertEqual(result["status"], "probe_failed_with_evidence")
        self.assertEqual(result["observation"]["boundary"]["boundary_error"], "readback failed")
        self.assertIn("selected_case", result["observation"])
        self.assertEqual(len(self.calls), 2)

    def test_rust_study_error_with_valid_boundary_remains_a_failed_probe(self):
        def failed_study(command, **kwargs):
            completed = self.runner(command, **kwargs)
            if command[0] != "cargo":
                attempt = Path(command[-1])
                (attempt / "run-outcome.json").write_bytes(encoded({
                    "status": "error", "all_cases_completed": False,
                    "error": "injected Rust study error"}))
                path = attempt / "summary.json"
                value = json.loads(path.read_bytes())
                value["run_error"] = "injected Rust study error"
                path.write_bytes(encoded(value))
                completed.returncode = 1
            return completed
        self.assertEqual(self.run_probe(failed_study), 1)
        result = json.loads((self.output / "result.json").read_bytes())
        self.assertEqual(result["status"], "probe_failed_with_evidence")
        self.assertEqual(result["observation"]["boundary"]["run_error"], "injected Rust study error")
        self.assertNotIn("selected_case", result["observation"])
        self.assertEqual(len(self.calls), 2)

    def test_exit_zero_missing_or_inconsistent_completion_is_not_accepted(self):
        for change in ("remove", "false_completion", "foreign_request", "missing_boundary"):
            with self.subTest(change=change):
                self.output = self.root / change
                self.calls.clear()
                def invalid(command, **kwargs):
                    completed = self.runner(command, **kwargs)
                    if command[0] != "cargo":
                        path = Path(command[-1]) / "run-outcome.json"
                        if change == "missing_boundary":
                            (Path(command[-1]) / "observed-boundary.json").unlink()
                        elif change == "remove":
                            path.unlink()
                        else:
                            value = json.loads(path.read_bytes())
                            if change == "false_completion":
                                value["all_cases_completed"] = False
                            else:
                                value["report"]["request_sha256"] = "foreign"
                            path.write_bytes(encoded(value))
                    return completed
                self.assertEqual(self.run_probe(invalid), 2)
                self.assertEqual(len(self.calls), 2)

    def test_invalid_budget_or_evidence_does_not_launch(self):
        with self.assertRaises(ValueError):
            API.supervise(self.failures, self.output, True, 10)
        (self.folder / "request.json").write_bytes(b"corrupted")
        with mock.patch.object(API, "owned_run") as run:
            self.assertEqual(API.supervise(self.failures, self.output), 2)
        run.assert_not_called()


class WorkflowContract(unittest.TestCase):
    def test_automatic_probe_is_bound_to_a_fresh_directory_even_on_a_reused_runner(self):
        workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
        block = workflow.split("id: byte_python\n", 1)[1].split("id: byte_boundary\n", 1)[0]
        setup = block.split("        run: |\n", 1)[1].split("          python -m pip", 1)[0]
        # Never execute arbitrary text extracted from a workflow.
        commands = (
            'prepared_dir="$(mktemp -d "$RUNNER_TEMP/byte-study-prepared.XXXXXXXX")"',
            "printf 'prepared_dir=%s\\n' \"$prepared_dir\" >> \"$GITHUB_OUTPUT\"",
            'export SPIRALTORCH_PREPARED_STUDY_DIAGNOSTICS="$prepared_dir"',
        )
        self.assertEqual(tuple(line.strip() for line in setup.splitlines()
                               if line.strip() and not line.lstrip().startswith("#")), commands)
        self.assertIn("if: failure() && steps.byte_python.outputs.prepared_dir != ''", block)
        self.assertIn("path: ${{ steps.byte_python.outputs.prepared_dir }}/", block)
        probe = workflow.split("id: byte_boundary\n", 1)[1].split("      - name:", 1)[0]
        self.assertIn("PREPARED_FAILURES: ${{ steps.byte_python.outputs.prepared_dir }}", probe)
        self.assertIn('--failures "${PREPARED_FAILURES:?missing prepared directory}"', probe)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runner temp"
            previous = fixture(root / "byte-study-prepared", version=4)
            folders = []
            for step in (1, 2):
                out = root / f"step-{step}"
                env = {"PATH": os.defpath, "RUNNER_TEMP": str(root), "GITHUB_OUTPUT": str(out)}
                command = "\n".join((*commands, 'printf "%s" "$SPIRALTORCH_PREPARED_STUDY_DIAGNOSTICS"'))
                path = Path(subprocess.check_output(["bash", "-eu", "-c", command], env=env, text=True))
                self.assertEqual(path.parent, root)
                self.assertEqual(out.read_text(), f"prepared_dir={path}\n")
                self.assertEqual(API.select(path), (None, "no_prepared_failure"))
                self.assertNotIn(path, folders)
                folders.append(path)
                fixture(path, version=6)
            self.assertEqual(API.select(previous.parent)[0]["version"], 4)

    def test_diagnostic_is_after_successful_retention_and_cannot_clear_original_failure(self):
        workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
        gpu = workflow.split("  wgpu-macos:\n", 1)[1].split("\n  wasm-build:", 1)[0]
        original = gpu.index("- name: Public Python attention and byte-LM handles on a real GPU")
        retained = gpu.index("- name: Retain exact prepared-study replay failure diagnostics")
        observed = gpu.index("- name: Observe one retained byte-study first-update boundary")
        archived = gpu.index("- name: Retain separate byte-study boundary diagnostics")
        self.assertLess(original, retained)
        self.assertLess(retained, observed)
        self.assertLess(observed, archived)
        self.assertIn("id: byte_python", gpu[original:retained])
        self.assertIn("id: prepared_evidence", gpu[retained:observed])
        self.assertIn("if: failure()", gpu[retained:observed])
        step = gpu[observed:archived]
        self.assertIn("if: failure() && steps.byte_python.outcome == 'failure' "
                      "&& steps.prepared_evidence.outcome == 'success'", step)
        self.assertIn("timeout-minutes: 35", step)
        self.assertIn("--build-timeout-seconds 900 --probe-timeout-seconds 900", step)
        self.assertNotIn("continue-on-error", gpu[original:])
        self.assertNotIn("|| true", gpu[original:])
        self.assertEqual(gpu.count("python -I -B bindings/st-py/tests/test_nn_byte_study.py -v"), 1)
        self.assertIn("if: always() && steps.byte_boundary.outcome != 'skipped'", gpu[archived:])
        self.assertIn("retention-days: 1", gpu[archived:])
        self.assertIn("python3 -I -S -B tools/test_run_byte_study_boundary.py", workflow)


if __name__ == "__main__":
    unittest.main()
