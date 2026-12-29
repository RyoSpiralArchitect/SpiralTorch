"""CPU-only orchestration controls; all numeric fixtures below are fabricated."""
import ast
from contextlib import ExitStack
import copy
from io import StringIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_byte_release_qualification as runner
from test_byte_release_contract import fabricated_admission
from test_byte_release_long_resume import FakeStudy

c, e = runner.contract, runner.evidence


def runtime(native):
    return dict(schema="spiraltorch.synthetic_gpu_runtime.v1", system="Darwin", native_library=native,
                adapter=dict(backend="Metal", device_type="IntegratedGpu", name="synthetic only"))


def inference_source():
    tree = ast.parse((runner.ROOT / c.STUDY).read_text())
    return next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "FRESH_INFERENCE" for target in node.targets))


def emit_short(index):
    for label, count in c.CAPTURES[index].items():
        for _ in range(count):
            files = {name: b'{"synthetic":true}' if name.endswith(".json") else b"synthetic"
                     for name in c.CAPTURE_FILES[label]}
            if label == "contextual_input":
                files = {"request.json": c.encoded({"cases": list(range(25))})}
            if label == "detached_round":
                files = {f"report-{i}.json": b'{"synthetic":true}' for i in range(2)}
            if label == "sgd_before":
                files["parameters.json"] = b"[[1.0]]"
            e.retain(label, lambda: files)
    if index == 7:
        e.retain("sgd_retained_gradient", lambda: {"expected.bin": b"raw", "observed.bin": b"raw"})


def short_evidence(index, directory):
    with e.recording(directory):
        emit_short(index)


def fake_children(directory, record, admission, package):
    audit = dict(foreign_import_attempts=[], blocked_setup_import_attempts=[],
                 unexpected_child_spawns=0, setup_subprocesses=[list(runner.replay.SETUP_COMMANDS[-1])])
    for index in range(4):
        location = directory / "children" / f"{index:04d}"
        location.mkdir(parents=True)
        row = dict(directory=f"children/{index:04d}", valid=True, spawn_observed=True, returncode=0,
                   child_outcome="no_foreign_ml_observed")
        child = dict(schema="spiraltorch.hosted_byte_replay.child.v1", outcome="no_foreign_ml_observed",
                     source_sha256=record["inference_source_sha256"], harness_sha256=record["harness_sha256"],
                     release_ready=False, native_library=record["native_library"],
                     qualification=dict(admission_sha256=c.digest(admission), package=package,
                                        runtime=runtime(record["native_library"])), **audit)
        c.save(location / "input.json", {"synthetic": True})
        parent_pid = c.read(directory / "worker-start.json")["pid"]
        pid = parent_pid + index + 1
        start = dict(pid=pid, parent_pid=parent_pid, admission_sha256=c.digest(admission), directory=location.name,
                     invocation_sha256=record["invocation_sha256"],
                     input_sha256=runner.artifacts.sha256(location / "input.json"))
        row["input_sha256"] = start["input_sha256"]
        child.update(pid=pid, start_sha256=c.digest(start))
        for name, value in (("parent-result.json", row), ("child-result.json", child),
                            ("child-start.json", start), ("stdout.log", {"synthetic": True, "child": index})):
            c.save(location / name, value)
        (location / "stderr.log").write_bytes(b"")
        stdout = location / "stdout.log"
        record.setdefault("inference_outputs", []).append(
            dict(bytes=stdout.stat().st_size, sha256=runner.artifacts.sha256(stdout)))
        record["child_runs"].append(row)


def fake_round(directory, admission, package, start=None):
    """A structural fixture, never evidence of native execution."""
    directory.mkdir()
    if start is None:
        start = dict(round=1, admission_sha256=c.digest(admission), status="started",
                     environment="local-metal", command_sha256="b" * 64, claim_sha256="c" * 64,
                     budget_remaining_seconds=5400)
    c.save(directory / "start.json", start)
    c.save(directory / "worker-start.json", dict(pid=1, admission_sha256=c.digest(admission),
                                                  interpreter_file=runner.replay.interpreter_file_command()[2],
                                                  invocation_sha256=c.digest(start)))
    native = {"filename": Path(admission["wheels"]["macos"]["native"]["path"]).name,
              "sha256": admission["wheels"]["macos"]["native"]["sha256"]}
    source_sha = runner.replay.hashlib.sha256(inference_source().encode()).hexdigest()
    audit = dict(foreign_import_attempts=[], blocked_setup_import_attempts=[],
                 unexpected_child_spawns=0, setup_subprocesses=[list(runner.replay.SETUP_COMMANDS[-1])])
    record = dict(schema="spiraltorch.byte_release.worker.v1", outcome="completed", release_ready=False,
                  invocation_sha256=c.digest(start), interpreter_file=runner.replay.interpreter_file_command()[2],
                  admission_sha256=c.digest(admission), round=start["round"], returncode=0, package=package,
                  native_library=native, harness_sha256=runner.artifacts.sha256(runner.replay.__file__),
                  tests=[], child_runs=[], inference_source_sha256=source_sha, **audit)
    c.save(directory / "runtime.json", runtime(native))
    for index, spec in enumerate(c.TESTS):
        location = directory / f"test-{index:02d}"
        location.mkdir()
        row = dict(test=list(spec), directory=location.name, valid=True, tests_run=1,
                   skipped=[], failures=[], errors=[], expected_failures=[], unexpected_successes=[])
        short_evidence(index, location / "retained")
        c.save(location / "result.json", row)
        record["tests"].append(row)
    runner.long_resume.exercise(FakeStudy().client(), directory / "test-09/long")
    fake_children(directory, record, admission, package)
    numeric = dict(record, outcome="tests_passed")
    numeric.pop("returncode")
    c.save(directory / "numeric-result.json", numeric)
    c.save(directory / "worker-result.json", record)
    return record


class PreflightOffline(unittest.TestCase):
    def test_preflight_rejects_every_identity_drift_before_execution(self):
        admission = fabricated_admission()
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            path = Path(temporary) / "admission.json"
            c.save(path, admission)
            stack.enter_context(patch.object(runner.sys, "platform", "darwin"))
            source = stack.enter_context(patch.object(c, "source_identity", return_value=admission["source"]))
            wheel = stack.enter_context(patch.object(runner.artifacts, "wheel_inventory", return_value=admission["wheels"]["macos"]))
            foreign = stack.enter_context(patch.object(runner.replay, "require_foreign_free_environment"))
            receipt = c.expected_installed_identity(admission["wheels"]["macos"])
            package = stack.enter_context(patch.object(runner.artifacts, "installed_identity", return_value=receipt))
            stack.enter_context(patch.dict(runner.os.environ, {}, clear=True))
            self.assertEqual(runner.preflight(path, c.digest(admission), "unused"), (admission, receipt))
            package.return_value = dict(receipt, package_files=receipt["package_files"] + 1)
            with self.assertRaisesRegex(ValueError, "installed package"):
                runner.preflight(path, c.digest(admission), "unused")
            package.return_value = receipt
            with self.assertRaisesRegex(ValueError, "digest"):
                runner.preflight(path, "0" * 64, "unused")
            source.return_value = {}
            with self.assertRaisesRegex(ValueError, "source tree"):
                runner.preflight(path, c.digest(admission), "unused")
            source.return_value = admission["source"]
            wheel.return_value = {}
            with self.assertRaisesRegex(ValueError, "selected wheel"):
                runner.preflight(path, c.digest(admission), "unused")
            wheel.return_value = admission["wheels"]["macos"]
            foreign.side_effect = RuntimeError("foreign installed")
            with self.assertRaisesRegex(RuntimeError, "foreign"):
                runner.preflight(path, c.digest(admission), "unused")
            foreign.side_effect = None
            package.side_effect = ValueError("installed bytes differ")
            with self.assertRaisesRegex(ValueError, "installed bytes"):
                runner.preflight(path, c.digest(admission), "unused")
            package.side_effect = None
            for kind in runner.replay.DIAGNOSTICS:
                with patch.dict(runner.os.environ, {"SPIRALTORCH_" + kind + "_STUDY_DIAGNOSTICS": "enabled"}):
                    with self.assertRaisesRegex(ValueError, "diagnostics"):
                        runner.preflight(path, c.digest(admission), "unused")
            with patch.object(runner.sys, "platform", "linux"), self.assertRaisesRegex(ValueError, "Metal"):
                runner.preflight(path, c.digest(admission), "unused")

    def test_default_cli_only_runs_cpu_preflight(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "file"
            path.write_bytes(b"synthetic")
            with patch.object(runner, "preflight", return_value=({}, {})) as check, \
                    patch.object(runner, "supervise") as run, patch("builtins.print"):
                self.assertEqual(runner.main(["--admission", str(path), "--admission-sha256", "a" * 64,
                                              "--wheel", str(path)]), 0)
                check.assert_called_once()
                run.assert_not_called()

    def test_fixed_tests_exist_without_importing_the_native_package(self):
        for path, name, method in c.TESTS:
            tree = ast.parse((runner.ROOT / path).read_text())
            cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
            self.assertIn(method, [node.name for node in cls.body if isinstance(node, ast.FunctionDef)])
        tree = ast.parse((runner.ROOT / c.STUDY).read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "StudyGpu")
        self.assertEqual(sorted(node.name for node in cls.body if isinstance(node, ast.FunctionDef)
                                and node.name.startswith("test_")), [row[2] for row in c.TESTS[:6]])


class EvidenceOffline(unittest.TestCase):
    def test_native_retention_call_sites_match_payload_contract(self):
        seen = set()
        for path in (c.STUDY, c.DECODER):
            for node in ast.walk(ast.parse((runner.ROOT / path).read_text())):
                if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name)
                        or node.func.id not in ("retain", "retain_segment") or not node.args
                        or not isinstance(node.args[0], ast.Constant)):
                    continue
                label = node.args[0].value
                seen.add(label)
                if node.func.id == "retain_segment":
                    actual = {"report.json", "checkpoint.json"}
                else:
                    payload = node.args[1].body
                    if isinstance(payload, ast.DictComp):
                        self.assertEqual(label, "detached_round")
                        actual = {"report-0.json", "report-1.json"}
                    else:
                        self.assertIsInstance(payload, ast.Dict)
                        actual = {ast.literal_eval(key) for key in payload.keys}
                self.assertEqual(actual, set(c.CAPTURE_FILES[label]), label)
        self.assertEqual(seen, set(c.CAPTURE_FILES))

    def test_required_payload_cannot_disappear_from_both_file_and_index(self):
        labels = set().union(*c.CAPTURES) | {"sgd_retained_gradient"}
        self.assertEqual(labels, set(c.CAPTURE_FILES))
        for label, names in c.CAPTURE_FILES.items():
            for missing in names:
                with self.subTest(label=label, missing=missing), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary) / "retained"
                    with e.recording(root):
                        e.retain(label, lambda: {name: b"{}" if name.endswith(".json") else b"raw" for name in names})
                    runner.verify_retained(root, {label: 1})
                    index = c.read(root / "index.json")
                    event = index["events"][0]
                    index["bytes"] -= event["files"].pop(missing)["bytes"]
                    (root / event["directory"] / missing).unlink()
                    (root / "index.json").write_bytes(c.encoded(index))
                    with self.assertRaisesRegex(ValueError, "retained event|payload filenames"):
                        runner.verify_retained(root, {label: 1})

    def test_seal_requires_both_worker_records_from_this_invocation(self):
        admission, package = fabricated_admission(), {"synthetic": True}
        for which in ("missing", "worker-start", "worker-result", "start"):
            with self.subTest(which=which), tempfile.TemporaryDirectory() as temporary, \
                    patch.object(c, "source_identity", return_value=admission["source"]):
                root = Path(temporary) / "round"
                fake_round(root, admission, package)
                if which == "missing":
                    (root / "worker-start.json").unlink()
                else:
                    path = root / (which + ".json")
                    key = "claim_sha256" if which == "start" else "invocation_sha256"
                    path.write_bytes(c.encoded(dict(c.read(path), **{key: "0" * 64})))
                with self.assertRaises((ValueError, FileNotFoundError)):
                    runner.verify_round(root, 0, admission, package)
                self.assertFalse((root / "verified-files.json").exists())

    def test_complete_fabricated_round_and_each_missing_audit_rejects(self):
        admission, package = fabricated_admission(), {"synthetic": True}
        with tempfile.TemporaryDirectory() as temporary, patch.object(c, "source_identity", return_value=admission["source"]):
            root = Path(temporary) / "round"
            record = fake_round(root, admission, package)
            self.assertTrue(c.is_hash(runner.verify_round(root, 0, admission, package)))
            mutations = (lambda r: r["tests"].pop(), lambda r: r["child_runs"].pop(),
                         lambda r: r.update(package={}), lambda r: r.update(admission_sha256="0" * 64),
                         lambda r: r.pop("foreign_import_attempts"), lambda r: r.pop("blocked_setup_import_attempts"),
                         lambda r: r.update(setup_subprocesses=[["sh", "-c", "echo hidden"]]),
                         lambda r: r.update(inference_source_sha256="0" * 64),
                         lambda r: r.update(harness_sha256="0" * 64),
                         lambda r: r["tests"][0].update(skipped=["not executed"]))
            numeric_path = root / "numeric-result.json"
            original = numeric_path.read_bytes()
            for index, mutate in enumerate(mutations):
                changed = copy.deepcopy(record)
                mutate(changed)
                (root / "worker-result.json").write_bytes(c.encoded(changed))
                # Exercise the individual checks beyond the duplicate report comparison.
                numeric = dict(changed, outcome="tests_passed")
                numeric.pop("returncode")
                numeric_path.write_bytes(c.encoded(numeric))
                with self.subTest(index=index), self.assertRaises(ValueError) as rejected:
                    runner.verify_round(root, 0, admission, package)
                self.assertNotIn("numerical result differs", str(rejected.exception))
            (root / "worker-result.json").write_bytes(c.encoded(record))
            with self.assertRaisesRegex(ValueError, "numerical result differs"):
                runner.verify_round(root, 0, admission, package)
            numeric_path.write_bytes(original)
            child_path = root / "children/0000/child-result.json"
            child = c.read(child_path)
            for key in ("schema", "release_ready", "harness_sha256", "setup_subprocesses", "qualification"):
                changed = copy.deepcopy(child)
                changed.pop(key)
                child_path.write_bytes(c.encoded(changed))
                with self.subTest(child_key=key), self.assertRaises(ValueError):
                    runner.verify_round(root, 0, admission, package)

    def test_fresh_inference_requires_its_own_start_and_typed_receipt(self):
        admission = fabricated_admission()
        package = c.expected_installed_identity(admission["wheels"]["macos"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "round"
            fake_round(root, admission, package)
            location = root / "children/0001"
            claim = c.read(location / "child-start.json")
            child = c.read(location / "child-result.json")
            runner.verify_round_payload(root, 0, admission, package)
            for defect in ("missing", "pid", "boolean", "worker_pid", "admission", "invocation",
                           "directory", "input", "receipt", "digest"):
                with self.subTest(defect=defect):
                    start, result = claim.copy(), copy.deepcopy(child)
                    if defect == "pid":
                        start["pid"] += 1
                    elif defect in ("boolean", "worker_pid"):
                        result["pid"] = start["pid"] = True if defect == "boolean" else 1
                    elif defect in ("admission", "invocation", "input"):
                        start[defect + "_sha256"] = "0" * 64
                    elif defect == "directory":
                        start["directory"] = "0002"
                    elif defect == "receipt":
                        result["qualification"]["package"]["python_bytecode_absent"] = 1
                    result["start_sha256"] = "0" * 64 if defect == "digest" else c.digest(start)
                    (location / "child-result.json").write_bytes(c.encoded(result))
                    if defect == "missing":
                        (location / "child-start.json").unlink()
                    else:
                        (location / "child-start.json").write_bytes(c.encoded(start))
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        runner.verify_round_payload(root, 0, admission, package, archived=True)

    def test_swapped_stdout_and_changed_parent_pid_cannot_be_sealed(self):
        admission = fabricated_admission()
        package = c.expected_installed_identity(admission["wheels"]["macos"])
        for defect in ("stdout", "parent_pid", "directory", "extra"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "round"
                fake_round(root, admission, package)
                runner.verify_round_payload(root, 0, admission, package)
                if defect == "stdout":
                    a, b = [root / f"children/{n:04d}/stdout.log" for n in (0, 1)]
                    first, second = a.read_bytes(), b.read_bytes()
                    self.assertNotEqual(first, second)
                    a.write_bytes(second)
                    b.write_bytes(first)
                elif defect == "directory":
                    (root / "children/0004").mkdir()
                elif defect == "extra":
                    (root / "children/0000/foreign.json").write_bytes(b"{}")
                else:
                    start = root / "worker-start.json"
                    start.write_bytes(c.encoded(dict(c.read(start), pid=42)))
                for archived in (False, True):
                    with self.subTest(archived=archived), self.assertRaises(ValueError):
                        runner.verify_round_payload(root, 0, admission, package, archived=archived)

    def test_parent_input_cannot_be_replaced_before_the_child_starts(self):
        admission = fabricated_admission()
        package = c.expected_installed_identity(admission["wheels"]["macos"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "round"
            record = fake_round(root, admission, package)
            location = root / "children/0000"
            # Keep the child receipt consistent with the replacement, not the parent's stdin.
            (location / "input.json").write_bytes(b"{}")
            start = c.read(location / "child-start.json")
            start["input_sha256"] = runner.artifacts.sha256(location / "input.json")
            (location / "child-start.json").write_bytes(c.encoded(start))
            result = c.read(location / "child-result.json")
            result["start_sha256"] = c.digest(start)
            (location / "child-result.json").write_bytes(c.encoded(result))
            self.assertNotEqual(record["child_runs"][0]["input_sha256"], start["input_sha256"])
            with self.assertRaises(ValueError):
                runner.verify_round_payload(root, 0, admission, package, archived=True)

    def test_retention_is_complete_exact_and_not_just_a_success_flag(self):
        for defect in ("changed", "missing", "duplicate", "extra", "pair", "incomplete", "coverage"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "raw"
                with e.recording(root):
                    e.retain("query_losses", lambda: {"expected.bin": b"a", "observed.bin": b"a"})
                index = c.read(root / "index.json")
                event = index["events"][0]
                path = root / event["directory"] / "observed.bin"
                if defect == "changed":
                    path.write_bytes(b"b")
                elif defect == "missing":
                    path.unlink()
                elif defect == "duplicate":
                    index["events"].append(copy.deepcopy(event))
                elif defect == "extra":
                    (root / "unknown.json").write_bytes(b"{}")
                elif defect == "pair":
                    path.write_bytes(b"b")
                    event["files"]["observed.bin"]["sha256"] = runner.artifacts.sha256(path)
                elif defect == "incomplete":
                    event["complete"] = False
                elif defect == "coverage":
                    event["label"] = "wrong"
                (root / "index.json").write_bytes(c.encoded(index))
                with self.assertRaises((ValueError, AssertionError, FileNotFoundError)):
                    runner.verify_retained(root, {"query_losses": 1})

    def test_long_rejects_mislabelled_boundaries_even_if_file_table_was_rebuilt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "long"
            runner.long_resume.exercise(FakeStudy().client(), root)
            original = c.read(root / "result.json")
            for name in ("first-checkpoint.json", "first-report.json"):
                key = "split-64/" + name
                saved = (root / key).read_bytes()
                for defect in ("split", "request"):
                    modified = (root / "split-1" / name).read_bytes() if defect == "split" else c.encoded(
                        dict(c.read(root / key), request_sha256="b" * 64))
                    (root / key).write_bytes(modified)
                    record = copy.deepcopy(original)
                    record["files"][key] = dict(bytes=len(modified), sha256=runner.artifacts.sha256(root / key))
                    (root / "result.json").write_bytes(c.encoded(record))
                    with self.subTest(name=name, defect=defect), self.assertRaises(ValueError):
                        runner.verify_long(root)
                    (root / key).write_bytes(saved)
                (root / "result.json").write_bytes(c.encoded(original))

    def test_long_verifier_requires_all_boundaries_and_original_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "long"
            runner.long_resume.exercise(FakeStudy().client(), root)
            runner.verify_long(root)
            original = c.read(root / "result.json")
            for mutate in (lambda r: r["files"].pop("split-1/first-checkpoint.json"),
                           lambda r: r.update(updates=128.0), lambda r: r.update(splits=[True, 64]),
                           lambda r: r.update(updates=127), lambda r: r.update(splits=[64, 1]),
                           lambda r: r.update(request_sha256="0" * 64)):
                bad = copy.deepcopy(original)
                mutate(bad)
                (root / "result.json").write_bytes(c.encoded(bad))
                with self.assertRaises(ValueError):
                    runner.verify_long(root)
            (root / "result.json").write_bytes(c.encoded(original))
            (root / "full-report.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                runner.verify_long(root)

    def test_runtime_never_accepts_cpu_or_missing_adapter(self):
        native = {"synthetic": True}
        self.assertTrue(runner.runtime_valid(runtime(native), native))
        for adapter in (None, {}, {"backend": "Metal", "device_type": "Cpu", "name": "CPU"},
                        {"backend": "Vulkan", "device_type": "DiscreteGpu", "name": "other"}):
            value = runtime(native)
            value["adapter"] = adapter
            self.assertFalse(runner.runtime_valid(value, native))


class WorkerOffline(unittest.TestCase):
    def test_missing_worker_claim_stops_the_supervisor_immediately(self):
        admission = fabricated_admission()
        package = {"synthetic": True}
        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / "ledger"
            c.initialize_ledger(ledger)
            output = ledger / "candidate-1/local-metal"

            def invoke(command, **kwargs):
                work = output / "round-1"
                fixture = Path(temporary) / "synthetic"
                fake_round(fixture, admission, package, c.read(work / "start.json"))
                for path in fixture.iterdir():
                    if path.name not in ("start.json", "worker-start.json"):
                        path.rename(work / path.name)
                return SimpleNamespace(returncode=0)

            with patch.object(runner, "preflight", return_value=(admission, package)), \
                    patch.object(c, "source_identity", return_value=admission["source"]), \
                    patch.object(runner.schedule, "owned_run", side_effect=invoke) as spawn, \
                    self.assertRaisesRegex(FileNotFoundError, "worker-start.json"):
                runner.supervise(ledger, "unused", c.digest(admission), "unused", "local-metal")
            self.assertEqual(spawn.call_count, 1)
            self.assertEqual(c.read(output / "result.json")["status"], "failed")
            self.assertEqual(c.read(output.parent / "local-metal.result.json")["status"], "failed")
            self.assertFalse((output / "round-1/verified-files.json").exists())
            self.assertFalse((output / "round-2").exists())

    def test_changed_claim_immediately_after_write_never_starts_a_worker(self):
        admission = fabricated_admission()
        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / "ledger"
            c.initialize_ledger(ledger)
            original = runner.schedule.save

            def swap(path, value):
                raw = original(path, value)
                if path.name == "start.json" and path.parent.name == "round-1":
                    path.write_bytes(c.encoded(dict(value, environment="hosted-metal")))
                return raw

            with patch.object(runner, "preflight", return_value=(admission, {})), \
                    patch.object(runner.schedule, "save", side_effect=swap), \
                    patch.object(runner.schedule, "owned_run", return_value=SimpleNamespace(returncode=1)) as spawn, \
                    self.assertRaisesRegex(ValueError, "claim changed"):
                runner.supervise(ledger, "unused", c.digest(admission), "unused", "local-metal")
            spawn.assert_not_called()
            self.assertFalse((ledger / "candidate-1/local-metal/round-2").exists())

    def test_replaced_invocation_stops_before_verification_or_the_next_worker(self):
        admission = fabricated_admission()
        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / "ledger"
            c.initialize_ledger(ledger)
            output = ledger / "candidate-1/local-metal"

            def replace(command, **kwargs):
                path = output / "round-1/start.json"
                path.write_bytes(c.encoded(dict(c.read(path), claim_sha256="f" * 64)))
                return runner.schedule.subprocess.CompletedProcess(command, 0)

            with patch.object(runner, "preflight", return_value=(admission, {})), \
                    patch.object(runner.schedule, "owned_run", side_effect=replace) as spawn, \
                    patch.object(runner, "verify_round") as verify, self.assertRaisesRegex(ValueError, "claim changed"):
                runner.supervise(ledger, "unused", c.digest(admission), "unused", "local-metal")
            verify.assert_not_called()
            self.assertEqual(spawn.call_count, 1)
            self.assertEqual(c.read(output / "result.json")["status"], "failed")
            self.assertFalse((output / "round-2").exists())

    def test_claim_does_not_finalize_an_output_created_by_another_owner(self):
        admission = fabricated_admission()
        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / "ledger"
            c.initialize_ledger(ledger)
            original = runner.schedule.run_three_rounds

            def other_owner(output, *args, **kwargs):
                output.mkdir()
                c.save(output / "start.json", {"foreign": True})
                return original(output, *args, **kwargs)

            with patch.object(runner, "preflight", return_value=(admission, {})), \
                    patch.object(runner.schedule, "run_three_rounds", side_effect=other_owner), \
                    patch.object(runner.schedule, "owned_run") as spawn, self.assertRaises(FileExistsError):
                runner.supervise(ledger, "unused", c.digest(admission), "unused", "local-metal")
            spawn.assert_not_called()
            candidate = ledger / "candidate-1"
            self.assertTrue((candidate / "local-metal.start.json").exists())
            self.assertFalse((candidate / "local-metal.result.json").exists())
            self.assertFalse((candidate / "local-metal/result.json").exists())

    def test_foreign_result_in_owned_directory_is_not_certified(self):
        admission = fabricated_admission()
        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / "ledger"
            c.initialize_ledger(ledger)
            directory = ledger / "candidate-1"
            output = directory / "local-metal"
            foreign = dict(copied=True, schema="spiraltorch.byte_release.environment_schedule.v1", status="failed",
                           admission_sha256=c.digest(admission), environment="local-metal", release_ready=False,
                           budget_seconds=5400, planned_rounds=3, rounds=[])

            def interfere(command, **_):
                c.save(output / "result.json", foreign)
                return runner.schedule.subprocess.CompletedProcess(command, 1)

            with patch.object(runner, "preflight", return_value=(admission, {})), \
                    patch.object(runner.schedule, "owned_run", side_effect=interfere) as spawn, \
                    self.assertRaises(FileExistsError):
                runner.supervise(ledger, "unused", c.digest(admission), "unused", "local-metal")
            self.assertEqual(spawn.call_count, 1)
            self.assertEqual(c.read(output / "result.json"), foreign)
            self.assertTrue((directory / "local-metal.start.json").is_file())
            self.assertFalse((directory / "local-metal.result.json").exists())

    def test_replaced_schedule_after_exclusive_save_is_not_certified(self):
        admission = fabricated_admission()
        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / "ledger"
            c.initialize_ledger(ledger)
            directory = ledger / "candidate-1"

            def after_save(output, digest, environment, *_args, on_created, on_saved, claim_sha256):
                output.mkdir()
                on_created()
                result = dict(schema="spiraltorch.byte_release.environment_schedule.v1", status="failed",
                              admission_sha256=digest, environment=environment, release_ready=False,
                              budget_seconds=5400, planned_rounds=3, rounds=[])
                path = output / "result.json"
                c.save(path, result)
                on_saved(result)
                path.write_bytes(c.encoded(dict(result, status="timeout")))
                return result

            with patch.object(runner, "preflight", return_value=(admission, {})), \
                    patch.object(runner.schedule, "run_three_rounds", side_effect=after_save), \
                    self.assertRaisesRegex(ValueError, "changed after write"):
                runner.supervise(ledger, "unused", c.digest(admission), "unused", "local-metal")
            self.assertFalse((directory / "local-metal.result.json").exists())

    def test_changed_claim_is_not_certified(self):
        admission = fabricated_admission()
        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / "ledger"
            c.initialize_ledger(ledger)
            directory = ledger / "candidate-1"

            def replace_claim(output, digest, environment, *_args, on_created, on_saved, claim_sha256):
                output.mkdir()
                on_created()
                claim = directory / "local-metal.start.json"
                claim.write_bytes(c.encoded(dict(c.read(claim), pid=-1)))
                result = dict(schema="spiraltorch.byte_release.environment_schedule.v1", status="failed",
                              admission_sha256=digest, environment=environment, release_ready=False)
                c.save(output / "result.json", result)
                on_saved(result)
                return result

            with patch.object(runner, "preflight", return_value=(admission, {})), \
                    patch.object(runner.schedule, "run_three_rounds", side_effect=replace_claim), \
                    self.assertRaisesRegex(ValueError, "claim changed"):
                runner.supervise(ledger, "unused", c.digest(admission), "unused", "local-metal")
            self.assertFalse((directory / "local-metal.result.json").exists())

    def test_unowned_output_is_never_completed_or_rebound(self):
        admission = fabricated_admission()
        for stale_result in (False, True):
            with self.subTest(stale_result=stale_result), tempfile.TemporaryDirectory() as temporary:
                ledger = Path(temporary) / "ledger"
                c.initialize_ledger(ledger)
                directory = c.admit(ledger, admission)
                output = directory / "local-metal"
                output.mkdir()
                c.save(output / "start.json", {"foreign": True})
                if stale_result:
                    c.save(output / "result.json", {
                        "schema": "spiraltorch.byte_release.environment_schedule.v1", "status": "failed",
                        "admission_sha256": c.digest(admission), "environment": "local-metal", "release_ready": False,
                    })
                before = {p.name: p.read_bytes() for p in output.iterdir()}
                with patch.object(runner, "preflight", return_value=(admission, {})), \
                        patch.object(runner.schedule, "owned_run") as spawn, self.assertRaises(FileExistsError):
                    runner.supervise(ledger, "unused", c.digest(admission), "unused", "local-metal")
                spawn.assert_not_called()
                self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})
                self.assertFalse((directory / "local-metal.start.json").exists())
                self.assertFalse((directory / "local-metal.result.json").exists())

    def test_fresh_child_checks_package_and_keeps_postlude_failures(self):
        for defect in ("none", "package", "input", "stdin", "ppid"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
                parent = Path(temporary)
                root = parent / "children/0000"
                admission, package = fabricated_admission(), {"synthetic": True}
                ppid = runner.os.getppid() if defect != "ppid" else runner.os.getpid() + 1
                c.save(parent / "worker-start.json", dict(pid=ppid,
                       admission_sha256=c.digest(admission), invocation_sha256="b" * 64))
                native = {"filename": "spiraltorch.abi3.so", "sha256": "d" * 64}
                record = {}
                guard = runner.QualifiedChildren(parent, "unused", "pass", native, record,
                                                 "unused", c.digest(admission), package)
                root.mkdir()
                record["child_runs"].append({"directory": "children/0000"})
                guard.before_child(root, '{"synthetic":true}')
                if defect == "input":
                    (root / "input.json").write_bytes(b"{}")
                # Exercise the generated bootstrap, with a CPU-only module double.
                bootstrap = guard.child_bootstrap(root)
                module = SimpleNamespace(run_path=lambda _: {"child_worker": runner.child_worker})
                stack.enter_context(patch.dict(sys.modules, {"runpy": module}))
                incoming = '{"synthetic":true}' + (" " if defect == "stdin" else "")
                stack.enter_context(patch.object(sys, "stdin", StringIO(incoming)))
                stack.enter_context(patch.object(runner, "preflight", return_value=(admission, package)))
                stack.enter_context(patch.object(runner.replay, "install_import_guards"))
                stack.enter_context(patch.object(runner.replay, "require_native_runtime"))
                stack.enter_context(patch.object(runner.sys, "addaudithook"))
                stack.enter_context(patch.object(runner.importlib, "import_module"))
                stack.enter_context(patch.object(runner.replay, "native_identity", return_value=native))
                stack.enter_context(patch.object(runner, "runtime_identity", return_value=runtime(native)))
                stack.enter_context(patch.object(runner.artifacts, "installed_identity",
                                                 return_value={} if defect == "package" else package))
                if defect != "none":
                    message = {"package": "postlude differs", "ppid": "parent PID"}.get(defect, "parent stdin")
                    with self.assertRaisesRegex(ValueError, message):
                        exec(bootstrap, {})
                else:
                    exec(bootstrap, {})
                result = c.read(root / "child-result.json")
                if defect == "none":
                    self.assertTrue(guard.additional_child_valid(result))
                self.assertEqual(result["outcome"], "no_foreign_ml_observed" if defect == "none" else "execution_error")
                self.assertFalse(result["release_ready"])
                self.assertEqual(result["source_sha256"], runner.replay.hashlib.sha256(b"pass").hexdigest())

    def test_successful_output_receipts_follow_the_actual_parent_streams(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = {}
            children = runner.QualifiedChildren(root, "unused", "pass", {}, record, "unused", "a" * 64, {})
            for index, stdout in enumerate(('{"artifact_id": null}\n', '{"artifact_id": "test"}\n')):
                directory = root / "children" / f"{index:04d}"
                directory.mkdir()
                record["child_runs"].append({"directory": f"children/{index:04d}"})
                result = SimpleNamespace(returncode=0, stdout=stdout, stderr="")
                with patch.object(runner.replay.GuardedChildren, "run", return_value=result):
                    self.assertIs(children.run([]), result)
                expected = result.stdout.encode("utf-8")
                self.assertEqual((directory / "stdout.log").read_bytes(), expected)
                self.assertEqual(record["inference_outputs"][index],
                                 dict(sha256=runner.replay.hashlib.sha256(expected).hexdigest(), bytes=len(expected)))

    def test_failed_child_streams_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = {}
            children = runner.QualifiedChildren(root, "unused", "pass", {}, record, "unused", "a" * 64, {})
            directory = root / "children/0000"
            directory.mkdir()
            (directory / "stderr.log").write_bytes(b"original failure")
            record["child_runs"].append({"directory": "children/0000", "valid": False})
            failed = SimpleNamespace(returncode=1, stdout="", stderr="original failure")
            with patch.object(runner.replay.GuardedChildren, "run", return_value=failed):
                self.assertIs(children.run([]), failed)
            self.assertEqual((directory / "stderr.log").read_bytes(), b"original failure")

    def test_complete_worker_and_three_round_supervisor_with_synthetic_native(self):
        admission = fabricated_admission()
        package = c.expected_installed_identity(admission["wheels"]["macos"])
        native = {"filename": "spiraltorch.abi3.so", "sha256": "d" * 64}
        executed, modules = [], {}
        def method(index):
            def test(_self):
                executed.append(index)
                emit_short(index)
                if index == 5:
                    children = modules[c.STUDY].subprocess
                    fake_children(children.output, children.record, admission, package)
                if index == 9:
                    runner.long_resume.exercise(FakeStudy().client(), runner.os.environ["SPIRALTORCH_BYTE_RELEASE_OUTPUT"])
            return test
        for index, (path, class_name, name) in enumerate(c.TESTS):
            if path not in modules:
                modules[path] = SimpleNamespace(st=object(), FRESH_INFERENCE=inference_source(), subprocess=None)
                setattr(modules[path], class_name, type(class_name, (unittest.TestCase,), {}))
            setattr(getattr(modules[path], class_name), name, method(index))
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root = Path(temporary).resolve()
            ledger = root / "ledger"
            c.initialize_ledger(ledger)
            wheel = root / "wheel.whl"
            wheel.write_bytes(b"synthetic only")
            original_sha = runner.artifacts.sha256
            stack.enter_context(patch.object(runner.artifacts, "sha256", side_effect=lambda path:
                                            admission["wheels"]["macos"]["sha256"] if Path(path) == wheel else original_sha(path)))
            stack.enter_context(patch.object(runner, "preflight", return_value=(admission, package)))
            stack.enter_context(patch.object(runner, "load_tests", return_value=modules))
            stack.enter_context(patch.object(runner.replay, "install_import_guards"))
            stack.enter_context(patch.object(runner.replay, "require_native_runtime"))
            stack.enter_context(patch.object(runner.sys, "addaudithook"))
            stack.enter_context(patch.object(runner.importlib, "import_module"))
            stack.enter_context(patch.object(runner.replay, "native_identity", return_value=native))
            stack.enter_context(patch.object(runner, "runtime_identity", return_value=runtime(native)))
            stack.enter_context(patch.object(runner.artifacts, "installed_identity", return_value=package))
            stack.enter_context(patch.object(c, "source_identity", return_value=admission["source"]))
            stack.enter_context(patch.dict(runner.os.environ, {}, clear=True))
            def invoke(command, **_kwargs):
                args = dict(zip(command[5::2], command[6::2]))
                code = runner.worker(args["--output"], args["--wheel"], args["--admission"],
                                     args["--admission-sha256"], int(args["--round"]))
                return SimpleNamespace(returncode=code)
            owned = stack.enter_context(patch.object(runner.schedule, "owned_run", side_effect=invoke))
            result = runner.supervise(ledger, "unused", c.digest(admission), wheel, "local-metal")
            self.assertEqual(result["status"], "verified_rounds")
            self.assertEqual(owned.call_count, 3)
            self.assertEqual(executed, list(range(10)) * 3)
            self.assertFalse(result["release_ready"])
            self.assertEqual(c.read(ledger / "candidate-1/local-metal.result.json")["status"], "verified_rounds")
            import byte_release_handoff as handoff
            self.assertEqual(handoff.verify_environment(ledger / "candidate-1", "local-metal"), admission)

    def test_preflight_failure_never_imports_native_or_starts_tests(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            c.save(root / "start.json", {"admission_sha256": "a" * 64, "round": 1})
            with patch.object(runner, "preflight", side_effect=ValueError("synthetic preflight")), \
                    patch.object(runner, "load_tests") as load, patch.object(runner, "runtime_identity") as probe:
                self.assertEqual(runner.worker(root, "unused", "unused", "a" * 64, 0), 1)
            load.assert_not_called()
            probe.assert_not_called()
            self.assertEqual(c.read(root / "worker-result.json")["error_type"], "ValueError")
            self.assertEqual(c.read(root / "numeric-result.json")["tests"], [])

    def test_first_numeric_failure_keeps_raw_evidence_even_if_postlude_fails(self):
        executed = []
        class Synthetic(unittest.TestCase):
            def test_first(self):
                executed.append(1)
                e.retain("failed", lambda: {"report.json": b'{"synthetic_failure":true}'})
                self.fail("synthetic mismatch")
            def test_second(self):
                executed.append(2)
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root = Path(temporary)
            c.save(root / "start.json", {"admission_sha256": "a" * 64, "round": 1})
            module = SimpleNamespace(StudyGpu=Synthetic, st=object(), FRESH_INFERENCE="pass", subprocess=None)
            stack.enter_context(patch.object(c, "TESTS", ((c.STUDY, "StudyGpu", "test_first"),
                                                         (c.STUDY, "StudyGpu", "test_second"))))
            stack.enter_context(patch.object(runner, "preflight", return_value=(fabricated_admission(), {})))
            stack.enter_context(patch.object(runner, "load_tests", return_value={c.STUDY: module}))
            stack.enter_context(patch.object(runner.replay, "install_import_guards"))
            stack.enter_context(patch.object(runner.replay, "require_native_runtime"))
            stack.enter_context(patch.object(runner.sys, "addaudithook"))
            stack.enter_context(patch.object(runner.importlib, "import_module"))
            stack.enter_context(patch.object(runner.replay, "native_identity", return_value={}))
            stack.enter_context(patch.object(runner, "runtime_identity", side_effect=ValueError("synthetic postlude")))
            stack.enter_context(patch.dict(runner.os.environ, {}, clear=True))
            self.assertEqual(runner.worker(root, "unused", "unused", "a" * 64, 0), 1)
            self.assertEqual(executed, [1])
            numeric, final = c.read(root / "numeric-result.json"), c.read(root / "worker-result.json")
            self.assertEqual(numeric["outcome"], "test_failure")
            self.assertEqual(final["outcome"], "test_failure")
            self.assertEqual(final["postlude_error"], "ValueError")
            self.assertTrue((root / "test-00/retained/index.json").is_file())
            self.assertFalse((root / "test-01").exists())

    def test_supervisor_claim_and_failure_are_retained_without_retry(self):
        admission = fabricated_admission()
        def fail_after_reservation(output, *args, on_created, on_saved, claim_sha256):
            output.mkdir()
            on_created()
            raise RuntimeError("synthetic failure")

        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / "ledger"
            c.initialize_ledger(ledger)
            with patch.object(runner, "preflight", return_value=(admission, {})), \
                    patch.object(runner.schedule, "run_three_rounds", side_effect=fail_after_reservation) as run:
                with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                    runner.supervise(ledger, "unused", c.digest(admission), "unused", "local-metal")
                with self.assertRaises(FileExistsError):
                    runner.supervise(ledger, "unused", c.digest(admission), "unused", "local-metal")
                self.assertEqual(run.call_count, 1)
            receipt = c.read(ledger / "candidate-1/local-metal.result.json")
            self.assertEqual(receipt["status"], "failed")
            result = c.read(ledger / "candidate-1/local-metal/result.json")
            self.assertEqual(receipt["evidence_sha256"], c.digest(result))
            self.assertEqual(result["origin"], "supervisor_missing_schedule")
            self.assertEqual(result["gpu_execution"], "not_inferred")


if __name__ == "__main__":
    unittest.main()
