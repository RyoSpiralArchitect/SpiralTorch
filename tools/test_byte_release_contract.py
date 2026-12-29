"""CPU-only candidate/attempt tests. Fabricated identities are not admissions."""
import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import byte_release_contract as contract
import prepare_byte_release_qualification as preparation
from test_byte_release_artifacts import wheel as fabricated_wheel


def fabricated_admission():
    value = dict(schema=contract.SCHEMA, decision=contract.DECISION, candidate=1,
                 tests=[list(row) for row in contract.TESTS], rounds=3,
                 environment_budget_seconds={"local-metal": 5400, "hosted-metal": 14400},
                 long_request_sha256=contract.long_resume.REQUEST_SHA256, release_ready=False,
                 version="0.4.35", source={"commit": "a" * 40, "tree": "b" * 40}, wheels={}, builds={})
    root = Path(__file__).resolve().parents[1]
    value["source"]["files"] = {name: contract.artifacts.sha256(root / name) for name in (
        "Cargo.lock", contract.STUDY, "tools/run_byte_study_replay.py", "tools/run_byte_release_qualification.py",
        "tools/byte_release_long_resume.py", "tools/verify_byte_corpus_resume.py", "tools/byte_release_evidence.py")}
    for index, platform in enumerate(("linux", "macos", "windows")):
        path = "spiraltorch/spiraltorch.pyd" if platform == "windows" else "spiraltorch/spiraltorch.abi3.so"
        value["wheels"][platform] = dict(platform=platform, version=value["version"], sha256=str(index) * 64,
                                         native={"path": path, "sha256": "d" * 64, "bytes": 1},
                                         files={path: {"sha256": "d" * 64, "bytes": 1}})
        value["builds"][platform] = dict(source_commit=value["source"]["commit"],
                                         wheel_sha256=value["wheels"][platform]["sha256"],
                                         receipt_sha256="e" * 64, toolchain="synthetic test only", features=["wgpu"])
    return value


def fabricated_repair(previous):
    value = copy.deepcopy(previous)
    value.update(candidate=2, version="0.4.36", prior_admission_sha256=contract.digest(previous),
                 repair_review="https://github.com/RyoSpiralArchitect/SpiralTorch/pull/999999")
    value["source"].update(commit="9" * 40, tree="f" * 40)
    for index, (platform, wheel) in enumerate(value["wheels"].items(), 4):
        wheel.update(version=value["version"], sha256=str(index) * 64)
        value["builds"][platform].update(source_commit=value["source"]["commit"], wheel_sha256=wheel["sha256"],
                                        receipt_sha256="b" * 64)
    return value


def reviewed_repair(value):
    return patch.object(contract, "REVIEWED_REPAIR",
                        (value["version"], value["repair_review"], value["prior_admission_sha256"]))


def fabricated_result(admission, environment="local-metal", status="verified_rounds"):
    return dict(schema="spiraltorch.byte_release.environment_schedule.v1",
                admission_sha256=contract.digest(admission), environment=environment,
                planned_rounds=3, budget_seconds=admission["environment_budget_seconds"][environment],
                status=status, release_ready=False,
                rounds=[dict(round=i + 1, status="verified", returncode=0, evidence_sha256="f" * 64)
                        for i in range(3)] if status == "verified_rounds" else [])


class AdmissionOffline(unittest.TestCase):
    def test_native_must_match_the_frozen_file_inventory(self):
        for defect in ("missing", "hash", "size", "boolean", "duplicate", "platform", "elsewhere"):
            with self.subTest(defect=defect):
                admission = fabricated_admission()
                wheel = admission["wheels"]["macos"]
                native, files = wheel["native"], wheel["files"]
                entry = files[native["path"]]
                if defect == "missing":
                    files.clear()
                elif defect == "hash":
                    entry["sha256"] = "e" * 64
                elif defect == "size":
                    entry["bytes"] += 1
                elif defect == "boolean":
                    native["bytes"] = True
                elif defect == "duplicate":
                    files["spiraltorch/spiraltorch.other.so"] = entry
                else:
                    path = "spiraltorch/spiraltorch.pyd" if defect == "platform" else "unpacked/spiraltorch.so"
                    files[path] = files.pop(native["path"])
                    native["path"] = path
                with self.assertRaises(ValueError):
                    contract.validate_admission(admission)

    def test_a_fractional_rounds_type_changes_the_decision_identity(self):
        with self.assertRaises(ValueError):
            contract.validate_admission(dict(fabricated_admission(), rounds=3.0))

    def test_unsuccessful_native_results_still_require_the_exact_schedule(self):
        admission = fabricated_admission()
        start = dict(environment="local-metal", admission_sha256=contract.digest(admission), release_ready=False)
        for status in ("timeout", "failed", "cancelled"):
            result = fabricated_result(admission, status=status)
            contract.validate_result(admission, "local-metal", start, result)
            for wrong in (dict(planned_rounds=3.0), dict(planned_rounds=1), dict(budget_seconds=14400),
                          dict(budget_seconds=None), dict(budget_seconds=5400.0)):
                with self.subTest(status=status, wrong=wrong), self.assertRaises(ValueError):
                    contract.validate_result(admission, "local-metal", start, dict(result, **wrong))

    def test_future_version_cannot_consume_the_initial_slot(self):
        value = fabricated_admission()
        value["version"] = "0.4.36"
        for wheel in value["wheels"].values():
            wheel["version"] = value["version"]
        with self.assertRaises(ValueError):
            contract.validate_admission(value)

    def test_published_and_failed_versions_cannot_qualify_for_the_next_decision(self):
        for version in ("0.4.33", "0.4.34"):
            with self.subTest(version=version):
                value = fabricated_admission()
                value["version"] = version
                for wheel in value["wheels"].values():
                    wheel["version"] = version
                with self.assertRaises(ValueError):
                    contract.validate_admission(value)

    def test_old_ledger_cannot_supply_a_new_attempt(self):
        for previous in ("spiraltorch.byte_release.2026-10-25.v1", "spiraltorch.byte_release.0.4.34.v1"):
            with self.subTest(previous=previous), tempfile.TemporaryDirectory() as temporary:
                ledger = Path(temporary)
                contract.save(ledger / "decision.json", {"decision": previous, "candidate_limit": 2})
                with self.assertRaisesRegex(ValueError, "another decision"):
                    contract.admit(ledger, fabricated_admission())
                self.assertFalse((ledger / "candidate-1").exists())

    def test_freeze_inventories_all_final_bytes_and_original_receipts(self):
        source = fabricated_admission()["source"]
        with tempfile.TemporaryDirectory() as temporary, patch.object(contract, "source_identity", return_value=source):
            root = Path(temporary)
            wheels, receipts = {}, {}
            for platform, target in (("linux", "manylinux2014_x86_64"), ("macos", "macosx_14_0_universal2"),
                                     ("windows", "win_amd64")):
                wheels[platform] = fabricated_wheel(root, target=target, version="0.4.35")
                receipts[platform] = root / (platform + ".json")
                contract.save(receipts[platform], dict(source_commit=source["commit"],
                              wheel_sha256=contract.artifacts.sha256(wheels[platform]),
                              toolchain="synthetic only", features=["wgpu", "logic", "kdsl"]))
            value = preparation.freeze(root, wheels, receipts)
            self.assertEqual(value["tests"], [list(row) for row in contract.TESTS])
            self.assertEqual(value["environment_budget_seconds"], {"local-metal": 5400, "hosted-metal": 14400})
            self.assertNotIn("budget_seconds", value)
            for platform in wheels:
                self.assertEqual(value["builds"][platform]["receipt_sha256"], contract.artifacts.sha256(receipts[platform]))
                self.assertIn("spiraltorch/__init__.py", value["wheels"][platform]["files"])
            with self.assertRaisesRegex(ValueError, "another platform"):
                preparation.freeze(root, dict(wheels, macos=wheels["linux"]), receipts)
            with patch.object(contract, "source_identity", side_effect=[source, {}]):
                with self.assertRaisesRegex(ValueError, "source changed"):
                    preparation.freeze(root, wheels, receipts)
            receipts["linux"].write_bytes(b'{"source_commit":"wrong"}')
            with self.assertRaisesRegex(ValueError, "build receipt"):
                preparation.freeze(root, wheels, receipts)

    def test_frozen_matrix_and_types(self):
        value = fabricated_admission()
        self.assertIs(contract.validate_admission(value), value)
        mutations = [lambda v: v.update(candidate=3), lambda v: v.update(candidate=True),
                     lambda v: v.update(version="0.4.32"), lambda v: v["tests"].pop(),
                     lambda v: v["tests"].reverse(), lambda v: v.update(rounds=1),
                     lambda v: v.update(budget_seconds=5401), lambda v: v.update(release_ready=True),
                     lambda v: v.update(schema="spiraltorch.byte_release.admission.v1"),
                     lambda v: v["environment_budget_seconds"].update({"local-metal": 14400}),
                     lambda v: v["environment_budget_seconds"].update({"hosted-metal": 5400}),
                     lambda v: v["environment_budget_seconds"].update({"hosted-metal": 14401}),
                     lambda v: v["environment_budget_seconds"].update({"hosted-metal": 14400.0}),
                     lambda v: v["environment_budget_seconds"].pop("hosted-metal"),
                     lambda v: v["environment_budget_seconds"].update({"other": 5400}),
                     lambda v: v["wheels"].pop("windows"), lambda v: v["builds"].pop("linux"),
                     lambda v: v["source"]["files"].update({"../escape": "a" * 64}),
                     lambda v: v["wheels"]["macos"].update(native=None),
                     lambda v: v["builds"]["linux"].update(wheel_sha256="f" * 64),
                     lambda v: v["builds"]["macos"].update(features=[None]),
                     lambda v: v["builds"]["windows"].update(source_commit="f" * 40),
                     lambda v: v.update(source=None), lambda v: v.update(long_request_sha256="f" * 64)]
        for index, mutate in enumerate(mutations):
            changed = copy.deepcopy(value)
            mutate(changed)
            with self.subTest(index=index), self.assertRaises(ValueError):
                contract.validate_admission(changed)

    def test_strict_json_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "contract.json"
            for raw in (b'{"a":1,"a":2}', b'{"a":NaN}'):
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    contract.read(path)
            path.unlink()
            contract.save(path, {"a": 1})
            with self.assertRaises(FileExistsError):
                contract.save(path, {"a": 2})
            with self.assertRaises(ValueError):
                contract.read(path, limit=1)

    def test_source_is_committed_clean_and_uncached(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def git(*args):
                return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.STDOUT)
            git("init", "-q")
            (root / "tools").mkdir()
            (root / "tools/test.py").write_text("pass\n")
            (root / "Cargo.lock").write_text("# synthetic\n")
            (root / ".gitignore").write_text("*.pyc\n")
            git("add", ".")
            git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                "-c", "commit.gpgsign=false", "commit", "-qm", "synthetic source")
            identity = contract.source_identity(root)
            self.assertEqual(set(identity["files"]), {"Cargo.lock", "tools/test.py"})
            (root / "untracked.py").write_text("pass\n")
            with self.assertRaisesRegex(ValueError, "clean committed"):
                contract.source_identity(root)
            (root / "untracked.py").unlink()
            (root / "tools/test.pyc").write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "bytecode"):
                contract.source_identity(root)


class LedgerOffline(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.ledger = Path(self.temporary.name).resolve() / "ledger"
        self.admission = fabricated_admission()

    def admitted(self):
        contract.initialize_ledger(self.ledger)
        return contract.admit(self.ledger, self.admission)

    def test_candidate_cannot_authorize_its_own_repair(self):
        with patch.object(contract, "REVIEWED_REPAIR", None):
            with self.assertRaisesRegex(ValueError, "no reviewed repair"):
                contract.validate_admission(fabricated_repair(self.admission))

    def repair(self):
        value = fabricated_repair(self.admission)
        approval = reviewed_repair(value)
        approval.start()
        self.addCleanup(approval.stop)
        return value

    def test_execution_never_creates_or_resets_a_ledger(self):
        with self.assertRaises(FileNotFoundError):
            contract.admit(self.ledger, self.admission)
        directory = self.admitted()
        self.assertEqual(contract.admit(self.ledger, self.admission), directory)
        changed = copy.deepcopy(self.admission)
        changed["source"]["tree"] = "f" * 40
        with self.assertRaisesRegex(ValueError, "different artifacts"):
            contract.admit(self.ledger, changed)
        with self.assertRaises(FileExistsError):
            contract.initialize_ledger(self.ledger)

    def test_orphan_receipt_stops_before_claim(self):
        directory = self.admitted()
        for environment in ("local-metal", "hosted-metal"):
            with self.subTest(environment=environment):
                result = directory / (environment + ".result.json")
                contract.save(result, {"foreign": True})
                with self.assertRaises(FileExistsError):
                    contract.claim_environment(directory, environment)
                self.assertEqual(contract.read(result), {"foreign": True})
                self.assertFalse((directory / (environment + ".start.json")).exists())

    def test_local_claim_is_single_use_even_without_output(self):
        directory = self.admitted()
        output = contract.claim_environment(directory, "local-metal")
        self.assertFalse(output.exists())
        with self.assertRaises(FileExistsError):
            contract.claim_environment(directory, "local-metal")
        with self.assertRaises(FileNotFoundError):
            contract.claim_environment(directory, "hosted-metal")

    def test_receipt_without_local_rounds_cannot_start_hosted(self):
        directory = self.admitted()
        contract.claim_environment(directory, "local-metal")
        contract.finish_environment(directory, "local-metal", fabricated_result(self.admission))
        with self.assertRaises((ValueError, FileNotFoundError)):
            contract.reserve_environment(directory, "hosted-metal")
        for suffix in ("start", "owner"):
            self.assertFalse((directory / f"hosted-metal.{suffix}.json").exists())

    def finish_local(self, directory):
        from test_byte_release_handoff import verified_body
        start = contract.read(directory / "local-metal.start.json")
        result = verified_body(directory / "local-metal", self.admission, start)
        contract.finish_environment(directory, "local-metal", result)

    def test_reserved_dispatch_excludes_a_second_execution_on_the_origin(self):
        for marker in ("dispatch", "dispatch-response", "run", "import"):
            with self.subTest(marker=marker):
                ledger = self.ledger.parent / marker
                contract.initialize_ledger(ledger)
                directory = contract.admit(ledger, self.admission)
                contract.claim_environment(directory, "local-metal")
                self.finish_local(directory)
                path = directory / f"hosted-metal.{marker}.json"
                contract.save(path, {})
                with self.assertRaises((ValueError, FileExistsError)):
                    contract.reserve_environment(directory, "hosted-metal")
                self.assertFalse((directory / "hosted-metal.start.json").exists())

    def test_interleaved_dispatch_and_execution_cannot_both_win(self):
        for marker in ("start", "dispatch"):
            with self.subTest(first=marker):
                ledger = self.ledger.parent / marker
                contract.initialize_ledger(ledger)
                directory = contract.admit(ledger, self.admission)
                contract.claim_environment(directory, "local-metal")
                self.finish_local(directory)
                original = contract.save

                def execute():
                    contract.reserve_environment(directory, "hosted-metal")

                def dispatch():
                    contract.reserve_dispatch(directory, {"synthetic": True})

                first, other = (execute, dispatch) if marker == "start" else (dispatch, execute)

                def interrupt(path, data):
                    if path.name in ("hosted-metal.owner.json", f"hosted-metal.{marker}.json"):
                        with patch.object(contract, "save", original):
                            other()
                    original(path, data)

                with patch.object(contract, "save", side_effect=interrupt), self.assertRaises(FileExistsError):
                    first()
                # The losing writer must not make the winner's result unrecoverable.
                self.assertEqual(sum((directory / f"hosted-metal.{suffix}.json").exists()
                                     for suffix in ("start", "dispatch")), 1)
                self.assertFalse((directory / f"hosted-metal.{marker}.json").exists())

    def test_interrupted_ownership_is_never_reusable(self):
        directory = self.admitted()
        contract.claim_environment(directory, "local-metal")
        self.finish_local(directory)
        contract.save(directory / "hosted-metal.owner.json", {})
        with self.assertRaises(FileExistsError):
            contract.reserve_environment(directory, "hosted-metal")
        with self.assertRaises(FileExistsError):
            contract.reserve_dispatch(directory, {"synthetic": True})
        self.assertFalse((directory / "hosted-metal.start.json").exists())
        self.assertFalse((directory / "hosted-metal.dispatch.json").exists())

    def test_hosted_requires_matching_three_round_local_success(self):
        directory = self.admitted()
        contract.claim_environment(directory, "local-metal")
        result = fabricated_result(self.admission)
        for mutate in (lambda r: r["rounds"].pop(), lambda r: r["rounds"].reverse(),
                       lambda r: r.update(budget_seconds=14400),
                       lambda r: r.update(admission_sha256="0" * 64),
                       lambda r: r["rounds"][1].update(returncode=1)):
            bad = copy.deepcopy(result)
            mutate(bad)
            with self.assertRaises(ValueError):
                contract.finish_environment(directory, "local-metal", bad)
        self.finish_local(directory)
        self.assertEqual(contract.claim_environment(directory, "hosted-metal"), directory / "hosted-metal")
        with self.assertRaises(FileExistsError):
            contract.claim_environment(directory, "hosted-metal")
        hosted = fabricated_result(self.admission, "hosted-metal")
        with self.assertRaisesRegex(ValueError, "three verified rounds"):
            contract.finish_environment(directory, "hosted-metal", dict(hosted, budget_seconds=5400))
        contract.finish_environment(directory, "hosted-metal", hosted)

    def test_summary_alone_is_not_a_terminal_failure(self):
        directory = self.admitted()
        receipt = {"admission_sha256": contract.digest(self.admission), "status": "failed",
                   "release_ready": False, "evidence_sha256": "d" * 64}
        contract.save(directory / "local-metal.result.json", receipt)
        with self.assertRaisesRegex(ValueError, "missing start"):
            contract.admit(self.ledger, self.repair())

    def test_failure_is_bound_to_the_claim_and_terminal_bytes(self):
        directory = self.admitted()
        output = contract.claim_environment(directory, "local-metal")
        output.mkdir()
        result = fabricated_result(self.admission, status="failed")
        contract.save(output / "result.json", result)
        contract.finish_environment(directory, "local-metal", result)
        for file in (output / "result.json", directory / "local-metal.start.json"):
            original = file.read_bytes()
            file.write_bytes(contract.encoded(dict(contract.read(file), environment="hosted-metal")))
            with self.assertRaisesRegex(ValueError, "previous result"):
                contract.admit(self.ledger, self.repair())
            file.write_bytes(original)

    def test_version_change_does_not_make_an_implementation_repair(self):
        directory = self.admitted()
        output = contract.claim_environment(directory, "local-metal")
        output.mkdir()
        result = fabricated_result(self.admission, status="failed")
        contract.save(output / "result.json", result)
        contract.finish_environment(directory, "local-metal", result)
        repair = self.repair()
        repair["source"] = self.admission["source"]
        for build in repair["builds"].values():
            build["source_commit"] = self.admission["source"]["commit"]
        repair["version"] = "0.4.36"
        for wheel in repair["wheels"].values():
            wheel["version"] = repair["version"]
        with self.assertRaisesRegex(ValueError, "unchanged retry"):
            contract.admit(self.ledger, repair)

    def test_failure_blocks_hosted_and_admits_only_one_changed_repair(self):
        directory = self.admitted()
        output = contract.claim_environment(directory, "local-metal")
        repair = self.repair()
        with self.assertRaisesRegex(ValueError, "unfinished"):
            contract.admit(self.ledger, repair)
        failed = fabricated_result(self.admission, status="failed")
        contract.finish_environment(directory, "local-metal", failed)
        with self.assertRaisesRegex(ValueError, "body is missing"):
            contract.admit(self.ledger, repair)
        output.mkdir()
        contract.save(output / "result.json", failed)
        with self.assertRaisesRegex(ValueError, "completed matching local"):
            contract.claim_environment(directory, "hosted-metal")
        wrong = dict(repair, prior_admission_sha256="0" * 64)
        with reviewed_repair(wrong), self.assertRaisesRegex(ValueError, "wrong predecessor"):
            contract.admit(self.ledger, wrong)
        for changed, message in ((wrong, "no reviewed repair"),
                                 (dict(repair, source=dict(repair["source"], tree=self.admission["source"]["tree"])),
                                  "unchanged retry")):
            with self.assertRaisesRegex(ValueError, message):
                contract.admit(self.ledger, changed)
        second = contract.admit(self.ledger, repair)
        self.assertEqual(second.name, "candidate-2")
        with self.assertRaisesRegex(ValueError, "superseded"):
            contract.claim_environment(directory, "local-metal")
        with self.assertRaises(ValueError):
            contract.admit(self.ledger, dict(repair, candidate=3))

    def test_success_is_not_permission_for_another_candidate(self):
        directory = self.admitted()
        output = contract.claim_environment(directory, "local-metal")
        output.mkdir()
        success = fabricated_result(self.admission)
        contract.save(output / "result.json", success)
        contract.finish_environment(directory, "local-metal", success)
        with self.assertRaisesRegex(ValueError, "terminal failure"):
            contract.admit(self.ledger, self.repair())


if __name__ == "__main__":
    unittest.main()
