"""CPU-only archive and saved-evidence checks; no native imports or network."""
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import byte_release_handoff as handoff
import run_byte_release_qualification as runner
from test_byte_release_artifacts import wheel as fake_wheel
from test_byte_release_contract import fabricated_admission, fabricated_repair, fabricated_result, reviewed_repair
from test_run_byte_release_qualification import fake_round

c = handoff.contract


def accepted_ledger(root, admission=None):
    if admission is None:
        admission = fabricated_admission()
    wheel = fake_wheel(root, version=admission["version"])
    admission["wheels"]["macos"] = handoff.artifacts.wheel_inventory(wheel)
    admission["builds"]["macos"]["wheel_sha256"] = admission["wheels"]["macos"]["sha256"]
    ledger = root / "ledger"
    if admission["candidate"] == 1:
        c.initialize_ledger(ledger)
    directory = c.admit(ledger, admission)
    environment = c.claim_environment(directory, "local-metal")
    schedule = verified_body(environment, admission, c.read(directory / "local-metal.start.json"))
    c.finish_environment(directory, "local-metal", schedule)
    return ledger, wheel, admission


def verified_body(environment, admission, claim):
    environment.mkdir()
    package = c.expected_installed_identity(admission["wheels"]["macos"])
    schedule = fabricated_result(admission, environment.name)
    c.save(environment / "start.json", dict(schedule, status="incomplete", rounds=[]))
    for index in range(3):
        location = environment / f"round-{index + 1}"
        row = schedule["rounds"][index]
        row.update(command_sha256=c.digest(["synthetic", environment.name, index]),
                   budget_remaining_seconds=float(schedule["budget_seconds"] - index - 1))
        start = dict(round=index + 1, status="started", claim_sha256=c.digest(claim),
                     environment=environment.name, admission_sha256=c.digest(admission),
                     command_sha256=row["command_sha256"],
                     budget_remaining_seconds=row["budget_remaining_seconds"])
        fake_round(location, admission, package, start)
        with patch.object(c, "source_identity", return_value=admission["source"]):
            sha = runner.verify_round(location, index, admission, package)
        row["evidence_sha256"] = sha
        c.save(location / "result.json", row)
    c.save(environment / "result.json", schedule)
    return schedule


class HandoffOffline(unittest.TestCase):
    def test_interpreter_audit_uses_the_sealed_source_not_the_recipient(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, wheel, admission = accepted_ledger(root)
            directory = ledger / "candidate-1"
            commands = runner.replay.SETUP_COMMANDS[:-1] + (("file", "-b", "/other/host/bin/python3"),)
            with patch.object(runner.replay, "SETUP_COMMANDS", commands):
                self.assertEqual(handoff.verify_environment(directory, "local-metal"), admission)
                packet = root / "input.zip"
                receipt = handoff.pack_input(ledger, wheel, packet)
                target = root / "recipient"
                handoff.unpack(packet, target, receipt["archive_sha256"], "input", c.digest(admission))
                self.assertEqual(handoff.verify_environment(target / "ledger/candidate-1", "local-metal"), admission)
                location = directory / "local-metal/round-1"
                package = c.expected_installed_identity(admission["wheels"]["macos"])
                with self.assertRaisesRegex(ValueError, "live allowlist"):
                    runner.verify_round_payload(location, 0, admission, package)

    def test_recipient_interpreter_cannot_replace_the_source_or_its_child(self):
        for defect in ("parent", "child", "claim"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                ledger, _, admission = accepted_ledger(root)
                location = ledger / "candidate-1/local-metal/round-1"
                package = c.expected_installed_identity(admission["wheels"]["macos"])
                commands = runner.replay.SETUP_COMMANDS[:-1] + (("file", "-b", "/other/host/bin/python3"),)
                if defect == "claim":
                    path = location / "worker-start.json"
                    path.write_bytes(c.encoded(dict(c.read(path), interpreter_file=commands[-1][2])))
                else:
                    names = ("children/0000/child-result.json",) if defect == "child" else (
                        "worker-result.json", "numeric-result.json")
                    for name in names:
                        path = location / name
                        path.write_bytes(c.encoded(dict(c.read(path), setup_subprocesses=[list(commands[-1])])))
                with patch.object(runner.replay, "SETUP_COMMANDS", commands), self.assertRaises(ValueError):
                    runner.verify_round_payload(location, 0, admission, package, archived=True)

    def test_self_consistent_reseal_cannot_omit_or_replace_numerical_evidence(self):
        for defect in ("summary_only", "runtime.json", "numeric-result.json", "test-04/result.json",
                       "children/0001/child-result.json", "children/0002/child-start.json",
                       "numeric_mismatch", "test-09/long/result.json"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                ledger, _, _ = accepted_ledger(root)
                directory = ledger / "candidate-1"
                output = directory / "local-metal"
                location = output / "round-1"
                result = c.read(output / "result.json")
                row = result["rounds"][0]
                seal_path = location / "verified-files.json"
                seal = c.read(seal_path)
                if defect == "summary_only":
                    keep = {"start.json", "worker-start.json", "worker-result.json"}
                    for name in set(seal) - keep:
                        (location / name).rename(root / ("saved-" + c.digest(name)))
                        del seal[name]
                elif defect == "numeric_mismatch":
                    path = location / "numeric-result.json"
                    path.write_bytes(c.encoded(dict(c.read(path), tests=[])))
                    seal[path.name] = handoff.artifacts.sha256(path)
                else:
                    (location / defect).rename(root / "retained")
                    del seal[defect]
                seal_path.write_bytes(c.encoded(seal))
                row["evidence_sha256"] = c.digest(seal)
                (location / "result.json").write_bytes(c.encoded(row))
                (output / "result.json").write_bytes(c.encoded(result))
                receipt = directory / "local-metal.result.json"
                receipt.write_bytes(c.encoded(dict(c.read(receipt), evidence_sha256=c.digest(result))))
                with self.assertRaises((ValueError, FileNotFoundError)):
                    c.reserve_environment(directory, "hosted-metal")
                self.assertFalse((directory / "hosted-metal.owner.json").exists())

    def test_interrupted_numeric_result_must_match_invocation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, _, admission = accepted_ledger(root)
            output = ledger / "candidate-1/local-metal"
            claim = c.read(output.parent / "local-metal.start.json")
            result = c.read(output / "result.json")
            row = result["rounds"][-1]
            row.update(status="timeout")
            del row["returncode"], row["evidence_sha256"]
            result["status"] = "timeout"
            c.validate_result(admission, "local-metal", claim, result)
            last = output / "round-3"
            for name in ("verified-files.json", "result.json", "worker-result.json"):
                (last / name).rename(root / ("saved-" + name))
            handoff.verify_retained_rounds(output, admission, result, claim)
            shutil.copyfile(output / "round-2/numeric-result.json", last / "numeric-result.json")
            with self.assertRaises(ValueError):
                handoff.verify_retained_rounds(output, admission, result, claim)

    def test_round_identity_is_inside_the_seal(self):
        for defect in ("duplicate", "start.json", "worker-result.json", "worker-start.json"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                ledger, _, _ = accepted_ledger(root)
                directory = ledger / "candidate-1"
                output = directory / "local-metal"
                one, two = output / "round-1", output / "round-2"
                result = c.read(output / "result.json")
                row = result["rounds"][1]
                if defect == "duplicate":
                    two.rename(root / "retained-second")
                    shutil.copytree(one, two)
                    row.update(result["rounds"][0], round=2)
                else:
                    replacement = c.read(one / defect)
                    (two / defect).write_bytes(c.encoded(replacement))
                    seal_path = two / "verified-files.json"
                    seal = c.read(seal_path)
                    seal[defect] = handoff.artifacts.sha256(two / defect)
                    seal_path.write_bytes(c.encoded(seal))
                    row["evidence_sha256"] = c.digest(seal)
                (two / "result.json").write_bytes(c.encoded(row))
                (output / "result.json").write_bytes(c.encoded(result))
                receipt = directory / "local-metal.result.json"
                receipt.write_bytes(c.encoded(dict(c.read(receipt), evidence_sha256=c.digest(result))))
                with self.assertRaises(ValueError):
                    handoff.verify_environment(directory, "local-metal")

    def test_repair_handoff_checks_the_failed_predecessor_on_both_sides(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger = root / "ledger"
            c.initialize_ledger(ledger)
            first = fabricated_admission()
            directory = c.admit(ledger, first)
            output = c.claim_environment(directory, "local-metal")
            output.mkdir()
            failed = fabricated_result(first, status="failed")
            c.save(output / "result.json", failed)
            c.finish_environment(directory, "local-metal", failed)
            second = fabricated_repair(first)
            with reviewed_repair(second):
                _, wheel, second = accepted_ledger(root, second)
                archive = root / "input.zip"
                receipt = handoff.pack_input(ledger, wheel, archive)
                decoded = root / "decoded"
                handoff.unpack(archive, decoded, receipt["archive_sha256"], "input", c.digest(second))
                c.admit(decoded / "ledger", second)
                copied = decoded / "ledger/candidate-1/local-metal/result.json"
                self.assertEqual(c.read(copied), failed)
                copied.unlink()
                with self.assertRaisesRegex(ValueError, "body is missing"):
                    c.admit(decoded / "ledger", second)
                (output / "result.json").unlink()
                with self.assertRaisesRegex(ValueError, "body is missing"):
                    handoff.pack_input(ledger, wheel, root / "rejected.zip")
                self.assertFalse((root / "rejected.zip").exists())

    def test_changed_start_cannot_authorize_the_same_rounds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, wheel, _ = accepted_ledger(root)
            claim = ledger / "candidate-1/local-metal.start.json"
            claim.write_bytes(c.encoded(dict(c.read(claim), pid=0)))
            with self.assertRaisesRegex(ValueError, "claim differs"):
                handoff.pack_input(ledger, wheel, root / "rejected.zip")

    def test_accepted_local_chain_and_complete_packet_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, wheel, admission = accepted_ledger(root)
            self.assertEqual(handoff.verify_environment(ledger / "candidate-1", "local-metal"), admission)
            archive = root / "input.zip"
            receipt = handoff.pack_input(ledger, wheel, archive)
            output = root / "decoded"
            manifest = handoff.unpack(archive, output, receipt["archive_sha256"], "input", c.digest(admission))
            self.assertIn("wheel/" + wheel.name, manifest["files"])
            self.assertEqual(handoff.verify_environment(output / "ledger/candidate-1", "local-metal"), admission)
            self.assertFalse((ledger / "candidate-1/hosted-metal.start.json").exists())
            self.assertFalse((ledger / "candidate-1/hosted-metal.dispatch.json").exists())
            self.assertFalse(receipt["release_ready"])
            with self.assertRaises(FileExistsError):
                handoff.unpack(archive, output, receipt["archive_sha256"], "input", c.digest(admission))

    def test_changed_round_bytes_and_receipt_do_not_transfer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, _wheel, _admission = accepted_ledger(root)
            directory = ledger / "candidate-1"
            path = directory / "local-metal/round-1/worker-result.json"
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "bytes changed"):
                handoff.verify_environment(directory, "local-metal")
            path.write_bytes(original)
            receipt = directory / "local-metal.result.json"
            value = c.read(receipt)
            value["evidence_sha256"] = "0" * 64
            receipt.write_bytes(c.encoded(value))
            with self.assertRaisesRegex(ValueError, "acceptance receipt"):
                handoff.verify_environment(directory, "local-metal")

    def test_resealed_result_cannot_borrow_the_other_environment_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, _wheel, _admission = accepted_ledger(root)
            directory = ledger / "candidate-1"
            result_path = directory / "local-metal/result.json"
            receipt_path = directory / "local-metal.result.json"
            result, receipt = c.read(result_path), c.read(receipt_path)
            result["budget_seconds"] = 14400
            receipt["evidence_sha256"] = c.digest(result)
            result_path.write_bytes(c.encoded(result))
            receipt_path.write_bytes(c.encoded(receipt))
            with self.assertRaisesRegex(ValueError, "acceptance receipt"):
                handoff.verify_environment(directory, "local-metal")

    def test_hosted_return_paths_must_be_available_before_packing(self):
        for stale in ("hosted-metal", "hosted-metal.result.json", "hosted-metal.dispatch-response.json",
                      "hosted-metal.import.json"):
            with self.subTest(stale=stale), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                ledger, wheel, _ = accepted_ledger(root)
                path = ledger / "candidate-1" / stale
                if stale == "hosted-metal":
                    path.mkdir()
                else:
                    try:
                        path.symlink_to(root / "absent")
                    except (OSError, NotImplementedError):
                        self.skipTest("symlinks unavailable")
                with self.assertRaisesRegex(ValueError, "already reserved"):
                    handoff.pack_input(ledger, wheel, root / "forbidden.zip")
                self.assertFalse((root / "forbidden.zip").exists())

    def test_environment_start_must_identify_the_same_schedule(self):
        with tempfile.TemporaryDirectory() as temporary:
            ledger, _, _admission = accepted_ledger(Path(temporary).resolve())
            directory = ledger / "candidate-1"
            path = directory / "local-metal/start.json"
            original = c.read(path)
            for change in (dict(environment="hosted-metal"), dict(admission_sha256="b" * 64),
                           dict(budget_seconds=14400), dict(status="verified_rounds"), dict(rounds=[{}])):
                with self.subTest(change=change):
                    path.write_bytes(c.encoded(dict(original, **change)))
                    with self.assertRaisesRegex(ValueError, "schedule start"):
                        handoff.verify_environment(directory, "local-metal")

    def test_hosted_reservation_cannot_be_repacked_as_a_fresh_attempt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, wheel, _admission = accepted_ledger(root)
            c.save(ledger / "candidate-1/hosted-metal.dispatch.json", {"synthetic": True})
            with self.assertRaisesRegex(ValueError, "already reserved"):
                handoff.pack_input(ledger, wheel, root / "forbidden.zip")

    def test_wrong_outer_digest_kind_and_admission_reject(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = root / "data.json"
            source.write_bytes(b"{}")
            archive = root / "result.zip"
            receipt = handoff.pack({"data.json": source}, archive, "result", "a" * 64)
            for index, (sha, kind, admission) in enumerate((("0" * 64, "result", "a" * 64),
                    (receipt["archive_sha256"], "input", "a" * 64),
                    (receipt["archive_sha256"], "result", "b" * 64))):
                with self.subTest(index=index), self.assertRaises(ValueError):
                    handoff.unpack(archive, root / str(index), sha, kind, admission)

    def test_unsafe_archive_members_and_incomplete_manifest_reject(self):
        for defect in ("traversal", "link", "duplicate", "missing", "changed", "extra", "private_key"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                member = "../escape" if defect == "traversal" else "input-key.txt" if defect == "private_key" else "data.json"
                manifest = dict(schema=handoff.SCHEMA, kind="result", admission_sha256="a" * 64,
                                release_ready=False, files={member: {"bytes": 2, "sha256": c.digest({})}})
                archive = root / "bad.zip"
                with zipfile.ZipFile(archive, "w") as output, warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    output.writestr(handoff.MANIFEST, c.encoded(manifest))
                    if defect != "missing":
                        info = zipfile.ZipInfo(member)
                        if defect == "link":
                            info.create_system = 3
                            info.external_attr = (stat.S_IFLNK | 0o777) << 16
                        output.writestr(info, b"[]" if defect == "changed" else b"{}")
                    if defect == "duplicate":
                        output.writestr(member, b"{}")
                    if defect == "extra":
                        output.writestr("extra.json", b"{}")
                with self.assertRaises(ValueError):
                    handoff.unpack(archive, root / "decoded", handoff.artifacts.sha256(archive), "result", "a" * 64)

    def test_pinned_file_change_and_limits_fail_before_transport(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = root / "data.json"
            source.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "frozen identity"):
                handoff.pack({"data.json": source}, root / "wrong.zip", "result", "a" * 64,
                             {"data.json": {"bytes": 2, "sha256": "0" * 64}})
            with patch.object(handoff, "MAX_TOTAL", 1), self.assertRaisesRegex(ValueError, "total size"):
                handoff.pack({"data.json": source}, root / "large.zip", "result", "a" * 64)
            source.unlink()
            source.symlink_to(root / "missing")
            with self.assertRaisesRegex(ValueError, "symbolic"):
                handoff.pack({"data.json": source}, root / "link.zip", "result", "a" * 64)


if __name__ == "__main__":
    unittest.main()
