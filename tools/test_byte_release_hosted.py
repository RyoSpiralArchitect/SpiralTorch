"""Hosted ownership tests with mocked GitHub; never submit a real workflow."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import byte_release_hosted as hosted
from test_byte_release_contract import fabricated_admission, fabricated_repair, reviewed_repair
from test_byte_release_handoff import accepted_ledger, verified_body

c = hosted.c
HEAD = "f" * 40
RECIPIENT = "age1" + "q" * 58  # Shape-only fake; age validates real checksums before execution.
SECRET = {"name": "ST_BYTE_RELEASE_CANDIDATE_1_INPUT_IDENTITY"}


def fake_run():
    return dict(id=123, run_attempt=1, event="workflow_dispatch", head_sha=HEAD,
                head_branch=hosted.branch(1), status="in_progress", conclusion=None)


def saved_dispatch(admission):
    inputs = dict(candidate="1", source_commit=admission["source"]["commit"], admission_sha256=c.digest(admission),
                  input_plaintext_sha256="b" * 64, input_ciphertext_sha256="c" * 64, result_recipient=RECIPIENT)
    return dict(schema=hosted.SCHEMA, admission_sha256=c.digest(admission), controller_commit=HEAD,
                candidate=1, branch=hosted.branch(1), release_ready=False, inputs=inputs)


def saved_binding(admission):
    return dict(schema=hosted.SCHEMA, admission_sha256=c.digest(admission), controller_commit=HEAD,
                run_attempt=1, run_id=123, dispatch_sha256=c.digest(saved_dispatch(admission)), release_ready=False)


class HostedOffline(unittest.TestCase):
    def test_verifier_source_drift_stops_before_first_unpack_not_as_candidate_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, _, admission = self.prepare(root)
            directory = ledger / "candidate-1"
            c.reserve_dispatch(directory, saved_dispatch(admission))
            c.save(directory / "hosted-metal.run.json", saved_binding(admission))
            verifier = root / "changed-source"
            verifier.mkdir()
            with patch.object(hosted, "ROOT", verifier), \
                    patch.object(hosted.handoff, "unpack", side_effect=AssertionError("consumed archive")) as unpack, \
                    patch.object(hosted, "unique_run", return_value=dict(fake_run(), status="completed", conclusion="success")):
                with self.assertRaisesRegex(ValueError, "verifier source"):
                    hosted.recover_result(directory, "unused", "1" * 64)
                unpack.assert_not_called()
            for name in ("hosted-return-123", "hosted-metal", "hosted-metal.start.json",
                         "hosted-metal.result.json", "hosted-metal.import.json"):
                self.assertFalse((directory / name).exists())

    def test_shadow_package_does_not_replace_the_pinned_recovery_verifier(self):
        admission = fabricated_admission()
        for module in ("run_byte_release_qualification", "byte_release_evidence"):
            with self.subTest(module=module), tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules):
                tools = Path(temporary).resolve()
                package = tools / module
                package.mkdir()
                (package / "__init__.py").write_bytes(b"raise KeyError('shadow')\n")
                sys.modules.pop(module, None)
                with patch.object(sys, "path", [str(tools), *sys.path]), self.assertRaisesRegex(ValueError, "verifier"):
                    hosted._verify_recovery_sources(admission)
        hosted._verify_recovery_sources(admission)

    def test_local_drift_after_unpack_leaves_original_available_for_inspection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, _, admission = self.prepare(root)
            directory = ledger / "candidate-1"
            c.reserve_dispatch(directory, saved_dispatch(admission))
            c.save(directory / "hosted-metal.run.json", saved_binding(admission))
            evidence = root / "evidence"
            evidence.mkdir()
            c.save(evidence / "hosted-context.json", {"admitted": False})
            archive = root / "original.zip"
            packet = hosted.pack_result(evidence, root / "missing", 1, archive, c.digest(admission))
            run = dict(fake_run(), status="completed", conclusion="cancelled")
            with patch.object(hosted, "unique_run", return_value=run):
                with patch.object(hosted, "_verify_recovery_sources", side_effect=[None, ValueError("drift")]), \
                        self.assertRaisesRegex(ValueError, "drift"):
                    hosted.recover_result(directory, archive, packet["archive_sha256"])
                self.assertEqual(c.artifacts.sha256(archive), packet["archive_sha256"])
                self.assertFalse((directory / "hosted-return-123").exists())
                hosted.handoff.require_vacant_hosted_output(directory, recovering=True)
                # Same original archive, no new run, no candidate failure until import.
                self.assertEqual(hosted.recover_result(directory, archive, packet["archive_sha256"])["status"], "failed")
                with self.assertRaisesRegex(ValueError, "already exists"):
                    hosted.recover_result(directory, archive, packet["archive_sha256"])

    def test_internally_consistent_but_replaced_pair_cannot_reuse_bound_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            ledger, _, admission = self.prepare(Path(temporary).resolve())
            directory = ledger / "candidate-1"
            altered = saved_dispatch(admission)
            altered["inputs"]["result_recipient"] = "age1" + "r" * 58
            c.reserve_dispatch(directory, altered)
            c.save(directory / "hosted-metal.run.json", saved_binding(admission))
            with patch.object(hosted, "unique_run", return_value=fake_run()) as observed:
                with self.assertRaises(ValueError):
                    hosted.bind_run(directory)
                with self.assertRaises(ValueError):
                    hosted.recover_result(directory, "unused", "1" * 64)
                observed.assert_not_called()

    def test_reserved_claim_and_owner_must_agree_before_observation(self):
        for defect in ("unowned", "execute", "changed", "misbound"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                ledger, _, admission = self.prepare(Path(temporary))
                directory = ledger / "candidate-1"
                claim = saved_dispatch(admission)
                if defect == "misbound":
                    claim["inputs"]["admission_sha256"] = "0" * 64
                if defect != "unowned":
                    c.reserve_hosted_owner(directory, "execute" if defect == "execute" else "dispatch", claim)
                if defect == "changed":
                    claim["inputs"]["input_ciphertext_sha256"] = "3" * 64
                c.save(directory / "hosted-metal.dispatch.json", claim)
                c.save(directory / "hosted-metal.run.json", saved_binding(admission))
                with patch.object(hosted, "unique_run", return_value=fake_run()) as observed:
                    with self.assertRaises(ValueError):
                        hosted.bind_run(directory)
                    with self.assertRaises(ValueError):
                        hosted.recover_result(directory, "unused", "1" * 64)
                    observed.assert_not_called()

    def test_old_client_cannot_bind_or_consume_a_different_transport(self):
        for defect in ("dispatch", "binding"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                ledger, _, admission = self.prepare(Path(temporary))
                directory = ledger / "candidate-1"
                v2 = "spiraltorch.byte_release.hosted.v2"
                base = dict(admission_sha256=c.digest(admission), controller_commit=HEAD, release_ready=False)
                c.reserve_dispatch(directory,
                                   dict(saved_dispatch(admission), schema=v2 if defect == "dispatch" else hosted.SCHEMA))
                with patch.object(hosted, "unique_run", return_value=fake_run()) as observed:
                    if defect == "dispatch":
                        with self.assertRaisesRegex(ValueError, "dispatch belongs"):
                            hosted.bind_run(directory)
                        self.assertFalse((directory / "hosted-metal.run.json").exists())
                    c.save(directory / "hosted-metal.run.json",
                           dict(base, run_id=123, run_attempt=1, schema=v2 if defect == "binding" else hosted.SCHEMA))
                    with self.assertRaisesRegex(ValueError, "another dispatch"):
                        hosted.recover_result(directory, "unused", "f" * 64)
                    observed.assert_not_called()
                    self.assertFalse((directory / "hosted-metal").exists())

    def test_preflight_rechecks_decision_and_output_before_claim(self):
        for changed in ("decision", "hosted-metal", "hosted-metal.run.json"):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as temporary:
                ledger, receipt, admission = self.prepare(Path(temporary))
                directory = ledger / "candidate-1"
                answers = iter([{"object": {"sha": HEAD}}, {"total_count": 0, "workflow_runs": []}, SECRET, None])

                def remote(*_args):
                    response = next(answers)
                    if response is SECRET:
                        if changed == "decision":
                            (ledger / "decision.json").write_text("{}")
                        else:
                            (directory / changed).mkdir()
                    return response

                with patch.object(hosted.handoff, "verify_environment", return_value=admission), \
                        patch.object(hosted, "controller_identity", return_value=(HEAD, {"sha256": "e" * 64})), \
                        patch.object(hosted, "api", side_effect=remote) as api:
                    with self.assertRaises(ValueError):
                        hosted.dispatch(ledger, "unused", receipt, RECIPIENT, execute=True)
                    self.assertEqual(api.call_count, 3)
                    self.assertFalse((directory / "hosted-metal.dispatch.json").exists())

    def test_preflight_rechecks_local_admission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, _, admission = accepted_ledger(root)
            directory = ledger / "candidate-1"
            receipt = root / "packet.json"
            c.save(receipt, dict(schema=hosted.handoff.SCHEMA, kind="input", admission_sha256=c.digest(admission),
                                 archive_sha256="d" * 64, release_ready=False))
            answers = iter([{"object": {"sha": HEAD}}, {"total_count": 0, "workflow_runs": []}, SECRET, None])

            def remote(*_args):
                response = next(answers)
                if response is SECRET:
                    (directory / "admission.json").unlink()
                return response

            with patch.object(hosted, "controller_identity", return_value=(HEAD, {"sha256": "e" * 64})), \
                    patch.object(hosted, "api", side_effect=remote) as api:
                with self.assertRaises((ValueError, FileNotFoundError)):
                    hosted.dispatch(ledger, "unused", receipt, RECIPIENT, execute=True)
                self.assertEqual(api.call_count, 3)
                self.assertFalse((directory / "hosted-metal.dispatch.json").exists())

    def test_preflight_rechecks_a_different_complete_admission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, _, first = accepted_ledger(root)
            other = root / "other"
            other.mkdir()
            second = fabricated_admission()
            second["builds"]["linux"]["receipt_sha256"] = "2" * 64
            replacement, _, second = accepted_ledger(other, second)
            self.assertNotEqual(first, second)
            receipt = root / "packet.json"
            c.save(receipt, dict(schema=hosted.handoff.SCHEMA, kind="input", admission_sha256=c.digest(first),
                                 archive_sha256="d" * 64, release_ready=False))
            answers = iter([{"object": {"sha": HEAD}}, {"total_count": 0, "workflow_runs": []}, SECRET, None])

            def remote(*_args):
                response = next(answers)
                if response is SECRET:
                    ledger.rename(root / "prior")
                    replacement.rename(ledger)
                return response

            with patch.object(hosted, "controller_identity", return_value=(HEAD, {"sha256": "e" * 64})), \
                    patch.object(hosted, "api", side_effect=remote) as api:
                with self.assertRaisesRegex(ValueError, "admission changed"):
                    hosted.dispatch(ledger, "unused", receipt, RECIPIENT, execute=True)
                self.assertEqual(api.call_count, 3)
                self.assertFalse((ledger / "candidate-1/hosted-metal.dispatch.json").exists())
                self.assertEqual(hosted.handoff.verify_environment(ledger / "candidate-1", "local-metal"), second)

    def test_preflight_rechecks_exact_admission_digest(self):
        with tempfile.TemporaryDirectory() as temporary:
            ledger, receipt, admission = self.prepare(Path(temporary))
            different = dict(admission, rounds=3.0)
            self.assertEqual(admission, different)
            self.assertNotEqual(c.digest(admission), c.digest(different))
            with patch.object(hosted.handoff, "verify_environment", side_effect=[admission, different]), \
                    patch.object(hosted, "controller_identity", return_value=(HEAD, {"sha256": "e" * 64})), \
                    patch.object(hosted, "api", side_effect=[{"object": {"sha": HEAD}},
                                 {"total_count": 0, "workflow_runs": []}, SECRET, None]) as api:
                with self.assertRaisesRegex(ValueError, "admission changed"):
                    hosted.dispatch(ledger, "unused", receipt, RECIPIENT, execute=True)
                self.assertEqual(api.call_count, 3)
                self.assertFalse((ledger / "candidate-1/hosted-metal.dispatch.json").exists())

    def test_unowned_output_stops_before_api(self):
        with tempfile.TemporaryDirectory() as temporary:
            ledger, receipt, admission = self.prepare(Path(temporary))
            directory = ledger / "candidate-1"
            (directory / "hosted-metal").mkdir()
            with patch.object(hosted.handoff, "verify_environment", return_value=admission), \
                    patch.object(hosted, "controller_identity", return_value=(HEAD, {"sha256": "e" * 64})), \
                    patch.object(hosted, "api", side_effect=[{"object": {"sha": HEAD}},
                                 {"total_count": 0, "workflow_runs": []}, SECRET, None]) as api:
                with self.assertRaisesRegex(ValueError, "already reserved"):
                    hosted.dispatch(ledger, "unused", receipt, RECIPIENT, execute=True)
                api.assert_not_called()
                self.assertFalse((directory / "hosted-metal.dispatch.json").exists())

    def test_changed_decision_stops_before_dispatch_or_any_api(self):
        for missing in (True, False):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as temporary:
                ledger, receipt, admission = self.prepare(Path(temporary))
                decision = ledger / "decision.json"
                decision.unlink()
                if not missing:
                    c.save(decision, {"decision": "spiraltorch.byte_release.2026-10-25.v1", "candidate_limit": 2})
                with patch.object(hosted.handoff, "verify_environment", return_value=admission), \
                        patch.object(hosted, "controller_identity", return_value=(HEAD, {"sha256": "e" * 64})), \
                        patch.object(hosted, "api", side_effect=[{"object": {"sha": HEAD}},
                                     {"total_count": 0, "workflow_runs": []}, SECRET, None]) as api:
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        hosted.dispatch(ledger, "unused", receipt, RECIPIENT, execute=True)
                    api.assert_not_called()
                self.assertFalse((ledger / "candidate-1/hosted-metal.dispatch.json").exists())

    def test_binding_from_another_transport_blocks_observation(self):
        with tempfile.TemporaryDirectory() as temporary:
            ledger, _, admission = self.prepare(Path(temporary).resolve())
            directory = ledger / "candidate-1"
            c.reserve_dispatch(directory, saved_dispatch(admission))
            c.save(directory / "hosted-metal.run.json",
                   dict(saved_binding(admission), schema="spiraltorch.byte_release.hosted.v2"))
            with patch.object(hosted, "unique_run", return_value=fake_run()) as observed:
                with self.assertRaises(ValueError):
                    hosted.bind_run(directory)
                observed.assert_not_called()

    def test_new_release_uses_distinct_controller_refs(self):
        for n in (1, 2):
            self.assertEqual(hosted.branch(n), f"spiralreality/byte-release-candidate-{n}-v0-4-35")
        for n in (True, 0, 3):
            with self.assertRaises(ValueError):
                hosted.branch(n)

    def test_verified_remote_return_is_bound_and_rechecked_before_import(self):
        for conclusion, defect in (("success", "overflow"), ("success", None), ("success", "numeric"),
                                   ("failure", None), ("failure", "start"),
                                   ("failure", "budget"), ("failure", "rounds"), ("failure", "timeout"),
                                   ("failure", "during"), ("failure", "orphan"), ("failure", "null"),
                                   ("failure", "order"), ("success", "origin"), ("failure", "code"),
                                   ("failure", "seal"), ("success", "local_copy"), ("success", "inputs"),
                                   ("failure", "worker-start"), ("failure", "worker-result")):
            with self.subTest(conclusion=conclusion, defect=defect), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                ledger, _wheel, admission = accepted_ledger(root)
                directory = ledger / "candidate-1"
                c.reserve_dispatch(directory, saved_dispatch(admission))
                self.assertEqual(c.read(directory / "hosted-metal.owner.json")["operation"], "dispatch")
                c.save(directory / "hosted-metal.run.json", saved_binding(admission))
                bundle, evidence = root / "bundle", root / "evidence"
                remote = bundle / "ledger/candidate-1"
                remote.mkdir(parents=True)
                evidence.mkdir()
                c.save(evidence / "hosted-context.json", dict(schema=hosted.SCHEMA, admitted=True, run_id=123,
                       run_attempt=1, controller_commit=HEAD, source_commit=admission["source"]["commit"],
                       inputs_sha256="b" * 64 if defect == "inputs" else c.digest(saved_dispatch(admission)["inputs"]),
                       admission_sha256=c.digest(admission), release_ready=False))
                c.save(remote / "admission.json", admission)
                output = remote / "hosted-metal"
                claim = dict(environment="hosted-metal", admission_sha256=c.digest(admission), release_ready=False)
                c.save(remote / "hosted-metal.start.json", claim)
                if defect in (None, "origin", "inputs", "numeric", "overflow"):
                    result = verified_body(output, admission, claim)
                    if defect in ("numeric", "overflow"):
                        # The retained bytes and digests agree, the resume values do not.
                        location = output / "round-1"
                        long = location / "test-09/long"
                        name = "ordinary-report.json" if defect == "overflow" else "split-64/resumed-report.json"
                        wrong = long / name
                        if defect == "overflow":
                            report = c.read(wrong)
                            report["cases"][0]["final_parameters"][0][0] = 1e100
                            wrong.write_bytes(c.encoded(report))
                        else:
                            wrong.write_bytes(b'{"changed":true}')
                        summary = c.read(long / "result.json")
                        summary["files"][name] = {
                            "bytes": wrong.stat().st_size, "sha256": hosted.handoff.artifacts.sha256(wrong)}
                        (long / "result.json").write_bytes(c.encoded(summary))
                        seal = c.read(location / "verified-files.json")
                        for changed in (wrong, long / "result.json"):
                            seal[changed.relative_to(location).as_posix()] = hosted.handoff.artifacts.sha256(changed)
                        (location / "verified-files.json").write_bytes(c.encoded(seal))
                        row = result["rounds"][0]
                        row["evidence_sha256"] = c.digest(seal)
                        (location / "result.json").write_bytes(c.encoded(row))
                        (output / "result.json").write_bytes(c.encoded(result))
                elif defect == "local_copy":
                    shutil.copytree(directory / "local-metal", output)
                    result = c.read(output / "result.json")
                    result["environment"] = "hosted-metal"
                    result["budget_seconds"] = admission["environment_budget_seconds"]["hosted-metal"]
                    (output / "result.json").write_bytes(c.encoded(result))
                    (output / "start.json").write_bytes(c.encoded(dict(result, status="incomplete", rounds=[])))
                else:
                    # Use the actual scheduler to retain a timeout before
                    # the first command or during a declared round.
                    during = ("during", "order", "code", "seal", "worker-start", "worker-result")
                    remaining = c.schedule.remaining if defect in during else TimeoutError
                    with patch.object(c.schedule, "remaining", side_effect=remaining), \
                            patch.object(c.schedule, "owned_run", side_effect=TimeoutError), \
                            self.assertRaises(TimeoutError):
                        c.schedule.run_three_rounds(output, c.digest(admission), "hosted-metal",
                            lambda *_: [sys.executable, "-I", "-B", "not-run"], self.fail,
                            claim_sha256=c.digest(claim))
                    result = c.read(output / "result.json")
                    if defect == "start":
                        shutil.copyfile(directory / "local-metal/start.json", output / "start.json")
                    elif defect in ("worker-start", "worker-result"):
                        shutil.copyfile(directory / f"local-metal/round-2/{defect}.json", output / f"round-1/{defect}.json")
                    elif defect == "orphan":
                        shutil.copytree(directory / "local-metal/round-1", output / "round-1")
                    elif defect == "seal":
                        shutil.copyfile(directory / "local-metal/round-2/verified-files.json",
                                        output / "round-1/verified-files.json")
                c.finish_environment(remote, "hosted-metal", result)
                receipt_path = remote / "hosted-metal.result.json"
                if defect == "origin":
                    path = remote / "hosted-metal.start.json"
                    altered = dict(c.read(path), origin="coordinator_observed_terminal_run", run_id=456)
                    path.write_bytes(c.encoded(altered))
                    receipt_path.write_bytes(c.encoded(dict(c.read(receipt_path), start_sha256=c.digest(altered))))
                if defect in ("budget", "rounds", "null", "order", "code"):
                    # Preserve a valid receipt for the conflicting native result.
                    if defect == "budget":
                        result["budget_seconds"] = admission["environment_budget_seconds"]["local-metal"]
                    elif defect == "null":
                        result["rounds"] = None
                    elif defect == "order":
                        result["rounds"][0]["round"] = 2
                    elif defect == "code":
                        result["rounds"][0]["returncode"] = 1
                    else:
                        result["planned_rounds"] = 2
                    (remote / "hosted-metal/result.json").write_bytes(c.encoded(result))
                    receipt_path.write_bytes(c.encoded(dict(c.read(receipt_path), evidence_sha256=c.digest(result))))
                archive = root / "result.zip"
                packet = hosted.pack_result(evidence, bundle, 1, archive, c.digest(admission))
                with patch.object(hosted, "unique_run", return_value=dict(fake_run(), status="completed", conclusion=conclusion)):
                    imported = hosted.recover_result(directory, archive, packet["archive_sha256"])
                    success = conclusion == "success" and not defect
                    expected = "verified_rounds" if success else "failed"
                    self.assertEqual(imported["status"], "timeout" if defect in ("timeout", "during") else expected)
                    with self.assertRaisesRegex(ValueError, "already exists"):
                        hosted.recover_result(directory, archive, packet["archive_sha256"])
                self.assertTrue((directory / "hosted-return-123/hosted-context.json").is_file())
                self.assertFalse(imported["release_ready"])
                if success:
                    hosted.handoff.verify_environment(directory, "hosted-metal")
                elif defect in ("timeout", "during"):
                    self.assertEqual(c.read(directory / "hosted-metal/result.json"), result)
                    self.assertEqual(c.read(directory / "hosted-metal.result.json")["evidence_sha256"], c.digest(result))
                else:
                    derived = c.read(directory / "hosted-metal/result.json")
                    self.assertEqual(derived["origin"], "coordinator_observed_terminal_run")
                    self.assertEqual(derived["gpu_execution"], "not_inferred")
                    self.assertEqual(derived["reason"], "missing_or_invalid_remote_acceptance" if defect
                                     else "numerical_rounds_returned_but_hosted_job_did_not_succeed")
                    if defect:
                        raw = directory / "hosted-return-123/ledger/candidate-1/hosted-metal"
                        self.assertEqual(c.read(raw / "start.json")["environment"],
                                         "local-metal" if defect == "start" else "hosted-metal")
                        self.assertEqual(c.encoded(c.read(raw / "result.json")), c.encoded(result))
                        if defect == "overflow":
                            retained = raw / "round-1/test-09/long/ordinary-report.json"
                            self.assertEqual(retained.read_bytes(), c.encoded(report))
                    receipt = c.read(directory / "hosted-metal.result.json")
                    self.assertEqual(receipt["start_sha256"], c.digest(c.read(directory / "hosted-metal.start.json")))

                    second = fabricated_repair(admission)
                    with reviewed_repair(second):
                        _, wheel, second = accepted_ledger(root, second)
                        packed = root / "repair.zip"
                        handoff = hosted.handoff
                        export = handoff.pack_input(ledger, wheel, packed)
                        unpacked = root / "repair"
                        handoff.unpack(packed, unpacked, export["archive_sha256"], "input", c.digest(second))
                        with patch.object(c, "source_identity", return_value=second["source"]):
                            result = hosted.verify_input(unpacked, 2, c.digest(second))
                            self.assertEqual(result["admission_sha256"], c.digest(second))
                            prior = unpacked / "ledger/candidate-1/hosted-metal/result.json"
                            self.assertEqual(c.read(prior), derived)
                            prior.write_bytes(c.encoded(dict(derived, run_id=456)))
                            with self.assertRaisesRegex(ValueError, "previous result"):
                                hosted.verify_input(unpacked, 2, c.digest(second))

    def test_live_and_incomplete_returns_never_become_a_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, _receipt, admission = self.prepare(root)
            directory = ledger / "candidate-1"
            c.reserve_dispatch(directory, saved_dispatch(admission))
            c.save(directory / "hosted-metal.run.json", saved_binding(admission))
            evidence = root / "evidence"
            evidence.mkdir()
            c.save(evidence / "hosted-context.json", {"admitted": False, "synthetic": True})
            archive = root / "partial.zip"
            packet = hosted.pack_result(evidence, root / "missing-bundle", 1, archive, c.digest(admission))
            with patch.object(hosted, "unique_run", return_value=fake_run()), self.assertRaisesRegex(ValueError, "still live"):
                hosted.recover_result(directory, archive, packet["archive_sha256"])
            self.assertFalse((directory / "hosted-return-123").exists())
            with patch.object(hosted, "unique_run", return_value=dict(fake_run(), status="completed", conclusion="cancelled")):
                imported = hosted.recover_result(directory, archive, packet["archive_sha256"])
            self.assertEqual(imported["status"], "failed")
            self.assertEqual(c.read(directory / "hosted-return-123/hosted-context.json"), {"admitted": False, "synthetic": True})

    def prepare(self, root):
        admission = fabricated_admission()
        ledger = root / "ledger"
        c.initialize_ledger(ledger)
        c.admit(ledger, admission)
        receipt = root / "packet.json"
        c.save(receipt, dict(schema=hosted.handoff.SCHEMA, kind="input", admission_sha256=c.digest(admission),
                             archive_sha256="d" * 64, release_ready=False))
        return ledger, receipt, admission

    def test_default_dispatch_only_preflights_and_explicit_dispatch_is_single_use(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, receipt, admission = self.prepare(root)
            with patch.object(hosted.handoff, "verify_environment", return_value=admission), \
                    patch.object(hosted, "controller_identity", return_value=(HEAD, {"sha256": "e" * 64})), \
                    patch.object(hosted, "api", side_effect=[{"object": {"sha": HEAD}}, {"total_count": 0, "workflow_runs": []}, SECRET]) as api:
                result = hosted.dispatch(ledger, "unused", receipt, RECIPIENT)
                self.assertFalse(result["dispatched"])
                self.assertEqual(api.call_count, 3)
                self.assertFalse((ledger / "candidate-1/hosted-metal.dispatch.json").exists())
            with patch.object(hosted.handoff, "verify_environment", return_value=admission), \
                    patch.object(hosted, "controller_identity", return_value=(HEAD, {"sha256": "e" * 64})), \
                    patch.object(hosted, "api", side_effect=[{"object": {"sha": HEAD}}, {"total_count": 0, "workflow_runs": []}, SECRET, None]) as api:
                result = hosted.dispatch(ledger, "unused", receipt, RECIPIENT, execute=True)
                self.assertTrue(result["dispatched"])
                self.assertEqual(api.call_count, 4)
                self.assertEqual(api.call_args.args[1]["inputs"]["admission_sha256"], c.digest(admission))
                with self.assertRaisesRegex(ValueError, "already reserved"):
                    hosted.dispatch(ledger, "unused", receipt, RECIPIENT, execute=True)
                self.assertEqual(api.call_count, 4)

    def test_ambiguous_post_retains_claim_and_never_resubmits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, receipt, admission = self.prepare(root)
            with patch.object(hosted.handoff, "verify_environment", return_value=admission), \
                    patch.object(hosted, "controller_identity", return_value=(HEAD, {"sha256": "e" * 64})), \
                    patch.object(hosted, "api", side_effect=[{"object": {"sha": HEAD}}, {"total_count": 0, "workflow_runs": []}, SECRET, TimeoutError()]) as api:
                with self.assertRaises(TimeoutError):
                    hosted.dispatch(ledger, "unused", receipt, RECIPIENT, execute=True)
                with self.assertRaisesRegex(ValueError, "already reserved"):
                    hosted.dispatch(ledger, "unused", receipt, RECIPIENT, execute=True)
                self.assertEqual(api.call_count, 4)
            response = c.read(ledger / "candidate-1/hosted-metal.dispatch-response.json")
            self.assertEqual(response["outcome"], "ambiguous_do_not_retry")

    def test_prior_run_cannot_dispatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, receipt, admission = self.prepare(root)
            with patch.object(hosted.handoff, "verify_environment", return_value=admission), \
                    patch.object(hosted, "controller_identity", return_value=(HEAD, {"sha256": "e" * 64})), \
                    patch.object(hosted, "api", side_effect=[{"object": {"sha": HEAD}}, {"total_count": 1, "workflow_runs": [fake_run()]}]) as api:
                with self.assertRaisesRegex(ValueError, "already has a dispatch"):
                    hosted.dispatch(ledger, "unused", receipt, RECIPIENT, execute=True)
                self.assertEqual(api.call_count, 2)
                self.assertFalse((ledger / "candidate-1/hosted-metal.dispatch.json").exists())

    def test_wrong_remote_or_missing_secret_stops_before_claim_or_submission(self):
        cases = (
            ([{"object": {"sha": "0" * 40}}], "remote controller"),
            ([{"object": {"sha": HEAD}}, {"total_count": 0, "workflow_runs": []}, {}], "temporary input secret"),
        )
        for responses, message in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                ledger, receipt, admission = self.prepare(root)
                with patch.object(hosted.handoff, "verify_environment", return_value=admission), \
                        patch.object(hosted, "controller_identity", return_value=(HEAD, {"sha256": "e" * 64})), \
                        patch.object(hosted, "api", side_effect=responses) as api:
                    with self.assertRaisesRegex(ValueError, message):
                        hosted.dispatch(ledger, "unused", receipt, RECIPIENT, execute=True)
                    self.assertEqual(api.call_count, len(responses))
                    self.assertTrue(all(len(call.args) == 1 for call in api.call_args_list))
                    self.assertFalse((ledger / "candidate-1/hosted-metal.dispatch.json").exists())

    def test_unique_run_rejects_duplicates_reruns_and_wrong_identity(self):
        for change in (dict(run_attempt=2), dict(head_sha="0" * 40), dict(event="push"), dict(head_branch="main")):
            with patch.object(hosted, "runs", return_value={"total_count": 1, "workflow_runs": [dict(fake_run(), **change)]}):
                with self.assertRaises(ValueError):
                    hosted.unique_run(1, HEAD)
        for count in (0, 2):
            with patch.object(hosted, "runs", return_value={"total_count": count, "workflow_runs": [fake_run()] * count}):
                with self.assertRaisesRegex(ValueError, "unique first"):
                    hosted.unique_run(1, HEAD)
        with patch.object(hosted, "runs", return_value={"total_count": 1, "workflow_runs": [fake_run()]}):
            self.assertEqual(hosted.unique_run(1, HEAD, 123)["id"], 123)
            with self.assertRaises(ValueError):
                hosted.unique_run(1, HEAD, 456)

    def test_binding_is_read_only_remote_and_idempotent_locally(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, _receipt, admission = self.prepare(root)
            directory = ledger / "candidate-1"
            c.reserve_dispatch(directory, saved_dispatch(admission))
            with patch.object(hosted, "unique_run", return_value=fake_run()):
                first = hosted.bind_run(directory)
                self.assertEqual(first, hosted.bind_run(directory))
            with patch.object(hosted, "unique_run", return_value=dict(fake_run(), id=456)):
                with self.assertRaisesRegex(ValueError, "different run binding"):
                    hosted.bind_run(directory)

    def test_controller_can_only_add_one_ciphertext_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            def git(*args):
                return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.STDOUT).decode().strip()
            def commit():
                git("add", ".")
                git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "synthetic")
            git("init", "-q")
            (root / "source.txt").write_text("synthetic")
            commit()
            source = git("rev-parse", "HEAD")
            (root / ".github").mkdir()
            (root / hosted.PACKET).write_bytes(b"synthetic ciphertext")
            commit()
            head, data = hosted.controller_identity(root, source)
            self.assertEqual(head, git("rev-parse", "HEAD"))
            self.assertTrue(c.is_hash(data["sha256"]))
            (root / "source.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "only one ciphertext"):
                hosted.controller_identity(root, source)

    def test_hosted_rejection_is_preserved_without_accessing_native_or_secret(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary).resolve() / "context.json"
            env = dict(CANDIDATE="1", SOURCE_COMMIT="a" * 40, GITHUB_SHA=HEAD,
                       GITHUB_REPOSITORY=hosted.REPO, GITHUB_RUN_ATTEMPT="2", GITHUB_REF="refs/heads/" + hosted.branch(1))
            with patch.object(hosted, "api") as api, self.assertRaises(ValueError):
                hosted.admit_run(path, env)
            api.assert_not_called()
            self.assertFalse(c.read(path)["admitted"])

    def test_hosted_first_run_admits_only_its_pinned_controller_and_ciphertext(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary).resolve() / "context.json"
            env = dict(CANDIDATE="1", SOURCE_COMMIT="a" * 40, GITHUB_SHA=HEAD,
                       GITHUB_REPOSITORY=hosted.REPO, GITHUB_RUN_ATTEMPT="1",
                       GITHUB_REF="refs/heads/" + hosted.branch(1), GITHUB_RUN_ID="123",
                       ADMISSION_SHA256="b" * 64, INPUT_PLAINTEXT_SHA256="c" * 64,
                       INPUT_CIPHERTEXT_SHA256="d" * 64, RESULT_RECIPIENT=RECIPIENT, ImageOS="synthetic-os",
                       ImageVersion="synthetic-image")
            with patch.object(hosted, "controller_identity", return_value=(HEAD, {"sha256": "d" * 64})) as controller, \
                    patch.object(hosted, "unique_run", return_value=fake_run()) as run:
                record = hosted.admit_run(path, env)
                self.assertTrue(record["admitted"])
                self.assertEqual(record["inputs_sha256"], c.digest(dict(
                    candidate="1", source_commit="a" * 40, admission_sha256="b" * 64,
                    input_plaintext_sha256="c" * 64, input_ciphertext_sha256="d" * 64, result_recipient=RECIPIENT)))
                self.assertEqual(c.read(path), record)
                self.assertFalse(record["release_ready"])
                controller.assert_called_once_with(hosted.ROOT, "a" * 40)
                run.assert_called_once_with(1, HEAD, 123)
            for index, identity in enumerate((("0" * 40, {"sha256": "d" * 64}), (HEAD, {"sha256": "0" * 64}))):
                rejected = path.with_name(f"rejected-{index}.json")
                with patch.object(hosted, "controller_identity", return_value=identity), \
                        patch.object(hosted, "unique_run") as run, self.assertRaisesRegex(ValueError, "source or ciphertext"):
                    hosted.admit_run(rejected, env)
                run.assert_not_called()
                self.assertFalse(c.read(rejected)["admitted"])

    def test_execution_verifier_rejects_consistently_pinned_extra_input(self):
        for extra in ("wheel/extra.whl", "ledger/candidate-2/admission.json", "other/sidecar"):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                ledger, wheel, admission = accepted_ledger(root)
                archive, output = root / "input.zip", root / "decoded"

                def inject(paths, destination, kind, digest, pins):
                    return hosted.handoff.pack({**paths, extra: wheel}, destination, kind, digest, pins)

                receipt = hosted.handoff._pack_input(ledger, wheel, archive, inject)
                hosted.handoff.unpack(archive, output, receipt["archive_sha256"], "input", c.digest(admission))
                with patch.object(c, "source_identity", return_value=admission["source"]), \
                        self.assertRaisesRegex(ValueError, "roster|active slot"):
                    hosted.verify_input(output, 1, c.digest(admission))

    def test_transported_input_must_match_the_execution_source_and_same_wheel(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            ledger, wheel, admission = accepted_ledger(root)
            archive = root / "input.zip"
            receipt = hosted.handoff.pack_input(ledger, wheel, archive)
            output = root / "decoded"
            hosted.handoff.unpack(archive, output, receipt["archive_sha256"], "input", c.digest(admission))
            with patch.object(c, "source_identity", return_value=admission["source"]):
                verified = hosted.verify_input(output, 1, c.digest(admission))
                self.assertEqual(verified["admission_sha256"], c.digest(admission))
                self.assertEqual(Path(verified["wheel"]).read_bytes(), wheel.read_bytes())
                with self.assertRaisesRegex(ValueError, "execution source"):
                    hosted.verify_input(output, 1, "0" * 64)
            with patch.object(c, "source_identity", return_value=dict(admission["source"], commit="0" * 40)), \
                    self.assertRaisesRegex(ValueError, "execution source"):
                hosted.verify_input(output, 1, c.digest(admission))
            self.assertFalse((output / "ledger/candidate-1/hosted-metal.start.json").exists())

    def test_workflow_is_manual_ciphertext_only_and_uses_the_same_frozen_source(self):
        source = (hosted.ROOT / ".github/workflows" / hosted.WORKFLOW).read_text()
        self.assertIn("workflow_dispatch:", source)
        self.assertNotIn("pull_request:", source)
        self.assertNotIn("schedule:", source)
        self.assertIn("timeout-minutes: 270", source)
        self.assertIn("cancel-in-progress: false", source)
        self.assertEqual(source.count("--environment hosted-metal --execute"), 1)
        self.assertIn("--no-index --no-deps --no-cache-dir --no-compile", source)
        self.assertLess(source.index("recipient-probe.age"), source.index("tools/byte_release_hosted.py admit-run"))
        self.assertLess(source.index("tools/byte_release_hosted.py admit-run"), source.index("INPUT_IDENTITY:"))
        self.assertLess(source.index("unset INPUT_IDENTITY"), source.index("run_byte_release_qualification.py"))
        upload = source.split("name: Upload only ciphertext and its digest", 1)[1]
        self.assertIn("public/result.zip.age", upload)
        self.assertNotIn("/evidence/", upload)
        self.assertNotIn("/input/", upload)
        self.assertNotIn("cargo", source)
        self.assertNotIn("maturin", source)


if __name__ == "__main__":
    unittest.main()
