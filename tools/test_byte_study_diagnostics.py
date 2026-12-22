"""No GPU/model required for exact-comparison diagnostic regressions."""
import ast
import hashlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

API = runpy.run_path(str(Path(__file__).with_name("byte_study_diagnostics.py")))


def study_method(name):
    source = Path(__file__).resolve().parents[1] / "bindings/st-py/tests/test_nn_byte_study.py"
    tree = ast.parse(source.read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "StudyGpu")
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name)
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name in ("baseline_directory", "checked_segments")]
    return compile(ast.Module(body=[*helpers, method], type_ignores=[]), str(source), "exec")


class BaselineResumeTests(unittest.TestCase):
    raw = b'{ "request":true }\n'
    saved = '{ "cursor":1 }\n'
    full = '{"cases":[{"training":[{"ce":1.0}],"final_parameters":[1234567]}]}'
    changed = '{"cases":[{"training":[{"ce":1.5}],"final_parameters":[7654321]}]}'

    def client(self, name, root, *, changed=True, terminal='{"step":2}', ordinary=False):
        first = mock.Mock(report_json='{"partial":1}')
        first.checkpoint.to_json.side_effect = [self.saved]
        full = mock.Mock(report_json=self.full)
        full.checkpoint.to_json.return_value = '{"step":2}'
        resumed = mock.Mock(report_json=self.changed if changed else self.full)
        resumed.checkpoint.to_json.side_effect = [terminal]
        study = mock.Mock()
        study.advance_wgpu.side_effect = [first, resumed] if ordinary else [full, first, resumed]
        study.run_wgpu.return_value = self.full
        parse = mock.Mock(return_value=study)
        runtime = mock.Mock(return_value={"test": True})
        recorded = []
        env = {} if root is None else {"SPIRALTORCH_BASELINE_STUDY_DIAGNOSTICS": str(root)}
        namespace = dict(API, Path=Path, os=SimpleNamespace(environ=env), json=json,
                         st=SimpleNamespace(nn=SimpleNamespace(ByteCorpusStudy=SimpleNamespace(from_json=parse))),
                         retain=lambda label, _: recorded.append(label),
                         retain_segment=lambda label, _: recorded.append(label),
                         runtime_identity=runtime, frozen_fixture=lambda: (self.raw,),
                         protocol=SimpleNamespace(encoded=lambda _: self.raw, decode_json=lambda _: {}),
                         optimizer_request=lambda *_: {}, optimizer_recipe=lambda: {"kind": "adamw.v1"},
                         clipping_request=lambda *_: {"cases": []}, learning_design=lambda: {})
        exec(study_method(name), namespace)
        return SimpleNamespace(run=lambda: namespace[name](self), study=study, parse=parse,
                               checked=namespace["checked_segments"], recorded=recorded,
                               runtime=runtime, first=first, full=full, resumed=resumed)

    def test_adamw_and_both_clip_failures_have_independent_roots_and_exact_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            for route in ("adamw", "clipped-sgd", "clipped-adamw"):
                with self.subTest(route=route):
                    clipped = route != "adamw"
                    name = ("test_clipped_learning_freeze_and_resume_are_one_rust_contract" if clipped
                            else "test_adamw_optimizer_history_survives_study_resume")
                    client = self.client(name, root, changed=route != "clipped-sgd", terminal='{"step":3}')
                    if route == "clipped-adamw":
                        # Run the real loop with a successful synthetic SGD arm first.
                        same = mock.Mock(report_json='{"cases":[{"final_parameters":[1]}],"gradient_clip":{}}')
                        same.checkpoint.to_json.return_value = "{}"
                        previous = mock.Mock(gradient_clip_recipe_json="{}")
                        previous.advance_wgpu.side_effect = [same, same, same]
                        disabled = mock.Mock()
                        disabled.run_wgpu.return_value = '{"cases":[{"final_parameters":[0]}]}'
                        invalid = mock.Mock()
                        invalid.checkpoint_from_json.side_effect = ValueError
                        client.parse.side_effect = [disabled, disabled, previous, invalid, invalid,
                                                    disabled, disabled, client.study]
                    with self.assertRaisesRegex(AssertionError, "exact baseline resume") as caught:
                        client.run()
                    self.assertNotRegex(str(caught.exception), "1234567|7654321")
                    target = Path(root) / route
                    receipt = json.loads((target / "summary.json").read_bytes())
                    self.assertEqual(receipt["comparison"], "exact_json_bytes_no_tolerance")
                    self.assertEqual((target / "request.json").read_bytes(), self.raw)
                    self.assertEqual((target / "first-checkpoint.json").read_bytes(), self.saved.encode())
                    self.assertEqual((target / "full-checkpoint.json").read_text(), '{"step":2}')
                    self.assertEqual((target / "resumed-checkpoint.json").read_text(), '{"step":3}')
                    self.assertEqual(bool(receipt["report_differences"]), route != "clipped-sgd")
                    self.assertTrue(receipt["checkpoint_differences"])
                    client.study.checkpoint_from_json.assert_called_once_with(self.saved)
                    client.first.checkpoint.to_json.assert_called_once_with()
                    self.assertEqual(client.study.advance_wgpu.call_args_list, [
                        mock.call(), mock.call(1), mock.call(resume=client.study.checkpoint_from_json.return_value)])
                    client.runtime.assert_called_once()
            self.assertEqual(len(list(Path(root).iterdir())), 3)

    @unittest.skipUnless(hasattr(AssertionError, "add_note"), "exception notes require Python 3.11")
    def test_checkpoint_comparison_follows_retention_and_never_replaces_exact_failure(self):
        for unavailable in (False, True):
            with self.subTest(unavailable=unavailable), tempfile.TemporaryDirectory() as root:
                client = self.client("test_adamw_optimizer_history_survives_study_resume", root)
                retained = []

                def compare(saved, left, right):
                    retained.append((Path(root) / "comparison" / "summary.json").is_file())
                    if unavailable:
                        raise ValueError("internal comparison details")
                    # A state match must never override the exact report gate.
                    return json.dumps({"schema": "spiraltorch.byte_corpus.resume_comparison.v1",
                                       "checkpoint_loss_history": {"status": "compared", "cursor": 1},
                                       "terminal": {"state_bits_equal": True}})

                client.study.compare_resume_checkpoints.side_effect = compare
                with self.assertRaisesRegex(AssertionError, "exact contextual-mixture resume") as caught:
                    client.checked(self.raw, "contextual", Path(root) / "comparison")
                client.study.compare_resume_checkpoints.assert_called_once_with(
                    client.first.checkpoint, client.full.checkpoint, client.resumed.checkpoint)
                client.study.compare_checkpoints.assert_not_called()
                history = json.loads(str(caught.exception).split(": ", 1)[1])["checkpoint_loss_history"]
                self.assertEqual(history, {"status": "unavailable"} if unavailable else
                                 {"status": "compared", "cursor": 1})
                self.assertEqual(retained, [True])
                self.assertEqual(client.study.advance_wgpu.call_count, 3)
                note, = caught.exception.__notes__
                if unavailable:
                    self.assertIn("unavailable", note)
                    self.assertNotIn("retained", note)
                    self.assertNotIn("internal comparison details", note)
                else:
                    self.assertEqual(json.loads(note), {"state_bits_equal": True})

    @unittest.skipUnless(hasattr(AssertionError, "add_note"), "exception notes require Python 3.11")
    def test_terminal_restore_note_keeps_a_saved_only_difference(self):
        complete = '{"step":2}'
        comparison = {
            "schema": "spiraltorch.byte_corpus.resume_comparison.v1",
            "checkpoint_loss_history": {"status": "compared", "cursor": 2},
            "terminal": {"state_bits_equal": True},
            "saved_vs_resumed_terminal": {"state_bits_equal": False, "backbone": {"differing": 1}},
        }
        with self.assertRaisesRegex(AssertionError, "exact .*resume") as caught:
            API["assert_exact_resume"](
                None, self.raw, first_report="{}", full_report="{}", resumed_report="[]",
                full_checkpoint=complete, resumed_checkpoint=complete, first_checkpoint='{"step":1}',
                resume_comparison=lambda: json.dumps(comparison))
        note, = caught.exception.__notes__
        self.assertEqual(json.loads(note), {key: comparison[key]
                         for key in ("terminal", "saved_vs_resumed_terminal")})

    def test_equal_segments_keep_record_order_without_querying_runtime(self):
        with tempfile.TemporaryDirectory() as root:
            for label in ("adamw", "learning", "contextual"):
                client = self.client("test_adamw_optimizer_history_survives_study_resume",
                                     root, changed=False)
                result = client.checked(self.raw, label, Path(root) / label)
                self.assertEqual(result, (client.study, client.full, client.first, self.saved))
                self.assertEqual(client.recorded, [f"{label}_{s}" for s in ("full", "partial", "resumed")])
                for segment in (client.full, client.first, client.resumed):
                    segment.checkpoint.to_json.assert_called_once_with()
                client.study.compare_checkpoints.assert_not_called()
                client.study.compare_resume_checkpoints.assert_not_called()
                client.runtime.assert_not_called()
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_ordinary_success_keeps_noop_and_repeated_run_without_diagnostic_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            client = self.client("test_full_run_and_split_resume_are_identical",
                                 root, ordinary=True, changed=False)
            client.first.checkpoint.to_json.side_effect = [self.saved] * 3
            client.resumed.checkpoint.completed_updates = 2
            client.study.advance_wgpu.side_effect = [client.first, client.resumed, client.resumed, ValueError]
            client.run()
            self.assertEqual(client.recorded, ["full_input", "full_ordinary", "full_partial",
                                               "full_resumed", "full_complete_noop", "full_repeated"])
            self.assertEqual(client.study.run_wgpu.call_count, 2)
            self.assertEqual(client.study.advance_wgpu.call_count, 4)
            client.resumed.checkpoint.to_json.assert_not_called()
            client.runtime.assert_not_called()
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_report_diff_precedes_failed_terminal_conversion_but_not_on_equality(self):
        for changed in (False, True):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as root:
                error = RuntimeError("private serialization failure")
                client = self.client("test_adamw_optimizer_history_survives_study_resume",
                                     root, changed=changed, terminal=error)
                with self.assertRaises(AssertionError if changed else RuntimeError) as caught:
                    client.run()
                if changed:
                    self.assertIn("training[0].ce", str(caught.exception))
                    self.assertNotIn("private", str(caught.exception))
                else:
                    self.assertIs(caught.exception, error)
                target = Path(root) / "adamw"
                self.assertEqual(json.loads((target / "interrupted.json").read_bytes())["stage"],
                                 "encode_resumed")
                self.assertEqual((target / "full-checkpoint.json").read_text(), '{"step":2}')
                self.assertFalse((target / "summary.json").exists())
                client.resumed.checkpoint.to_json.assert_called_once_with()
                client.runtime.assert_not_called()

    def test_ordinary_comparison_is_lazy_and_never_fabricates_a_checkpoint(self):
        for enabled, interrupted in ((False, False), (True, False), (True, True)):
            with self.subTest(enabled=enabled, interrupted=interrupted), tempfile.TemporaryDirectory() as root:
                client = self.client("test_full_run_and_split_resume_are_identical",
                                     root if enabled else None, ordinary=True)
                if interrupted:
                    client.study.checkpoint_from_json.side_effect = ValueError("stop at restore")
                with self.assertRaises(ValueError if interrupted else AssertionError):
                    client.run()
                client.study.run_wgpu.assert_called_once_with()
                self.assertEqual(client.study.advance_wgpu.call_count, 1 if interrupted else 2)
                client.study.checkpoint_from_json.assert_called_once_with(self.saved.encode())
                client.first.checkpoint.to_json.assert_called_once_with()
                self.assertEqual(client.resumed.checkpoint.to_json.call_count, int(enabled and not interrupted))
                self.assertEqual(client.runtime.call_count, int(enabled and not interrupted))
                if not enabled:
                    self.assertEqual(list(Path(root).iterdir()), [])
                    continue
                target = Path(root) / "ordinary"
                self.assertEqual((target / "full-report.json").read_text(), self.full)
                self.assertEqual((target / "first-checkpoint.json").read_bytes(), self.saved.encode())
                self.assertFalse((target / "full-checkpoint.json").exists())
                if interrupted:
                    self.assertFalse((target / "summary.json").exists())
                    self.assertFalse((target / "resumed-report.json").exists())
                else:
                    receipt = json.loads((target / "summary.json").read_text())
                    self.assertEqual(receipt["full_checkpoint"], "not_returned_by_run_api")


class ResumeHistoryTests(unittest.TestCase):
    def setUp(self):
        names = [f"private-case-{i}" for i in range(25)]
        self.request = json.dumps({
            "schema": "spiraltorch.byte_corpus.request.v10", "cases": [{"name": n} for n in names],
            "checkpoint_every": 2, "train_batches": [0, 1, 2], "validation_batches": [0, 1],
        }).encode()

        def checkpoint(stop):
            return {
                "schema": "spiraltorch.byte_corpus.checkpoint.v10",
                "request_sha256": hashlib.sha256(self.request).hexdigest(), "completed_updates": stop,
                "cases": [{"name": name, "model_json": "private-model",
                           "training": [{"revision": i, "ce": 1.0} for i in range(1, stop + 1)],
                           "validation": [{"revision": i, "batch_losses": [2.0, 0.0]}
                                          for i in (0, 2, 3) if i <= stop]} for name in names],
            }

        self.first, self.full, self.resumed = checkpoint(1), checkpoint(3), checkpoint(3)

    def failure(self, *, first=None, request=None, resumed_report="[]"):
        with self.assertRaisesRegex(AssertionError, "exact contextual-mixture resume") as caught:
            API["assert_exact_resume"](
                None, self.request if request is None else request, first_report="{}",
                full_report="{}", resumed_report=resumed_report, full_checkpoint=json.dumps(self.full),
                resumed_checkpoint=json.dumps(self.resumed),
                first_checkpoint=json.dumps(self.first) if first is None else first)
        msg = str(caught.exception)
        self.assertNotIn("private-", msg)
        return json.loads(msg.split(": ", 1)[1])["checkpoint_loss_history"]

    def test_distinguishes_independent_prefix_drift_from_changed_copied_history(self):
        self.full["cases"][0]["training"][0]["ce"] = 1.5
        self.resumed["cases"][23]["validation"][0]["batch_losses"][1] = -0.0
        summary = self.failure()
        self.assertEqual(summary["cursor"], 1)
        self.assertEqual(summary["saved_vs_full"], dict(compared=75, different=1,
                         first=dict(case=0, revision=1, metric="training_ce")))
        self.assertEqual(summary["saved_vs_resumed"], dict(compared=75, different=1,
                         first=dict(case=23, revision=0, metric="validation_ce", batch=1)))
        self.assertEqual(summary["after_cursor"], dict(compared=150, different=0, first=None))

    def test_first_by_revision_across_cases_is_not_limited_by_the_log_sample(self):
        for case in self.resumed["cases"]:
            case["model_json"] = "private-changed"
            case["training"][2]["ce"] = 1.25
        self.resumed["cases"][0]["validation"][1]["batch_losses"][0] = 0.5
        self.resumed["cases"][23]["training"][1]["ce"] = 1.75
        summary = self.failure()
        self.assertEqual(summary["after_cursor"], dict(compared=150, different=27,
                         first=dict(case=23, revision=2, metric="training_ce")))
        self.assertEqual(summary["saved_vs_full"]["different"], 0)
        self.assertEqual(summary["saved_vs_resumed"]["different"], 0)
        self.assertEqual(summary["terminal_model_json_differences"], 25)
        self.assertLess(len(json.dumps(summary)), 800)

    def test_opaque_model_drift_alone_still_fails_at_zero_and_completed_boundaries(self):
        self.resumed["cases"][7]["model_json"] = "private-altered"
        for cursor in (0, 3):
            first = json.loads(json.dumps(self.full))
            first["completed_updates"] = cursor
            for case in first["cases"]:
                case["training"] = case["training"][:cursor]
                case["validation"] = [p for p in case["validation"] if p["revision"] <= cursor]
            summary = self.failure(first=json.dumps(first).encode(), resumed_report="{}")
            self.assertEqual(summary["terminal_model_json_differences"], 1)
            self.assertEqual(summary["saved_vs_full"]["compared"], 50 if cursor == 0 else 225)
            self.assertEqual(summary["after_cursor"]["compared"], 175 if cursor == 0 else 0)
            for group in ("saved_vs_full", "saved_vs_resumed", "after_cursor"):
                self.assertEqual(summary[group]["different"], 0)
                self.assertIsNone(summary[group]["first"])

    def test_positional_inputs_keep_the_direct_schema_and_bad_cases_do_not_mask_failures(self):
        broken = json.loads(self.request)
        broken["cases"][0] = None
        self.assertEqual(self.failure(request=json.dumps(broken).encode()), {"status": "unavailable"})
        for value, suffix in (("1.0", ""), ("1.0000000596046448", ".direct_f32.v1")):
            request = json.loads(self.request)
            request["cases"][0]["parameters"] = [["token_embedding", [1], ["word"]]]
            raw = json.dumps(request).replace('"word"', value).encode()
            for checkpoint in (self.first, self.full, self.resumed):
                checkpoint.update(schema="spiraltorch.byte_corpus.checkpoint.v10" + suffix,
                                  request_sha256=hashlib.sha256(raw).hexdigest())
            self.assertEqual(self.failure(request=raw)["status"], "compared")

    def test_integer_loss_words_are_valid_but_boolean_words_are_not(self):
        first = json.dumps(self.first).replace('"ce": 1.0', '"ce": 1').replace("[2.0, 0.0]", "[2, 0]")
        self.assertEqual(self.failure(first=first)["saved_vs_full"]["different"], 0)
        for wrong in (first.replace('"ce": 1', '"ce": true'), first.replace("[2, 0]", "[2, false]")):
            self.assertEqual(self.failure(first=wrong), {"status": "unavailable"})

    def test_recorded_losses_compare_float32_words_not_float64(self):
        first = json.dumps(self.first)
        for literal, different in (("1.000000059604644775390626", 1), ("1.000000001", 0)):
            raw = first.replace('"ce": 1.0', '"ce": ' + literal, 1)
            self.assertEqual(self.failure(first=raw)["saved_vs_full"]["different"], different)
        for literal in ("1e-50", "1e-500"):
            raw = first.replace("[2.0, 0.0]", "[2.0, " + literal + "]", 1)
            self.assertEqual(self.failure(first=raw), {"status": "unavailable"})

    def test_refuses_unbound_and_incomplete_histories_without_losing_the_mismatch(self):
        self.assertEqual(self.failure(request=self.request + b" "), {"status": "unavailable"})
        for raw in ("{", "{}", '{"cases":[],"cases":[]}', "NaN", "[]"):
            self.assertEqual(self.failure(first=raw), {"status": "unavailable"})
        for owner, key, value in (
            (self.first, "completed_updates", True),
            (self.first, "schema", "spiraltorch.byte_corpus.checkpoint.v9"),
            (self.full, "completed_updates", 2),
            (self.first["cases"][0], "name", "private-swapped"),
            (self.first["cases"][0]["training"][0], "revision", True),
            (self.full["cases"][0]["validation"][1], "revision", 1),
            (self.resumed["cases"][0]["validation"][2], "batch_losses", [2.0]),
            (self.resumed["cases"][0]["training"][1], "ce", True),
            (self.resumed["cases"][0]["training"][1], "ce", -1.0),
            (self.resumed["cases"][0], "training", []),
        ):
            with self.subTest(key=key), mock.patch.dict(owner, {key: value}):
                self.assertEqual(self.failure(), {"status": "unavailable"})

    def test_equal_raw_results_never_inspect_the_partial_checkpoint(self):
        with mock.patch.dict(API["assert_exact_resume"].__globals__,
                             {"_checkpoint_loss_history": mock.Mock(side_effect=AssertionError("unexpected parsing"))}):
            API["assert_exact_resume"](None, b"{}", first_report="{}", full_report="{}", resumed_report="{}",
                                       first_checkpoint=b"not parsed", full_checkpoint="{}", resumed_checkpoint="{}")


class DiagnosticTests(unittest.TestCase):
    def test_detached_client_keeps_four_pairs_and_collects_only_after_failure(self):
        name = "test_detached_calls_share_a_recipe_not_mutable_models"
        code = study_method(name)
        def report(value, private):
            return json.dumps({"cases": [{"final_parameters": [private] * 40,
                                          "training": [{"ce": value}],
                                          "model_json": f"private-{private}", "private-key": private}]})

        baseline, changed = report(5.5, 789012), report(5.25, 345678)
        for fails, retain in ((False, True), (True, True), (True, False)):
            with self.subTest(fails=fails, retain=retain), tempfile.TemporaryDirectory() as directory:
                study = SimpleNamespace(request_sha256=hashlib.sha256(b"{}").hexdigest(),
                                        run_wgpu=mock.Mock(side_effect=[baseline] * 7 +
                                                          [changed if fails else baseline, baseline]))
                parse = mock.Mock(return_value=study)
                pool = mock.MagicMock()
                pool.__enter__.return_value.map.side_effect = lambda run, items: [run(i) for i in items]
                factory = mock.Mock(return_value=pool)
                collect = mock.Mock(return_value={"native_library": {"sha256": "synthetic"}})
                events = []
                namespace = dict(st=SimpleNamespace(nn=SimpleNamespace(ByteCorpusStudy=SimpleNamespace(from_json=parse))),
                                 fixture=lambda: (b"{}",), retain=lambda label, data: events.append((label, data())),
                                 ThreadPoolExecutor=factory, hashlib=hashlib,
                                 os=SimpleNamespace(environ={"SPIRALTORCH_DETACHED_STUDY_DIAGNOSTICS": directory}
                                                    if retain else {}),
                                 assert_exact_detached=API["assert_exact_detached"], runtime_identity=collect)
                exec(code, namespace)
                run = namespace[name]
                if fails:
                    with self.assertRaisesRegex(AssertionError, "exact detached comparison round 3") as caught:
                        run(self)
                    message = str(caught.exception)
                    self.assertNotRegex(message, r"private-|789012|345678")
                    self.assertIn("5.25", message)
                    self.assertIn("training[0].ce", message)
                    summaries = json.loads(message.split(": ", 1)[1])
                    self.assertEqual([item["raw_equal"] for item in summaries], [False, True])
                    self.assertEqual(summaries[0]["counts"], {"final_parameters": 40, "other": 3})
                    self.assertEqual(summaries[1]["difference_count"], 0)
                    if retain:
                        saved = json.loads((Path(directory) / "round-3" / "summary.json").read_text())
                        self.assertEqual(saved["difference_summaries"][0],
                                         API["exact_report_difference_summary"](baseline, changed))
                        self.assertEqual((Path(directory) / "round-3" / "actual-0.json").read_text(), changed)
                else:
                    run(self)
                parse.assert_called_once_with(b"{}")
                self.assertEqual(study.run_wgpu.call_count, 9)
                self.assertEqual(factory.call_args_list, [mock.call(max_workers=2)] * 4)
                self.assertEqual([label for label, _ in events],
                                 ["detached_input", "detached_expected"] + ["detached_round"] * 4)
                self.assertEqual(events[-1][1], {"report-0.json": changed if fails else baseline,
                                                 "report-1.json": baseline})
                self.assertEqual(collect.call_count, int(fails and retain))
                self.assertEqual((Path(directory) / "round-3" / "summary.json").exists(), fails and retain)

    def test_detached_collision_stops_at_first_pair_without_leaking_values(self):
        name = "test_detached_calls_share_a_recipe_not_mutable_models"
        baseline = '{"cases":[{"training":[{"ce":5.0}]}]}'
        changed = '{"cases":[{"training":[{"ce":5.000000000000001}],"private-key":7}]}'
        with tempfile.TemporaryDirectory() as root, mock.patch("sys.stderr", new_callable=io.StringIO) as log:
            target = Path(root) / "round-0"
            target.write_bytes(b"first")
            study = SimpleNamespace(run_wgpu=mock.Mock(side_effect=[baseline, baseline, changed]))
            pool = mock.MagicMock()
            pool.__enter__.return_value.map.side_effect = lambda run, items: [run(i) for i in items]
            runtime = mock.Mock()
            namespace = dict(assert_exact_detached=API["assert_exact_detached"], fixture=lambda: (b"{}",),
                             retain=lambda *_: None, runtime_identity=runtime,
                             ThreadPoolExecutor=mock.Mock(return_value=pool), st=mock.Mock(),
                             os=SimpleNamespace(environ={"SPIRALTORCH_DETACHED_STUDY_DIAGNOSTICS": root}))
            namespace["st"].nn.ByteCorpusStudy.from_json.return_value = study
            exec(study_method(name), namespace)
            with self.assertRaisesRegex(AssertionError, "exact detached comparison round 0") as caught:
                namespace[name](self)
            self.assertIn("5.000000000000001", str(caught.exception))
            self.assertIn("FileExistsError", log.getvalue())
            self.assertNotIn(root, log.getvalue())
            self.assertNotIn("private-key", str(caught.exception))
            self.assertEqual(target.read_bytes(), b"first")
            self.assertEqual(study.run_wgpu.call_count, 3)
            runtime.assert_not_called()

    def test_required_recording_is_strict_on_success_and_secondary_on_mismatch(self):
        for detached in (False, True):
            for matched in (False, True):
                with self.subTest(detached=detached, matched=matched), mock.patch("sys.stderr", new_callable=io.StringIO) as log:
                    baseline, result = "{}", "{}" if matched else "{ }"
                    record = mock.Mock(side_effect=OSError("private-disk-error"))
                    runtime, boundaries = mock.Mock(), mock.Mock()
                    with self.assertRaises(OSError if matched else AssertionError) as caught:
                        if detached:
                            API["assert_exact_detached"](None, b"{}", baseline, [baseline, result], 0,
                                                         record=record, runtime_context=runtime)
                        else:
                            API["assert_exact_run_resume"](None, b"{}", baseline, result, record=record,
                                                           boundaries=boundaries, runtime_context=runtime)
                    record.assert_called_once_with()
                    runtime.assert_not_called()
                    boundaries.assert_not_called()
                    if matched:
                        self.assertEqual(log.getvalue(), "")
                    else:
                        self.assertIn("serialization_only", str(caught.exception))
                        self.assertNotIn("private-disk-error", log.getvalue() + str(caught.exception))
                        self.assertIn("OSError", log.getvalue())

    def test_prepared_pair_keeps_only_the_returned_host_prefix(self):
        code = study_method("prepared_pair")
        stages = ["advance_first", "retain_first", "encode_first", "restore",
                  "advance_resumed", "retain_resumed", "run_full"]
        payloads = [("request.json", b'{ "request":1 }'), ("first-report.json", b'{"a":1}'),
                    ("first-checkpoint.json", b'{ "cursor":1 }'), ("resumed-report.json", b'{"a":2}')]
        counts = [1, 2, 2, 3, 3, 4, 4, None]
        self.assertEqual(len(counts), len(stages) + 1)
        for stop, count in zip(stages + [None], counts):
            with self.subTest(stop=stop), tempfile.TemporaryDirectory() as root:
                target = Path(root) / "version-9"
                env = {"SPIRALTORCH_PREPARED_STUDY_DIAGNOSTICS": root}
                calls, problem = [], RuntimeError("original rejection")

                def step(name, value=None):
                    calls.append(name)
                    if name == stop:
                        raise problem
                    return value

                study, restart, owner = mock.Mock(), object(), mock.Mock()
                first, resumed = mock.Mock(report_json='{"a":1}'), mock.Mock(report_json='{"a":2}')
                first.checkpoint.to_json.side_effect = lambda: step("encode_first", '{ "cursor":1 }')
                study.checkpoint_from_json.side_effect = lambda saved: step("restore", restart)
                study.advance_wgpu.side_effect = lambda n=None, *, resume=None: (
                    step("advance_first", first) if n == 1 else step("advance_resumed", resumed))
                study.run_wgpu.side_effect = lambda: step("run_full", "full")
                labels = {"prepared_partial": "retain_first", "prepared_resumed": "retain_resumed"}
                namespace = dict(API, os=SimpleNamespace(environ=env),
                                 retain_segment=lambda label, _: step(labels[label]))
                exec(code, namespace)
                pair = namespace["prepared_pair"]
                if stop is None:
                    self.assertIs(pair(owner, 9, payloads[0][1], study), resumed)
                    self.assertFalse(target.exists())
                    owner.check_prepared_resume.assert_called_once_with(
                        9, payloads[0][1], "full", first, resumed, saved='{ "cursor":1 }')
                    self.assertEqual(study.advance_wgpu.call_args_list,
                                     [mock.call(1), mock.call(resume=restart)])
                    self.assertEqual(calls, stages)
                else:
                    with self.assertRaises(RuntimeError) as caught:
                        pair(owner, 9, payloads[0][1], study)
                    self.assertIs(caught.exception, problem)
                    self.assertEqual(calls, stages[:stages.index(stop) + 1])
                    owner.check_prepared_resume.assert_not_called()
                    expected = dict(payloads[:count])
                    self.assertEqual({p.name for p in target.iterdir()}, {"interrupted.json", *expected})
                    for name, raw in expected.items():
                        self.assertEqual((target / name).read_bytes(), raw)
                    self.assertEqual(json.loads((target / "interrupted.json").read_bytes()), {
                        "schema": "spiraltorch.synthetic_resume_interruption.v1", "stage": stop,
                        "files": {name: "sha256:" + hashlib.sha256(raw).hexdigest()
                                  for name, raw in expected.items()}})
                resumed.checkpoint.to_json.assert_not_called()

    def test_prepared_run_error_survives_disabled_or_unwritable_retention(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "version-4"
            target.mkdir()
            (target / "request.json").write_bytes(b"first")
            for enabled in (False, True):
                env = {"SPIRALTORCH_PREPARED_STUDY_DIAGNOSTICS": root} if enabled else {}
                study = mock.Mock()
                study.advance_wgpu.side_effect = RuntimeError("original")
                namespace = dict(API, os=SimpleNamespace(environ=env))
                exec(study_method("prepared_pair"), namespace)
                with mock.patch("sys.stderr", new_callable=io.StringIO) as log:
                    with self.assertRaisesRegex(RuntimeError, "^original$"):
                        namespace["prepared_pair"](self, 4, b"second", study)
                self.assertEqual("FileExistsError" in log.getvalue(), enabled)
                self.assertEqual((target / "request.json").read_bytes(), b"first")
                study.advance_wgpu.assert_called_once_with(1)
                study.run_wgpu.assert_not_called()

    def test_prepared_client_retains_the_full_report_once_and_does_not_retry_checkpoints(self):
        namespace = dict(assert_exact_run_resume=API["assert_exact_run_resume"], Path=Path,
                         os=SimpleNamespace(environ={}), st=mock.Mock(), runtime_identity=mock.Mock())
        exec(study_method("check_prepared_resume"), namespace)
        for matched in (False, True):
            with self.subTest(matched=matched):
                first, resumed = mock.Mock(), mock.Mock()
                resumed.report_json = "{}" if matched else "[]"
                events = []
                namespace["retain"] = lambda label, data: events.append((label, data()))
                check = namespace["check_prepared_resume"]
                if matched:
                    check(self, 9, b"{}", "{}", first, resumed, saved="{}")
                else:
                    with self.assertRaisesRegex(AssertionError, "exact uninterrupted/resumed"):
                        check(self, 9, b"{}", "{}", first, resumed, saved="{}")
                self.assertEqual(events, [("prepared_full", {"report.json": "{}"})])
                first.checkpoint.to_json.assert_not_called()
                resumed.checkpoint.to_json.assert_not_called()
                namespace["runtime_identity"].assert_not_called()

    def test_prepared_checkpoint_failure_keeps_previous_boundaries_without_retry(self):
        code = study_method("check_prepared_resume")
        for failed in (False, True):
            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as root:
                target = Path(root) / "version-9"
                first = mock.Mock(report_json='{ "step":1 }')
                resumed = mock.Mock(report_json='{"loss":2}')
                first.checkpoint.to_json.side_effect = AssertionError("must reuse actual resume input")
                if failed:
                    resumed.checkpoint.to_json.side_effect = OSError("private-boundary")
                else:
                    resumed.checkpoint.to_json.return_value = '{"cursor":2}'
                runtime = mock.Mock(return_value={})
                namespace = dict(assert_exact_run_resume=API["assert_exact_run_resume"], Path=Path,
                                 os=SimpleNamespace(environ={"SPIRALTORCH_PREPARED_STUDY_DIAGNOSTICS": root}),
                                 retain=mock.Mock(), runtime_identity=runtime, st=mock.Mock())
                exec(code, namespace)
                with mock.patch("sys.stderr", new_callable=io.StringIO) as log:
                    with self.assertRaisesRegex(AssertionError, "exact uninterrupted/resumed") as caught:
                        namespace["check_prepared_resume"](self, 9, b"{}", '{"loss":1}', first, resumed,
                                                           saved='{ "cursor":1 }')
                self.assertNotIn("private-boundary", log.getvalue() + str(caught.exception))
                first.checkpoint.to_json.assert_not_called()
                resumed.checkpoint.to_json.assert_called_once_with()
                self.assertEqual(runtime.call_count, int(not failed))
                expected = {"request.json": b"{}", "full-report.json": b'{"loss":1}',
                            "resumed-report.json": b'{"loss":2}', "first-report.json": b'{ "step":1 }',
                            "first-checkpoint.json": b'{ "cursor":1 }'}
                marker = "interrupted.json" if failed else "summary.json"
                if not failed:
                    expected.update({"resumed-checkpoint.json": b'{"cursor":2}', "runtime.json": b"{}"})
                self.assertEqual({p.name for p in target.iterdir()}, {*expected, marker})
                record = json.loads((target / marker).read_bytes())
                if failed:
                    self.assertEqual(record["stage"], "collect_run_boundaries")
                self.assertEqual(record["files"], {
                    k: "sha256:" + hashlib.sha256(v).hexdigest() for k, v in expected.items()})
                for name, raw in expected.items():
                    self.assertEqual((target / name).read_bytes(), raw)

    def test_resume_metadata_runs_only_after_numerical_files_are_closed(self):
        for prepared in (False, True):
            with self.subTest(prepared=prepared), tempfile.TemporaryDirectory() as root:
                target = Path(root) / "resume"
                expected = {"request.json": b"{}", "full-report.json": b'{"ce":1}',
                            "resumed-report.json": b'{"ce":2}', "first-report.json": b'{ "partial":1 }',
                            "first-checkpoint.json": b'{"cursor":1}', "resumed-checkpoint.json": b'{"cursor":2}'}
                if not prepared:
                    expected["full-checkpoint.json"] = b'{ "cursor":2 }'
                seen = []

                def collect():
                    seen.append({p.name: p.read_bytes() for p in target.iterdir()} if target.exists() else None)
                    raise OSError("private-adapter")

                def retain(request):
                    if prepared:
                        return API["retain_run_resume_failure"](
                            target, request, '{"ce":1}', '{"ce":2}', runtime_context=collect,
                            boundaries=lambda: ('{ "partial":1 }', '{"cursor":1}', '{"cursor":2}'))
                    return API["retain_resume_failure"](
                        target, request, full_report='{"ce":1}', resumed_report='{"ce":2}',
                        first_report='{ "partial":1 }', full_checkpoint='{ "cursor":2 }',
                        first_checkpoint='{"cursor":1}', resumed_checkpoint='{"cursor":2}', runtime_context=collect)

                result = retain(b"{}")
                raw = (target / "runtime.json").read_bytes()
                self.assertEqual(json.loads(raw), {"status": "collection_failed", "error_type": "OSError"})
                self.assertEqual(result["files"]["runtime.json"], "sha256:" + hashlib.sha256(raw).hexdigest())
                with self.assertRaises(FileExistsError):
                    retain(b"{}")
                with self.assertRaises(ValueError):
                    retain({})
                self.assertEqual(seen, [expected])

    def test_contextual_interruption_retains_only_returned_bytes_and_never_retries(self):
        name = "test_clipped_contextual_mixtures_preserve_all_frozen_clocks"
        code = study_method(name)
        phases = ("parse", "advance_full", "retain_full", "advance_first", "retain_first",
                  "encode_first", "restore", "advance_resumed", "retain_resumed", "encode_full",
                  "encode_resumed")
        raw = b'{ "synthetic":true }\n'
        report = json.dumps({"cases": [{"optimizer_state": {}, "final_parameters": []}] * 25})
        first_report, saved, terminal = '{ "step":1 }', '{ "cursor":1 }', '{"cursor":2}'
        for stop in (*phases, None):
            with self.subTest(stop=stop), tempfile.TemporaryDirectory() as root:
                path = Path(root) / "diagnostics"
                events, restart = [], object()
                failure = RuntimeError("do not serialize error details")

                def step(phase, result=None):
                    events.append(phase)
                    if phase == stop:
                        raise failure
                    return result

                def advance(*args, **kwargs):
                    if kwargs:
                        self.assertEqual((args, kwargs), ((), {"resume": restart}))
                        label = "resumed"
                    elif args:
                        self.assertEqual(args, (1,))
                        label = "first"
                    else:
                        label = "full"
                    checkpoint = SimpleNamespace(to_json=lambda: step(
                        "encode_" + label, saved if label == "first" else terminal))
                    return step("advance_" + label, SimpleNamespace(
                        report_json=first_report if label == "first" else report, checkpoint=checkpoint))

                def restore(value):
                    self.assertEqual(value, saved)
                    return step("restore", restart)

                def parse(value):
                    self.assertEqual(value, raw)
                    return step("parse", SimpleNamespace(advance_wgpu=advance, checkpoint_from_json=restore,
                                                         optimizer_recipe_json="{}"))

                preparation = SimpleNamespace(request_json="{}")
                builder = SimpleNamespace(from_json=lambda *_a, **_k: SimpleNamespace(
                    prepare=lambda: preparation, prepare_wgpu=lambda: preparation))
                nn = SimpleNamespace(ByteCorpusBiasCalibration=builder, ByteCorpusMixtureControls=builder,
                                     ByteCorpusQueryMixtureControls=builder,
                                     ByteCorpusStudy=SimpleNamespace(from_json=parse))
                validate, runtime = mock.Mock(), mock.Mock()
                protocol = SimpleNamespace(decode_json=json.loads, encoded=lambda _: raw, parameter_frozen=None,
                                           load_reference=lambda _: SimpleNamespace(validate_state=validate))
                labels = {"contextual_full": "retain_full", "contextual_partial": "retain_first",
                          "contextual_resumed": "retain_resumed"}
                namespace = dict(st=SimpleNamespace(nn=nn), protocol=protocol, two_head_source=lambda: b"{}",
                                 clipping_request=lambda _: {"cases": [{"parameters": []}] * 25},
                                 optimizer_request=lambda x: x, retain=lambda *_: None, json=json,
                                 retain_segment=lambda label, _: step(labels[label]), runtime_identity=runtime,
                                 os=SimpleNamespace(environ={"SPIRALTORCH_RESUME_STUDY_DIAGNOSTICS": path}),
                                 check_resume_reports=API["check_resume_reports"],
                                 assert_exact_resume=API["assert_exact_resume"],
                                 retain_resume_interruption=API["retain_resume_interruption"])
                exec(code, namespace)
                if stop is None:
                    namespace[name](self)
                    self.assertEqual(events, [*phases, "encode_first"])
                    self.assertEqual(validate.call_count, 25)
                    self.assertFalse(path.exists())
                else:
                    with self.assertRaises(RuntimeError) as caught:
                        namespace[name](self)
                    self.assertIs(caught.exception, failure)
                    self.assertEqual(events, list(phases[:phases.index(stop) + 1]))
                    expected = {"request.json": raw}
                    for event, filename, data in (
                            ("advance_full", "full-report.json", report),
                            ("advance_first", "first-report.json", first_report),
                            ("encode_first", "first-checkpoint.json", saved),
                            ("advance_resumed", "resumed-report.json", report),
                            ("encode_full", "full-checkpoint.json", terminal)):
                        if event in events[:-1]:
                            expected[filename] = data.encode()
                    self.assertEqual({p.name for p in path.iterdir()}, {"interrupted.json", *expected})
                    self.assertEqual(json.loads((path / "interrupted.json").read_text()), {
                        "schema": "spiraltorch.synthetic_resume_interruption.v1", "stage": stop,
                        "files": {k: "sha256:" + hashlib.sha256(v).hexdigest() for k, v in expected.items()}})
                    for filename, data in expected.items():
                        self.assertEqual((path / filename).read_bytes(), data)
                runtime.assert_not_called()

    def test_contextual_interruption_is_lazy_without_a_directory(self):
        class Unreadable:
            @property
            def report_json(self):
                raise AssertionError("disabled diagnostics must not access reports")

        for disabled in (None, ""):
            with self.subTest(directory=disabled), mock.patch("sys.stderr", new_callable=io.StringIO) as log:
                API["retain_resume_interruption"](disabled, b"{}", stage="advance_first", full=Unreadable(),
                                                   first=None, saved=None, resumed=None, full_checkpoint=None)
                self.assertEqual(log.getvalue(), "")

    def test_contextual_retention_collision_preserves_the_first_evidence_and_the_diff(self):
        with tempfile.TemporaryDirectory() as root, mock.patch("sys.stderr", new_callable=io.StringIO) as log:
            target = Path(root) / "private-existing-target"
            target.write_bytes(b"original")
            API["retain_resume_interruption"](target, b"{}", stage="parse", full=None, first=None,
                                               saved=None, resumed=None, full_checkpoint=None)
            with self.assertRaisesRegex(AssertionError, "exact contextual-mixture resume") as caught:
                API["assert_exact_resume"](target, b"{}", full_report='{"ce":1}', first_report="{}",
                                           resumed_report='{"ce":2}', full_checkpoint="{}",
                                           first_checkpoint="{}", resumed_checkpoint="{}")
            self.assertIn("$.ce", str(caught.exception))
            self.assertEqual(target.read_bytes(), b"original")
            self.assertEqual(log.getvalue().count("FileExistsError"), 2)
            self.assertNotIn(str(target), log.getvalue())

    def test_summary_counts_late_metric_changes_without_unbounded_examples(self):
        left = {"cases": [{"final_parameters": [[0.] * 100], "training": [{"ce": 5.5}],
                           "validation": [{"ce": 5.4}]}]}
        right = {"cases": [{"final_parameters": [[1e-7] * 100], "training": [{"ce": 5.4}],
                            "validation": [{"ce": 5.3}]}]}
        before, after = json.dumps(left), json.dumps(right)
        summary = API["exact_report_difference_summary"](before, after, limit=3)
        self.assertTrue(summary["complete"])
        self.assertFalse(summary["raw_equal"])
        self.assertEqual(summary["difference_count"], 102)
        parameters, other = (summary["groups"][key] for key in ("final_parameters", "other"))
        self.assertEqual(parameters["count"], 100)
        self.assertEqual(len(parameters["examples"]), 3)
        self.assertTrue(parameters["truncated"])
        self.assertEqual(other["count"], 2)
        self.assertFalse(other["truncated"])
        self.assertEqual([item["path"] for item in other["examples"]],
                         ["$.cases[0].training[0].ce", "$.cases[0].validation[0].ce"])
        self.assertEqual(API["exact_report_differences"](before, after, limit=3), parameters["examples"])
        self.assertEqual(API["exact_report_difference_summary"](before, before)["difference_count"], 0)

    def test_summary_keeps_structural_and_serialization_failures_distinct(self):
        for before, after, kind in (("{}", '{"x":1}', "keys"), ("[]", "[1]", "length"),
                                    ("1", "1.0", "type"), ("0.0", "-0.0", "value"),
                                    ('{"x":1}', '{ "x": 1 }', "serialization_only")):
            with self.subTest(kind=kind):
                summary = API["exact_report_difference_summary"](before, after)
                self.assertFalse(summary["raw_equal"])
                self.assertTrue(summary["complete"])
                self.assertEqual(summary["difference_count"], 1)
                self.assertEqual(summary["groups"]["other"]["examples"][0]["kind"], kind)
        summary = API["exact_report_difference_summary"]('{"final_parameters":[0]}',
                                                          '{"final_parameters":[1]}')
        self.assertEqual(summary["groups"]["final_parameters"]["count"], 0)
        self.assertEqual(summary["groups"]["other"]["count"], 1)
        summary = API["exact_report_difference_summary"]("{}", json.dumps({str(i): 0 for i in range(100)}))
        example = summary["groups"]["other"]["examples"][0]
        self.assertEqual(example["extra_count"], 100)
        self.assertEqual(len(example["extra"]), 16)

    def test_summary_rejects_ambiguous_nonfinite_and_deep_json_without_inventing_totals(self):
        for raw in ("broken", '{"x":0,"x":1}', "NaN", "Infinity", "1e400"):
            with self.subTest(raw=raw[:32]):
                summary = API["exact_report_difference_summary"]("{}", raw)
                self.assertFalse(summary["complete"])
                self.assertIsNone(summary["difference_count"])
                self.assertIsNone(summary["groups"]["other"]["count"])
                self.assertEqual(summary["groups"]["other"]["examples"][0]["kind"], "invalid_json")
                json.dumps(summary, allow_nan=False)
        summary = API["exact_report_difference_summary"]("[" * 200 + "0" + "]" * 200,
                                                          "[" * 200 + "1" + "]" * 200)
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["incomplete_reason"], "analysis_limit")
        self.assertIsNone(summary["difference_count"])
        for limit in (0, 65, True, 1.0):
            with self.assertRaises(ValueError):
                API["exact_report_difference_summary"]("[]", "[]", limit=limit)

    def test_detached_metadata_is_collected_after_original_bytes_and_hash_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "round-3"

            def collect():
                self.assertEqual((target / "request.json").read_bytes(), b'{ "request": true }')
                self.assertEqual((target / "expected.json").read_bytes(), b'{"x":1}')
                self.assertEqual((target / "actual-0.json").read_bytes(), b'{"x":2}')
                self.assertEqual((target / "actual-1.json").read_bytes(), b'{"x":1}')
                return {"native_library": {"sha256": "synthetic"}}

            context = mock.Mock(side_effect=collect)
            result = API["retain_detached_failure"](directory, b'{ "request": true }', '{"x":1}',
                                                     ['{"x":2}', '{"x":1}'], 3, runtime_context=context)
            context.assert_called_once_with()
            self.assertEqual(len(result["files"]), 5)
            self.assertEqual(result["difference_summaries"][0]["difference_count"], 1)
            self.assertTrue(result["difference_summaries"][1]["raw_equal"])
            for name, digest in result["files"].items():
                self.assertEqual(digest, "sha256:" + hashlib.sha256((target / name).read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                API["retain_detached_failure"](directory, b"{}", "{}", ["[]", "{}"], 3,
                                                runtime_context=context)
            context.assert_called_once_with()

    def test_detached_metadata_failure_cannot_replace_numerical_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            result = API["retain_detached_failure"](
                directory, b"{}", '{"x":1}', ['{"x":2}', '{"x":1}'], 0,
                runtime_context=mock.Mock(side_effect=RuntimeError("private-secret")))
            target = Path(directory) / "round-0"
            self.assertEqual((target / "actual-0.json").read_bytes(), b'{"x":2}')
            context = (target / "runtime.json").read_text()
            self.assertNotIn("private-secret", context)
            self.assertEqual(json.loads(context)["status"], "collection_failed")
            self.assertEqual(result["difference_summaries"][0]["difference_count"], 1)

    def test_uninterrupted_replay_keeps_actual_reports_without_inventing_checkpoint(self):
        boundaries = mock.Mock(return_value=(b'{ "step": 1 }', '{"cursor":1}', '{"cursor":2}'))
        context = mock.Mock(return_value={"adapter": "synthetic"})
        with tempfile.TemporaryDirectory() as name:
            target = Path(name) / "version-6"
            API["assert_exact_run_resume"](target, b"{}", '{"w":1}', '{"w":1}',
                                           boundaries=boundaries, runtime_context=context)
            boundaries.assert_not_called()
            context.assert_not_called()
            self.assertFalse(target.exists())
            with self.assertRaisesRegex(AssertionError, "exact uninterrupted/resumed"):
                API["assert_exact_run_resume"](None, b"{}", '{"w":1}', '{"w":100}',
                                               boundaries=boundaries, runtime_context=context)
            boundaries.assert_not_called()
            with self.assertRaisesRegex(AssertionError, "exact uninterrupted/resumed"):
                API["assert_exact_run_resume"](target, b'{ "request": true }', '{"w":1}', '{"w":100}',
                                               boundaries=boundaries, runtime_context=context)
            boundaries.assert_called_once_with()
            context.assert_called_once_with()
            summary = json.loads((target / "summary.json").read_text())
            self.assertEqual(len(summary["files"]), 7)
            self.assertEqual(summary["full_checkpoint"], "not_returned_by_run_api")
            self.assertFalse((target / "full-checkpoint.json").exists())
            self.assertEqual((target / "first-report.json").read_bytes(), b'{ "step": 1 }')
            self.assertEqual(summary["report_differences"][0]["path"], "$.w")
            for filename, digest in summary["files"].items():
                self.assertEqual(digest, "sha256:" + hashlib.sha256((target / filename).read_bytes()).hexdigest())
            with mock.patch("sys.stderr", new_callable=io.StringIO) as log:
                with self.assertRaisesRegex(AssertionError, "exact uninterrupted/resumed"):
                    API["assert_exact_run_resume"](target, b"{}", "{}", "[]", boundaries=boundaries)
                self.assertIn("FileExistsError", log.getvalue())
                self.assertNotIn(str(target), log.getvalue())
            with self.assertRaises(FileExistsError):
                API["retain_run_resume_failure"](target, b"{}", "{}", "[]", boundaries=boundaries)
            self.assertEqual((target / "request.json").read_bytes(), b'{ "request": true }')

    def test_failed_boundary_or_stderr_does_not_replace_report_mismatch(self):
        for closed in (False, True):
            with self.subTest(closed=closed), tempfile.TemporaryDirectory() as root:
                boundaries = mock.Mock(side_effect=OSError("private-boundary"))
                runtime = mock.Mock()
                log = io.StringIO()
                if closed:
                    log.close()
                with mock.patch("sys.stderr", log), self.assertRaisesRegex(AssertionError, "serialization_only"):
                    API["assert_exact_run_resume"](Path(root) / "diagnostic", b"{}", "{}", "{ }",
                                                   boundaries=boundaries, runtime_context=runtime)
                boundaries.assert_called_once_with()
                runtime.assert_not_called()
                target = Path(root) / "diagnostic"
                expected = {"request.json": b"{}", "full-report.json": b"{}", "resumed-report.json": b"{ }"}
                self.assertEqual({p.name for p in target.iterdir()}, {"interrupted.json", *expected})
                self.assertEqual(json.loads((target / "interrupted.json").read_text()), {
                    "schema": "spiraltorch.synthetic_resume_interruption.v1", "stage": "collect_run_boundaries",
                    "files": {k: "sha256:" + hashlib.sha256(v).hexdigest() for k, v in expected.items()}})
                for filename, data in expected.items():
                    self.assertEqual((target / filename).read_bytes(), data)
                if not closed:
                    self.assertIn("OSError", log.getvalue())
                    self.assertNotIn("private-boundary", log.getvalue())

    def test_incomplete_or_extra_boundary_never_produces_a_complete_receipt(self):
        for count in (0, 1, 2, 4):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as root:
                target = Path(root) / "version-8"
                runtime = mock.Mock()
                with self.assertRaisesRegex(ValueError, "three resume boundaries"):
                    API["retain_run_resume_failure"](target, b"{}", "{}", "[]", runtime_context=runtime,
                                                     boundaries=lambda: iter(["{}"] * count))
                runtime.assert_not_called()
                self.assertFalse((target / "summary.json").exists())
                record = json.loads((target / "interrupted.json").read_bytes())
                self.assertEqual(record["stage"], "collect_run_boundaries")
                self.assertEqual(len(record["files"]), 3 + min(count, 3))

    def test_uninterrupted_replay_rejects_invalid_payloads_before_retention(self):
        for raw in ({}, bytearray(b"{}"), b" " * (64 * 1024 * 1024 + 1)):
            with tempfile.TemporaryDirectory() as name:
                target = Path(name) / "version-8"
                with self.assertRaises(ValueError):
                    API["retain_run_resume_failure"](target, raw, "{}", "[]", boundaries=lambda: ("{}", "{}", "{}"))
                self.assertFalse(target.exists())

    def test_runtime_context_is_lazy_bounded_and_hash_bound(self):
        payloads = dict(full_report='{"ce":1}', first_report='{"ce":3}', resumed_report='{"ce":1}',
                        full_checkpoint="{}", first_checkpoint="{}", resumed_checkpoint="{}")
        collect = mock.Mock(return_value={"adapter": {"name": "synthetic GPU", "backend": "Metal"}})
        with tempfile.TemporaryDirectory() as name:
            target = Path(name) / "resume"
            API["assert_exact_resume"](target, b"{}", runtime_context=collect, **payloads)
            collect.assert_not_called()
            self.assertFalse(target.exists())
            payloads["resumed_report"] = '{"ce":2}'
            with self.assertRaises(AssertionError):
                API["assert_exact_resume"](None, b"{}", runtime_context=collect, **payloads)
            collect.assert_not_called()
            with self.assertRaises(AssertionError):
                API["assert_exact_resume"](target, b"{}", runtime_context=collect, **payloads)
            collect.assert_called_once_with()
            raw = (target / "runtime.json").read_bytes()
            report = json.loads((target / "summary.json").read_text())
            self.assertEqual(json.loads(raw), collect.return_value)
            self.assertEqual(report["files"]["runtime.json"], "sha256:" + hashlib.sha256(raw).hexdigest())

    def test_context_failure_cannot_erase_original_mismatch_or_leak_exception_message(self):
        payloads = dict(full_report="{}", first_report="{}", resumed_report="[]",
                        full_checkpoint="{}", first_checkpoint="{}", resumed_checkpoint="{}")
        collectors = [mock.Mock(side_effect=RuntimeError("private-secret")),
                      lambda: {"long": "x" * (16 * 1024)}, lambda: {"x": float("nan")}, lambda: []]
        for collect in collectors:
            with self.subTest(collect=collect), tempfile.TemporaryDirectory() as name:
                target = Path(name) / "resume"
                with self.assertRaisesRegex(AssertionError, "exact contextual-mixture resume"):
                    API["assert_exact_resume"](target, b"{}", runtime_context=collect, **payloads)
                self.assertEqual((target / "resumed-report.json").read_text(), "[]")
                raw = (target / "runtime.json").read_text()
                self.assertNotIn("private-secret", raw)
                self.assertEqual(json.loads(raw)["status"], "collection_failed")

    def test_runtime_identity_selects_only_nonsecret_fields_without_tensor_execution(self):
        device = SimpleNamespace(adapter_info=lambda: {"name": "synthetic GPU", "backend": "Metal"})
        st = SimpleNamespace(wgpu=SimpleNamespace(WgpuTensorDevice=SimpleNamespace(create=lambda: device)))
        with tempfile.TemporaryDirectory() as name:
            library = Path(name) / "native.so"
            library.write_bytes(b"synthetic library")
            with mock.patch("importlib.import_module", return_value=SimpleNamespace(__file__=str(library))):
                result = API["runtime_identity"](st)
            self.assertEqual(result["native_library"], {
                "filename": "native.so", "sha256": hashlib.sha256(b"synthetic library").hexdigest()})
            self.assertEqual(result["adapter"]["name"], "synthetic GPU")
            self.assertNotIn(name, json.dumps(result))
            self.assertEqual(set(result), {"schema", "python", "system", "release", "os_version",
                                          "machine", "native_library", "adapter"})

    def test_exact_resume_gate_fails_either_difference_with_or_without_retention(self):
        base = dict(full_report='{"ce":1}', first_report='{"ce":3}', resumed_report='{"ce":1}',
                    full_checkpoint='{"moments":[1]}', first_checkpoint='{"moments":[3]}',
                    resumed_checkpoint='{"moments":[1]}')
        for changed in ({"resumed_report": '{"ce":2}'}, {"resumed_checkpoint": '{"moments":[2]}'},
                        {"resumed_report": '{"ce":2}', "resumed_checkpoint": '{"moments":[2]}'},
                        {"resumed_report": '{ "ce": 1 }'}):
            for enabled in (False, True):
                with self.subTest(changed=changed, enabled=enabled), tempfile.TemporaryDirectory() as name:
                    target = Path(name) / "resume"
                    with self.assertRaisesRegex(AssertionError, "exact contextual-mixture resume"):
                        API["assert_exact_resume"](target if enabled else None, b"{}", **dict(base, **changed))
                    self.assertEqual(target.exists(), enabled)
                    if enabled:
                        self.assertTrue((target / "summary.json").is_file())
        with tempfile.TemporaryDirectory() as name:
            target = Path(name) / "resume"
            API["assert_exact_resume"](target, b"{}", **base)
            self.assertFalse(target.exists())

    def test_resume_log_keeps_both_histories_without_printing_weights_or_changing_receipts(self):
        def payload(field, terminal, ce, loss):
            case = {field: terminal, "training": [{"ce": 1.0}, {"ce": ce}],
                    "validation": [{"batch_losses": [loss]}]}
            return json.dumps({"cases": [{}, case]})

        full = payload("final_parameters", [[111111.25] * 40], 2.0, 3.0)
        resumed = payload("final_parameters", [[222222.25] * 40], 2.5, 3.5)
        checkpoints = (payload("model_json", "private-left", 2.0, 3.0),
                       payload("model_json", "private-right", 2.5, 3.5))
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "resume"
            with self.assertRaises(AssertionError) as failure:
                API["assert_exact_resume"](target, b"{}", full_report=full, resumed_report=resumed,
                                           first_report="{}", first_checkpoint="{}",
                                           full_checkpoint=checkpoints[0], resumed_checkpoint=checkpoints[1])
            message = str(failure.exception)
            self.assertNotRegex(message, "111111|222222|private-")
            log = json.loads(message.split(": ", 1)[1])
            for section, terminal in (("reports", "final_parameters"), ("checkpoints", "model_json")):
                entries = log[section]
                self.assertLessEqual(len(entries), 16)
                self.assertEqual(entries[:2], [
                    {"path": "$.cases[1].training[1].ce", "kind": "value", "expected": 2.0, "actual": 2.5},
                    {"path": "$.cases[1].validation[0].batch_losses[0]", "kind": "value",
                     "expected": 3.0, "actual": 3.5},
                ])
                self.assertTrue(any(terminal in entry["path"] for entry in entries))
            receipt = json.loads((target / "summary.json").read_text())
            self.assertEqual(receipt["report_differences"], API["exact_report_differences"](full, resumed))
            self.assertEqual(len(receipt["report_differences"]), 16)
            self.assertEqual(receipt["checkpoint_differences"], API["exact_report_differences"](*checkpoints))
            self.assertEqual((target / "full-report.json").read_bytes(), full.encode())

    def test_run_resume_log_is_bounded_and_does_not_trust_rendered_paths(self):
        def payload(side, value):
            return json.dumps({"cases": [{"final_parameters": [value], "training": [{"ce": side}],
                                          "validation": [{"batch_losses": [value] * 12}],
                                          "private-key": value, side: "other"}] * 20})

        boundaries = mock.Mock()
        with self.assertRaises(AssertionError) as failure:
            API["assert_exact_run_resume"](None, b"{}", payload("private-left", 1.0),
                                           payload("private-right", 2.0), boundaries=boundaries)
        boundaries.assert_not_called()
        message = str(failure.exception)
        self.assertNotIn("private-", message)
        entries = json.loads(message.split(": ", 1)[1])
        self.assertLessEqual(len(entries), 16)
        self.assertTrue(any("batch_losses" in item["path"] for item in entries))
        for item in entries:
            if "batch_losses" not in item["path"]:
                self.assertEqual(set(item), {"path", "kind"})

    def test_log_only_shows_numbers_for_structural_metric_paths(self):
        def payload(value):
            return json.dumps({"cases[0].training[0].ce": value,
                               "cases": [{"training": [{"ce": value}, {"ce": 10**80 if value else 10**90}],
                                          "validation": [{"batch_losses": [bool(value)]}]}]})

        entries = API["_resume_log_differences"](payload(0.0), payload(1.0))
        self.assertEqual(len(entries), 4)
        self.assertEqual([row for row in entries if "expected" in row or "actual" in row], [
            {"path": "$.cases[0].training[0].ce", "kind": "value", "expected": 0.0, "actual": 1.0}
        ])

    def test_resume_log_retains_non_numeric_failure_kinds(self):
        for left, right, kind in [('{"x":1}', '{ "x":1}', "serialization_only"),
                                  ('{"x":1,"x":2}', '{}', "invalid_json"),
                                  ('{"cases":[]}', '{"cases":[{}]}', "length")]:
            with self.subTest(kind=kind), self.assertRaises(AssertionError) as failure:
                API["assert_exact_resume"](None, b"{}", full_report=left, resumed_report=right,
                                           first_report="{}", first_checkpoint="{}",
                                           full_checkpoint="{}", resumed_checkpoint="{}")
            log = json.loads(str(failure.exception).split(": ", 1)[1])
            self.assertEqual(log["reports"][0]["kind"], kind)
            self.assertEqual(log["checkpoints"], [])

    def test_resume_receipt_keeps_all_boundaries_and_exact_bytes(self):
        payloads = dict(full_report='{"ce":1}', first_report='{"ce":3}',
                        resumed_report='{"ce":2}', full_checkpoint='{"moments":[1]}',
                        first_checkpoint=b'{ "moments": [3] }', resumed_checkpoint='{"moments":[2]}')
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "resume"
            report = API["retain_resume_failure"](target, b'{ "fixture": true }', **payloads)
            self.assertEqual(len(report["files"]), 7)
            self.assertEqual((target / "request.json").read_bytes(), b'{ "fixture": true }')
            for name, raw in payloads.items():
                filename = name.replace("_", "-") + ".json"
                self.assertEqual((target / filename).read_bytes(),
                                 raw.encode() if isinstance(raw, str) else raw)
            for filename, expected in report["files"].items():
                self.assertEqual(expected, "sha256:" + hashlib.sha256((target / filename).read_bytes()).hexdigest())
            self.assertEqual(report["comparison"], "exact_json_bytes_no_tolerance")
            self.assertEqual(report["report_differences"][0]["path"], "$.ce")
            self.assertEqual(report["checkpoint_differences"][0]["path"], "$.moments[0]")
            self.assertEqual(json.loads((target / "summary.json").read_text()), report)
            with self.assertRaises(FileExistsError):
                API["retain_resume_failure"](target, b"{}", **payloads)
            self.assertEqual((target / "request.json").read_bytes(), b'{ "fixture": true }')

    def test_resume_payload_validation_precedes_creating_any_files(self):
        payloads = dict(full_report="{}", first_report="{}", resumed_report="{}",
                        full_checkpoint="{}", first_checkpoint="{}", resumed_checkpoint="{}")
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "resume"
            for invalid in ({}, None, bytearray(b"{}"), b" " * (64 * 1024 * 1024 + 1)):
                with self.assertRaises(ValueError):
                    API["retain_resume_failure"](target, invalid, **payloads)
                self.assertFalse(target.exists())
            with self.assertRaises(ValueError):
                API["retain_resume_failure"](target, b"{}", **dict(payloads, first_checkpoint={}))
            self.assertFalse(target.exists())

    def test_resume_capture_does_not_follow_an_existing_file_or_symlink(self):
        payloads = dict(full_report="{}", first_report="{}", resumed_report="{}",
                        full_checkpoint="{}", first_checkpoint="{}", resumed_checkpoint="{}")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "existing-file"
            target.write_bytes(b"preserve")
            with self.assertRaises(FileExistsError):
                API["retain_resume_failure"](target, b"{}", **payloads)
            self.assertEqual(target.read_bytes(), b"preserve")
            destination = root / "elsewhere"
            destination.mkdir()
            link = root / "link"
            link.symlink_to(destination, target_is_directory=True)
            with self.assertRaises(FileExistsError):
                API["retain_resume_failure"](link, b"{}", **payloads)
            self.assertEqual(list(destination.iterdir()), [])

    def test_small_float_differences_remain_exact_failures(self):
        before = json.dumps({"cases": [{"validation": [5.501455783843994]}]})
        after = json.dumps({"cases": [{"validation": [5.501457691192627]}]})
        diff = API["exact_report_differences"](before, after)
        self.assertEqual(len(diff), 1)
        self.assertEqual(diff[0]["path"], "$.cases[0].validation[0]")
        self.assertNotEqual(diff[0]["expected"], diff[0]["actual"])
        self.assertEqual(API["exact_report_differences"](before, before), [])

    def test_structure_types_encoding_and_invalid_json_are_distinct(self):
        checks = (("{}", '{"extra":1}', "keys"), ("[]", "[1]", "length"),
                  ("true", "1", "type"), ('{"x":1}', '{ "x": 1 }', "serialization_only"),
                  ("invalid", "{}", "invalid_json"))
        for before, after, kind in checks:
            self.assertEqual(API["exact_report_differences"](before, after)[0]["kind"], kind)

    def test_difference_count_and_strings_are_bounded(self):
        diff = API["exact_report_differences"](json.dumps([0] * 100), json.dumps([1] * 100), limit=3)
        self.assertEqual(len(diff), 3)
        long = API["exact_report_differences"](json.dumps("a" * 1000), json.dumps("b" * 1000))
        self.assertEqual(len(long[0]["expected"]), 160)
        for limit in (0, 65, True):
            with self.assertRaises(ValueError):
                API["exact_report_differences"]("[]", "[]", limit=limit)

    def test_receipts_retain_original_bytes_and_never_overwrite(self):
        with tempfile.TemporaryDirectory() as name:
            report = API["retain_detached_failure"](name, b'{ "fixture": true }', '{"x":1}',
                                                     ['{"x":2}', '{"x":1}'], 0)
            target = Path(name) / "round-0"
            self.assertEqual((target / "request.json").read_bytes(), b'{ "fixture": true }')
            for filename, expected in report["files"].items():
                self.assertEqual(expected, "sha256:" + hashlib.sha256((target / filename).read_bytes()).hexdigest())
            self.assertEqual(report["comparison"], "exact_json_bytes_no_tolerance")
            self.assertEqual(report["differences"][1], [])
            self.assertEqual(json.loads((target / "summary.json").read_text()), report)
            with self.assertRaises(FileExistsError):
                API["retain_detached_failure"](name, b"{}", "{}", ["{}", "{}"], 0)


if __name__ == "__main__":
    unittest.main()
