"""Artificial bytes only. No training, device or extension imports."""

import hashlib
from copy import deepcopy
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from byte_forward_observation import SEGMENT, inspect_observation, save_observation
from test_inspect_byte_residual_rows import copy_graphs, edge, graph, with_attention


def fixture(*, residual=False, resumed=False):
    report = {
        "request_sha256": "b" * 64,
        "cases": [
            {"name": "other"},
            {
                "name": "selected",
                "training": [{"revision": 1}, {"revision": 2, "ce": -0.0}],
            },
        ],
    }
    outcome = {
        "schema": "spiraltorch.byte_forward_graph_diagnostic.v1",
        "request_sha256": report["request_sha256"],
        "case": "selected",
        "requested_before_update": 2,
        "start_after_update": int(resumed),
        "resume_checkpoint_json_sha256": "a" * 64 if resumed else None,
        "resume_checkpoint_hash_encoding": "ByteCorpusStudyCheckpoint::to_json",
        "capture_status": "copies_submitted",
        "boundary": "after_forward_and_loss_submission_before_backward",
        "max_capture_bytes": 512,
        "status": "completed",
        "all_cases_completed": True,
        "release_ready": False,
        "report": report,
    }
    capture = edge() if residual else graph()
    if residual:
        outcome.update(schema="spiraltorch.byte_residual_edge_observation.v1", selected_block=3)
        capture.update(successor="head", submitted_forward="1" if resumed else "3")
        for case in report["cases"]:
            case["training"] = [dict(revision=1, ce=1.0), dict(revision=2, ce=-0.0)]
            case["validation"] = [dict(revision=n, batch_losses=[2.0]) for n in (0, 2)]
    else:
        capture["captured_bytes"] = 128
    capture["parameter_revision"] = "1"
    return outcome, capture


def accepted_fixture(ce=-0.0):
    outcome, data = fixture(residual=True, resumed=True)
    bits = int.from_bytes(struct.pack(">f", ce), "big")
    outcome["report"]["cases"][1]["training"][1]["ce"] = ce
    outcome.update(
        schema="spiraltorch.byte_accepted_residual_edge_observation.v1",
        boundary="after_accepted_update_before_evaluation",
        selected_update=outcome.pop("requested_before_update"),
        accepted_ce_f32_bits=bits,
    )
    data.update(schema="spiraltorch.byte_accepted_residual_edges.v1", accepted_ce_f32_bits=bits)
    return outcome, data


def fake(outcome, data):
    def encode(value):
        return json.dumps(value, separators=(",", ":"))

    return Mock(
        run_outcome_json=encode(outcome),
        report_json=encode(outcome["report"]) if "report" in outcome else None,
        checkpoint=None,
        read_diagnostic_json=Mock(return_value=encode(data)),
    )


def segment_fixture(*, stop=2, resumed=False):
    outcome, data = accepted_fixture()
    data["submitted_forward"] = "1" if resumed else "4"
    outcome.update(
        schema=SEGMENT,
        start_after_update=int(resumed),
        resume_checkpoint_json_sha256="a" * 64 if resumed else None,
        stop_after=stop,
        total_updates=3,
    )
    cases = outcome["report"]["cases"]
    kind = "result" if stop == 3 else "partial"
    outcome["report"]["schema"] = f"spiraltorch.byte_corpus.{kind}.v10"
    for row in cases:
        row["training"] = [{"revision": i, "ce": 0.10000000149011612} for i in range(1, stop + 1)]
        row["validation"] = [
            {"revision": i, "batch_losses": [0.10000000149011612, -0.0]}
            for i in range(stop + 1)
            if i % 2 == 0 or i == outcome["total_updates"]
        ]
    cases[1]["training"][1]["ce"] = -0.0
    saved = {
        "schema": "spiraltorch.byte_corpus.checkpoint.v10",
        "request_sha256": outcome["request_sha256"],
        "completed_updates": stop,
        "cases": deepcopy(cases),
    }
    saved["cases"][0]["training"][0]["ce"] = 0.1
    saved["cases"][0]["validation"][0]["batch_losses"][0] = 0.1
    return outcome, data, saved


def segment_fake(outcome, data, saved):
    raw = json.dumps(saved, separators=(",", ":")) if saved is not None else None
    outcome["output_checkpoint_json_sha256"] = (
        hashlib.sha256(raw.encode()).hexdigest() if raw else None
    )
    obs = fake(outcome, data)
    obs.checkpoint = Mock(to_json=Mock(return_value=raw)) if raw else None
    return obs


class ForwardFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "one"

    def test_portable_parameter_fixture_matches_pinned_saved_files(self):
        from test_verify_byte_corpus_resume import fixture as resume_fixture, parameter_observation

        checkpoint = resume_fixture()[5]
        checkpoint["request_sha256"] = "e" * 64
        data = parameter_observation(checkpoint)
        outcome, capture = (json.loads(data[key]) for key in ("outcome_json", "capture_json"))
        pin = save_observation(fake(outcome, capture), self.root)
        self.assertEqual(pin, data["expected_sha256"])
        result = inspect_observation(self.root, pin, check_graph_copies=True)
        self.assertEqual(result["observation"]["status"], "error")
        self.assertEqual(result["observation"]["requested_before_update"], 2)
        self.assertEqual(capture["submitted_forward"], "3")
        for entry in capture["graphs"]:
            d = entry["diagnostic"]
            self.assertEqual((d["submitted_forward"], d["input_generation"],
                              d["parameter_revision"], d["submitted_backwards_at_capture"]),
                             ("3", "3", "2", "1"))
        words = capture["graphs"][1]["diagnostic"]["parameter_bits"][0]
        self.assertEqual(words[3] ^ words[0], 1)

    def test_copy_check_rejects_mixed_forward_clocks_despite_matching_words(self):
        from test_verify_byte_corpus_resume import fixture as resume_fixture, parameter_observation

        checkpoint = resume_fixture()[5]
        checkpoint["request_sha256"] = "e" * 64
        data = parameter_observation(checkpoint)
        outcome = json.loads(data["outcome_json"])
        broken = json.loads(data["capture_json"])
        del broken["graphs"]
        missing = self.root.with_name("missing_graphs")
        broken_pin = save_observation(fake(outcome, broken), missing)
        with self.assertRaises(ValueError):
            inspect_observation(missing, broken_pin, residual_contrasts=True)
        for key in ("submitted_forward", "input_generation", "submitted_backwards_at_capture",
                    "parameter_revision"):
            capture = json.loads(data["capture_json"])
            qkv = next(g["diagnostic"] for g in capture["graphs"] if g["name"].endswith(".qkv"))
            qkv[key] = str(int(qkv[key]) - 1)
            path = self.root.with_name(key)
            pin = save_observation(fake(outcome, capture), path)
            for mode in ("check_graph_copies", "check_graph_residuals", "residual_contrasts", "skip_constraints"):
                with self.subTest(key=key, mode=mode), self.assertRaisesRegex(ValueError, "graph clocks"):
                    inspect_observation(path, pin, **{mode: True})

    def test_copy_check_rejects_consistent_but_impossible_resume_clocks(self):
        from test_verify_byte_corpus_resume import fixture as resume_fixture, parameter_observation

        checkpoint = resume_fixture()[5]
        checkpoint["request_sha256"] = "e" * 64
        data = parameter_observation(checkpoint)
        outcome = json.loads(data["outcome_json"])
        outcome.update(start_after_update=1, resume_checkpoint_json_sha256="a" * 64)
        for n in ("1", "99"):
            capture = json.loads(data["capture_json"])
            capture["submitted_forward"] = n
            for entry in capture["graphs"]:
                entry["diagnostic"].update(
                    submitted_forward=n, input_generation=n, parameter_revision="1",
                    submitted_backwards_at_capture="0",
                )
            path = self.root.with_name("resumed-" + n)
            pin = save_observation(fake(outcome, capture), path)
            if n == "1":
                inspect_observation(path, pin, check_graph_copies=True)
            else:
                with self.assertRaisesRegex(ValueError, "graph clocks"):
                    inspect_observation(path, pin, check_graph_copies=True)

    def test_segment_preserves_both_checkpoint_identities_and_exact_history(self):
        for stop, resumed in [(2, False), (3, True)]:
            target = self.root.with_name(str(stop))
            obs = segment_fake(*segment_fixture(stop=stop, resumed=resumed))
            pin = save_observation(obs, target)
            obs.read_diagnostic_json.assert_called_once_with()
            obs.checkpoint.to_json.assert_called_once_with()
            meta = inspect_observation(target, pin)["observation"]
            self.assertEqual(
                (meta["selected_update"], meta["stop_after"], meta["total_updates"]),
                (2, stop, 3),
            )
            self.assertEqual(meta["resume_checkpoint_json_sha256"], "a" * 64 if resumed else None)
            raw = (target / "checkpoint.json").read_bytes()
            self.assertEqual(meta["output_checkpoint_json_sha256"], hashlib.sha256(raw).hexdigest())
            (target / "checkpoint.json").write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                inspect_observation(target, pin)

    def test_segment_rejects_rehashed_inconsistent_history_and_cursor(self):
        for i, change in enumerate(
            [
                lambda o, c: c.update(request_sha256="c" * 64),
                lambda o, c: c.update(completed_updates=True),
                lambda o, c: c.update(completed_updates=1),
                lambda o, c: c.update(schema="spiraltorch.byte_corpus.checkpoint.v9"),
                lambda o, c: c["cases"].reverse(),
                lambda o, c: c["cases"][0]["training"].pop(),
                lambda o, c: c["cases"][0]["training"][0].update(revision=True),
                lambda o, c: c["cases"][0]["training"][0].update(ce=0.2),
                lambda o, c: c["cases"][1]["training"][1].update(ce=0.0),
                lambda o, c: o.update(stop_after=1),
                lambda o, c: o.update(total_updates=1),
                lambda o, c: o.update(total_updates=2),
            ]
        ):
            with self.subTest(change=i):
                outcome, data, saved = segment_fixture()
                change(outcome, saved)
                target = self.root.with_name(str(i))
                pin = save_observation(segment_fake(outcome, data, saved), target)
                with self.assertRaises(ValueError):
                    inspect_observation(target, pin)

    def test_segment_rejects_matching_negative_ce_with_fresh_hashes(self):
        for field in ("training", "validation"):
            outcome, data, saved = segment_fixture()
            for record in (saved, outcome["report"]):
                case = record["cases"][0]
                if field == "training":
                    case[field][0]["ce"] = -(2.0**-149)
                else:
                    case[field][0]["batch_losses"][1] = -0.01
            target = self.root.with_name(field)
            pin = save_observation(segment_fake(outcome, data, saved), target)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "invalid .* loss"):
                inspect_observation(target, pin)

    def test_segment_rejects_validation_only_substitution_with_fresh_hashes(self):
        for i, change in enumerate(
            [
                lambda v: v[1].update(batch_losses=[0.099999994, -0.0]),
                lambda v: v[0].update(batch_losses=[0.1, 0.0]),
                lambda v: v[0].update(revision=False),
                lambda v: v[1].update(revision=1),
                lambda v: v[1]["batch_losses"].pop(),
                lambda v: v.pop(),
            ]
        ):
            with self.subTest(change=i):
                outcome, data, saved = segment_fixture(resumed=True)
                # A different case from the selected one, with identical training CE.
                change(saved["cases"][0]["validation"])
                target = self.root.with_name(str(i))
                pin = save_observation(segment_fake(outcome, data, saved), target)
                with self.assertRaisesRegex(ValueError, "validation"):
                    inspect_observation(target, pin)

    def test_validation_error_locates_the_batch_without_printing_losses(self):
        outcome, data, saved = segment_fixture(stop=3)
        outcome["report"]["cases"][1]["validation"][2]["batch_losses"][1] = 0.0625
        pin = save_observation(segment_fake(outcome, data, saved), self.root)
        with self.assertRaisesRegex(
            ValueError, "^checkpoint validation loss differs at case 1, revision 3, batch 1$"
        ):
            inspect_observation(self.root, pin)

    def test_segment_binds_the_capture_to_validation_before_the_selected_step(self):
        for i, (restored, wrong) in enumerate(((True, "4"), (False, "1"), (False, "6"))):
            outcome, data, saved = segment_fixture(stop=3, resumed=restored)
            data["submitted_forward"] = wrong
            target = self.root.with_name(f"wrong-clock-{i}")
            pin = save_observation(segment_fake(outcome, data, saved), target)
            with self.assertRaisesRegex(ValueError, "forward clock"):
                inspect_observation(target, pin)

    def test_rejects_impossible_cadence_even_when_all_histories_agree(self):
        outcome, data, saved = segment_fixture(stop=3)
        for rows in (saved["cases"], outcome["report"]["cases"]):
            for row in rows:
                # Revision 1 implies a validation at 2 as well.
                row["validation"][1]["revision"] = 1
        pin = save_observation(segment_fake(outcome, data, saved), self.root)
        with self.assertRaisesRegex(ValueError, "validation schedule"):
            inspect_observation(self.root, pin)

    def test_partial_segment_between_evaluations_has_only_initial_validation(self):
        outcome, data, saved = segment_fixture(stop=2)
        for rows in (saved["cases"], outcome["report"]["cases"]):
            for row in rows:
                row["validation"] = row["validation"][:1]
        pin = save_observation(segment_fake(outcome, data, saved), self.root)
        self.assertEqual(inspect_observation(self.root, pin)["observation"]["stop_after"], 2)

    def test_segment_rejects_invalid_validation_even_when_both_files_agree(self):
        for i, change in enumerate(
            [
                lambda v: v.clear(),
                lambda v: v.pop(0),
                lambda v: v.pop(),
                lambda v: v[1].update(revision=0),
                lambda v: v[1].update(revision=4),
                lambda v: v[1].update(revision=1),
                lambda v: v[1].update(batch_losses=[]),
                lambda v: v[1].update(batch_losses=[0.1]),
                lambda v: v[1].update(batch_losses=[False, -0.0]),
                lambda v: v[1].update(batch_losses=[1e100, -0.0]),
            ]
        ):
            with self.subTest(change=i):
                outcome, data, saved = segment_fixture(stop=3)
                for rows in (saved["cases"], outcome["report"]["cases"]):
                    change(rows[1]["validation"])
                target = self.root.with_name(str(i))
                pin = save_observation(segment_fake(outcome, data, saved), target)
                with self.assertRaisesRegex(ValueError, "validation"):
                    inspect_observation(target, pin)

    def test_segment_error_can_keep_earlier_copy_but_never_returns_checkpoint(self):
        outcome, data, saved = segment_fixture()
        del outcome["report"]
        outcome.update(status="error", all_cases_completed=False, error="failed later")
        pin = save_observation(segment_fake(outcome, data, None), self.root)
        meta = inspect_observation(self.root, pin)["observation"]
        self.assertEqual(meta["status"], "error")
        self.assertIsNone(meta["output_checkpoint_json_sha256"])
        self.assertFalse((self.root / "checkpoint.json").exists())
        obs = segment_fake(outcome, data, saved)
        with self.assertRaisesRegex(ValueError, "output checkpoint"):
            save_observation(obs, self.root.with_name("unexpected"))
        obs.read_diagnostic_json.assert_not_called()

    def test_failed_segment_still_requires_a_possible_forward(self):
        outcome, data, _ = segment_fixture()
        del outcome["report"]
        outcome.update(status="error", all_cases_completed=False, error="failed later",
                       output_checkpoint_json_sha256=None)
        data["submitted_forward"] = "0"
        pin = save_observation(fake(outcome, data), self.root)
        with self.assertRaisesRegex(ValueError, "graph clocks"):
            inspect_observation(self.root, pin)

    def test_segment_saves_checkpoint_before_copy_failure_or_read_error(self):
        for status in ("error", "copies_submitted"):
            outcome, data, saved = segment_fixture()
            outcome["capture_status"] = status
            obs = segment_fake(outcome, data, saved)
            obs.read_diagnostic_json.side_effect = RuntimeError("map failed")
            target = self.root.with_name(status)
            with self.assertRaises(RuntimeError if status == "copies_submitted" else ValueError):
                save_observation(obs, target)
            self.assertEqual(
                (target / "checkpoint.json").read_text(),
                obs.checkpoint.to_json.return_value,
            )
            self.assertFalse((target / "observation.json").exists())
            self.assertEqual(obs.read_diagnostic_json.call_count, int(status == "copies_submitted"))

    def test_segment_saves_host_checkpoint_before_reader_size_limit(self):
        obs = segment_fake(*segment_fixture())
        with patch("byte_forward_observation.MAX_OUTCOME", 100):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                save_observation(obs, self.root)
        self.assertEqual(
            (self.root / "checkpoint.json").read_text(), obs.checkpoint.to_json.return_value
        )
        obs.read_diagnostic_json.assert_not_called()

    def test_non_segment_refuses_an_attached_checkpoint_before_consuming_copy(self):
        outcome, data, saved = segment_fixture()
        outcome.update(schema="spiraltorch.byte_accepted_residual_edge_observation.v1")
        obs = segment_fake(outcome, data, saved)
        with self.assertRaisesRegex(ValueError, "unexpected checkpoint"):
            save_observation(obs, self.root)
        obs.read_diagnostic_json.assert_not_called()

    def test_segment_refuses_missing_or_substituted_output_before_one_shot_read(self):
        for i, value in enumerate([None, Mock(to_json=Mock(return_value="{}"))]):
            obs = segment_fake(*segment_fixture())
            obs.checkpoint = value
            with self.assertRaisesRegex(ValueError, "output checkpoint"):
                save_observation(obs, self.root.with_name(str(i)))
            obs.read_diagnostic_json.assert_not_called()

    def test_graph_round_trip_preserves_bytes_and_uses_model_not_forward_counter(self):
        obs = fake(*fixture())
        pin = save_observation(obs, self.root)
        obs.read_diagnostic_json.assert_called_once_with()
        for name, raw in [
            ("report.json", obs.report_json),
            ("run-outcome.json", obs.run_outcome_json),
            ("capture.json", obs.read_diagnostic_json.return_value),
        ]:
            self.assertEqual((self.root / name).read_bytes(), raw.encode())
        self.assertEqual(
            pin,
            hashlib.sha256((self.root / "observation.json").read_bytes()).hexdigest(),
        )
        result = inspect_observation(self.root, pin, block=3)
        meta = result["observation"]
        self.assertEqual(
            (meta["case"], meta["case_index"], meta["requested_before_update"]),
            ("selected", 1, 2),
        )
        self.assertEqual(result["submitted_forward"], str(2**64 - 1))
        self.assertFalse(result["release_ready"])
        self.assertIsNone(meta["resume_checkpoint_json_sha256"])
        with self.assertRaises(FileExistsError):
            save_observation(obs, self.root)
        obs.read_diagnostic_json.assert_called_once_with()

    def test_resumed_edge_retains_checkpoint_and_runs_existing_row_checks(self):
        pin = save_observation(fake(*fixture(residual=True, resumed=True)), self.root)
        result = inspect_observation(self.root, pin, check_residual_adds=True)
        self.assertEqual(result["observation"]["resume_checkpoint_json_sha256"], "a" * 64)
        self.assertEqual(result["observation"]["start_after_update"], 1)
        self.assertIn("residual_checks", result)
        self.assertEqual(result["block"], 3)

    def test_failed_run_with_available_copy_does_not_invent_a_report_or_case_index(
        self,
    ):
        outcome, data = fixture()
        del outcome["report"]
        outcome.update(status="error", all_cases_completed=False, error="private failure")
        pin = save_observation(fake(outcome, data), self.root)
        result = inspect_observation(self.root, pin, block=3)
        self.assertIsNone(result["observation"]["case_index"])
        self.assertEqual(result["observation"]["status"], "error")
        self.assertNotIn("private failure", json.dumps(result))
        self.assertFalse((self.root / "report.json").exists())

    def test_post_receipt_matches_loss_and_preserves_the_forward_revision(self):
        for i, ce in enumerate([-0.0, 1.375, 1.0 / 3]):
            target = self.root.with_name(str(i))
            outcome, data = accepted_fixture(ce)
            pin = save_observation(fake(outcome, data), target)
            result = inspect_observation(target, pin, check_residual_adds=True)
            self.assertEqual(result["accepted_ce_f32_bits"], data["accepted_ce_f32_bits"])
            self.assertEqual(result["parameter_revision"], "1")
            self.assertEqual(result["observation"]["selected_update"], 2)
            self.assertNotIn("requested_before_update", result["observation"])
            self.assertIn("residual_checks", result)

    def test_post_receipt_rejects_mixed_boundaries_and_different_losses(self):
        for i, (outer, inner) in enumerate(
            [
                ({"boundary": "after_forward_and_loss_submission_before_backward"}, {}),
                ({"requested_before_update": 2}, {}),
                ({"accepted_ce_f32_bits": False}, {}),
                ({"accepted_ce_f32_bits": 0}, {"accepted_ce_f32_bits": 0}),
                ({}, {"accepted_ce_f32_bits": 0x80000001}),
                ({}, {"schema": "spiraltorch.byte_residual_edges.v1"}),
                ({}, {"parameter_revision": "2"}),
            ]
        ):
            with self.subTest(outer=outer, inner=inner):
                outcome, data = accepted_fixture()
                target = self.root.with_name(str(i))
                pin = save_observation(fake(outcome | outer, data | inner), target)
                with self.assertRaises(ValueError):
                    inspect_observation(target, pin)

    def test_later_study_failure_cannot_claim_a_negative_accepted_loss(self):
        outcome, data = accepted_fixture(-1.0)
        del outcome["report"]
        outcome.update(status="error", all_cases_completed=False, error="later failure")
        pin = save_observation(fake(outcome, data), self.root)
        with self.assertRaisesRegex(ValueError, "invalid accepted loss"):
            inspect_observation(self.root, pin)

    def test_later_study_failure_preserves_the_accepted_point_but_not_a_report(self):
        outcome, data = accepted_fixture(1.375)
        del outcome["report"]
        outcome.update(status="error", all_cases_completed=False, error="later failure")
        pin = save_observation(fake(outcome, data), self.root)
        result = inspect_observation(self.root, pin)
        self.assertEqual(result["observation"]["status"], "error")
        self.assertIsNone(result["observation"]["case_index"])
        self.assertEqual(result["accepted_ce_f32_bits"], 0x3FB00000)
        outcome["accepted_ce_f32_bits"] = data["accepted_ce_f32_bits"] = 0x7FC00000
        target = self.root.with_name("nonfinite")
        pin = save_observation(fake(outcome, data), target)
        with self.assertRaisesRegex(ValueError, "invalid accepted loss"):
            inspect_observation(target, pin)

    def test_pre_backward_payload_must_not_claim_a_received_loss(self):
        outcome, data = fixture(residual=True)
        data["accepted_ce_f32_bits"] = 0
        pin = save_observation(fake(outcome, data), self.root)
        with self.assertRaisesRegex(ValueError, "unexpected post-acceptance"):
            inspect_observation(self.root, pin)

    def test_pre_backward_graph_cannot_claim_an_accepted_update(self):
        outcome, data = fixture()
        data["selected_update"] = 2
        pin = save_observation(fake(outcome, data), self.root)
        with self.assertRaisesRegex(ValueError, "unexpected post-acceptance update"):
            inspect_observation(self.root, pin, block=3)

    def test_read_failure_does_not_lose_completed_report_or_claim_completion(self):
        obs = fake(*fixture())

        def read():
            self.assertEqual((self.root / "report.json").read_text(), obs.report_json)
            self.assertEqual((self.root / "run-outcome.json").read_text(), obs.run_outcome_json)
            raise RuntimeError("sensitive path")

        obs.read_diagnostic_json.side_effect = read
        with self.assertRaisesRegex(RuntimeError, "sensitive path"):
            save_observation(obs, self.root)
        obs.read_diagnostic_json.assert_called_once_with()
        self.assertNotIn("sensitive", (self.root / "read-error.txt").read_text())
        self.assertFalse((self.root / "observation.json").exists())

    def test_unavailable_copy_or_wrong_schema_never_consumes(self):
        for i, change in enumerate(
            [
                {"capture_status": "not_reached"},
                {"capture_status": "error"},
                {"schema": "spiraltorch.byte_feed_vjp_observation.v1"},
            ]
        ):
            outcome, data = fixture()
            obs = fake(outcome | change, data)
            directory = self.root.with_name(str(i))
            with self.assertRaises(ValueError):
                save_observation(obs, directory)
            self.assertTrue((directory / "run-outcome.json").exists())
            obs.read_diagnostic_json.assert_not_called()

    def test_every_member_and_external_pin_are_checked_even_for_whitespace(self):
        pin = save_observation(fake(*fixture()), self.root)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            inspect_observation(self.root, "0" * 64, block=3)
        for path in self.root.iterdir():
            with self.subTest(name=path.name):
                raw = path.read_bytes()
                path.write_bytes(raw + b" ")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    inspect_observation(self.root, pin, block=3)
                path.write_bytes(raw)

    def test_separately_hashed_report_must_preserve_signed_zero(self):
        obs = fake(*fixture())
        obs.report_json = obs.report_json.replace("-0.0", "0.0")
        pin = save_observation(obs, self.root)
        with self.assertRaisesRegex(ValueError, "report bytes"):
            inspect_observation(self.root, pin, block=3)

    def test_pinned_and_raw_layer_norm_use_the_same_head(self):
        from test_verify_byte_corpus_resume import observation_fixture, parameter_observation

        checkpoint = observation_fixture(1)
        checkpoint["request_sha256"] = hashlib.sha256(b"synthetic head row fixture").hexdigest()
        sample = parameter_observation(checkpoint, completed=True)
        outcome, data = (json.loads(sample[key]) for key in ("outcome_json", "capture_json"))
        pin = save_observation(fake(outcome, data), self.root)
        self.assertEqual(pin, sample["expected_sha256"])
        raw = self.root / "capture.json"
        results = []
        for tool, src, digest in (
            ("byte_forward_observation.py", self.root, pin),
            ("inspect_byte_residual_rows.py", raw, hashlib.sha256(raw.read_bytes()).hexdigest()),
        ):
            result = subprocess.run(
                [
                    sys.executable,
                    "-ISB",
                    str(Path(__file__).with_name(tool)),
                    str(src),
                    "--expect-sha256",
                    digest,
                    "--position",
                    "1",
                    "--head-layer-norm",
                    "1e-5",
                ],
                capture_output=True,
                check=True,
                timeout=10,
            )
            results.append(json.loads(result.stdout))
        self.assertEqual(results[0]["observation"]["sha256"], pin)
        self.assertEqual(results[0]["head_layer_norm"], results[1]["head_layer_norm"])
        c = results[0]["head_layer_norm"]["comparison"]
        self.assertEqual(c["output_position"], 1)
        # Both synthetic inputs are flat. The zero outputs omit the nonzero bias.
        self.assertEqual(c["minimizer_count"], 2)
        self.assertEqual(c["aligned_numeric_differences"], 4)

    def test_head_layer_norm_alone_rejects_rehashed_stale_head(self):
        from test_verify_byte_corpus_resume import observation_fixture, parameter_observation

        checkpoint = observation_fixture(1)
        checkpoint["request_sha256"] = "e" * 64
        sample = parameter_observation(checkpoint, completed=True)
        outcome, data = (json.loads(sample[key]) for key in ("outcome_json", "capture_json"))
        head = next(g["diagnostic"] for g in data["graphs"] if g["name"] == "head")
        self.assertEqual(head["input_generation"], "3")
        head["input_generation"] = "2"
        pin = save_observation(fake(outcome, data), self.root)
        with self.assertRaisesRegex(ValueError, "graph clocks"):
            inspect_observation(self.root, pin, head_layer_norm_epsilon=1e-5)

    def test_rehashed_edge_cannot_claim_impossible_clock_or_successor(self):
        for i, (change, message) in enumerate((
            (dict(submitted_forward=str(2**64 - 1)), "graph clocks"),
            (dict(successor="next_block_pre"), "impossible study block"),
            (dict(block=4), "impossible study block"),
        )):
            with self.subTest(change=change):
                outcome, data = accepted_fixture()
                data.update(change)
                outcome["selected_block"] = data["block"]
                path = self.root.with_name(str(i))
                pin = save_observation(fake(outcome, data), path)
                with self.assertRaisesRegex(ValueError, message):
                    inspect_observation(path, pin, check_residual_adds=True)

    def test_pinned_residual_cli_preserves_shared_span_disagreement(self):
        outcome, data = accepted_fixture()
        data["shared_value_spans"] = dict(first_add_to_feed=True, second_add_to_successor=True)
        data["sites"][6]["value_bits"][9] ^= 1
        pin = save_observation(fake(outcome, data), self.root)
        result = subprocess.run(
            [
                sys.executable,
                "-ISB",
                str(Path(__file__).with_name("byte_forward_observation.py")),
                str(self.root),
                "--expect-sha256",
                pin,
                "--batch",
                "1",
                "--check-residual-adds",
                "--residual-contrasts",
                "--skip-constraints",
            ],
            capture_output=True,
            check=True,
            timeout=10,
        )
        summary = json.loads(result.stdout)
        self.assertEqual(summary["observation"]["sha256"], pin)
        self.assertEqual(summary["shared_value_spans"], data["shared_value_spans"])
        self.assertIn("first_add_output", summary["residual_contrasts"]["comparison"])
        self.assertIn("second_add_output", summary["skip_constraints"])
        check = summary["residual_checks"]["binding_checks"]["second_add_to_successor"]
        self.assertTrue(check["shared_value_span"])
        self.assertEqual(check["first_word_difference"]["position"], 0)
        self.assertEqual(check["first_word_difference"]["channel"], 1)
        data["shared_value_spans"]["first_add_to_feed"] = False
        (self.root / "capture.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            inspect_observation(self.root, pin, check_residual_adds=True)

    def test_completed_graph_uses_recorded_validation_not_another_possible_schedule(self):
        outcome, _ = fixture(resumed=True)
        outcome.update(max_capture_bytes=65536, requested_before_update=3)
        case = outcome["report"]["cases"][1]
        case["training"].append({"revision": 3, "ce": 0.0})
        case["validation"] = [{"revision": i, "batch_losses": [1.0]} for i in (0, 2, 3)]
        outcome["report"]["cases"][0].update(
            training=deepcopy(case["training"]), validation=deepcopy(case["validation"]),
        )
        for n in ("2", "3"):
            data = copy_graphs() | {"parameter_revision": "2", "captured_bytes": 16384,
                                    "submitted_forward": n}
            for entry in data["graphs"]:
                entry["diagnostic"].update(submitted_forward=n, input_generation=n,
                                           parameter_revision="2", submitted_backwards_at_capture="1")
            path = self.root.with_name("completed-" + n)
            pin = save_observation(fake(outcome, data), path)
            if n == "3":
                inspect_observation(path, pin, check_graph_copies=True)
                outcome["report"]["cases"][0]["validation"].pop(1)
                different = self.root.with_name("different-history")
                pin = save_observation(fake(outcome, data), different)
                with self.assertRaisesRegex(ValueError, "validation schedule differs"):
                    inspect_observation(different, pin, check_graph_copies=True)
            else:
                with self.assertRaisesRegex(ValueError, "forward clock"):
                    inspect_observation(path, pin, check_graph_copies=True)

    def test_pinned_and_raw_copy_checks_read_the_same_selected_batch(self):
        outcome, _ = fixture()
        outcome["report"]["cases"][1]["validation"] = [
            {"revision": i, "batch_losses": [1.0]} for i in (0, 2)
        ]
        outcome["report"]["cases"][0].update(
            training=deepcopy(outcome["report"]["cases"][1]["training"]),
            validation=deepcopy(outcome["report"]["cases"][1]["validation"]),
        )
        outcome["max_capture_bytes"] = 65536
        data = copy_graphs() | {"parameter_revision": "1", "captured_bytes": 16384}
        data["submitted_forward"] = "3"
        for entry in data["graphs"]:
            entry["diagnostic"].update(submitted_forward="3", input_generation="3",
                                       parameter_revision="2", submitted_backwards_at_capture="1")
        data["graphs"][2]["diagnostic"]["activation_bits"][0][-1] ^= 1
        pin = save_observation(fake(outcome, data), self.root)
        results = []
        for tool, source, extra in (
            ("byte_forward_observation.py", self.root, ["--expect-sha256", pin]),
            ("inspect_byte_residual_rows.py", self.root / "capture.json", []),
        ):
            result = subprocess.run(
                [
                    sys.executable,
                    "-ISB",
                    str(Path(__file__).with_name(tool)),
                    str(source),
                    "--batch",
                    "1",
                    "--check-graph-copies",
                    "--check-graph-residuals",
                    "--residual-contrasts",
                    "--skip-constraints",
                    *extra,
                ],
                capture_output=True,
                check=True,
                timeout=10,
            )
            results.append(json.loads(result.stdout))
        self.assertEqual(results[0]["observation"]["sha256"], pin)
        self.assertEqual(results[0]["graph_copies"], results[1]["graph_copies"])
        self.assertEqual(results[0]["graph_residuals"], results[1]["graph_residuals"])
        self.assertEqual(results[0]["residual_contrasts"], results[1]["residual_contrasts"])
        self.assertEqual(results[0]["skip_constraints"], results[1]["skip_constraints"])
        self.assertNotIn("second_add_output", results[0]["skip_constraints"])
        self.assertTrue(results[0]["skip_constraints"]["successor_bound_input"]["possible"])
        c = results[0]["residual_contrasts"]["comparison"]
        self.assertEqual(c["successor_bound_input"]["reference"]["linf"], 17)
        self.assertEqual(results[0]["graph_residuals"]["batch"], 1)
        self.assertEqual(results[0]["graph_residuals"]["successor"], "block.1.pre")
        wave = results[0]["graph_copies"]["comparisons"][1]
        self.assertEqual(wave["comparison"]["word_differences"], 1)

    def test_pinned_and_raw_attention_cli_read_the_same_graph(self):
        outcome, data = fixture()
        data["counter_encoding"] = "u64_decimal_strings"
        data["graphs"] = with_attention()["graphs"]
        data["captured_bytes"] = 480
        pin = save_observation(fake(outcome, data), self.root)
        raw = self.root / "capture.json"
        results = []
        for tool, src, digest in [
            ("byte_forward_observation.py", self.root, pin),
            ("inspect_byte_residual_rows.py", raw, hashlib.sha256(raw.read_bytes()).hexdigest()),
        ]:
            result = subprocess.run(
                [
                    sys.executable,
                    "-ISB",
                    str(Path(__file__).with_name(tool)),
                    str(src),
                    "--expect-sha256",
                    digest,
                    "--block",
                    "3",
                    "--check-attention-values",
                ],
                capture_output=True,
                check=True,
                timeout=10,
            )
            results.append(json.loads(result.stdout))
        self.assertEqual(results[0]["observation"]["sha256"], pin)
        self.assertEqual(results[0]["attention_values"], results[1]["attention_values"])
        self.assertEqual(results[0]["attention_values"]["comparison"]["outside_prefix_range"], 0)

    def test_isolated_cli_rejects_substitution_with_same_shape_and_revision(self):
        pin = save_observation(fake(*fixture(residual=True)), self.root)
        command = [
            sys.executable,
            "-ISB",
            str(Path(__file__).with_name("byte_forward_observation.py")),
            str(self.root),
            "--expect-sha256",
            pin,
        ]
        result = subprocess.run(command, capture_output=True, check=True, timeout=10)
        self.assertEqual(json.loads(result.stdout)["observation"]["sha256"], pin)
        other = self.root.with_name("two")
        outcome, data = fixture(residual=True, resumed=True)
        data["sites"][0]["value_bits"][0] ^= 1
        save_observation(fake(outcome, data), other)
        (self.root / "capture.json").write_bytes((other / "capture.json").read_bytes())
        result = subprocess.run(command, capture_output=True, timeout=10)
        self.assertEqual((result.returncode, result.stdout), (2, b""))
        self.assertIn(b"SHA-256 mismatch", result.stderr)

    def test_invalid_outcome_never_consumes_the_one_read(self):
        for i, raw in enumerate(['{"case":"a","case":"a"}', '{"x":1e999}', '{"schema":[]}']):
            obs = fake(*fixture())
            obs.run_outcome_json = raw
            target = self.root.with_name(str(i))
            with self.assertRaises(ValueError):
                save_observation(obs, target)
            self.assertEqual((target / "run-outcome.json").read_bytes(), raw.encode())
            obs.read_diagnostic_json.assert_not_called()

    def test_duplicate_case_or_wrong_report_clock_is_rejected(self):
        for i in range(2):
            outcome, data = fixture()
            cases = outcome["report"]["cases"]
            if i == 0:
                cases[0]["name"] = "selected"
            else:
                cases[1]["training"][1]["revision"] = 1
            target = self.root.with_name(str(i))
            pin = save_observation(fake(outcome, data), target)
            with self.assertRaisesRegex(ValueError, "ambiguous case|training revision"):
                inspect_observation(target, pin, block=3)

    def test_pinning_alone_does_not_qualify_an_inconsistent_selection(self):
        for i, (outcome_changes, capture_changes) in enumerate(
            [
                ({"start_after_update": 1}, {}),
                ({"start_after_update": True}, {}),
                ({"requested_before_update": 0}, {}),
                ({"request_sha256": "e" * 64}, {}),
                ({"case": "missing"}, {}),
                ({"boundary": "after_backward"}, {}),
                ({"selected_block": 0}, {}),
                ({"max_capture_bytes": 475}, {}),
                ({}, {"parameter_revision": "2"}),
                ({}, {"schema": "spiraltorch.byte_decoder_graph_diagnostic.v1"}),
            ]
        ):
            with self.subTest(outcome=outcome_changes, capture=capture_changes):
                outcome, data = fixture(residual=True)
                directory = self.root.with_name(str(i))
                pin = save_observation(
                    fake(outcome | outcome_changes, data | capture_changes), directory
                )
                with self.assertRaises(ValueError):
                    inspect_observation(directory, pin)


if __name__ == "__main__":
    unittest.main()
