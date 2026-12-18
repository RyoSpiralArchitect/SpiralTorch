"""Synthetic journal records only. Does not install a handler or load a model."""
import hashlib
import math
import os
from pathlib import Path
import runpy
import struct
import tempfile
import unittest
from unittest import mock

api = runpy.run_path(str(Path(__file__).with_name("native_cpu_phases.py")))
PhaseJournal, inspect = api["PhaseJournal"], api["inspect"]
TEST = struct.pack("<9q", 1, 10, -6, -1, -1, 0, 1, 0, 1)
FAULT = struct.pack("<9q", 1, 11, 128, 13, 4096, 15, 0, 1, 1)
N = len(TEST)
PLAN = ["78.check", "79.paired", "79.update", "79.check"]


def pin(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


class Phases(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "trace"
        self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_APPEND, 0o600)
        self.addCleanup(os.close, self.fd)

    def complete(self, monitored=True):
        if monitored:
            os.write(self.fd, TEST)
        journal = PhaseJournal(self.fd, PLAN, monitored=monitored)
        for label in PLAN:
            self.assertEqual(journal.call(label, pow, 2, exp=3), 8)
        journal.finish()
        return self.path.read_bytes()

    def test_completed_and_missing_seal(self):
        data = self.complete(False)
        s = inspect(data, PLAN, monitored=False)
        self.assertEqual((s["status"], s["returned"], s["last_returned"]), ("sealed", 4, PLAN[-1]))
        self.assertFalse(s["signal_selftest"])
        self.assertEqual(inspect(data[:-N], PLAN, monitored=False)["status"], "incomplete")

    def test_every_strict_prefix_is_unsealed(self):
        data = self.complete()
        self.assertEqual(inspect(data, PLAN, monitored=True)["status"], "sealed")
        for size in range(len(data)):
            state = inspect(data[:size], PLAN, monitored=True)
            self.assertEqual(state["status"], "truncated" if size % N else "incomplete")
            self.assertEqual(state["trailing_bytes"], size % N)

    def test_fatal_record_at_every_boundary(self):
        data = self.complete()
        for i in range(1, len(data)//N + 1):
            s = inspect(data[:i*N] + FAULT, PLAN, monitored=True)
            self.assertEqual(s["status"], "native_signal")
            self.assertEqual(s["returned"], max(0, i//2-1))
            self.assertEqual(s["active"], {3: PLAN[0], 5: PLAN[1], 7: PLAN[2], 9: PLAN[3]}.get(i))
            self.assertEqual(s["fault"]["sp_mod16"], 15)
            self.assertEqual(s["fault"]["extension_offset"], 4096)
            self.assertTrue(s["fault"]["sp_is_mask"])

    def test_bad_order_bad_plan_and_duplicate_records(self):
        data = self.complete()
        for damaged in (data[N:], TEST + data, data[:3*N]+data[2*N:],
                        data[:3*N]+data[4*N:], data[:4*N]+FAULT+data[4*N:],
                        data+data[-N:], data+FAULT+FAULT):
            with self.assertRaises(ValueError):
                inspect(damaged, PLAN, monitored=True)
        for other in (PLAN[::-1], PLAN[:-1], ["changed", *PLAN[1:]]):
            with self.assertRaises(ValueError):
                inspect(data, other, monitored=True)

    def test_selftest_required_and_cannot_reuse_log(self):
        with self.assertRaises(ValueError):
            PhaseJournal(self.fd, PLAN, monitored=True)
        os.write(self.fd, TEST[:-8]+bytes(8))
        for monitored in (False, True):
            with self.assertRaises(ValueError):
                PhaseJournal(self.fd, PLAN, monitored=monitored)
        self.assertEqual(self.path.stat().st_size, N)

    def test_installs_only_after_checking_the_descriptor(self):
        def install(fd):
            self.assertEqual(fd, self.fd)
            os.write(fd, TEST)
            return 0

        hook = mock.Mock(side_effect=install)
        with self.assertRaises(ValueError):
            PhaseJournal(self.fd, PLAN, monitored=False, install=hook)
        for flags in (os.O_WRONLY | os.O_APPEND, os.O_RDONLY | os.O_APPEND, os.O_RDWR):
            fd = os.open(self.path, flags)
            try:
                with self.assertRaisesRegex(ValueError, "O_RDWR"):
                    PhaseJournal(fd, PLAN, monitored=True, install=hook)
            finally:
                os.close(fd)
        hook.assert_not_called()
        journal = PhaseJournal(self.fd, PLAN, monitored=True, install=hook)
        journal.call(PLAN[0], int)
        with self.assertRaises(ValueError):
            PhaseJournal(self.fd, PLAN, monitored=True, install=hook)
        hook.assert_called_once_with(self.fd)
        status = inspect(self.path.read_bytes(), PLAN, monitored=True)
        self.assertTrue(status["signal_selftest"])
        self.assertEqual(status["last_returned"], PLAN[0])

    def test_install_failure_or_missing_selftest_cannot_start(self):
        for status in (4, None, False):
            with self.assertRaises(RuntimeError):
                PhaseJournal(self.fd, PLAN, monitored=True, install=lambda fd: status)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            PhaseJournal(self.fd, PLAN, monitored=True, install=lambda fd: 0)
        self.assertEqual(self.path.read_bytes(), b"")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            PhaseJournal(self.fd, PLAN, monitored=True,
                         install=lambda fd: os.write(fd, TEST + TEST) - 2*N)
        self.assertEqual(self.path.read_bytes(), TEST + TEST)

    def test_labels_only_and_exception_is_terminal(self):
        journal = PhaseJournal(self.fd, PLAN, monitored=False)
        with self.assertRaisesRegex(RuntimeError, "hidden"):
            journal.call(PLAN[0], mock.Mock(side_effect=RuntimeError("hidden")), b"private")
        with self.assertRaises(RuntimeError):
            journal.call(PLAN[0], int)
        with self.assertRaises(RuntimeError):
            journal.finish()
        data = self.path.read_bytes()
        self.assertNotIn(b"hidden", data)
        self.assertNotIn(b"private", data)
        s = inspect(data, PLAN, monitored=False)
        self.assertEqual((s["status"], s["failed"], s["returned"]), ("exception", PLAN[0], 0))

    def test_wrong_operation_fails_before_invocation(self):
        fn = mock.Mock()
        journal = PhaseJournal(self.fd, PLAN, monitored=False)
        with self.assertRaises(ValueError):
            journal.call(PLAN[1], fn)
        with self.assertRaises(RuntimeError):
            journal.call(PLAN[0], fn)
        fn.assert_not_called()

    def test_short_write_never_enters_call(self):
        journal = PhaseJournal(self.fd, PLAN, monitored=False)
        fn = mock.Mock()
        with mock.patch.object(os, "write", return_value=N-1):
            with self.assertRaises(OSError):
                journal.call(PLAN[0], fn)
        fn.assert_not_called()
        with self.assertRaises(RuntimeError):
            journal.finish()

    def test_invalid_labels(self):
        for labels in ("abc", [], [""], [0], ["a\nb"], ["a" * 57]):
            with self.assertRaises(ValueError):
                PhaseJournal(self.fd, labels, monitored=False)

    def test_pinned_checkpoint_verifies_multiple_chunks_and_returns_state(self):
        state = mock.Mock()
        payload = b"x" * (1 << 20) + b"last"
        state.checkpoint_with_id.return_value = payload, pin(payload)
        path = self.path.with_name("weight")
        journal = PhaseJournal(self.fd, ["save"], monitored=False)
        result = api["checked_checkpoint"](journal, "save", lambda: state,
                                           expected_id=pin(payload), destination=path)
        self.assertIs(result, state)
        self.assertEqual(path.read_bytes(), payload)
        state.checkpoint_with_id.assert_called_once_with()
        journal.finish()

    def test_bad_checkpoint_cannot_reach_the_next_phase(self):
        for data, reported in [(b"new", b"new"), (b"new", b"old"), (b"old", b"new")]:
            with self.subTest(data=data, reported=reported), tempfile.TemporaryFile() as output:
                journal = PhaseJournal(output.fileno(), ["save", "later"], monitored=False)
                state = mock.Mock()
                state.checkpoint_with_id.return_value = data, pin(reported)
                path = self.path.with_name("wrong")
                with self.assertRaises(ValueError):
                    api["checked_checkpoint"](journal, "save", lambda: state,
                                              expected_id=pin(b"old"), destination=path)
                self.assertFalse(path.exists())
                with self.assertRaises(RuntimeError):
                    journal.call("later", int)
                output.seek(0)
                self.assertEqual(inspect(output.read(), ["save", "later"], monitored=False)["failed"], "save")

    def test_preflight_rejects_bad_pin_or_existing_file_before_call(self):
        produce = mock.Mock()
        for expected, dest, error in [(None, None, ValueError), ("bad", None, ValueError),
                                      (pin(b"old"), self.path, FileExistsError)]:
            with tempfile.TemporaryFile() as output:
                journal = PhaseJournal(output.fileno(), ["save"], monitored=False)
                with self.assertRaises(error):
                    api["checked_checkpoint"](journal, "save", produce,
                                              expected_id=expected, destination=dest)
        produce.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"")

    def test_calibration_checks_every_field_before_selection(self):
        record = (b'{"best":0,"choices":[0,1],"features":[0.5],'
                  b'"risks":[0.3,0.4,0.5],"seed":"A"}\n')
        for change in ({}, {"features": [0.6]}, {"risks": [0.3, 0.4, 0.6]},
                       {"choices": [0, 2]}, {"best_expert": 1}, {"risks": [math.nan]}):
            with self.subTest(change=change), tempfile.TemporaryFile() as output:
                journal = PhaseJournal(output.fileno(), ["calibrate", "select"], monitored=False)
                result = mock.Mock(features=[0.5], risks=[0.3, 0.4, 0.5], choices=[0, 1], best_expert=0)
                result.configure_mock(**change)
                if change:
                    with self.assertRaises(ValueError):
                        api["checked_calibration"](journal, "calibrate", lambda: result,
                                                   seed="A", expected_id=pin(record))
                    with self.assertRaises(RuntimeError):
                        journal.call("select", result.selector)
                    result.selector.assert_not_called()
                else:
                    path = self.path.with_name("record")
                    verified = api["checked_calibration"](journal, "calibrate", lambda: result,
                                                           seed="A", expected_id=pin(record), destination=path)
                    self.assertIs(verified, result)
                    self.assertEqual(path.read_bytes(), record)
                    journal.call("select", verified.selector)
                    journal.finish()

    def test_paired_uses_the_two_binding_signatures_and_checks_before_return(self):
        modes = {"axis": None, "static": True, "dynamic": False}
        plan = [name for mode in modes for name in api["paired_labels"](mode)]
        journal = PhaseJournal(self.fd, plan, monitored=False)
        for tag, flag in modes.items():
            state = mock.Mock()
            loss = state.paired_loss_gradients.return_value
            loss.loss, loss.target_tokens = 1.0, 2
            check = mock.Mock(return_value=True)
            ids, shape = [1, 0, 1, 2], [2, 2]
            result = api["paired_step"](journal, tag, state, ids, shape, pair_mix=0.5,
                                        distance=0.125, check=check, intercepts_only=flag)
            state.paired_loss_gradients.assert_called_once_with(ids, shape, pair_mix=0.5)
            if flag is None:
                loss.step_at_distance.assert_called_once_with(0.125)
            else:
                loss.step_at_distance.assert_called_once_with(0.125, intercepts_only=flag)
            check.assert_called_once_with(state, loss, result)
            self.assertIs(result, loss.step_at_distance.return_value)
        journal.finish()
        self.assertEqual(inspect(self.path.read_bytes(), plan, monitored=False)["status"], "sealed")

    def test_invalid_loss_cannot_update(self):
        plan = api["paired_labels"]("79")
        journal = PhaseJournal(self.fd, plan, monitored=False)
        state = mock.Mock()
        loss = state.paired_loss_gradients.return_value
        loss.target_tokens, loss.loss = 2, float("nan")
        with self.assertRaisesRegex(ValueError, "invalid paired loss"):
            api["paired_step"](journal, "79", state, [], [2, 2], pair_mix=0.5,
                               distance=0.125, check=mock.Mock())
        loss.step_at_distance.assert_not_called()
        s = inspect(self.path.read_bytes(), plan, monitored=False)
        self.assertEqual((s["failed"], s["last_returned"]), ("79.loss", "79.paired"))

    def test_rejected_check_cannot_be_sealed(self):
        plan = api["paired_labels"]("79")
        journal = PhaseJournal(self.fd, plan, monitored=False)
        state = mock.Mock()
        loss = state.paired_loss_gradients.return_value
        loss.target_tokens, loss.loss = 2, 1.0
        with self.assertRaisesRegex(ValueError, "unverified"):
            api["paired_step"](journal, "79", state, [], [2, 2], pair_mix=0.5,
                               distance=0.125, check=lambda *_: False)
        s = inspect(self.path.read_bytes(), plan, monitored=False)
        self.assertEqual((s["failed"], s["last_returned"]), ("79.check", "79.update"))
        with self.assertRaises(RuntimeError):
            journal.finish()

    def test_reference_stops_at_first_different_scalar(self):
        expected = api["StepReference"]("x", 1.0, 5.0, 0.125)
        cases = [
            (expected, None),
            (expected._replace(tag="other"), "x.loss"),
            (expected._replace(loss=math.nextafter(1., 2.)), "x.loss"),
            (expected._replace(gradient_norm=math.nextafter(5., 4.)), "x.loss"),
            (expected._replace(travel=math.inf), "x.loss"),
            (expected._replace(travel=math.nextafter(0.125, 0.)), "x.check"),
        ]
        plan = api["paired_labels"]("x")
        for ref, failure in cases:
            with self.subTest(reference=ref), tempfile.TemporaryFile() as output:
                journal = PhaseJournal(output.fileno(), plan, monitored=False)
                state = mock.Mock(parameters=[1.0])
                loss = state.paired_loss_gradients.return_value
                loss.target_tokens, loss.loss, loss.gradients = 2, 1., [3., 4.]
                loss.step_at_distance.return_value.parameters = [1.125]
                check = mock.Mock(return_value=True)

                def step():
                    return api["paired_step"](journal, "x", state, [], [2, 2],
                                              pair_mix=0.5, distance=0.125, check=check,
                                              reference=ref)
                if failure is None:
                    self.assertIs(step(), loss.step_at_distance.return_value)
                    journal.finish()
                else:
                    with self.assertRaises(ValueError):
                        step()
                    with self.assertRaises(RuntimeError):
                        journal.finish()
                self.assertEqual(loss.step_at_distance.call_count, int(failure != "x.loss"))
                self.assertEqual(check.call_count, int(failure is None))
                output.seek(0)
                report = inspect(output.read(), plan, monitored=False)
                self.assertEqual(report["failed"], failure)
                self.assertEqual(report["status"], "exception" if failure else "sealed")


if __name__ == "__main__":
    unittest.main()
