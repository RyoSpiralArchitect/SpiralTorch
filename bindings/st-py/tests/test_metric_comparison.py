"""Offline checks for the shared comparison driver. No extension or Node needed."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch


compare = runpy.run_path(str(Path(__file__).with_name("metric_comparison.py")))[
    "compare"
]


def grade(plan, observations):
    return dict(passed=True, observations=observations)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "attempt"
        self.plan = dict(answers=[1], prompts=[[1, 0]])
        self.native = {"a": {"loss": [0.25]}}
        self.train = Mock(return_value=self.native)
        patcher = patch.object(subprocess, "run")
        self.peer = patcher.start()
        self.addCleanup(patcher.stop)
        self.raw = b' {"a":{"loss":[0.25]}}\n'
        self.peer.return_value.stdout = self.raw

    def invoke(
        self,
        *,
        replay=False,
        peers=1,
        score=grade,
        plan=None,
        weights=b"weights",
        study="test.py",
        script="peer.cjs",
        failed=False,
    ):
        output = io.StringIO()
        with redirect_stdout(output):
            options = {"replay" if replay else "record": self.directory}
            paths = [] if replay else [Path("module")] * peers
            try:
                compare(
                    plan or self.plan,
                    weights,
                    paths,
                    self.train,
                    score,
                    script,
                    study=study,
                    **options,
                )
            except SystemExit as exc:
                if not failed or exc.code != 1:
                    raise
            else:
                self.assertFalse(failed)
        return json.loads(output.getvalue())

    def test_cli_rejects_mixed_modes_before_execution(self):
        source = Path(__file__).with_name("metric_policy_selector.py")
        main = runpy.run_path(str(source))["main"]
        directory = str(self.directory)
        for flags in (
            ["--plan", "--record", directory],
            ["--plan", "--replay", directory],
            ["--run", "--replay", directory, "--wasm", "module"],
            ["--run", "--replay", directory, "--record", directory],
        ):
            with (
                self.subTest(flags=flags),
                patch.object(sys, "argv", [str(source), *flags]),
            ):
                with (
                    patch.dict(main.__globals__, native=self.train),
                    redirect_stderr(io.StringIO()),
                ):
                    with self.assertRaises(SystemExit) as exc:
                        main()
                self.assertEqual(exc.exception.code, 2)
        self.assertFalse(self.directory.exists())
        self.train.assert_not_called()
        self.peer.assert_not_called()

    def test_no_observations_when_training_raises(self):
        self.train.side_effect = RuntimeError("no outputs")
        with self.assertRaisesRegex(RuntimeError, "no outputs"):
            self.invoke()
        manifest = json.loads((self.directory / "manifest.json").read_bytes())
        self.assertEqual(manifest["stage"], "native")
        self.assertEqual(manifest["status"], "error")
        self.assertEqual(manifest["outputs"], [])
        with self.assertRaisesRegex(ValueError, "no native observations"):
            self.invoke(replay=True)
        self.train.assert_called_once()
        self.peer.assert_not_called()

    def test_roundtrip_is_read_only_and_never_reruns(self):
        live = self.invoke(peers=2)
        self.assertEqual(self.peer.call_count, 2)
        self.assertNotIn("answers", json.loads(self.peer.call_args.kwargs["input"]))
        self.assertEqual((self.directory / "wasm-1.json").read_bytes(), self.raw)
        files = {f: f.read_bytes() for f in self.directory.iterdir()}
        self.train.side_effect = self.peer.side_effect = AssertionError("rerun")
        with self.assertRaises(FileExistsError):
            self.invoke()
        replay = self.invoke(replay=True)
        self.assertTrue(replay.pop("replay")["complete"])
        self.assertEqual(live, replay)
        self.assertEqual(files, {f: f.read_bytes() for f in self.directory.iterdir()})

    def test_native_grader_failure_preserves_raw_not_a_pass(self):
        def reject(plan, observations):
            self.assertEqual(
                json.loads((self.directory / "native.json").read_bytes()), self.native
            )
            raise ValueError("verifier")

        with self.assertRaisesRegex(ValueError, "verifier"):
            self.invoke(score=reject)
        replay = self.invoke(replay=True, failed=True)
        self.assertFalse(replay["passed"])
        self.assertTrue(replay["native"]["passed"])
        self.assertEqual(replay["wasm"], [])
        self.assertEqual(
            replay["replay"],
            dict(
                original_status="error",
                stage="native-score",
                complete=False,
                expected_wasm=1,
                rescored_passed=True,
            ),
        )
        self.peer.assert_not_called()
        self.train.assert_called_once()

    def test_all_outputs_present_does_not_erase_a_failure(self):
        def reject(plan, observations):
            return dict(passed=False, observations=observations)

        self.assertFalse(self.invoke(peers=0, score=reject, failed=True)["passed"])
        replay = self.invoke(replay=True, failed=True)
        self.assertFalse(replay["passed"])
        self.assertEqual(replay["replay"]["original_status"], "failed")
        self.assertTrue(replay["replay"]["complete"])
        self.assertTrue(replay["replay"]["rescored_passed"])

    def test_peer_failure_does_not_trigger_later_peers(self):
        self.peer.return_value.stdout = b'{"a":{"loss":[0.25],"unknown":[1]}}'
        with self.assertRaisesRegex(ValueError, "observation fields"):
            self.invoke(peers=2)
        self.assertEqual(
            (self.directory / "wasm-0.json").read_bytes(), self.peer.return_value.stdout
        )
        with self.assertRaisesRegex(ValueError, "observation fields"):
            self.invoke(replay=True)
        self.peer.assert_called_once()

    def test_timeout_stdout_is_not_an_observation(self):
        self.peer.side_effect = subprocess.TimeoutExpired("node", 60, output=self.raw)
        with self.assertRaises(subprocess.TimeoutExpired):
            self.invoke()
        self.assertEqual((self.directory / "wasm-0.partial").read_bytes(), self.raw)
        self.assertFalse((self.directory / "wasm-0.json").exists())
        self.assertFalse(self.invoke(replay=True, failed=True)["replay"]["complete"])
        self.peer.assert_called_once()

    def test_invalid_peer_bytes_are_preserved(self):
        for i, raw in enumerate(
            [b'{"a":', b'{"a":1,"a":2}', b'{"a":{"loss":[1e999]}}']
        ):
            with self.subTest(raw=raw):
                self.directory = self.directory.with_name(str(i))
                self.peer.return_value.stdout = raw
                with self.assertRaises(ValueError):
                    self.invoke()
                self.assertEqual((self.directory / "wasm-0.json").read_bytes(), raw)
                with self.assertRaises(ValueError):
                    self.invoke(replay=True)

    def test_nonfinite_native_is_preserved_and_rejected(self):
        self.train.return_value = {"a": {"loss": [float("nan")]}}
        with self.assertRaises(ValueError):
            self.invoke()
        self.assertIn(b"NaN", (self.directory / "native.json").read_bytes())
        with self.assertRaises(ValueError):
            self.invoke(replay=True)
        self.peer.assert_not_called()

    def test_reject_stale_mixed_or_incomplete_before_scoring(self):
        self.invoke()
        score = Mock(side_effect=AssertionError("premature score"))
        for change in (
            dict(study="other.py"),
            dict(script="other.cjs"),
            dict(weights=b"other"),
            dict(plan=dict(self.plan, answers=[0])),
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, "differ"),
            ):
                self.invoke(replay=True, score=score, **change)
        for name in (
            "wasm-0.json",
            "native.json",
            "run.json",
            "manifest.json",
            "manifest.sha256",
        ):
            path = self.directory / name
            data = path.read_bytes()
            path.write_bytes(b"{}" if name != "manifest.json" else b"{")
            with self.assertRaises(ValueError):
                self.invoke(replay=True, score=score)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                self.invoke(replay=True, score=score)
            path.write_bytes(data)
        self.train.assert_called_once()
        self.peer.assert_called_once()


if __name__ == "__main__":
    unittest.main()
