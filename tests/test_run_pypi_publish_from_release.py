#!/usr/bin/env python3
"""Unit coverage for the safe GitHub Release-to-PyPI workflow runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_pypi_publish_from_release.py"
SPEC = importlib.util.spec_from_file_location("run_pypi_publish_from_release", SCRIPT)
assert SPEC and SPEC.loader
run_pypi_publish_from_release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_pypi_publish_from_release)


def ready_status(*, secret_present: bool = False, published: bool = False) -> dict[str, object]:
    return {
        "release_tag": "v0.4.11",
        "expected_wheels": 3,
        "ready": {
            "local_versions": True,
            "github_release": True,
            "pypi_published": published,
            "github_token_secret": secret_present,
        },
        "commands": {
            "token_secret_setup": "python scripts/configure_pypi_token_secret.py --token-source prompt",
        },
    }


class RunPyPIPublishFromReleaseTests(unittest.TestCase):
    def test_partial_index_never_authorizes_token_or_trusted_upload(self) -> None:
        for method in ("token", "trusted"):
            for override in (True, False):
                status = ready_status(secret_present=True)
                status["ready"]["pypi_version_present"] = True
                status["pypi"] = {"file_count": 1, "wheel_count": 1, "published": False}
                with self.subTest(method=method, override=override), self.assertRaisesRegex(
                    run_pypi_publish_from_release.PublishRunError, "partial"
                ):
                    run_pypi_publish_from_release.ensure_publish_ready(
                        status, publish_method=method, allow_published=override
                    )

    def test_token_publish_requires_environment_secret(self) -> None:
        with self.assertRaisesRegex(
            run_pypi_publish_from_release.PublishRunError,
            "configure_pypi_token_secret.py",
        ):
            run_pypi_publish_from_release.ensure_publish_ready(
                ready_status(secret_present=False),
                publish_method="token",
                allow_published=False,
            )

    def test_dry_run_does_not_require_environment_secret(self) -> None:
        run_pypi_publish_from_release.ensure_publish_ready(
            ready_status(secret_present=False),
            publish_method="dry-run",
            allow_published=False,
        )

    def test_refuses_already_published_version_by_default(self) -> None:
        with self.assertRaisesRegex(run_pypi_publish_from_release.PublishRunError, "already exposes"):
            run_pypi_publish_from_release.ensure_publish_ready(
                ready_status(secret_present=True, published=True),
                publish_method="token",
                allow_published=False,
            )

    def test_existing_version_is_never_an_upload_target_even_with_legacy_override(self) -> None:
        for method in ("token", "trusted"):
            with self.subTest(method=method), self.assertRaisesRegex(
                run_pypi_publish_from_release.PublishRunError, "already exposes"
            ):
                run_pypi_publish_from_release.ensure_publish_ready(
                    ready_status(secret_present=True, published=True), publish_method=method, allow_published=True
                )

    def test_dry_run_allows_already_published_version(self) -> None:
        run_pypi_publish_from_release.ensure_publish_ready(
            ready_status(secret_present=False, published=True),
            publish_method="dry-run",
            allow_published=False,
        )

    def test_workflow_run_command_uses_explicit_release_inputs(self) -> None:
        command = run_pypi_publish_from_release.workflow_run_command(
            main_sha="a" * 40,
            expected_wheel_set="b" * 64,
            repo="RyoSpiralArchitect/SpiralTorch",
            ref="main",
            tag="v0.4.11",
            expected_wheels=3,
            publish_method="token",
            skip_existing=True,
        )

        self.assertEqual(
            command[:7],
            [
                "gh",
                "api",
                "--method",
                "POST",
                "-H",
                "X-GitHub-Api-Version: 2026-03-10",
                "repos/RyoSpiralArchitect/SpiralTorch/actions/workflows/publish_pypi_from_release.yml/dispatches",
            ],
        )
        self.assertIn("ref=main", command)
        self.assertIn("inputs[expected_main_sha]=" + "a" * 40, command)
        self.assertIn("inputs[expected_wheel_set]=" + "b" * 64, command)
        self.assertIn("inputs[release_tag]=v0.4.11", command)
        self.assertIn("inputs[expected_wheels]=3", command)
        self.assertIn("inputs[publish_method]=token", command)
        self.assertIn("inputs[skip_existing]=false", command)

    def test_no_watch_still_checks_the_exact_main_commit_and_accepted_run(self) -> None:
        runner = run_pypi_publish_from_release
        argv = ["publish", "--repo", "test/repo", "--run-list-delay", "0", "--publish-method", "token",
                "--expected-main-sha", "a" * 40, "--expected-wheel-set", "b" * 64]
        receipt = dict(workflow_run_id=123, run_url="https://api.github.com/repos/test/repo/actions/runs/123",
                       html_url="https://github.com/test/repo/actions/runs/123")
        sha = "a" * 40
        row = dict(id=123, run_attempt=1, head_branch="main", event="workflow_dispatch", head_sha=sha,
                   path=".github/workflows/publish_pypi_from_release.yml", display_title="PyPI v0.4.11 (token)",
                   html_url=receipt["html_url"], status="queued", conclusion=None)
        for change in (dict(head_sha="b" * 40), dict(run_attempt=2), dict(html_url="https://example.invalid"), {}):
            def invoke(command, **_):
                if "POST" in command:
                    body = receipt
                elif command[-1] == "repos/test/repo/git/ref/heads/main":
                    body = {"ref": "refs/heads/main", "object": {"type": "commit", "sha": sha}}
                else:
                    body = dict(row, **change)
                return runner.subprocess.CompletedProcess([], 0, stdout=runner.json.dumps(body))

            with self.subTest(change=change), mock.patch("sys.argv", argv), \
                    mock.patch.object(runner.release_status, "print_text"), \
                    mock.patch.object(runner.release_status, "build_status", return_value=ready_status(secret_present=True)), \
                    mock.patch.object(runner, "run", side_effect=invoke) as runs, \
                    mock.patch.object(runner, "watch_run") as watch:
                if change:
                    with self.assertRaises(runner.PublishRunError):
                        runner.main()
                else:
                    self.assertEqual(runner.main(), 0)
                calls = [c.args[0] for c in runs.call_args_list]
                self.assertEqual(len(calls), 3)
                self.assertEqual(sum("POST" in command for command in calls), 1)
                self.assertIn(f"inputs[expected_main_sha]={sha}", calls[1])
                self.assertEqual(calls[-1][-1], "repos/test/repo/actions/runs/123")
                watch.assert_not_called()

    def test_main_moved_since_review_stops_before_post(self) -> None:
        runner = run_pypi_publish_from_release
        for method in ("dry-run", "token", "trusted"):
            argv = ["publish", "--publish-method", method, "--expected-main-sha", "a" * 40]
            with self.subTest(method=method), mock.patch("sys.argv", argv), \
                    mock.patch.object(runner.release_status, "print_text"), \
                    mock.patch.object(runner.release_status, "build_status", return_value=ready_status(secret_present=True)), \
                    mock.patch.object(runner, "main_revision", return_value="b" * 40), \
                    mock.patch.object(runner, "run") as invoke:
                with self.assertRaisesRegex(runner.PublishRunError, "reviewed main"):
                    runner.main()
                invoke.assert_not_called()

    def test_real_dispatch_requires_independent_pins(self) -> None:
        runner = run_pypi_publish_from_release
        for method in ("token", "trusted"):
            for sha, wheel_set in ((None, None), ("a" * 40, None), (None, "b" * 64), ("a" * 40, "invalid")):
                args = mock.Mock(repo="test/repo", ref="main", watch=False, run_list_delay=0,
                                 publish_method=method, expected_wheels=3, skip_existing=False,
                                 allow_published=False, print_only=False, expected_main_sha=sha,
                                 expected_wheel_set=wheel_set)
                with self.subTest(method=method, sha=sha, wheel_set=wheel_set), \
                        mock.patch.object(runner, "parse_args", return_value=args), \
                        mock.patch.object(runner.release_status, "print_text"), \
                        mock.patch.object(runner.release_status, "build_status", return_value=ready_status(secret_present=True)), \
                        mock.patch.object(runner, "main_revision", return_value="a" * 40), \
                        mock.patch.object(runner, "run") as invoke:
                    with self.assertRaises(runner.PublishRunError):
                        runner.main()
                    invoke.assert_not_called()

    def test_receipt_allows_only_repo_casing_to_change(self) -> None:
        runner = run_pypi_publish_from_release
        url = "https://github.com/Test/Repo/actions/runs/123"
        receipt = dict(workflow_run_id=123, html_url=url, run_url="https://api.github.com/repos/Test/Repo/actions/runs/123")
        self.assertEqual(runner.dispatched_run_id("test/repo", runner.json.dumps(receipt)), (123, url))
        data = dict(id=123, run_attempt=1, head_branch="main", event="workflow_dispatch", head_sha="a" * 40,
                    html_url=url, path=".github/workflows/publish_pypi_from_release.yml", display_title="PyPI v0.4.34 (token)")
        proc = runner.subprocess.CompletedProcess([], 0, stdout=runner.json.dumps(data))
        with mock.patch.object(runner, "run", return_value=proc):
            runner.check_run_identity("test/repo", 123, "v0.4.34", "token", main_sha="a" * 40, finished=False)
        for key in ("run_url", "html_url"):
            for wrong in ("Test/other/actions", "test/repo/ACTIONS", "Test/Repo/trick/actions"):
                bad = dict(receipt)
                bad[key] = bad[key].replace("Test/Repo/actions", wrong)
                with self.subTest(key=key, wrong=wrong), self.assertRaises(runner.PublishRunError):
                    runner.dispatched_run_id("test/repo", runner.json.dumps(bad))

    def test_dispatch_connection_loss_never_suggests_a_repeat(self) -> None:
        runner = run_pypi_publish_from_release
        argv = ["publish", "--repo", "test/repo", "--watch", "--publish-method", "token",
                "--expected-main-sha", "a" * 40, "--expected-wheel-set", "b" * 64]
        error = runner.subprocess.CalledProcessError(1, ["gh"], stderr="connection lost")
        with mock.patch("sys.argv", argv), mock.patch.object(runner.release_status, "print_text"), \
                mock.patch.object(runner.release_status, "build_status", return_value=ready_status(secret_present=True)), \
                mock.patch.object(runner, "main_revision", return_value="a" * 40), \
                mock.patch.object(runner, "run", side_effect=error) as invoke, mock.patch.object(runner, "watch_run") as watch:
            with self.assertRaisesRegex(runner.PublishRunError, "do not resubmit"):
                runner.main()
            self.assertEqual(invoke.call_count, 1)
            self.assertIn("POST", invoke.call_args.args[0])
            watch.assert_not_called()

    def test_watch_does_not_count_an_earlier_dry_run_when_dispatch_id_is_missing(self) -> None:
        runner = run_pypi_publish_from_release
        args = mock.Mock(repo="test/repo", ref="main", watch=True, run_list_delay=0, watch_interval=1,
                         publish_method="token", expected_wheels=3, skip_existing=False,
                         allow_published=False, print_only=False, expected_main_sha="a" * 40, expected_wheel_set="b" * 64)
        old = '[{"databaseId": 123, "url": "https://github.com/test/repo/actions/runs/123"}]'
        submitted = runner.subprocess.CompletedProcess([], 0, stdout="", stderr="")
        stale = runner.subprocess.CompletedProcess([], 0, stdout=old, stderr="")
        with mock.patch.object(runner, "parse_args", return_value=args), \
                mock.patch.object(runner, "main_revision", return_value="a" * 40), \
                mock.patch.object(runner, "status_args"), mock.patch.object(runner.release_status, "print_text"), \
                mock.patch.object(runner.release_status, "build_status", return_value=ready_status(secret_present=True)), \
                mock.patch.object(runner, "run", side_effect=[submitted, stale]) as invoke, \
                mock.patch.object(runner, "watch_run") as watch:
            with self.assertRaises(runner.PublishRunError):
                runner.main()
            self.assertEqual(invoke.call_count, 1)
            watch.assert_not_called()

    def test_dispatch_receipt_is_pinned_to_the_repository_and_exact_request(self) -> None:
        runner = run_pypi_publish_from_release
        receipt = ('{"workflow_run_id":123,"run_url":"https://api.github.com/repos/test/repo/actions/runs/123",'
                   '"html_url":"https://github.com/test/repo/actions/runs/123"}')
        self.assertEqual(runner.dispatched_run_id("test/repo", receipt),
                         (123, "https://github.com/test/repo/actions/runs/123"))
        for bad in (receipt.replace("test/repo", "elsewhere/repo"), receipt.replace(":123,", ":true,"), "{}"):
            with self.assertRaises(runner.PublishRunError):
                runner.dispatched_run_id("test/repo", bad)
        data = dict(id=123, run_attempt=1, head_branch="main", event="workflow_dispatch",
                    head_sha="a" * 40, html_url="https://github.com/test/repo/actions/runs/123",
                    path=".github/workflows/publish_pypi_from_release.yml", display_title="PyPI v0.4.34 (token)",
                    status="completed", conclusion="success")
        proc = runner.subprocess.CompletedProcess([], 0, stdout=runner.json.dumps(data))
        with mock.patch.object(runner, "run", return_value=proc):
            runner.check_run_identity("test/repo", 123, "v0.4.34", "token", main_sha="a" * 40, finished=True)
            for change in (dict(id=121), dict(run_attempt=2), dict(head_branch="dev"),
                           dict(head_sha="b" * 40), dict(html_url="https://example.invalid"),
                           dict(display_title="PyPI v0.4.34 (dry-run)"), dict(display_title="PyPI v0.4.33 (token)"),
                           dict(status="in_progress"), dict(conclusion="failure")):
                proc.stdout = runner.json.dumps(dict(data, **change))
                with self.subTest(change=change), self.assertRaises(runner.PublishRunError):
                    runner.check_run_identity("test/repo", 123, "v0.4.34", "token", main_sha="a" * 40, finished=True)

    def test_watch_run_accepts_successful_run_after_transient_watch_failure(self) -> None:
        watch_failure = run_pypi_publish_from_release.subprocess.CalledProcessError(
            returncode=1,
            cmd=["gh", "run", "watch"],
        )
        status_success = run_pypi_publish_from_release.subprocess.CompletedProcess(
            args=["gh", "run", "view"],
            returncode=0,
            stdout='{"status": "completed", "conclusion": "success", "url": "https://example.test/run"}',
            stderr="",
        )
        with mock.patch.object(
            run_pypi_publish_from_release,
            "run",
            side_effect=[watch_failure, status_success],
        ):
            run_pypi_publish_from_release.watch_run("RyoSpiralArchitect/SpiralTorch", 123, interval=10)

    def test_watch_run_reports_failed_conclusion_after_watch_failure(self) -> None:
        watch_failure = run_pypi_publish_from_release.subprocess.CalledProcessError(
            returncode=1,
            cmd=["gh", "run", "watch"],
        )
        status_failure = run_pypi_publish_from_release.subprocess.CompletedProcess(
            args=["gh", "run", "view"],
            returncode=0,
            stdout='{"status": "completed", "conclusion": "failure", "url": "https://example.test/run"}',
            stderr="",
        )
        with mock.patch.object(
            run_pypi_publish_from_release,
            "run",
            side_effect=[watch_failure, status_failure],
        ):
            with self.assertRaisesRegex(run_pypi_publish_from_release.PublishRunError, "conclusion=failure"):
                run_pypi_publish_from_release.watch_run("RyoSpiralArchitect/SpiralTorch", 123, interval=10)


if __name__ == "__main__":
    unittest.main()
