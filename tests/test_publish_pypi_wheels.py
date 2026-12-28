#!/usr/bin/env python3
"""Unit coverage for the conservative PyPI wheel publisher helper."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "publish_pypi_wheels.py"
SPEC = importlib.util.spec_from_file_location("publish_pypi_wheels", SCRIPT)
assert SPEC and SPEC.loader
publish_pypi_wheels = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(publish_pypi_wheels)


class _Response(io.BytesIO):
    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class PublishPyPIWheelsTests(unittest.TestCase):
    def write_minimal_wheel(
        self,
        root: Path,
        *,
        version: str = "0.4.10",
        include_type_payloads: bool = True,
        omit_payload: str | None = None,
    ) -> Path:
        wheel = root / f"spiraltorch-{version}-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr(
                f"spiraltorch-{version}.dist-info/METADATA",
                f"Metadata-Version: 2.1\nName: spiraltorch\nVersion: {version}\n",
            )
            if include_type_payloads:
                for payload in publish_pypi_wheels.REQUIRED_WHEEL_PAYLOADS:
                    if payload != omit_payload:
                        archive.writestr(payload, "")
        return wheel

    def test_install_smoke_uses_only_public_index_and_approved_hashes(self) -> None:
        publisher = publish_pypi_wheels
        pinned = {f"spiraltorch-0.4.34-{letter}.whl": letter * 64 for letter in "abc"}
        commands = []

        def capture(args, *, env, cwd):
            commands.append(args)
            self.assertTrue(cwd.is_dir())
            self.assertIn("-I", args)
            self.assertNotIn("PIP_EXTRA_INDEX_URL", env)
            self.assertNotIn("PYTHONPATH", env)
            self.assertNotIn("PYPI_API_TOKEN", env)
            self.assertNotIn("CUSTOM_TOKEN", env)
            if "install" in args:
                self.assertEqual(env["PIP_CONFIG_FILE"], publisher.os.devnull)
                self.assertIn("--isolated", args)
                self.assertIn("--no-deps", args)
                self.assertIn("--require-hashes", args)
                self.assertEqual(args[args.index("--index-url") + 1], "https://pypi.org/simple")
                spec = Path(args[args.index("-r") + 1]).read_text()
                self.assertEqual(spec.split(), ["spiraltorch==0.4.34"] +
                                 ["--hash=sha256:" + digest for digest in sorted(pinned.values())])
            else:
                self.assertIn("-S", args)
                self.assertIn("sys.path.insert", args[-1])

        with mock.patch.dict(publisher.os.environ, PIP_EXTRA_INDEX_URL="https://invalid.invalid", PYTHONPATH="/other",
                             PYPI_API_TOKEN="synthetic", CUSTOM_TOKEN="synthetic"), \
                mock.patch.object(publisher, "run", side_effect=capture):
            publisher.smoke_pypi_install("python", "0.4.34", pinned)
            self.assertEqual(len(commands), 2)
            with self.assertRaises(publisher.PublishError):
                publisher.smoke_pypi_install("python", "0.4.34\n--extra-index-url", pinned)
            self.assertEqual(len(commands), 2)

    def test_read_token_supports_hidden_prompt_source(self) -> None:
        with mock.patch.object(publish_pypi_wheels.getpass, "getpass", return_value=" pypi-test-token\n"):
            token, metadata = publish_pypi_wheels.read_token("prompt", "PYPI_API_TOKEN")

        self.assertEqual(token, "pypi-test-token")
        self.assertEqual(metadata["source"], "prompt")
        self.assertTrue(metadata["trimmed"])
        self.assertTrue(metadata["starts_with_pypi"])
        self.assertTrue(metadata["is_ascii"])
        self.assertFalse(metadata["contains_whitespace"])

    def test_parse_sha256_lines_rejects_duplicate_entries(self) -> None:
        digest = "a" * 64
        text = f"{digest}  wheel.whl\n{digest}  wheel.whl\n"

        with self.assertRaisesRegex(publish_pypi_wheels.PublishError, "Duplicate"):
            publish_pypi_wheels.parse_sha256_lines(text)

    def test_validate_wheel_metadata_requires_type_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wheel = self.write_minimal_wheel(Path(tmp))

            with mock.patch.object(publish_pypi_wheels, "log"):
                publish_pypi_wheels.validate_wheel_metadata([wheel], "0.4.10")

    def test_validate_wheel_metadata_reports_missing_type_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wheel = self.write_minimal_wheel(Path(tmp), include_type_payloads=False)

            with self.assertRaisesRegex(publish_pypi_wheels.PublishError, "py\\.typed"):
                publish_pypi_wheels.validate_wheel_metadata([wheel], "0.4.10")

    def test_validate_wheel_metadata_reports_missing_hf_cli_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wheel = self.write_minimal_wheel(
                Path(tmp),
                omit_payload="examples/hf_finetune_bridge.py",
            )

            with self.assertRaisesRegex(
                publish_pypi_wheels.PublishError,
                "examples/hf_finetune_bridge\\.py",
            ):
                publish_pypi_wheels.validate_wheel_metadata([wheel], "0.4.10")

    def test_validate_wheel_metadata_reports_version_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wheel = self.write_minimal_wheel(Path(tmp), version="0.4.10")

            with self.assertRaisesRegex(publish_pypi_wheels.PublishError, "expected version 0.4.11"):
                publish_pypi_wheels.validate_wheel_metadata([wheel], "0.4.11")

    def test_unreadable_index_or_empty_existing_version_cannot_authorize_upload(self) -> None:
        for records in (None, {}, []):
            payload = {"releases": {"0.4.34": records}}
            with self.subTest(records=records), mock.patch.object(
                publish_pypi_wheels, "urlopen", return_value=_Response(json.dumps(payload).encode())
            ), self.assertRaises(publish_pypi_wheels.PublishError):
                publish_pypi_wheels.pypi_release_file_count("0.4.34")

    def test_project_files_hidden_in_older_release_block_preflight(self) -> None:
        old = [{"filename": "spiraltorch-0.4.33-cp38-abi3-win_amd64.whl"}]
        payload = {"info": {"name": "spiraltorch", "version": "0.4.33"}, "urls": old,
                   "releases": {"0.4.33": old, "0.4.32": [{"filename": "spiraltorch-0.4.34-stale.whl"}]}}
        with mock.patch.object(publish_pypi_wheels, "urlopen", return_value=_Response(json.dumps(payload).encode())), \
                self.assertRaises(publish_pypi_wheels.PublishError):
            publish_pypi_wheels.pypi_release_file_count("0.4.34")

    def test_project_files_must_match_local_and_version_specific_files(self) -> None:
        publisher = publish_pypi_wheels
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            wheels = [root / f"spiraltorch-0.4.34-py3-none-{platform}.whl" for platform in ("x", "y", "z")]
            for path in wheels:
                path.touch()
            urls = [{"filename": path.name, "digests": {"sha256": publisher.file_sha256(path)}} for path in wheels]
            for defect in ("sdist", "digest", "yanked", "extra", None):
                project = json.loads(json.dumps(urls))
                version = json.loads(json.dumps(urls))
                if defect == "sdist":
                    project[2]["filename"] = "spiraltorch-0.4.34.tar.gz"
                elif defect == "digest":
                    project[1]["digests"]["sha256"] = "0" * 64
                elif defect == "yanked":
                    version[2]["yanked"] = True
                elif defect == "extra":
                    version.append({"filename": "spiraltorch-0.4.34.tar.gz"})
                index = {"info": {"name": "spiraltorch", "version": "0.4.34"},
                         "releases": {"0.4.34": project}, "urls": project}
                def opener(url, **_kwargs):
                    return _Response(json.dumps(index if url == publisher.PYPI_JSON_URL else {"urls": version}).encode())

                argv = ["publish", "--dist", temporary, "--skip-existing", "--token-source", "none"]
                with self.subTest(defect=defect), mock.patch("sys.argv", argv), \
                        mock.patch.object(publisher, "urlopen", side_effect=opener), \
                        mock.patch.object(publisher, "twine_check"), mock.patch.object(publisher, "validate_wheel_metadata"), \
                        mock.patch.object(publisher, "read_token") as token, mock.patch.object(publisher, "twine_upload") as upload:
                    if defect:
                        with self.assertRaises(publisher.PublishError):
                            publisher.main()
                    else:
                        self.assertEqual(publisher.main(), 0)
                    upload.assert_not_called()
                    token.assert_not_called()

    def test_preflight_consistent_existing_project_and_unused_version(self) -> None:
        files = [{"filename": f"spiraltorch-0.4.33-x-{os}.whl"} for os in ("linux", "macos", "win")]
        payload = {"info": {"name": "spiraltorch", "version": "0.4.33"},
                   "releases": {"0.4.33": files}, "urls": list(reversed(files))}
        url = "https://pypi.org/pypi/spiraltorch/0.4.34/json"
        absent = publish_pypi_wheels.HTTPError(url, 404, "Not Found", {}, None)
        with mock.patch.object(publish_pypi_wheels, "urlopen",
                               side_effect=[_Response(json.dumps(payload).encode()), absent]) as opener:
            self.assertEqual(publish_pypi_wheels.pypi_release_file_count("0.4.34"), 0)
            self.assertEqual([call.args[0] for call in opener.call_args_list],
                             [publish_pypi_wheels.PYPI_JSON_URL, url])

    def test_preflight_stale_project_requires_explicit_version_absence(self) -> None:
        publisher = publish_pypi_wheels
        url = "https://pypi.org/pypi/spiraltorch/0.4.34/json"
        files = [{"filename": "spiraltorch-0.4.33-x.whl"}]
        payload = {"info": {"name": "spiraltorch", "version": "0.4.33"},
                   "releases": {"0.4.33": files}, "urls": files}
        wheels = [Path(f"spiraltorch-0.4.34-py3-none-{platform}.whl") for platform in ("x", "y", "z")]
        for response in (_Response(b'{"urls":[{"filename":"spiraltorch-0.4.34-x.whl"}]}'),
                         _Response(b"{}"), _Response(b"not JSON"),
                         publisher.HTTPError(url, 403, "Denied", {}, None),
                         publisher.HTTPError(url, 429, "Rate limited", {}, None),
                         publisher.HTTPError(url + "/other", 404, "Not Found", {}, None),
                         publisher.URLError("not reachable"), TimeoutError()):
            with self.subTest(response=response), mock.patch("sys.argv", [
                "publish", "--dist", ".", "--require-unused", "--dry-run", "--token-source", "none",
            ]), mock.patch.object(publisher, "discover_wheels", return_value=wheels), \
                    mock.patch.object(publisher, "file_sha256", return_value="a" * 64), \
                    mock.patch.object(publisher, "twine_check"), mock.patch.object(publisher, "validate_wheel_metadata"), \
                    mock.patch.object(publisher, "urlopen",
                                      side_effect=[_Response(json.dumps(payload).encode()), response]), \
                    mock.patch.object(publisher, "read_token", wraps=publisher.read_token) as token, \
                    mock.patch.object(publisher, "twine_upload") as upload:
                with self.assertRaises(publisher.PublishError):
                    publisher.main()
                token.assert_not_called()
                upload.assert_not_called()

    def test_post_upload_visibility_wait_does_not_infer_a_new_upload_is_safe(self) -> None:
        publisher = publish_pypi_wheels
        files = [{"filename": "spiraltorch-0.4.33-x.whl"}]
        stale = {"info": {"name": "spiraltorch", "version": "0.4.33"},
                 "releases": {"0.4.33": files}, "urls": files}
        current = {"releases": {"0.4.34": [{"filename": "spiraltorch-0.4.34-x.whl"}]}}
        empty = {"releases": {"0.4.34": []}}
        with mock.patch.object(publisher, "urlopen", side_effect=[
            _Response(json.dumps(data).encode()) for data in (stale, empty, current)
        ]) as opener, mock.patch.object(publisher.time, "sleep"):
            self.assertEqual(publisher.wait_for_pypi_files("0.4.34", 1, 60), 1)
            self.assertEqual([call.args[0] for call in opener.call_args_list], [publisher.PYPI_JSON_URL] * 3)

    def test_inconsistent_project_cannot_prove_the_requested_version_is_unused(self) -> None:
        payload = {"info": {"version": "0.4.34"}, "releases": {},
                   "urls": [{"filename": "spiraltorch-0.4.34-py3-none-any.whl"}]}
        with mock.patch.object(publish_pypi_wheels, "urlopen", return_value=_Response(json.dumps(payload).encode())), \
                self.assertRaises(publish_pypi_wheels.PublishError):
            publish_pypi_wheels.pypi_release_file_count("0.4.34")

    def test_preflight_stops_on_nested_duplicate_or_incomplete_wheels(self) -> None:
        publisher = publish_pypi_wheels
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            wheels = [root / f"spiraltorch-0.4.34-py3-none-{platform}.whl" for platform in ("x", "y", "z")]
            wheels[0].touch()
            with self.subTest("partial"), self.assertRaises(publisher.PublishError):
                publisher.discover_wheels(root)
            for path in wheels[1:]:
                path.touch()
            self.assertEqual(publisher.discover_wheels(root), wheels)
            (root / "a").mkdir()
            (root / "a" / wheels[0].name).touch()
            with self.subTest("nested"), self.assertRaises(publisher.PublishError):
                publisher.discover_wheels(root)

    def test_preflight_stops_on_new_partial_after_prompt_or_other_destination(self) -> None:
        publisher = publish_pypi_wheels
        wheels = [Path(f"spiraltorch-0.4.34-py3-none-{platform}.whl") for platform in ("x", "y", "z")]
        for flags, counts in (([], [0, 1]), (["--skip-existing", "--repository-url", "https://example.invalid"], [3])):
            argv = ["publish", "--dist", ".", "--token-source", "prompt", *flags]
            with self.subTest(flags=flags), mock.patch("sys.argv", argv), \
                    mock.patch.object(publisher, "discover_wheels", return_value=wheels), \
                    mock.patch.object(publisher, "file_sha256", return_value="a" * 64), \
                    mock.patch.object(publisher, "twine_check"), mock.patch.object(publisher, "validate_wheel_metadata"), \
                    mock.patch.object(publisher, "pypi_release_file_count", side_effect=counts), \
                    mock.patch.object(publisher, "verify_pypi_wheel_checksums"), \
                    mock.patch.object(publisher, "read_token", return_value=("fake", {})) as token, \
                    mock.patch.object(publisher, "require_upload_token"), \
                    mock.patch.object(publisher, "twine_upload") as upload, \
                    mock.patch.object(publisher, "wait_for_pypi_files"), mock.patch.object(publisher, "smoke_pypi_install"):
                with self.assertRaises(publisher.PublishError):
                    publisher.main()
                self.assertEqual(token.call_count, 0 if flags else 1)
                upload.assert_not_called()

    def test_publish_job_pin_matches_sorted_sha256sum_bytes(self) -> None:
        p = publish_pypi_wheels
        files = {f"spiraltorch-0.4.34-{letter}.whl": letter * 64 for letter in "cba"}
        table = "".join(f"{letter * 64}  spiraltorch-0.4.34-{letter}.whl\n" for letter in "abc")
        self.assertEqual(p.wheel_set_sha256(files), p.hashlib.sha256(table.encode()).hexdigest())
        for unsafe in ("dir/a.whl", "a\nname.whl", "\\unsafe.whl", "wrong-version", ".hidden.whl"):
            with self.subTest(unsafe=unsafe), self.assertRaises(p.PublishError):
                p.wheel_set_sha256({unsafe: "a" * 64, **files})

    def test_matching_foreign_manifest_cannot_replace_the_reviewed_set(self) -> None:
        p = publish_pypi_wheels
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for letter in "xyz":
                (root / f"spiraltorch-0.4.34-py3-none-{letter}.whl").write_bytes(letter.encode())
            approved = p.wheel_set_sha256(p.wheel_digests(p.discover_wheels(root)))
            (root / "spiraltorch-0.4.34-py3-none-z.whl").write_bytes(b"substituted")
            replacement = p.wheel_digests(p.discover_wheels(root))
            argv = ["publish", "--dist", temporary, "--token-source", "none", "--github-release-tag", "v0.4.34",
                    "--dry-run", "--require-unused", "--github-output", str(root / "outputs"),
                    "--expected-wheel-set", approved]
            with mock.patch("sys.argv", argv), mock.patch.object(p, "twine_check") as check, \
                    mock.patch.object(p, "verify_github_release_wheel_checksums", return_value=replacement), \
                    mock.patch.object(p, "read_token") as token, mock.patch.object(p, "twine_upload") as upload:
                with self.assertRaisesRegex(p.PublishError, "reviewed wheel"):
                    p.main()
                self.assertFalse((root / "outputs").exists())
                check.assert_not_called()
                token.assert_not_called()
                upload.assert_not_called()

    def test_handoff_requires_verified_unused_wheels_without_any_upload_authority(self) -> None:
        p = publish_pypi_wheels
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "outputs"
            for platform in "xyz":
                (root / f"spiraltorch-0.4.34-py3-none-{platform}.whl").write_bytes(platform.encode())
            pinned = p.wheel_digests(p.discover_wheels(root))
            manifest = "".join(f"{digest}  {name}\n" for name, digest in pinned.items())
            for count, token, changed in ((1, "none", False), (0, "prompt", False), (0, "none", True), (0, "none", False)):
                argv = ["publish", "--dist", temporary, "--token-source", token, "--github-release-tag", "v0.4.34",
                        "--expected-wheel-set", p.wheel_set_sha256(pinned), "--dry-run", "--require-unused",
                        "--github-output", str(output)]
                with self.subTest(count=count, token=token, changed=changed), mock.patch("sys.argv", argv), \
                        mock.patch.object(p, "log"), mock.patch.object(p, "twine_check"), \
                        mock.patch.object(p, "validate_wheel_metadata"), \
                        mock.patch.object(p, "download_text", return_value=manifest if not changed else manifest[66:]), \
                        mock.patch.object(p, "pypi_release_file_count", return_value=count), \
                        mock.patch.object(p, "read_token", return_value=p.read_token("none", "TEST_ONLY")) as read, \
                        mock.patch.object(p, "twine_upload") as upload:
                    if count or token != "none" or changed:
                        with self.assertRaises(p.PublishError):
                            p.main()
                        self.assertFalse(output.exists())
                        read.assert_not_called()
                    else:
                        self.assertEqual(p.main(), 0)
                        self.assertEqual(output.read_text(), f"wheel_set={p.wheel_set_sha256(pinned)}\n")
                    upload.assert_not_called()

    def test_authenticated_upload_uses_only_the_pinned_release(self) -> None:
        p = publish_pypi_wheels
        for change in ("prompt", "dist_after_check", "wrong_index", "none"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                wheels = [root / f"spiraltorch-0.4.34-py3-none-{platform}.whl" for platform in "xyz"]
                for path in wheels:
                    path.write_bytes(path.name.encode())
                original = {w.name: p.file_sha256(w) for w in wheels}
                manifest = "".join(f"{digest}  {name}\n" for name, digest in original.items())
                remote = dict(original)
                sent = []

                def prompt(*_):
                    if change == "prompt":
                        wheels[0].write_bytes(b"replaced")
                    return "fake", {}

                def send(args, staged, token):
                    sent.extend(staged)
                    if change in ("dist_after_check", "wrong_index"):
                        wheels[0].write_bytes(b"replaced")
                    if change == "wrong_index":
                        remote[wheels[0].name] = p.file_sha256(wheels[0])
                    self.assertEqual({w.name: p.file_sha256(w) for w in staged}, original)

                argv = ["publish", "--dist", temporary, "--token-source", "prompt",
                        "--github-release-tag", "v0.4.34", "--no-smoke"]
                with mock.patch("sys.argv", argv), mock.patch.object(p, "log"), \
                        mock.patch.object(p, "twine_check"), mock.patch.object(p, "validate_wheel_metadata"), \
                        mock.patch.object(p, "download_text", return_value=manifest), \
                        mock.patch.object(p, "pypi_release_file_count", side_effect=[0, 0, 3]), \
                        mock.patch.object(p, "read_token", side_effect=prompt), \
                        mock.patch.object(p, "require_upload_token"), mock.patch.object(p, "twine_upload", side_effect=send), \
                        mock.patch.object(p, "wait_for_pypi_files", return_value=3), \
                        mock.patch.object(p, "pypi_release_wheel_digests", return_value=remote):
                    if change in ("prompt", "wrong_index"):
                        with self.assertRaises(p.PublishError):
                            p.main()
                    else:
                        self.assertEqual(p.main(), 0)
                    self.assertEqual(len(sent), 0 if change == "prompt" else 3)
                    self.assertTrue(all(not w.exists() and w.parent != root for w in sent))

    def test_existing_version_is_verified_or_refused_before_any_token_or_upload(self) -> None:
        wheels = [Path(f"spiraltorch-0.4.34-py3-none-{platform}.whl") for platform in ("x", "y", "z")]
        publisher = publish_pypi_wheels
        for count, flags, verify_only in (
            (1, ["--skip-existing"], False),
            (1, ["--dry-run"], False),
            (3, [], False),
            (3, ["--dry-run", "--require-unused"], False),
            (3, ["--skip-existing"], True),
            (3, ["--dry-run"], True),
        ):
            argv = ["publish", "--dist", ".", "--token-source", "none", *flags]
            with self.subTest(count=count, flags=flags), mock.patch("sys.argv", argv), \
                    mock.patch.object(publisher, "discover_wheels", return_value=wheels), \
                    mock.patch.object(publisher, "file_sha256", return_value="a" * 64), \
                    mock.patch.object(publisher, "twine_check"), mock.patch.object(publisher, "validate_wheel_metadata"), \
                    mock.patch.object(publisher, "pypi_release_file_count", return_value=count), \
                    mock.patch.object(publisher, "verify_pypi_wheel_checksums") as verify, \
                    mock.patch.object(publisher, "read_token") as token, mock.patch.object(publisher, "twine_upload") as upload:
                if verify_only:
                    self.assertEqual(publisher.main(), 0)
                    verify.assert_called_once_with({w.name: "a" * 64 for w in wheels}, "0.4.34")
                else:
                    with self.assertRaises(publisher.PublishError):
                        publisher.main()
                    verify.assert_not_called()
                token.assert_not_called()
                upload.assert_not_called()

    def test_pypi_release_wheel_digests_filters_non_wheels(self) -> None:
        payload = {
            "urls": [
                {"filename": "spiraltorch-0.4.10.whl", "digests": {"sha256": "ABC" + "0" * 61}},
                {"filename": "spiraltorch-0.4.10.tar.gz", "digests": {"sha256": "f" * 64}},
            ],
        }

        def fake_urlopen(*args: object, **kwargs: object) -> _Response:
            return _Response(json.dumps(payload).encode("utf-8"))

        with mock.patch.object(publish_pypi_wheels, "urlopen", side_effect=fake_urlopen):
            self.assertEqual(
                publish_pypi_wheels.pypi_release_wheel_digests("0.4.10"),
                {"spiraltorch-0.4.10.whl": "abc" + "0" * 61},
            )

    def test_verify_pypi_wheel_checksums_matches_local_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "spiraltorch-0.4.10-py3-none-any.whl"
            wheel.write_bytes(b"spiral")
            digest = publish_pypi_wheels.file_sha256(wheel)

            with mock.patch.object(
                publish_pypi_wheels,
                "pypi_release_wheel_digests",
                return_value={wheel.name: digest},
            ):
                publish_pypi_wheels.verify_pypi_wheel_checksums([wheel], "0.4.10")

    def test_verify_pypi_wheel_checksums_reports_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "spiraltorch-0.4.10-py3-none-any.whl"
            wheel.write_bytes(b"spiral")

            with mock.patch.object(
                publish_pypi_wheels,
                "pypi_release_wheel_digests",
                return_value={wheel.name: "0" * 64},
            ):
                with self.assertRaisesRegex(publish_pypi_wheels.PublishError, "mismatched"):
                    publish_pypi_wheels.verify_pypi_wheel_checksums([wheel], "0.4.10")


if __name__ == "__main__":
    unittest.main()
