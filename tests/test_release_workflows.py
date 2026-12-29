#!/usr/bin/env python3
"""Contract checks for release GitHub Actions workflows."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import re
import runpy
import subprocess
import tempfile
import textwrap
import unittest
from unittest import mock
import zipfile


ROOT = Path(__file__).resolve().parents[1]
WHEEL_JOBS = (("wheels.yml", "build-wheels"), ("release_wheels.yml", "wheels"))


class ReleaseWorkflowTests(unittest.TestCase):
    def _assert_learning_smoke_before_qualified_upload(self, workflow, job_name):
        marker = f"\n  {job_name}:\n"
        self.assertEqual(workflow.count(marker), 1)
        job = re.split(r"\n  [a-zA-Z0-9_-]+:\n", workflow.split(marker, 1)[1], maxsplit=1)[0]
        config, steps_text = job.split("\n    steps:\n", 1)
        self.assertNotRegex(config, r"(?m)^    continue-on-error:")
        steps = re.split(r"(?m)^      - ", steps_text)[1:]
        command = "python -I ../../tools/smoke_learning_stack.py"
        smoke_steps = [step for step in steps if command in [line.strip() for line in step.splitlines()]]
        self.assertEqual(len(smoke_steps), 1, "one learning smoke step is required in the wheel job")
        # Unqualified evidence precedes smoke by design; it is not a candidate upload.
        uploads = [step for step in steps
                   if re.search(r"(?m)^(?:uses: |        uses: )actions/upload-artifact@", step)
                   and re.search(r"(?m)^          name: ['\"]?wheels?-", step)]
        self.assertEqual(len(uploads), 1, "one qualified wheel upload is required in the wheel job")
        smoke, upload = smoke_steps[0], uploads[0]
        self.assertLess(steps.index(smoke), steps.index(upload))
        self.assertIn("          path: target/wheels/*.whl\n", upload)
        for step in (smoke, upload):
            conditions = [value.strip() for value in re.findall(r"(?m)^(?:        )?if:(.*)$", step)]
            self.assertIn(conditions, ([], ["success()"], ["${{ success() }}"]))
            self.assertNotRegex(step, r"(?m)^(?:        )?continue-on-error:")
        return "      - " + smoke, "      - " + upload

    def test_all_wheel_paths_execute_smoke_before_artifact_upload(self):
        for filename, job_name in WHEEL_JOBS:
            with self.subTest(workflow=filename):
                workflow = (ROOT / ".github/workflows" / filename).read_text(encoding="utf-8")
                smoke, upload = self._assert_learning_smoke_before_qualified_upload(workflow, job_name)
                self.assertLess(workflow.index("name: unqualified-wheel-"), workflow.index(smoke))
                self.assertLess(workflow.index(smoke), workflow.index(upload))
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("python -I tools/smoke_learning_stack.py", ci)
        self.assertIn("python -I tests/test_release_learning_smoke.py", ci)
        self.assertIn("python -P tests/test_release_workflows.py", ci)
        self.assertIn("python -I -B bindings/st-py/tests/test_nn_byte_decoder.py -v", ci)
        self.assertEqual(ci.count("python -I -B bindings/st-py/tests/test_nn_byte_serving.py -v"), 2)

    def test_learning_upload_contract_rejects_missing_reordered_or_duplicate_gates(self):
        command = "python -I ../../tools/smoke_learning_stack.py"
        for filename, job_name in WHEEL_JOBS:
            workflow = (ROOT / ".github/workflows" / filename).read_text(encoding="utf-8")
            smoke, upload = self._assert_learning_smoke_before_qualified_upload(workflow, job_name)
            mutations = {
                "early-upload": workflow.replace(upload, "", 1).replace(smoke, upload + smoke, 1),
                "missing-upload": workflow.replace(upload, "", 1),
                "duplicate-upload": workflow.replace(upload, upload + upload, 1),
                "unqualified-only": workflow.replace(upload, upload.replace(
                    "          name: ", "          name: unqualified-", 1), 1),
                "missing-smoke": workflow.replace(command, "python -I unrelated.py", 1),
                "commented-smoke": workflow.replace(command, "# " + command, 1),
            }
            for mutation, changed in mutations.items():
                with self.subTest(workflow=filename, mutation=mutation), self.assertRaises(AssertionError):
                    self._assert_learning_smoke_before_qualified_upload(changed, job_name)

    def test_learning_upload_contract_rejects_failure_bypasses(self):
        for filename, job_name in WHEEL_JOBS:
            workflow = (ROOT / ".github/workflows" / filename).read_text(encoding="utf-8")
            smoke, upload = self._assert_learning_smoke_before_qualified_upload(workflow, job_name)
            for owner, step in (("smoke", smoke), ("upload", upload)):
                first_line, rest = step.split("\n", 1)
                for bypass in ("if: always()", "if: failure()", "if: false",
                               "if:\n          always()", "continue-on-error: true"):
                    changed = workflow.replace(step, first_line + "\n        " + bypass + "\n" + rest, 1)
                    with self.subTest(workflow=filename, owner=owner, bypass=bypass), \
                            self.assertRaises(AssertionError):
                        self._assert_learning_smoke_before_qualified_upload(changed, job_name)
                for bypass in ("if: always()", "continue-on-error: true"):
                    replacement = ("      - " + bypass + "\n        "
                                   + first_line.removeprefix("      - ") + "\n" + rest)
                    changed = workflow.replace(step, replacement, 1)
                    with self.subTest(workflow=filename, owner=owner, first_key=bypass), \
                            self.assertRaises(AssertionError):
                        self._assert_learning_smoke_before_qualified_upload(changed, job_name)
            marker = f"\n  {job_name}:\n"
            changed = workflow.replace(marker, marker + "    continue-on-error: true\n", 1)
            with self.subTest(workflow=filename, owner="job"), self.assertRaises(AssertionError):
                self._assert_learning_smoke_before_qualified_upload(changed, job_name)

    def test_learning_upload_contract_accepts_explicit_success_conditions(self):
        for filename, job_name in WHEEL_JOBS:
            workflow = (ROOT / ".github/workflows" / filename).read_text(encoding="utf-8")
            smoke, upload = self._assert_learning_smoke_before_qualified_upload(workflow, job_name)
            for condition in ("success()", "${{ success() }}"):
                changed = workflow
                first_key = workflow
                for step in (smoke, upload):
                    first_line, rest = step.split("\n", 1)
                    changed = changed.replace(step, first_line + "\n        if: " + condition + "\n" + rest, 1)
                    replacement = ("      - if: " + condition + "\n        "
                                   + first_line.removeprefix("      - ") + "\n" + rest)
                    first_key = first_key.replace(step, replacement, 1)
                with self.subTest(workflow=filename, condition=condition):
                    self._assert_learning_smoke_before_qualified_upload(changed, job_name)
                with self.subTest(workflow=filename, first_key=condition):
                    self._assert_learning_smoke_before_qualified_upload(first_key, job_name)

    def test_retained_boundary_client_is_qualified_after_original_failure_handling(self) -> None:
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        gpu = ci.split("\n  wgpu-macos:\n", 1)[1].split("\n  wasm-build:\n", 1)[0]
        original = next(step for step in gpu.split("\n      - ")
                        if "id: byte_python\n" in step)
        commands = [line.strip() for line in original.splitlines()
                    if line.strip().startswith("python -I -B bindings/st-py/tests/")]
        self.assertEqual(commands, [f"python -I -B bindings/st-py/tests/{name}.py -v" for name in (
            "test_wgpu_attention", "test_nn_attention_training",
            "test_nn_residual_attention_training", "test_nn_byte_decoder",
            "test_nn_byte_study", "test_nn_byte_serving", "test_nn_byte_generation",
        )])
        name = "name: Qualify the separate Python retained-boundary client"
        diagnostic = next(step for step in gpu.split("\n      - ") if name in step)
        command = "python -I -B bindings/st-py/tests/test_nn_byte_study_boundary.py -v"
        self.assertIn("if: success()\n", diagnostic)
        self.assertIn("timeout-minutes: 10\n", diagnostic)
        self.assertIn('SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS: "1"', diagnostic)
        self.assertIn('SPIRALTORCH_STRICT_GPU: "1"', diagnostic)
        self.assertEqual(diagnostic.split("        run: ", 1)[1].strip(), command)
        self.assertEqual(gpu.count(command), 1)
        self.assertNotIn("continue-on-error", diagnostic)
        self.assertNotIn("SPIRALTORCH_PREPARED_STUDY_DIAGNOSTICS", diagnostic)
        order = [
            "id: byte_python\n",
            "name: Retain exact detached-study failure diagnostics",
            "name: Retain exact contextual-mixture resume failure diagnostics",
            "name: Retain exact prepared-study replay failure diagnostics",
            "id: byte_boundary\n",
            "name: Retain separate byte-study boundary diagnostics",
            name,
        ]
        for marker in order:
            self.assertEqual(gpu.count(marker), 1)
        positions = [gpu.index(marker) for marker in order]
        self.assertEqual(positions, sorted(positions))
        portable = re.split(r"\n  [a-zA-Z0-9_-]+:\n",
                            ci.split("\n  python-docs-smoke:\n", 1)[1], maxsplit=1)[0]
        self.assertIn("python -I -B bindings/st-py/tests/test_nn_byte_study_boundary.py BoundaryPortable -v",
                      portable)
        for scope in (ci.split("\njobs:\n", 1)[0], portable):
            self.assertNotIn("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS:", scope)
            self.assertNotIn("SPIRALTORCH_STRICT_GPU:", scope)

    def test_gpu_study_failures_retain_each_original_comparison(self) -> None:
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        gpu = ci.split("\n  wgpu-macos:\n", 1)[1].split("\n  wasm-build:\n", 1)[0]
        self.assertNotIn("continue-on-error", gpu)
        steps = [[line.strip() for line in step.splitlines()]
                 for step in re.split(r"(?m)^      - ", gpu)[1:]]
        run, = (step for step in steps if "id: byte_python" in step)
        study = run.index("python -I -B bindings/st-py/tests/test_nn_byte_study.py -v")
        # Prepared replays must never pick up evidence from an older invocation.
        setup = [
            'prepared_dir="$(mktemp -d "$RUNNER_TEMP/byte-study-prepared.XXXXXXXX")"',
            "printf 'prepared_dir=%s\\n' \"$prepared_dir\" >> \"$GITHUB_OUTPUT\"",
            'export SPIRALTORCH_PREPARED_STUDY_DIAGNOSTICS="$prepared_dir"',
        ]
        start = run.index(setup[0])
        self.assertEqual(run[start:start + len(setup)], setup)
        self.assertLess(start + len(setup) - 1, study)
        prepared = "${{ steps.byte_python.outputs.prepared_dir }}"
        for kind in ("detached", "resume", "prepared"):
            artifact, = (step for step in steps if f"name: synthetic-byte-study-{kind}-failure" in step)
            self.assertLess(steps.index(run), steps.index(artifact))
            if kind == "prepared":
                self.assertIn("id: prepared_evidence", artifact)
                self.assertIn("if: failure() && steps.byte_python.outputs.prepared_dir != ''", artifact)
                path = prepared
                probe, = (step for step in steps if "id: byte_boundary" in step)
                self.assertLess(steps.index(artifact), steps.index(probe))
                self.assertIn("if: failure() && steps.byte_python.outcome == 'failure' "
                              "&& steps.prepared_evidence.outcome == 'success'", probe)
                self.assertIn(f"PREPARED_FAILURES: {prepared}", probe)
                command = probe.index("python -I -S -B tools/run_byte_study_boundary.py \\")
                self.assertEqual(probe[command + 1],
                                 '--failures "${PREPARED_FAILURES:?missing prepared directory}" \\')
            else:
                path = f"${{{{ runner.temp }}}}/byte-study-{kind}"
                self.assertIn(f"SPIRALTORCH_{kind.upper()}_STUDY_DIAGNOSTICS: {path}", run)
                self.assertIn("if: failure()", artifact)
            self.assertIn("uses: actions/upload-artifact@v7", artifact)
            self.assertIn(f"path: {path}/", artifact)
            self.assertIn("retention-days: 1", artifact)

    def test_gpu_original_wheel_is_retained_before_any_python_gpu_test(self) -> None:
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        gpu = ci.split("\n  wgpu-macos:\n", 1)[1].split("\n  wasm-build:\n", 1)[0]
        artifact = next(step for step in gpu.split("\n      - ")
                        if "name: unqualified-wheel-ci-gpu\n" in step)
        self.assertIn("if: always() && steps.wheel_build.outcome != 'skipped'\n", artifact)
        self.assertIn("uses: actions/upload-artifact@v7\n", artifact)
        self.assertIn("path: ${{ runner.temp }}/wheel-build-evidence/\n", artifact)
        self.assertIn("retention-days: 7", artifact)
        self.assertIn("if-no-files-found: error\n", artifact)
        self.assertNotIn("run:", artifact)
        self.assertNotIn("continue-on-error", artifact)
        self.assertNotIn("overwrite:", artifact)
        self.assertLess(gpu.index("id: wheel_build"), gpu.index("name: unqualified-wheel-ci-gpu\n"))
        self.assertLess(gpu.index("name: unqualified-wheel-ci-gpu\n"), gpu.index("id: byte_python"))
        self.assertEqual(gpu.count("wheel_build_provenance.py build --role ci-gpu"), 1)

    def test_license_metadata_is_checked_before_wheel_builds(self) -> None:
        command = "python -I -B scripts/security/generate_repo_manifest.py --check-only"
        official = (ROOT / ".github/workflows/release_wheels.yml").read_text(encoding="utf-8")
        contract = official.split("\n  release_contract:\n", 1)[1].split("\n  wheels:\n", 1)[0]
        self.assertIn(command, contract)
        self.assertIn('python-version: "3.12"', contract)
        self.assertNotIn("continue-on-error", contract)
        wheels = official.split("\n  wheels:\n", 1)[1].split("\n  pypi:\n", 1)[0]
        self.assertIn("needs: release_contract", wheels)
        manual = (ROOT / ".github/workflows/wheels.yml").read_text(encoding="utf-8")
        self.assertLess(manual.index(command), manual.index("- name: Build wheel"))
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        inventory = ci.split("\n  workspace-inventory:\n", 1)[1].split("\n  version-consistency:\n", 1)[0]
        self.assertIn(command.replace("python ", "python3 "), inventory)
        self.assertIn("python3 -I -B tests/test_generate_repo_manifest.py", inventory)

    def test_package_version_matches_native_manifest_and_lock(self) -> None:
        metadata = (ROOT / "bindings/st-py/pyproject.toml").read_text(encoding="utf-8")
        version = re.search(r'^version = "([^"]+)"$', metadata, re.MULTILINE).group(1)
        manifest = (ROOT / "bindings/st-py/Cargo.toml").read_text(encoding="utf-8")
        native_version = re.search(r'^version = "([^"]+)"$', manifest, re.MULTILINE).group(1)
        self.assertEqual(native_version, version)
        lock = (ROOT / "Cargo.lock").read_text(encoding="utf-8")
        locked_versions = re.findall(
            r'^name = "spiraltorch-py"\nversion = "([^"]+)"$', lock, re.MULTILINE
        )
        self.assertEqual(locked_versions, [version])

    def test_manual_publish_contract_rejects_missing_tag_before_build(self) -> None:
        workflow = (ROOT / ".github/workflows/release_wheels.yml").read_text(encoding="utf-8")
        contract = workflow.split("\n  release_contract:\n", 1)[1].split("\n  wheels:\n", 1)[0]
        script = textwrap.dedent(contract.split("        run: |\n", 1)[1].split("\n      - ", 1)[0])
        metadata = (ROOT / "bindings/st-py/pyproject.toml").read_text(encoding="utf-8")
        version = re.search(r'^version = "([^"]+)"$', metadata, re.MULTILINE).group(1)
        for publish, finalize, tag, expected_error in (
            ("true", "false", "", "publish_pypi=true requires release_tag"),
            ("false", "false", "", None),
            ("false", "false", f"v{version}", None),
            ("true", "false", f"v{version}", "publish_pypi=true requires finalize_release=true"),
            ("false", "true", "", "finalize_release=true requires release_tag"),
            ("true", "true", f"v{version}", None),
        ):
            with self.subTest(publish=publish, finalize=finalize, tag=tag):
                env = dict(os.environ, EVENT_NAME="workflow_dispatch", REF_NAME="main",
                           INPUT_PUBLISH_PYPI=publish, INPUT_RELEASE_TAG=tag,
                           INPUT_CHECKOUT_REF=tag, INPUT_FINALIZE_RELEASE=finalize,
                           GITHUB_REF="refs/heads/main", GITHUB_RUN_ATTEMPT="1", INPUT_PYPI_METHOD="token")
                result = subprocess.run(["bash", "-c", script], cwd=ROOT, env=env,
                                        text=True, capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 1 if expected_error else 0, result.stdout + result.stderr)
                if expected_error:
                    self.assertIn(expected_error, result.stderr)
        self.assertIn("INPUT_PUBLISH_PYPI: ${{ inputs.publish_pypi }}", contract)
        for extra in ({"GITHUB_REF": "refs/heads/another"}, {"GITHUB_RUN_ATTEMPT": "2"},
                      {"INPUT_PYPI_METHOD": "unsupported"}):
            with self.subTest(extra=extra):
                settings = dict(os.environ, EVENT_NAME="workflow_dispatch", REF_NAME="main",
                                GITHUB_REF="refs/heads/main", GITHUB_RUN_ATTEMPT="1", INPUT_PYPI_METHOD="trusted",
                                INPUT_PUBLISH_PYPI="true", INPUT_FINALIZE_RELEASE="true",
                                INPUT_RELEASE_TAG=f"v{version}", INPUT_CHECKOUT_REF=f"v{version}")
                result = subprocess.run(["bash", "-c", script], cwd=ROOT, env={**settings, **extra},
                                        text=True, capture_output=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)

    def test_tag_build_retains_signed_payload_without_automatic_publication(self) -> None:
        workflow = (ROOT / ".github/workflows/release_wheels.yml").read_text()
        option = workflow.split("      finalize_release:\n", 1)[1].split("      publish_pypi:\n", 1)[0]
        self.assertIn("type: boolean", option)
        self.assertIn("default: false", option)
        gate = "if: github.event_name == 'workflow_dispatch' && inputs.finalize_release"
        finalizer = next(step for step in workflow.split("\n      - ")
                         if "name: Attach verified draft assets and publish last" in step)
        self.assertIn(gate, finalizer)
        self.assertIn("await finalize({", finalizer)
        retention = next(step for step in workflow.split("\n      - ")
                         if "name: Retain exact signed payload before publication" in step)
        self.assertNotIn("if:", retention)
        self.assertIn("actions/upload-artifact@v7", retention)
        for job in ("pypi", "verify_pypi"):
            header = workflow.split(f"\n  {job}:\n", 1)[1].split("    runs-on:", 1)[0]
            self.assertIn(gate, header)
        runbook = (ROOT / "docs/ops/byte-release-qualification.md").read_text()
        self.assertIn("recover_github_release.yml", runbook)
        self.assertIn("Do not use `finalize_release=true`", runbook)

    def test_direct_pypi_publish_waits_for_verified_github_release(self) -> None:
        workflow = (ROOT / ".github/workflows/release_wheels.yml").read_text(encoding="utf-8")
        publish = workflow.split("\n  pypi:\n", 1)[1].split("\n  verify_pypi:\n", 1)[0]
        needs = publish.split("\n    needs:", 1)[1].split("\n    if:", 1)[0]
        self.assertEqual(set(re.findall(r"^      - (\w+)$", needs, re.MULTILINE)),
                         {"wheels", "attach"})
        self.assertIn("github.event_name == 'workflow_dispatch'", publish)
        self.assertIn("inputs.publish_pypi == 'true'", publish)
        self.assertIn("inputs.finalize_release", publish)
        self.assertNotIn("always()", publish)
        self.assertNotIn("continue-on-error", publish)
        attach = workflow.split("\n  attach:\n", 1)[1]
        self.assertIn("    needs: wheels\n", attach)
        self.assertNotIn("continue-on-error", attach)
        self.assertIn("await finalize({", attach)

    def test_draft_recovery_reads_exact_retained_payload_without_regeneration(self) -> None:
        recovery = (ROOT / ".github/workflows/recover_github_release.yml").read_text()
        runbook = (ROOT / "docs/ops/release.md").read_text()
        dispatch = "gh workflow run recover_github_release.yml --ref main"
        self.assertEqual(runbook.count(dispatch), 1)
        invocation = runbook.split(dispatch)[1].split("```")[0]
        self.assertIn("#approved-recovery-inputs", runbook)
        self.assertIn("recoveryArtifact({", recovery)
        self.assertIn("ref: ${{ github.sha }}", recovery)
        self.assertIn("ref: ${{ inputs.release_tag }}", recovery)
        self.assertIn("path: release-source", recovery)
        self.assertIn("cwd: 'release-source'", recovery)
        self.assertEqual(recovery.count("ARTIFACT_ID: ${{ steps.source.outputs.artifact_id }}"), 2)
        self.assertIn("artifactId: process.env.ARTIFACT_ID,", recovery)
        self.assertIn("SOURCE_RUN_ID: ${{ inputs.source_run_id }}", recovery)
        self.assertIn("actions/artifacts/$ARTIFACT_ID/zip", recovery)
        self.assertIn('test "$GITHUB_RUN_ATTEMPT" = 1', recovery)
        self.assertIn('test "$GITHUB_SHA" = "$EXPECTED_MAIN_SHA"', recovery)
        self.assertIn('test "$GITHUB_REF" = refs/heads/main', recovery)
        self.assertEqual(recovery.count("const approval = recoveryApproval(process.env);"), 2)
        self.assertEqual(recovery.count("runId: process.env.SOURCE_RUN_ID, approval,"), 2)
        self.assertIn("dist: 'retained-dist', approval,", recovery)
        for field in ("main_sha", "source_sha", "draft_id", "notes_sha256", "archive_sha256", "payload_sha256"):
            key = "expected_" + field
            self.assertIn("-f " + key + "=", invocation)
            self.assertIn(key.upper() + ": $" + "{{ inputs." + key + " }}", recovery)
            self.assertRegex(recovery, rf"(?m)^      {key}:\n        description: [^\n]+\n        required: true$")
        self.assertLess(recovery.index('test "$GITHUB_SHA"'), recovery.index("actions/checkout@"))
        self.assertLess(recovery.index('retained-dist "$EXPECTED_ARCHIVE_SHA256"'), recovery.index("gh attestation verify"))
        self.assertLess(recovery.index("gh attestation verify"), recovery.index("await finalize({"))
        self.assertIn("gh attestation verify", recovery)
        self.assertIn("attestations: read", recovery)
        self.assertNotIn("attestations: write", recovery)
        self.assertIn('--source-ref "refs/tags/$RELEASE_TAG"', recovery)
        self.assertIn('--source-digest "$SOURCE_SHA"', recovery)
        self.assertIn("--deny-self-hosted-runners", recovery)
        self.assertIn("--cert-identity ", recovery)
        self.assertNotIn("--signer-workflow ", recovery)
        self.assertNotIn("--signer-repo ", recovery)
        self.assertNotIn("--cert-identity-regex ", recovery)
        self.assertIn("group: release-wheels-${{ inputs.release_tag }}", recovery)
        for forbidden in [
            "cargo ", "maturin ", "generate_repo_manifest", "sbom-action",
            "gh-action-sigstore-python", "attest-build-provenance",
            "pypi-publish", "id-token: write",
        ]:
            self.assertNotIn(forbidden, recovery)

    def test_recovery_verifies_every_wheel_and_stops_on_listing_failure(self) -> None:
        workflow = (ROOT / ".github/workflows/recover_github_release.yml").read_text()
        step = workflow.split("- name: Verify original exact-tag wheel provenance\n", 1)[1]
        script = textwrap.dedent(step.split("        run: |\n", 1)[1].split("\n      - name:", 1)[0])
        prefix = """
        gh() {
          test "$1 $2" = "attestation verify"
          printf '%s\\n' "$3"
          test "$3" != "$FAIL"
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp, "retained-dist", "nested")
            dest.mkdir(parents=True)

            def execute(extra="", fail=""):
                return subprocess.run(
                    ["bash", "-c", textwrap.dedent(prefix) + extra + "\n" + script],
                    cwd=tmp, capture_output=True, text=True, check=False,
                    env={"PATH": os.defpath, "TMPDIR": tmp, "FAIL": fail, "RELEASE_TAG": "v1.2.3",
                         "GITHUB_REPOSITORY": "example/project", "SOURCE_SHA": "a" * 40},
                )

            self.assertNotEqual(execute().returncode, 0)
            for name in ("linux.whl", "mac.whl", "win.whl"):
                (dest / name).touch()
            result = execute()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(sorted(result.stdout.splitlines()), sorted(str(p.relative_to(tmp)) for p in dest.iterdir()))
            self.assertNotEqual(execute(fail=result.stdout.splitlines()[1]).returncode, 0)
            partial = execute('find() { command find "$@"; return 86; }')
            self.assertEqual(partial.returncode, 86)
            self.assertEqual(partial.stdout, "")
            (dest / "unexpected.whl").touch()
            self.assertNotEqual(execute().returncode, 0)

    def test_recovery_checks_all_ten_bundles_before_publication(self) -> None:
        workflow = (ROOT / ".github/workflows/recover_github_release.yml").read_text()
        check = workflow.index("scripts/unpack_release_payload.py verify-signatures")
        self.assertLess(workflow.index("gh attestation verify"), check)
        self.assertLess(check, workflow.index("await finalize({"))
        self.assertIn('verify-signatures retained-dist "$GITHUB_REPOSITORY" "$RELEASE_TAG"', workflow)
        verify = runpy.run_path(str(ROOT / "scripts/unpack_release_payload.py"))["verify_signatures"]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            files = [dest / f"payload-{i}" for i in range(10)]
            for path in files:
                path.write_bytes(b"fixture")
                path.with_name(path.name + ".sigstore.json").write_bytes(b"bundle")
            check_signature = mock.Mock()
            with mock.patch.object(runpy, "run_path", return_value={"run_sigstore_verify": check_signature}):
                verify(dest, "owner/repo", "v1.2.3")
                self.assertEqual(check_signature.call_args_list, [
                    mock.call(path, "owner/repo", "v1.2.3") for path in files
                ])
                check_signature.side_effect = SystemExit("signature rejected")
                with self.assertRaisesRegex(SystemExit, "signature rejected"):
                    verify(dest, "owner/repo", "v1.2.3")
                (dest / "payload-9.sigstore.json").unlink()
                with self.assertRaisesRegex(ValueError, "ten"):
                    verify(dest, "owner/repo", "v1.2.3")

    def test_recovery_checks_original_archive_before_writing_payload(self) -> None:
        unpack = runpy.run_path(str(ROOT / "scripts/unpack_release_payload.py"))["unpack"]
        with tempfile.TemporaryDirectory() as tmp:
            archive, output = Path(tmp, "original.zip"), Path(tmp, "recovered")

            def fixture(names):
                with zipfile.ZipFile(archive, "w") as payload:
                    for name in names:
                        payload.writestr(name, b"example")
                return hashlib.sha256(archive.read_bytes()).hexdigest()

            names = ["wheels/linux.whl", "wheels/mac.whl", "wheels/win.whl", "wheels.sha256"]
            for invalid in [names[1:], names + ["../other"], names + ["WHEELS.SHA256"]]:
                with self.assertRaises(ValueError):
                    unpack(archive, output, fixture(invalid))
                self.assertFalse(output.exists())
            expected = fixture(names)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                unpack(archive, output, "0" * 64)
            self.assertFalse(output.exists())
            unpack(archive, output, expected)
            for name in names:
                self.assertEqual((output / name).read_bytes(), b"example")
            with self.assertRaises(FileExistsError):
                unpack(archive, output, expected)

    def test_release_stages_verified_draft_before_publishing(self) -> None:
        workflow = (ROOT / ".github/workflows/release_wheels.yml").read_text()
        self.assertNotIn("softprops/action-gh-release", workflow)
        self.assertNotIn("overwrite_files", workflow)
        self.assertIn("cancel-in-progress: false", workflow)
        self.assertIn("inputs.release_tag || github.ref_name", workflow)
        self.assertIn("await preflight({ github, repo: context.repo", workflow)
        self.assertIn("await finalize({", workflow)
        self.assertIn("execFileSync('git', ['rev-parse', 'HEAD']", workflow)
        self.assertIn("actions/github-script@v8", workflow)
        attach = workflow.partition("\n  attach:\n")[2]
        self.assertIn("pattern: wheels-*", attach)
        self.assertIn("name: signed-release-payload-", workflow)
        self.assertLess(
            workflow.index("Retain exact signed payload before publication"),
            workflow.index("Attach verified draft assets and publish last"),
        )
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertIn("node --test tests/test_finalize_github_release.cjs", ci)
        runbook = (ROOT / "docs/ops/release.md").read_text()
        self.assertIn('--verify-tag --draft', runbook)
        self.assertIn("Do not publish an empty release", runbook)

    def test_release_docs_match_active_package_version(self) -> None:
        metadata = (ROOT / "bindings/st-py/pyproject.toml").read_text(encoding="utf-8")
        version = re.search(r'^version = "([^"]+)"$', metadata, re.MULTILINE).group(1)
        for path in ["docs/ops/release.md"]:
            with self.subTest(path=path):
                text = (ROOT / path).read_text(encoding="utf-8")
                versions = re.findall(r"\b(?:VERSION=|release_tag=v)(\d+\.\d+\.\d+)", text)
                self.assertTrue(versions)
                self.assertEqual(set(versions), {version})
        runbook = (ROOT / "docs/ops/release.md").read_text(encoding="utf-8")
        self.assertIn(f"Expected pre-publish shape for `{version}`", runbook)
        self.assertIn("--no-clipboard", runbook)
        package_readme = (ROOT / "bindings/st-py/README.md").read_text(encoding="utf-8")
        self.assertIn(f"Version {version}", package_readme)
        changelog = (ROOT / "bindings/st-py/CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn(f"## {version}\n", changelog)

    def test_wheel_smoke_includes_native_layer_norm_learning(self) -> None:
        smoke = (ROOT / "tools/smoke_autograd.py").read_text(encoding="utf-8")
        self.assertIn('example.with_name("autograd_layer_norm.py")', smoke)
        self.assertIn('runpy.run_path(str(layer_norm))["run"]()', smoke)
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("test_layer_norm_autograd.py", ci)
        self.assertIn("--test layer_norm_autograd", ci)
        self.assertIn("node bindings/st-wasm/tests/layer_norm_autograd.cjs", ci)

    def test_native_weight_loading_is_gated_without_foreign_ml(self) -> None:
        for filename in ("ci.yml", "release_wheels.yml"):
            workflow = (ROOT / ".github/workflows" / filename).read_text(encoding="utf-8")
            self.assertIn("bindings/st-py/tests/test_native_weights.py -v", workflow)
            self.assertIn("bindings/st-py/tests/test_native_causal_lm.py -v", workflow)
            self.assertIn("bindings/st-py/tests/test_native_causal_lm_evaluation.py -v", workflow)
            self.assertIn("bindings/st-py/examples/native_weights_geometry.py", workflow)
        test = (ROOT / "bindings/st-py/tests/test_native_weights.py").read_text(encoding="utf-8")
        self.assertIn("NoForeignML()", test)
        self.assertIn('"safetensors"', test)
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("bindings/st-py/tests/test_native_weights_parity.py", ci)
        self.assertIn("bindings/st-py/tests/test_native_causal_lm_parity.py", ci)
        self.assertIn("bindings/st-py/tests/test_native_causal_lm_learning_parity.py", ci)
        self.assertIn("bindings/st-py/tests/test_native_causal_lm_evaluation_parity.py", ci)
        self.assertIn("python -I -B tests/test_native_gpt2_probe.py", ci)
        self.assertIn("python -I -B tests/test_native_gpt2_learning_probe.py", ci)

    def test_official_actions_use_node24_generation(self) -> None:
        workflow_dir = ROOT / ".github" / "workflows"
        workflow_text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in sorted(workflow_dir.glob("*.yml"))
        )

        self.assertNotIn("actions/checkout@v4", workflow_text)
        self.assertNotIn("actions/upload-artifact@v4", workflow_text)
        self.assertNotIn("actions/download-artifact@v4", workflow_text)
        self.assertNotIn("actions/cache@v4", workflow_text)
        self.assertNotIn("actions/setup-go@v5", workflow_text)
        self.assertIn("actions/checkout@v5", workflow_text)
        self.assertIn("actions/upload-artifact@v7", workflow_text)
        self.assertIn("actions/download-artifact@v7", workflow_text)
        self.assertIn("actions/cache@v5", workflow_text)
        self.assertIn("actions/setup-go@v6", workflow_text)

    def test_native_readout_and_evaluation_gate_each_installed_wheel_and_python_floor(self) -> None:
        scripts = ("bindings/st-py/tests/test_native_geometry_adamw.py -v",
                   "bindings/st-py/tests/test_native_causal_lm_readout.py -v",
                   "bindings/st-py/tests/test_native_causal_lm_evaluation.py -v")
        floor_step = "      - name: Verify installed wheel on CPython 3.8 (Linux)\n"
        for filename in ("ci.yml", "wheels.yml", "release_wheels.yml"):
            with self.subTest(workflow=filename):
                workflow = (ROOT / ".github/workflows" / filename).read_text(encoding="utf-8")
                normal, floor = workflow.split(floor_step, 1)
                floor = floor.split("\n      - ", 1)[0]
                prefix = "" if filename == "ci.yml" else "../../"
                for script in scripts:
                    self.assertIn("python -I -B " + prefix + script, normal)
                    self.assertIn("python -I -B " + script, floor)
                    if filename != "ci.yml":
                        final_upload = next(step for step in workflow.split("\n      - ")
                                            if "uses: actions/upload-artifact@" in step
                                            and re.search(r"name: wheels?-\$", step))
                        self.assertLess(workflow.index("python -I -B " + script), workflow.index(final_upload))
                self.assertIn("pip install --no-deps --force-reinstall", floor)
                self.assertNotIn("continue-on-error", floor)

    def test_ci_python_floor_covers_release_wheel_tests(self) -> None:
        def commands(filename):
            workflow = (ROOT / ".github/workflows" / filename).read_text(encoding="utf-8")
            marker = "      - name: Verify installed wheel on CPython 3.8 (Linux)\n"
            self.assertEqual(workflow.count(marker), 1)
            step = workflow.split(marker)[1].split("\n      - ", 1)[0]
            self.assertNotIn("continue-on-error", step)
            commands = [line.strip() for line in step.splitlines()]
            self.assertEqual(commands.count("python -I tools/smoke_learning_stack.py"), 1)
            tests = [line.strip() for line in step.splitlines()
                     if line.strip().startswith("python -I -B bindings/st-py/tests/")]
            self.assertEqual(len(tests), len(set(tests)), filename)
            return set(tests)

        release = commands("release_wheels.yml")
        self.assertIn("python -I -B bindings/st-py/tests/test_native_causal_lm_training.py -v", release)
        self.assertLessEqual(release, commands("ci.yml"))

    def test_native_layer_learning_is_gated_without_foreign_ml_or_stubs(self) -> None:
        script = "bindings/st-py/tests/test_nn_native_learning.py -v"
        for filename in ("ci.yml", "wheels.yml", "release_wheels.yml"):
            workflow = (ROOT / ".github/workflows" / filename).read_text(encoding="utf-8")
            normal, floor = workflow.split("      - name: Verify installed wheel on CPython 3.8 (Linux)\n", 1)
            floor = floor.split("\n      - ", 1)[0]
            prefix = "" if filename == "ci.yml" else "../../"
            with self.subTest(workflow=filename):
                self.assertIn("python -I -B " + prefix + script, normal)
                self.assertIn("python -I -B " + script, floor)
        smoke = (ROOT / "bindings/st-py/tests/test_nn_native_learning.py").read_text(encoding="utf-8")
        self.assertIn("sys.meta_path.insert(0, NativeOnly())", smoke)
        self.assertIn('"torch", "transformers", "peft", "accelerate", "numpy", "safetensors"', smoke)
        legacy = (ROOT / "bindings/st-py/tests/test_nn_linear_sequential.py").read_text(encoding="utf-8")
        self.assertNotIn("_ensure_torch_stub", legacy)

    def test_manual_and_official_smokes_identify_external_gradient_basis(self) -> None:
        for filename in ("wheels.yml", "release_wheels.yml"):
            with self.subTest(workflow=filename):
                workflow = (ROOT / ".github/workflows" / filename).read_text(encoding="utf-8")
                invocation = workflow.split("partial_loss = trainer.step_partial(", 1)[1].split(")", 1)[0]
                self.assertIn('gradient_basis="spiraltorch.release.smoke.control.v1"', invocation)

    def test_native_repetition_is_gated_with_forbidden_imports_and_optional_reference(self) -> None:
        script = "bindings/st-py/tests/test_native_causal_lm_repetition.py -v"
        for filename in ("ci.yml", "wheels.yml", "release_wheels.yml"):
            workflow = (ROOT / ".github/workflows" / filename).read_text()
            normal, floor = workflow.split("      - name: Verify installed wheel on CPython 3.8 (Linux)\n", 1)
            prefix = "" if filename == "ci.yml" else "../../"
            self.assertIn("python -I -B " + prefix + script, normal)
            self.assertIn("python -I -B " + script, floor)
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertIn("bindings/st-py/tests/test_native_causal_lm_repetition_parity.py", ci)
        test = (ROOT / "bindings/st-py/tests/test_native_causal_lm_repetition.py").read_text()
        self.assertIn("NoForeignML()", test)

    def test_release_payload_must_use_the_first_reviewed_main_dispatch(self) -> None:
        workflow = (ROOT / ".github/workflows/publish_pypi_from_release.yml").read_text()
        step = workflow.split("      - name: Validate PyPI publish method\n", 1)[1].split("\n      - ", 1)[0]
        script = textwrap.dedent(step.split("        run: |\n", 1)[1])
        env = dict(os.environ, GITHUB_REF="refs/heads/main", GITHUB_SHA="a" * 40, GITHUB_RUN_ATTEMPT="1",
                   EXPECTED_MAIN_SHA="a" * 40, EXPECTED_WHEEL_SET="b" * 64, RELEASE_TAG="v0.4.34", EXPECTED_WHEELS="3",
                   PUBLISH_METHOD="dry-run", GITHUB_REPOSITORY="test/repo")
        for extra in ({}, {"PUBLISH_METHOD": "token"}, {"PUBLISH_METHOD": "trusted"},
                      {"EXPECTED_MAIN_SHA": "b" * 40}, {"GITHUB_REF": "refs/tags/main"},
                      {"GITHUB_REF": "refs/heads/another"}, {"GITHUB_RUN_ATTEMPT": "2"},
                      {"EXPECTED_WHEELS": "2"}, {"RELEASE_TAG": "--help"}, {"PUBLISH_METHOD": "other"}):
            with self.subTest(extra=extra):
                result = subprocess.run(["bash", "-c", script], env={**env, **extra},
                                        text=True, capture_output=True, timeout=5)
                self.assertEqual(result.returncode == 0, not extra or extra.get("PUBLISH_METHOD") in ("token", "trusted"))

    def test_both_release_routes_isolate_upload_authority(self) -> None:
        for filename, gate, method in (("publish_pypi_from_release.yml", "publish", "publish_method"),
                                       ("release_wheels.yml", "pypi", "pypi_publish_method")):
            with self.subTest(filename=filename):
                workflow = (ROOT / ".github/workflows" / filename).read_text()
                jobs = re.split(r"(?m)^  ([a-z_]+):\n", workflow.split("\njobs:\n", 1)[1])
                parts = dict(zip(jobs[1::2], jobs[2::2]))
                preflight = parts[gate]
                self.assertIn("contents: read", preflight)
                self.assertNotIn("id-token:", preflight)
                self.assertNotIn("secrets.", preflight)
                self.assertNotIn("environment:", preflight)
                self.assertNotIn("continue-on-error", preflight)
                self.assertIn("--require-unused", preflight)
                self.assertIn("--github-output", preflight)
                self.assertIn("python scripts/publish_pypi_wheels.py", preflight)
                self.assertIn("github.ref == 'refs/heads/main'", workflow)
                self.assertIn("group: publish-pypi-${{ inputs.release_tag }}", workflow)
                for mode in ("token", "trusted"):
                    job = parts[f"pypi_{mode}"]
                    self.assertIn(f"needs: {gate}\n", job)
                    self.assertIn(f"if: inputs.{method} == '{mode}'", job)
                    self.assertIn("github.ref == 'refs/heads/main'", job)
                    self.assertIn("github.run_attempt == 1", job)
                    self.assertIn("environment: pypi", job)
                    self.assertIn("skip-existing: false", job)
                    self.assertNotIn("continue-on-error", job)
                    self.assertNotIn("checkout@", job)
                    self.assertNotIn("pip install", job)
                    self.assertEqual("id-token: write" in job, mode == "trusted")
                    self.assertEqual("secrets.PYPI_API_TOKEN" in job, mode == "token")
                    self.assertLess(job.index("restore_pypi"), job.index("pypa/gh-action-pypi-publish@"))
                self.assertEqual(workflow.count("pypa/gh-action-pypi-publish@"), 2)
                self.assertIn(f"needs.{gate}.outputs.wheel_set", parts["pypi_token"])
                self.assertIn("== 404", parts["pypi_token"])
                verify = parts["verify" if gate == "publish" else "verify_pypi"]
                for mode in ("token", "trusted"):
                    self.assertIn(f"needs.pypi_{mode}.result == 'success'", verify)

    def test_recheck_refuses_ambiguous_project_even_when_version_returns_404(self) -> None:
        files = [{"filename": "spiraltorch-0.4.33-a.whl"}]
        target = [{"filename": "spiraltorch-0.4.34-b.whl"}]
        index = dict(info=dict(name="spiraltorch", version="0.4.33"), urls=files, releases={"0.4.33": files})
        scripts = []
        for filename in ("publish_pypi_from_release.yml", "release_wheels.yml"):
            workflow = (ROOT / ".github/workflows" / filename).read_text()
            step = workflow.split("      - &restore_pypi\n")[1].split("\n      - ", 1)[0]
            self.assertIn('[[ "$status" == 404 ]] || exit 1', step)
            before_download = textwrap.dedent(step.split("        run: |\n", 1)[1].split("          gh release view", 1)[0])
            command = 'gh() { echo "$GITHUB_SHA"; return 26; }\n' + before_download
            result = subprocess.run(["bash", "-c", command], env=dict(GITHUB_SHA="a" * 40, GITHUB_REPOSITORY="test/repo"),
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 26, result.stderr)
            scripts.append(step.split("""jq -se --arg v "$version" '""", 1)[1].split("'", 1)[0])
        self.assertEqual(*scripts)
        for payload, expected in (
            (index, True),
            (dict(index, info=dict(index["info"], version="0.4.34"), urls=target), False),
            (dict(index, urls=target), False),
            (dict(index, releases={"0.4.33": files, "0.4.34": []}), False),
            (dict(index, releases={"0.4.33": files, "0.4.31": target}), False),
            (dict(index, releases={"0.4.33": files * 2}, urls=files * 2), False),
        ):
            with self.subTest(payload=payload):
                result = subprocess.run(["jq", "-se", "--arg", "v", "0.4.34", scripts[0]],
                                        input=json.dumps(payload), text=True, capture_output=True)
                self.assertEqual(result.returncode == 0, expected, result.stderr)

    def test_existing_release_upload_requires_operator_pins_before_checkout(self) -> None:
        workflow = (ROOT / ".github/workflows/publish_pypi_from_release.yml").read_text()
        start = workflow.index("      - name: Validate PyPI publish method")
        check = textwrap.dedent(workflow[start:].split("        run: |\n", 1)[1].split("\n      - uses:", 1)[0])
        self.assertIn("EXPECTED_WHEEL_SET: ${{ inputs.expected_wheel_set }}", workflow)
        self.assertIn('test "$actual" = "$EXPECTED_WHEEL_SET"', workflow)
        self.assertIn('guard+=(--expected-wheel-set "$EXPECTED_WHEEL_SET")', workflow)
        for method in ("token", "trusted", "dry-run"):
            for sha, wheels, real in (("a" * 40, "b" * 64, True), ("a" * 40, "", False),
                                      ("", "b" * 64, False), ("", "", False)):
                env = dict(GITHUB_REF="refs/heads/main", GITHUB_RUN_ATTEMPT="1", GITHUB_SHA="a" * 40,
                           EXPECTED_MAIN_SHA=sha, EXPECTED_WHEEL_SET=wheels, EXPECTED_WHEELS="3",
                           RELEASE_TAG="v0.4.34", GITHUB_REPOSITORY="test/repo", PUBLISH_METHOD=method)
                with self.subTest(method=method, sha=sha, wheels=wheels):
                    result = subprocess.run(["bash", "-c", check], env=env, text=True, capture_output=True)
                    self.assertEqual(result.returncode == 0, real or method == "dry-run", result.stderr)

    def test_partial_index_guard_precedes_both_real_uploads(self) -> None:
        workflow = (ROOT / ".github/workflows/publish_pypi_from_release.yml").read_text()
        start = workflow.index("python scripts/publish_pypi_wheels.py")
        step = workflow[workflow.rindex("      - name:", 0, start):workflow.index("      - name:", start)]
        self.assertIn("--dry-run", step)
        self.assertIn("--token-source none", step)
        self.assertIn("guard=(--require-unused)", step)
        self.assertIn("if [[ \"$PUBLISH_METHOD\" == 'dry-run' ]]; then", step)
        self.assertIn('"${guard[@]}"', step)
        self.assertEqual(workflow.count("skip-existing: false"), 2)
        self.assertIn("group: publish-pypi-${{ inputs.release_tag }}", workflow)
        self.assertIn("cancel-in-progress: false", workflow)
        guard_end = workflow.index("      - name:", start)
        token_start = workflow.index("      - name: Publish to PyPI (token)")
        self.assertNotIn("secrets.PYPI_API_TOKEN", workflow[:guard_end])
        presence = workflow[guard_end:token_start]
        self.assertIn("HAS_PYPI_TOKEN: ${{ secrets.PYPI_API_TOKEN != '' }}", presence)
        self.assertIn("if: inputs.publish_method == 'token'", presence)
        self.assertIn('if [ "$HAS_PYPI_TOKEN" != "true" ]; then', presence)
        self.assertEqual(workflow.count("secrets.PYPI_API_TOKEN"), 2)
        self.assertIn("password: ${{ secrets.PYPI_API_TOKEN }}", workflow)
        self.assertNotIn("--skip-existing", step)
        self.assertNotIn("if:", step)
        self.assertNotIn("continue-on-error", step)
        for mode in ("token", "trusted publishing"):
            self.assertLess(start, workflow.index(f"Publish to PyPI ({mode})"))

    def test_publish_from_release_has_safe_dry_run_mode(self) -> None:
        workflow = (
            ROOT / ".github" / "workflows" / "publish_pypi_from_release.yml"
        ).read_text(encoding="utf-8")

        self.assertNotIn("actions/setup-python@v5", workflow)
        self.assertIn("actions/setup-python@v6", workflow)
        self.assertIn('python-version: "3.12"', workflow)
        self.assertIn("- dry-run", workflow)
        self.assertIn('default: "dry-run"', workflow)
        self.assertIn("publish_method=dry-run selected", workflow)
        self.assertIn("Dry-run completed without uploading to PyPI.", workflow)
        self.assertIn("if: inputs.publish_method == 'dry-run'", workflow)
        self.assertIn("if: inputs.publish_method != 'dry-run'", workflow)
        self.assertIn("--dist release-dist", workflow)

    def test_publish_from_release_uses_canonical_wheel_payload_gate(self) -> None:
        workflow = (
            ROOT / ".github" / "workflows" / "publish_pypi_from_release.yml"
        ).read_text(encoding="utf-8")

        self.assertIn(
            "from scripts.publish_pypi_wheels import validate_wheel_metadata",
            workflow,
        )
        self.assertIn("validate_wheel_metadata(wheels, expected)", workflow)
        self.assertNotIn("required_payloads = {", workflow)

    def test_release_wheels_smoke_hf_clis_and_gate_direct_publish(self) -> None:
        workflow = (ROOT / ".github" / "workflows" / "release_wheels.yml").read_text(
            encoding="utf-8"
        )

        self.assertIn("python -P ../../tools/smoke_hf_console_scripts.py", workflow)
        self.assertIn(
            "python -P ../../tools/smoke_zspace_runtime_protocols.py",
            workflow,
        )
        self.assertIn(
            "from scripts.publish_pypi_wheels import validate_wheel_metadata",
            workflow,
        )
        self.assertIn("validate_wheel_metadata(wheels, expected)", workflow)

    def test_all_wheel_builds_smoke_rust_owned_zspace_protocols(self) -> None:
        for workflow_name in ["wheels.yml", "release_wheels.yml"]:
            with self.subTest(workflow=workflow_name):
                workflow = (ROOT / ".github" / "workflows" / workflow_name).read_text(
                    encoding="utf-8"
                )
                self.assertIn(
                    "python -P ../../tools/smoke_zspace_runtime_protocols.py",
                    workflow,
                )

    def test_pypi_publish_verification_requires_latest_release(self) -> None:
        publish_from_release = (
            ROOT / ".github" / "workflows" / "publish_pypi_from_release.yml"
        ).read_text(encoding="utf-8")
        release_wheels = (
            ROOT / ".github" / "workflows" / "release_wheels.yml"
        ).read_text(encoding="utf-8")

        verification = (
            ROOT / ".github" / "workflows" / "verify_pypi_release.yml"
        ).read_text(encoding="utf-8")
        self.assertIn("require_latest: true", publish_from_release)
        self.assertIn("needs: publish", publish_from_release)
        self.assertIn(
            "uses: ./.github/workflows/verify_pypi_release.yml", publish_from_release
        )
        self.assertIn("--require-latest", verification)
        self.assertIn("--require-latest", release_wheels)
        self.assertIn("--require-simple-index", verification)
        self.assertIn("--require-simple-index", release_wheels)
        self.assertIn("--index-url https://pypi.org/simple", verification)

    def test_pypi_verification_can_be_repeated_without_upload_authority(self) -> None:
        workflow = (
            ROOT / ".github" / "workflows" / "verify_pypi_release.yml"
        ).read_text(encoding="utf-8")
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("workflow_call:", workflow)
        self.assertIn("contents: read", workflow)
        self.assertIn("timeout-minutes: 10", workflow)
        self.assertIn("persist-credentials: false", workflow)
        job_env = workflow.partition("    env:\n")[2].partition("    steps:\n")[0]
        self.assertTrue(job_env)
        self.assertNotIn("${{ runner.", job_env)
        self.assertEqual(
            workflow.count("          PYPI_REQUIREMENTS: ${{ runner.temp }}"), 2
        )
        for upload_authority in [
            "secrets.",
            "secrets:",
            "environment:",
            "id-token: write",
            "twine",
            "pypi-publish@",
            "gh release upload",
        ]:
            with self.subTest(authority=upload_authority):
                self.assertNotIn(upload_authority, workflow)
        self.assertIn('--pip-requirements "$PYPI_REQUIREMENTS"', workflow)
        self.assertIn('--requirement "$PYPI_REQUIREMENTS"', workflow)
        self.assertIn("--require-hashes", workflow)
        self.assertIn("--no-deps", workflow)
        self.assertIn("target in Path(st.__file__).resolve().parents", workflow)
        self.assertIn("assert st._rs is not None", workflow)
        self.assertIn("target in Path(st._rs.__file__).resolve().parents", workflow)
        self.assertNotIn("|| true", workflow)

    def test_all_wheels_execute_nonlinear_training_before_upload(self) -> None:
        for name in ["wheels.yml", "release_wheels.yml"]:
            workflow = (ROOT / ".github" / "workflows" / name).read_text(
                encoding="utf-8"
            )
            self.assertIn("python -I ../../tools/smoke_autograd.py", workflow)
        ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("test_autograd_nonlinear.py", ci)
        self.assertIn("python -I tools/smoke_autograd.py", ci)
        self.assertIn("--test autograd_nonlinear", ci)

    def test_release_verifier_uses_isolated_python_and_quoted_arguments(self) -> None:
        workflow = (ROOT / ".github" / "workflows" / "verify-release.yml").read_text(
            encoding="utf-8"
        )

        self.assertIn('PYTHONNOUSERSITE: "1"', workflow)
        self.assertIn('python-version: "3.12"', workflow)
        self.assertIn('ARGS=(--repo "${REPOSITORY}")', workflow)
        self.assertIn('ARGS+=(--tag "${RELEASE_TAG}")', workflow)
        self.assertIn(
            'python scripts/security/verify_release.py "${ARGS[@]}"', workflow
        )
        self.assertNotIn("TAG_ARG=", workflow)


if __name__ == "__main__":
    unittest.main()
