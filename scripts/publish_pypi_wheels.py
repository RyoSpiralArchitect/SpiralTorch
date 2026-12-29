#!/usr/bin/env python3
"""Safely publish SpiralTorch wheel artifacts to PyPI.

The helper is intentionally conservative: it never prints the PyPI token,
validates wheel metadata before upload, checks the current PyPI release state,
and can run as a dry-run while waiting for credentials.
"""
from __future__ import annotations

import argparse
from email.parser import Parser
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Iterable, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pypi_release_index import confirm_version_absent, exact_wheel_digests as index_digests, local_wheels, version_files

UPLOAD_URL = "https://upload.pypi.org/legacy/"

PACKAGE = "spiraltorch"
PYPI_JSON_URL = f"https://pypi.org/pypi/{PACKAGE}/json"
ROOT = Path(__file__).resolve().parents[1]
HF_CLI_PAYLOAD_MANIFEST = (
    ROOT / "bindings" / "st-py" / "spiraltorch" / "hf_cli_payloads.json"
)


def required_hf_cli_wheel_payloads() -> tuple[str, ...]:
    payload = json.loads(HF_CLI_PAYLOAD_MANIFEST.read_text(encoding="utf-8"))
    if payload.get("schema") != "spiraltorch.hf_cli_payloads.v1":
        raise RuntimeError("unsupported SpiralTorch HF CLI payload manifest")
    required = payload.get("required_payloads")
    if not isinstance(required, list) or any(
        not isinstance(value, str) or not value for value in required
    ):
        raise RuntimeError("SpiralTorch HF CLI payload manifest is malformed")
    return tuple(f"examples/{value}" for value in required)


REQUIRED_WHEEL_PAYLOADS = (
    "spiraltorch/__init__.pyi",
    "spiraltorch/hf_cli_payloads.json",
    "spiraltorch/py.typed",
    "spiraltorch/spiralk.pyi",
    *required_hf_cli_wheel_payloads(),
)


class PublishError(RuntimeError):
    """Raised for user-actionable release publishing failures."""


def log(message: str) -> None:
    print(message, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, required=True, help="Directory containing wheel artifacts.")
    parser.add_argument("--expected-wheel-set", help="Digest computed independently from the approved release wheels.")
    parser.add_argument(
        "--expected-version",
        help="Require every discovered wheel to use this exact package version.",
    )
    parser.add_argument(
        "--token-source",
        choices=("clipboard", "env", "prompt", "none"),
        default="clipboard",
        help=(
            "Where to read the PyPI API token from before upload. "
            "Use prompt when pbpaste is not visible from this shell. Default: clipboard via pbpaste."
        ),
    )
    parser.add_argument(
        "--token-env",
        default="PYPI_API_TOKEN",
        help="Environment variable used when --token-source=env. Default: PYPI_API_TOKEN.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate wheels and report PyPI/token readiness without uploading.",
    )
    parser.add_argument(
        "--github-output",
        type=Path,
        help="Emit the verified wheel set digest for an unused release in an Actions preflight.",
    )
    parser.add_argument(
        "--require-unused",
        action="store_true",
        help="Fail the preflight on any existing release, even in a dry-run.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Verify an already complete, byte-identical release instead of uploading again.",
    )
    parser.add_argument(
        "--repository-url",
        help="Only the production PyPI endpoint is supported; digest checks use the same index.",
    )
    parser.add_argument(
        "--github-release-tag",
        help=(
            "Optional GitHub Release tag whose wheels.sha256 must exactly match "
            "the local wheel set before upload."
        ),
    )
    parser.add_argument(
        "--github-release-repo",
        default=os.environ.get("GITHUB_REPOSITORY", "RyoSpiralArchitect/SpiralTorch"),
        help=(
            "Repository slug used with --github-release-tag. "
            "Defaults to $GITHUB_REPOSITORY or RyoSpiralArchitect/SpiralTorch."
        ),
    )
    parser.add_argument(
        "--github-token-env",
        default="GITHUB_TOKEN",
        help="Optional environment variable for authenticated release asset download. Default: GITHUB_TOKEN.",
    )
    parser.add_argument(
        "--no-smoke",
        action="store_true",
        help="Skip the post-upload pip install/import smoke test.",
    )
    parser.add_argument(
        "--verify-timeout",
        type=float,
        default=180.0,
        help="Seconds to wait for PyPI JSON to expose the uploaded files. Default: 180.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used for twine and smoke tests. Default: current interpreter.",
    )
    return parser.parse_args()


def run(
    args: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    log("+ " + " ".join(args))
    return subprocess.run(args, check=True, env=env, cwd=cwd, text=True)


def discover_wheels(dist: Path) -> list[Path]:
    try:
        wheels = local_wheels(dist, PACKAGE)
    except ValueError as exc:
        raise PublishError(str(exc)) from exc
    if len(wheels) != 3:
        raise PublishError(f"Expected three distinct top-level {PACKAGE} wheels in a clean directory")
    return wheels


def wheel_version(path: Path) -> str:
    parts = path.name.split("-")
    if len(parts) < 2 or parts[0] != PACKAGE:
        raise PublishError(f"Unexpected wheel filename: {path.name}")
    return parts[1]


def validate_versions(wheels: Iterable[Path], expected: str | None) -> str:
    versions = {wheel_version(path) for path in wheels}
    if len(versions) != 1:
        raise PublishError(f"Wheel artifacts disagree on versions: {sorted(versions)}")
    version = versions.pop()
    if expected is not None and version != expected:
        raise PublishError(f"Wheel version {version} does not match --expected-version {expected}")
    return version


def twine_check(python: str, wheels: Sequence[Path]) -> None:
    run([python, "-m", "twine", "check", *(str(path) for path in wheels)])


def validate_wheel_metadata(wheels: Sequence[Path], expected_version: str) -> None:
    """Validate package metadata and required runtime payloads before upload."""

    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            names = set(archive.namelist())
            metadata_names = [
                name for name in names
                if name.endswith(".dist-info/METADATA")
            ]
            if len(metadata_names) != 1:
                raise PublishError(
                    f"{wheel.name}: expected one METADATA file, found {len(metadata_names)}"
                )
            missing_payloads = sorted(set(REQUIRED_WHEEL_PAYLOADS) - names)
            if missing_payloads:
                raise PublishError(
                    f"{wheel.name}: missing required wheel payloads: "
                    + ", ".join(missing_payloads)
                )
            metadata = Parser().parsestr(archive.read(metadata_names[0]).decode("utf-8"))

        actual_version = metadata.get("Version")
        if actual_version != expected_version:
            raise PublishError(
                f"{wheel.name}: expected version {expected_version}, found {actual_version}"
            )
        log(
            f"wheel_metadata=ok wheel={wheel.name} version={actual_version} "
            f"required_payloads={len(REQUIRED_WHEEL_PAYLOADS)}"
        )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_text(url: str, *, token: str | None = None) -> str:
    headers = {"Accept": "application/octet-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, headers=headers)
    try:
        with urlopen(request, timeout=30) as response:
            return response.read().decode("utf-8")
    except (HTTPError, URLError, TimeoutError, UnicodeDecodeError) as exc:
        raise PublishError(f"Unable to download release metadata from {url}") from exc


def parse_sha256_lines(text: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 2:
            raise PublishError(f"Malformed wheels.sha256 line: {line!r}")
        digest, name = parts
        if len(digest) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in digest):
            raise PublishError(f"Malformed sha256 digest for {name}: {digest}")
        if name in entries:
            raise PublishError(f"Duplicate wheels.sha256 entry for {name}")
        entries[name] = digest.lower()
    return entries


def verify_github_release_wheel_checksums(
    wheels: Sequence[Path],
    *,
    repo: str,
    tag: str,
    token_env: str,
) -> dict[str, str]:
    url = f"https://github.com/{repo}/releases/download/{tag}/wheels.sha256"
    token = os.environ.get(token_env) or None
    expected = parse_sha256_lines(download_text(url, token=token))
    local = {path.name: file_sha256(path) for path in wheels}

    expected_wheels = {name: digest for name, digest in expected.items() if name.endswith(".whl")}
    if not expected_wheels:
        raise PublishError(f"Release {tag} did not expose any wheel entries in wheels.sha256")

    missing = sorted(set(expected_wheels) - set(local))
    extra = sorted(set(local) - set(expected_wheels))
    mismatched = sorted(name for name in set(local) & set(expected_wheels) if local[name] != expected_wheels[name])

    if missing or extra or mismatched:
        details = {
            "missing": missing,
            "extra": extra,
            "mismatched": mismatched,
        }
        raise PublishError(
            f"Local wheels do not match GitHub Release {repo}@{tag} wheels.sha256: "
            + json.dumps(details, sort_keys=True)
        )

    log(f"github_release_wheel_checksums=ok repo={repo} tag={tag} wheels={len(local)}")
    return expected_wheels


def read_clipboard() -> str:
    try:
        return subprocess.check_output(["pbpaste"], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PublishError("Unable to read clipboard with pbpaste") from exc


def read_token(source: str, env_name: str) -> tuple[str, dict[str, object]]:
    raw = ""
    if source == "clipboard":
        raw = read_clipboard()
    elif source == "env":
        raw = os.environ.get(env_name, "")
    elif source == "prompt":
        raw = getpass.getpass("PyPI token for spiraltorch (hidden): ")

    token = raw.strip()
    metadata = {
        "source": source,
        "chars": len(token),
        "trimmed": token != raw,
        "starts_with_pypi": token.startswith("pypi-"),
        "is_ascii": all(ord(ch) < 128 for ch in token),
        "contains_whitespace": any(ch.isspace() for ch in token),
    }
    return token, metadata


def token_is_upload_ready(metadata: dict[str, object]) -> bool:
    return bool(metadata["starts_with_pypi"] and metadata["is_ascii"] and not metadata["contains_whitespace"])


def require_upload_token(token: str, metadata: dict[str, object]) -> None:
    if not token:
        raise PublishError(f"PyPI token is empty (source={metadata['source']})")
    if not token_is_upload_ready(metadata):
        raise PublishError(
            "PyPI token is not upload-ready: "
            f"starts_with_pypi={metadata['starts_with_pypi']} "
            f"is_ascii={metadata['is_ascii']} "
            f"contains_whitespace={metadata['contains_whitespace']} "
            f"chars={metadata['chars']}"
        )


def wheel_digests(wheels: Sequence[Path] | dict[str, str]) -> dict[str, str]:
    if isinstance(wheels, dict):
        return wheels
    return {path.name: file_sha256(path) for path in wheels}


def wheel_set_sha256(pinned: dict[str, str]) -> str:
    """Hash the exact LC_ALL=C sha256sum listing rechecked in the upload job."""
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._+-]*\.whl", name) for name in pinned):
        raise PublishError("Unsupported wheel name for Actions handoff")
    listing = "".join(f"{pinned[name]}  {name}\n" for name in sorted(pinned))
    return hashlib.sha256(listing.encode("ascii")).hexdigest()


def pypi_release_file_count(
    version: str, *, expected: Sequence[Path] | dict[str, str] | None = None, awaiting_visibility: bool = False
) -> int:
    try:
        with urlopen(PYPI_JSON_URL, timeout=20) as response:
            payload = json.load(response)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise PublishError(f"Unable to read PyPI JSON from {PYPI_JSON_URL}") from exc
    try:
        files = version_files(payload, PACKAGE, version)
        if files is None and not awaiting_visibility:
            confirm_version_absent(PACKAGE, version, opener=urlopen)
    except ValueError as exc:
        raise PublishError(str(exc)) from exc
    if files is None or (awaiting_visibility and not files):
        return 0
    if not files:
        raise PublishError(f"PyPI returned an empty or invalid file list for existing version {version}")
    if expected is not None:
        local = wheel_digests(expected)
        if sorted(local) != files or len(local) != len(expected):
            raise PublishError("PyPI project file set does not equal the local wheel set")
        for entries in [payload["releases"][version]] + (
            [payload.get("urls")] if payload.get("info", {}).get("version") == version else []
        ):
            if exact_wheel_digests(entries) != local:
                raise PublishError("PyPI project digests do not match the local wheel set")
    return len(files)


def exact_wheel_digests(entries: object) -> dict[str, str]:
    try:
        return index_digests(entries)
    except ValueError as exc:
        raise PublishError(str(exc)) from exc


def pypi_release_wheel_digests(version: str, *, exact: bool = False) -> dict[str, str]:
    url = f"https://pypi.org/pypi/{PACKAGE}/{version}/json"
    try:
        with urlopen(url, timeout=20) as response:
            payload = json.load(response)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise PublishError(f"Unable to read PyPI JSON from {url}") from exc

    urls = payload.get("urls") if isinstance(payload, dict) else None
    if exact:
        return exact_wheel_digests(urls)
    if not isinstance(urls, list):
        raise PublishError(f"PyPI JSON for {PACKAGE}=={version} did not include a urls list")

    wheels: dict[str, str] = {}
    for file_info in urls:
        if not isinstance(file_info, dict):
            continue
        filename = file_info.get("filename")
        if not isinstance(filename, str) or not filename.endswith(".whl"):
            continue
        digest = (file_info.get("digests") or {}).get("sha256")
        if not isinstance(digest, str):
            raise PublishError(f"PyPI file {filename} did not expose a sha256 digest")
        if filename in wheels:
            raise PublishError(f"Duplicate PyPI wheel entry for {filename}")
        wheels[filename] = digest.lower()
    return wheels


def verify_pypi_wheel_checksums(wheels: Sequence[Path] | dict[str, str], version: str) -> None:
    local = wheel_digests(wheels)
    pypi = pypi_release_wheel_digests(version, exact=True)

    missing = sorted(set(local) - set(pypi))
    extra = sorted(set(pypi) - set(local))
    mismatched = sorted(name for name in set(local) & set(pypi) if local[name] != pypi[name])
    if missing or extra or mismatched:
        details = {"missing": missing, "extra": extra, "mismatched": mismatched}
        raise PublishError(
            f"PyPI wheels for {PACKAGE}=={version} do not match local upload set: "
            + json.dumps(details, sort_keys=True)
        )

    log(f"pypi_wheel_checksums=ok version={version} wheels={len(local)}")


def wait_for_pypi_files(version: str, expected_at_least: int, timeout: float) -> int:
    deadline = time.monotonic() + timeout
    last_count = 0
    while True:
        # A successful upload can appear on the version endpoint before this listing.
        last_count = pypi_release_file_count(version, awaiting_visibility=True)
        if last_count >= expected_at_least:
            return last_count
        if time.monotonic() >= deadline:
            raise PublishError(
                f"Timed out waiting for PyPI to expose {expected_at_least} files for {version}; last_count={last_count}"
            )
        time.sleep(5.0)


def twine_upload(args: argparse.Namespace, wheels: Sequence[Path], token: str) -> None:
    command = [args.python, "-m", "twine", "upload", "--non-interactive"]
    command.extend(["--repository-url", UPLOAD_URL])
    command.extend(str(path) for path in wheels)

    env = os.environ.copy()
    env.pop("TWINE_REPOSITORY", None)
    env.pop("TWINE_REPOSITORY_URL", None)
    env["TWINE_USERNAME"] = "__token__"
    env["TWINE_PASSWORD"] = token
    run(command, env=env)


def smoke_pypi_install(python: str, version: str, pinned: dict[str, str]) -> None:
    if (not re.fullmatch(r"[0-9][0-9a-zA-Z.+!_]*", version) or len(pinned) != 3
            or not all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in pinned.values())):
        raise PublishError("Invalid pinned package requirement")
    requirement = f"{PACKAGE}=={version}" + "".join(f" --hash=sha256:{h}" for h in sorted(pinned.values()))
    script = textwrap.dedent(
        f"""
        import os
        import sys
        from pathlib import Path

        smoke_target = Path(os.environ["SPIRALTORCH_SMOKE_TARGET"]).resolve()
        sys.path.insert(0, str(smoke_target))
        import spiraltorch as st
        from spiraltorch.nn import Linear

        module_path = Path(st.__file__).resolve()
        assert smoke_target in module_path.parents, module_path

        assert st.__version__ == {version!r}, st.__version__
        layer = Linear(2, 2, name="pypi_smoke")
        state = dict(layer.state_dict())
        assert "pypi_smoke::weight" in state
        assert "pypi_smoke::bias" in state
        info = st.build_info()
        assert info.get("package") == "spiraltorch-py", info
        assert info.get("version") == {version!r}, info
        print("pypi smoke ok", st.__version__, sorted(state), flush=True)
        """
    )
    with tempfile.TemporaryDirectory(prefix="spiraltorch-pypi-smoke-") as directory:
        work = Path(directory)
        spec, target = work / "requirements.txt", work / "site"
        spec.write_text(requirement + "\n", encoding="ascii")
        # A custom upload credential can have an arbitrary environment name.
        allowed = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL"}
        env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
        env["PIP_CONFIG_FILE"] = os.devnull
        python = os.path.abspath(shutil.which(python) or python)
        run([python, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
             "--index-url", "https://pypi.org/simple", "--no-cache-dir", "--no-deps", "--only-binary=:all:",
             "--require-hashes", "--target", str(target), "-r", str(spec)], env=env, cwd=work)
        env["SPIRALTORCH_SMOKE_TARGET"] = str(target)
        run([python, "-I", "-S", "-B", "-c", script], env=env, cwd=work)


def main() -> int:
    args = parse_args()
    if args.github_output and not (args.require_unused and args.github_release_tag
                                   and args.dry_run and args.token_source == "none"):
        raise PublishError("GitHub output requires an unauthenticated unused-release preflight")
    if args.repository_url not in (None, UPLOAD_URL):
        raise PublishError("Only the production PyPI repository can be verified")
    wheels = discover_wheels(args.dist)
    version = validate_versions(wheels, args.expected_version)

    log(f"discovered_wheels={len(wheels)}")
    log(f"version={version}")
    for wheel in wheels:
        log(f"wheel={wheel}")

    pinned = wheel_digests(wheels)
    if args.expected_wheel_set is not None and args.expected_wheel_set != wheel_set_sha256(pinned):
        raise PublishError("The reviewed wheel set differs from these files")
    twine_check(args.python, wheels)
    validate_wheel_metadata(wheels, version)
    if args.github_release_tag:
        manifest = verify_github_release_wheel_checksums(
            wheels,
            repo=args.github_release_repo,
            tag=args.github_release_tag,
            token_env=args.github_token_env,
        )
        if manifest != pinned:
            raise PublishError("Release wheels changed during validation")

    pypi_files = pypi_release_file_count(version, expected=pinned)
    log(f"pypi_files_for_{version}={pypi_files}")
    if pypi_files:
        if pypi_files != len(wheels):
            raise PublishError(f"PyPI has a partial or unexpected set of {pypi_files} files for {version}")
        if args.require_unused or not (args.skip_existing or args.dry_run):
            raise PublishError(f"PyPI already exposes {pypi_files} file(s) for {version}; refusing upload")
        verify_pypi_wheel_checksums(pinned, version)
        log("existing_verified=true uploaded=false")
        return 0

    token, token_metadata = read_token(args.token_source, args.token_env)
    redacted_token_metadata = dict(token_metadata)
    log("token_metadata=" + json.dumps(redacted_token_metadata, sort_keys=True))

    if args.dry_run:
        if args.github_output:
            with args.github_output.open("a", encoding="utf-8") as output:
                output.write(f"wheel_set={wheel_set_sha256(pinned)}\n")
        log(f"dry_run=true upload_ready={token_is_upload_ready(token_metadata)}")
        return 0

    require_upload_token(token, token_metadata)
    if pypi_release_file_count(version):
        raise PublishError("PyPI release appeared during preflight; refusing upload")
    # A build can replace a same-named wheel while the prompt is open. Do not
    # pass mutable build paths to Twine or re-derive the expected digests later.
    with tempfile.TemporaryDirectory(prefix="spiraltorch-pypi-upload-") as staging:
        if discover_wheels(args.dist) != wheels:
            raise PublishError("Release wheel inventory changed during preflight")
        for wheel in wheels:
            with wheel.open("rb") as source, (Path(staging) / wheel.name).open("xb") as target:
                shutil.copyfileobj(source, target)
        staged = discover_wheels(Path(staging))
        if wheel_digests(staged) != pinned:
            raise PublishError("Release wheel bytes changed during preflight")
        twine_upload(args, staged, token)
    visible_files = wait_for_pypi_files(version, len(wheels), args.verify_timeout)
    log(f"pypi_visible_files_for_{version}={visible_files}")
    if pypi_release_file_count(version, expected=pinned) != len(wheels):
        raise PublishError("PyPI project files disappeared after upload")
    verify_pypi_wheel_checksums(pinned, version)
    if not args.no_smoke:
        smoke_pypi_install(args.python, version, pinned)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PublishError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
