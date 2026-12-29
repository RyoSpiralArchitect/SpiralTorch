"""Unpack the approved GitHub artifact, never a reconstituted payload."""

from __future__ import annotations

import hashlib
import re
import runpy
import shutil
import stat
import sys
import zipfile
from pathlib import Path


def unpack(archive: Path, destination: Path, expected: str) -> None:
    with archive.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
        if checksum.hexdigest() != expected:
            raise ValueError("archive does not match the reviewed SHA-256")
        stream.seek(0)
        with zipfile.ZipFile(stream) as payload:
            items = payload.infolist()
            if not 1 <= len(items) <= 64 or sum(i.file_size for i in items) > 256 * 1024**2:
                raise ValueError("unexpected retained payload size")
            names = set()
            for item in items:
                name = item.filename
                parts = (name[:-1] if item.is_dir() else name).split("/")
                kind = stat.S_IFDIR if item.is_dir() else stat.S_IFREG
                if (
                    item.orig_filename != name
                    or name.lower() in names
                    or len(parts) > 4
                    or not all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_+.\-]{0,242}", p) for p in parts)
                    or stat.S_IFMT(item.external_attr >> 16) not in (0, kind)
                    or item.flag_bits & 1
                    or (item.is_dir() and item.file_size)
                ):
                    raise ValueError("unexpected retained payload path or type")
                names.add(name.lower())
            wheels = [i for i in items if not i.is_dir() and i.filename.endswith(".whl")]
            if len(wheels) != 3:
                raise ValueError("expected exactly three wheels")
            destination.mkdir(mode=0o700)
            for item in items:
                if item.is_dir():
                    continue
                target = destination / item.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                with payload.open(item) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                    if output.tell() != item.file_size:
                        raise ValueError("incomplete retained payload member")


def verify_signatures(destination: Path, repo: str, tag: str) -> None:
    files = {path for path in destination.rglob("*") if path.is_file()}
    payload = sorted(path for path in files if not path.name.endswith(".sigstore.json"))
    if len(payload) != 10 or files - set(payload) != {
        path.with_name(path.name + ".sigstore.json") for path in payload
    }:
        raise ValueError("expected exactly ten payloads with matching Sigstore bundles")
    verifier = runpy.run_path(str(Path(__file__).parent / "security" / "verify_release.py"))
    for path in payload:
        # No workflow_dispatch aliases or legacy certificate fallback during recovery.
        verifier["run_sigstore_verify"](path, repo, tag)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "verify-signatures":
        verify_signatures(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif len(sys.argv) == 4:
        unpack(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
    else:
        raise SystemExit("expected ZIP DEST SHA256 or verify-signatures DEST REPO TAG")
