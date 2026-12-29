"""Conservative project-index parsing shared by diagnostics and the uploader."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote


def confirm_version_absent(package: str, version: str, *, opener: Callable[..., Any]) -> None:
    """A project listing can lag the release endpoint. Only its direct 404 agrees."""
    url = f"https://pypi.org/pypi/{quote(package, safe='')}/{quote(version, safe='')}/json"
    try:
        with opener(url, timeout=20):
            raise ValueError(f"PyPI version endpoint already responds for {package}=={version}")
    except HTTPError as exc:
        with exc:
            if exc.code == 404 and exc.geturl() == url:
                return
            raise ValueError(f"Cannot confirm PyPI version absence at {url}: HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ValueError(f"Cannot confirm PyPI version absence at {url}") from exc


def local_wheels(dist: Path, package: str) -> list[Path]:
    """Keep local inventory and the exact upload set in agreement."""
    wheels = sorted(dist.rglob("*.whl"))
    if (dist.is_symlink() or len({p.name for p in wheels}) != len(wheels)
            or any(p.parent != dist or p.is_symlink() or not p.is_file()
                   or not p.name.startswith(f"{package}-") for p in wheels)):
        raise ValueError(f"Expected distinct top-level {package} wheels in a clean directory")
    return wheels


def exact_wheel_digests(entries: object) -> dict[str, str]:
    if not isinstance(entries, list):
        raise ValueError("Invalid PyPI release entries")
    wheels: dict[str, str] = {}
    for entry in entries:
        filename = entry.get("filename") if isinstance(entry, dict) else None
        if (not isinstance(filename, str) or not filename.endswith(".whl") or filename in wheels
                or entry.get("yanked", False) is not False or not isinstance(entry.get("digests"), dict)):
            raise ValueError("Unexpected, duplicate or yanked PyPI release file")
        digest = entry["digests"].get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or set(digest.lower()) - set("0123456789abcdef"):
            raise ValueError("Missing or invalid PyPI file digest")
        wheels[filename] = digest.lower()
    return wheels


def _names(files: Any) -> list[str]:
    if not isinstance(files, list) or not all(
        isinstance(entry, dict) and isinstance(entry.get("filename"), str) and entry["filename"]
        for entry in files
    ):
        raise ValueError("Invalid PyPI file list")
    names = sorted(entry["filename"] for entry in files)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate PyPI filenames")
    return names


def version_files(payload: Any, package: str, version: str) -> list[str] | None:
    """None means absent here, not unused: also check the version endpoint before upload."""
    releases = payload.get("releases") if isinstance(payload, dict) else None
    if not isinstance(releases, dict):
        raise ValueError("PyPI JSON did not include a releases object")
    stem = f"{package}-{version}"
    for other_version, entries in releases.items():
        if other_version != version and any(
            name.startswith(stem + "-") or name in (stem + ".zip", stem + ".tar.gz")
            for name in _names(entries)
        ):
            raise ValueError("PyPI lists target files under a different version")
    if version in releases:
        return _names(releases[version])
    info = payload.get("info")
    latest = info.get("version") if isinstance(info, dict) else None
    if (not isinstance(latest, str) or not latest or latest not in releases
            or info.get("name") != package):
        raise ValueError("Cannot establish that the PyPI version is unused")
    current = _names(payload.get("urls"))
    if not current or current != _names(releases[latest]):
        raise ValueError("Inconsistent latest files in PyPI project index")
    return None
