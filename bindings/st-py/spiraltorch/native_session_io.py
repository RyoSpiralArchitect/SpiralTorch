"""Bounded checkpoint I/O for native models. Rust verifies model semantics."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import NativeCausalLm


_GEOMETRY_IO_LIMIT = 64 * 1024 * 1024


def read_limited(path: Path, limit: int) -> bytes:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("expected a regular file, not a link")
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with open(path, "rb", opener=lambda p, f: os.open(p, f | flags)) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 <= info.st_size <= limit:
            raise ValueError("expected a regular file within the native recovery budget")
        raw = stream.read(info.st_size)
        if len(raw) != info.st_size or stream.read(1):
            raise ValueError("file size changed during native recovery")
        return raw


def read_pinned_session(checkpoint: Path, expected_id: str, metadata: Path):
    """Return exact bytes and the caller-selected boundary for from_session_checkpoint_at."""
    from . import NativeCausalLmTrainingSession

    meta = json.loads(read_limited(metadata, 1_048_576))
    keys = ("recorded_data_id", "post_lora_id", "post_geometry_id")
    if (not isinstance(meta, dict) or meta.get("checkpoint_id") != expected_id
            or "completed_updates" not in meta or not all(k in meta for k in keys)):
        raise ValueError("session boundary is missing or belongs to another checkpoint")
    raw = read_limited(checkpoint, NativeCausalLmTrainingSession.MAX_CHECKPOINT_BYTES)
    if "sha256:" + hashlib.sha256(raw).hexdigest() != expected_id:
        raise ValueError("session checkpoint differs from pinned identity")
    return raw, dict(update=meta["completed_updates"], **{k: meta[k] for k in keys})


def save_native_geometry(model: NativeCausalLm, path: str | os.PathLike[str]) -> str:
    """Create a new geometry-only checkpoint; return its Rust content ID."""
    from . import NativeCausalLm

    if not isinstance(model, NativeCausalLm):
        raise TypeError("expected a native causal language model")
    artifact = model.geometry_artifact()
    if artifact is None:
        raise ValueError("model has no attached geometry")
    raw = artifact.to_json().encode("utf-8")
    if len(raw) > _GEOMETRY_IO_LIMIT:
        raise ValueError("geometry exceeds the checkpoint I/O budget")
    target = Path(path)
    if os.path.lexists(target):
        raise FileExistsError(f"checkpoint already exists: {target}")
    fd, staged = tempfile.mkstemp(prefix=".st-geometry-", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        # Same-directory link publishes complete bytes without replacing a
        # concurrent writer. Do not fall back to a clobbering rename.
        os.link(staged, target)
    finally:
        os.unlink(staged)
    return artifact.artifact_id


def restore_native_geometry(base: NativeCausalLm, path: str | os.PathLike[str], *,
                            expected_id: str) -> NativeCausalLm:
    """Bind exact checkpoint bytes to a geometry-free base without modifying it.

    Supply the ID recorded when saving, not a digest derived from the input
    file. LoRA, optimizer slots, decoder caches and the base are not serialized.
    """
    from . import GeometryAdapterArtifact, NativeCausalLm

    if not isinstance(base, NativeCausalLm):
        raise TypeError("expected a native causal language model")
    if base.geometry_artifact_id is not None:
        raise ValueError("restore requires a model without attached geometry")
    raw = read_limited(Path(path), _GEOMETRY_IO_LIMIT)
    artifact = GeometryAdapterArtifact.from_json(raw.decode("utf-8"), expected_id, base.base_model_identity)
    return base.with_geometry(artifact)
