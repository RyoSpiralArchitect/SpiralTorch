"""Produce a new pinned source-plane artifact, without loading base-model weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from spiraltorch import NativeCausalLmBoundRoleArtifact


def transform(source: Path, expected_id: str, destination: Path, factor: float, scope: str | None) -> dict:
    # Bound the read before handing an unknown file to the binding.
    limit = 1024 * 1024
    with source.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("bound-role payload exceeds 1 MiB")
    parent = NativeCausalLmBoundRoleArtifact.from_json(data, expected_id=expected_id)
    if parent.source_plane_gains is None:
        raise ValueError("the parent has no source-plane slot")
    result = parent.with_source_plane_scale(factor)
    if scope is not None:
        result = result.with_source_plane_scope(scope)
    output = result.to_json().encode("utf-8")
    if "sha256:" + hashlib.sha256(output).hexdigest() != result.artifact_id:
        raise ValueError("serialized artifact does not match its native ID")

    # Publish complete bytes without ever replacing an existing destination.
    with TemporaryDirectory(dir=destination.parent, prefix=".source-plane-") as stage:
        with NamedTemporaryFile(dir=stage, delete=False) as f:
            temp = Path(f.name)
            f.write(output)
            f.flush()
            os.fsync(f.fileno())
        os.link(temp, destination)
    return dict(parent_id=parent.artifact_id, artifact_id=result.artifact_id,
                parent_gains=parent.source_plane_gains, gains=result.source_plane_gains,
                factor=factor, scope=result.source_plane_scope)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="canonical bound-role artifact JSON")
    parser.add_argument("destination", type=Path, help="new path on a local hard-link-capable filesystem")
    parser.add_argument("--expected-id", required=True, help="trusted parent sha256:... ID")
    parser.add_argument("--scale", required=True, type=float)
    parser.add_argument("--scope", choices=("continuous", "cue_anchors"),
                        help="omit to preserve the parent's scope")
    args = parser.parse_args()
    print(json.dumps(transform(args.source, args.expected_id, args.destination, args.scale, args.scope), allow_nan=False))


if __name__ == "__main__":
    main()
