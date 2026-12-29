"""Measure both checkpoint readers without disturbing a test runner's tracer."""
import importlib.abc
import json
from pathlib import Path
import runpy
import sys
import tempfile
import tracemalloc


class NoForeignML(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in {"torch", "numpy", "transformers", "accelerate", "safetensors"}:
            raise AssertionError("foreign ML import: " + fullname)


if __name__ == "__main__":
    sys.meta_path.insert(0, NoForeignML())

import spiraltorch as st  # noqa: E402
from spiraltorch import native_corpus_runs as runs  # noqa: E402


def measure(read, path, expected):
    limit = st.NativeCausalLmTrainer.MAX_CHECKPOINT_BYTES
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        data = read(path, limit)
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    if data != expected:
        raise AssertionError("checkpoint content changed during read")
    return peak


def main():
    # This interpreter belongs to the probe, even if tracing was on at startup.
    tracemalloc.stop()
    example = Path(__file__).resolve().parents[1] / "examples/native_geometry_corpus_training.py"
    read = runpy.run_path(str(example))["read"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tiny"
        data = b"x" * 2048
        path.write_bytes(data)
        print(json.dumps({"example": measure(read, path, data),
                          "recovery": measure(runs._read, path, data)}))


if __name__ == "__main__":
    main()
