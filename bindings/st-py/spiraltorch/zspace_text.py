"""Batch the existing native wave encoder in an explicit coordinate frame."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Literal, Tuple, Union

if TYPE_CHECKING:
    from . import Tensor

_Texts = Union[List[str], Tuple[str, ...]]
_Form = Literal["none", "nfc", "nfkc"]
_Encoding = Literal["bucket", "lifted"]


@dataclass(frozen=True)
class ZSpaceTextBatch:
    """Right-zero-padded tensor and the Rust report, in input order."""

    tensor: Tensor
    report: dict[str, Any]

    @property
    def widths(self) -> tuple[int, ...]:
        """Actual coordinates per row before padding, after normalization."""
        return tuple(self.report["widths"])


def _call(name: str, texts: _Texts, width: int, normalization: _Form,
          curvature: float, temperature: float, encoding: _Encoding) -> Any:
    from . import _rs

    method = getattr(_rs, name, None)
    if not callable(method):
        raise RuntimeError(f"Z-space text batches need a matching native extension with {name}")
    if type(encoding) is not str:
        raise TypeError("encoding must be a string")
    spec: dict[str, Any] = {"texts": texts, "width": width, "normalization": normalization,
                            "curvature": curvature, "temperature": temperature}
    if encoding != "bucket":
        if encoding == "lifted" and getattr(_rs, "ZSPACE_TEXT_LIFTED_VERSION", None) != 1:
            raise RuntimeError("lifted encoding needs a matching native extension")
        spec["encoding"] = encoding
    return method(spec)


def inspect_zspace_texts(
    texts: _Texts, *, width: int, normalization: _Form = "none",
    curvature: float = -1., temperature: float = .5, encoding: _Encoding = "bucket",
) -> dict[str, Any]:
    """Inspect normalized forms, prefix collisions and overflow without encoding.

    Width is in coordinates, two per Unicode scalar. The hypothetical
    discarded suffix is reported, not silently removed. Coordinate collisions
    are unknown until encoding. This report contains the normalized input.
    """
    return _call("_inspect_zspace_texts", texts, width, normalization, curvature, temperature, encoding)


def encode_zspace_batch(
    texts: _Texts, *, width: int, normalization: _Form = "none",
    curvature: float = -1., temperature: float = .5, encoding: _Encoding = "bucket",
) -> ZSpaceTextBatch:
    """Encode whole strings and pad *coordinates*, never text. Reject overflow.

    Use a fixed even width in 2..2048 and pass a list or tuple of 1..512
    nonempty strings. Use the same width and options for all comparisons.
    "lifted" preserves high code-point bits in a second signal channel.
    Equal coordinates do not imply equal text. See report["coordinate_collisions"].
    """
    tensor, report = _call("_encode_zspace_batch", texts, width, normalization, curvature, temperature, encoding)
    return ZSpaceTextBatch(tensor, report)
