"""Read a native paired-role pullback sent as JSON, without running a model."""

import json
import math
import struct
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    TypedDict,
    Union,
    cast,
)

PairedGapKind = Literal["binary", "rank", "weakest_lane", "anchored_rank"]


class _PlainObjective(TypedDict):
    kind: Literal["binary", "rank", "weakest_lane"]


class _AnchoredObjective(TypedDict):
    kind: Literal["anchored_rank"]
    reference_center: float
    stiffness: float


class _WeakestLane(TypedDict):
    signed_margin: float
    active: List[bool]


class _OptionalLane(TypedDict, total=False):
    weakest_lane: _WeakestLane


class PairedGapScore(_OptionalLane):
    schema: Literal["spiraltorch.paired_token_gap.v1"]
    objective: Union[_PlainObjective, _AnchoredObjective]
    tokens: List[int]
    logits: List[List[float]]
    gaps: List[float]
    half_difference: float
    center: float
    center_drift: Optional[float]
    center_penalty: float
    binary_loss: float
    rank_loss: float
    loss: float
    row_derivatives: List[float]


class PairedRoleCueGradient(TypedDict):
    score: PairedGapScore
    shared_gradient: List[float]
    role_gradient: List[float]


_SCALARS = (
    "half_difference",
    "center",
    "center_penalty",
    "binary_loss",
    "rank_loss",
    "loss",
)
_F32 = struct.Struct("!f")


def _unique(pairs: List[Any]) -> Dict[str, Any]:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate field in paired role JSON: " + key)
        obj[key] = value
    return obj


def _fields(value: Any, *keys: str) -> None:
    if not isinstance(value, dict) or value.keys() != set(keys):
        raise ValueError("expected paired role fields: " + ", ".join(keys))


def _number(x: Any) -> float:
    if type(x) not in (int, float):
        raise ValueError("expected a finite number in paired role JSON")
    try:
        f = float(x)
    except OverflowError as exc:
        raise ValueError("number outside binary64 range") from exc
    if not math.isfinite(f):
        raise ValueError("nonfinite value in paired role JSON")
    return f


def _f32(x: Any) -> float:
    try:
        return float(_F32.unpack(_F32.pack(_number(x)))[0])
    except OverflowError as exc:
        raise ValueError("number outside binary32 range") from exc


def _row(value: Any, width: int, convert: Callable[[Any], float]) -> List[float]:
    if not isinstance(value, list) or len(value) != width:
        raise ValueError("wrong row length in paired role JSON")
    return [convert(v) for v in value]


def _ids(value: Sequence[int]) -> bool:
    return (
        len(value) == 2
        and all(type(i) is int and i >= 0 for i in value)
        and value[0] != value[1]
    )


def decode_paired_role_gradient(
    payload: Union[str, bytes], *, expected_tokens: Sequence[int], expected_width: int
) -> PairedRoleCueGradient:
    """Decode a Rust paired_role_cue_gradient report from Python or WASM JSON.

    Pin the ordered candidate IDs and hidden width at the receiving end. This
    checks the wire representation, not model, prefix, or checkpoint identity.
    Only f32 fields are narrowed; Rust's f64 scores and loss seeds are preserved.
    """
    if (
        type(expected_width) is not int
        or expected_width <= 0
        or not _ids(expected_tokens)
    ):
        raise ValueError("expected a positive hidden width and two distinct token IDs")
    obj = json.loads(payload, object_pairs_hook=_unique)
    _fields(obj, "score", "shared_gradient", "role_gradient")
    s = obj["score"]
    if not isinstance(s, dict) or s.get("schema") != "spiraltorch.paired_token_gap.v1":
        raise ValueError("unsupported paired token gap schema")
    objective = s.get("objective")
    if not isinstance(objective, dict):
        raise ValueError("expected a paired gap objective")
    kind = objective.get("kind")
    if kind == "anchored_rank":
        _fields(objective, "kind", "reference_center", "stiffness")
        objective["reference_center"] = _number(objective["reference_center"])
        objective["stiffness"] = _number(objective["stiffness"])
        if objective["stiffness"] <= 0:
            raise ValueError("anchor stiffness must be positive")
    elif kind in ("rank", "binary", "weakest_lane"):
        _fields(objective, "kind")
    else:
        raise ValueError("unknown paired gap objective")
    extra = ("weakest_lane",) if kind == "weakest_lane" else ()
    _fields(
        s,
        "schema",
        "objective",
        "tokens",
        "logits",
        "gaps",
        "row_derivatives",
        "center_drift",
        *_SCALARS,
        *extra,
    )
    ids = s["tokens"]
    if not isinstance(ids, list) or not _ids(ids) or list(expected_tokens) != ids:
        raise ValueError("ordered token IDs do not match")
    if not isinstance(s["logits"], list) or len(s["logits"]) != 2:
        raise ValueError("expected two logit rows")
    s["logits"] = [_row(row, 2, _f32) for row in s["logits"]]
    for key in ("gaps", "row_derivatives"):
        s[key] = _row(s[key], 2, _number)
    for key in _SCALARS:
        s[key] = _number(s[key])
    if kind == "anchored_rank":
        s["center_drift"] = _number(s["center_drift"])
    elif s["center_drift"] is not None:
        raise ValueError("unexpected center drift without an anchor")
    if kind == "weakest_lane":
        lane = s["weakest_lane"]
        _fields(lane, "signed_margin", "active")
        lane["signed_margin"] = _number(lane["signed_margin"])
        active = lane["active"]
        if not (
            isinstance(active, list)
            and len(active) == 2
            and all(type(x) is bool for x in active)
            and any(active)
        ):
            raise ValueError("invalid weakest lane mask")
    for key in ("shared_gradient", "role_gradient"):
        obj[key] = _row(obj[key], expected_width, _f32)
    return cast(PairedRoleCueGradient, obj)
