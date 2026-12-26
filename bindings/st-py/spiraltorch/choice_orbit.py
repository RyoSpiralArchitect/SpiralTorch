"""Rotate the presentation of finite choices, then compare them in one frame.

The model reports relative weights, not hidden logits or calibrated confidences.
Only the Rust core defines the action, the readout and its logit pullback.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from string import ascii_uppercase
from typing import TYPE_CHECKING, Any

from .zspace_inference import ZSpacePartialBundle

if TYPE_CHECKING:
    from .api_llm_runtime import ApiLLMTrace, ApiLLMZSpaceRuntime


def _native(name: str) -> Callable[..., Any]:
    from . import _rs

    op = getattr(_rs, name, None)
    if not callable(op):
        raise RuntimeError(f"choice orbits need a matching SpiralTorch Rust extension with {name}")
    return op


def choice_orbit_orders(size: int, *, mirrored: bool = False) -> list[list[int]]:
    """Return left rotations and optionally those of the reversed ring.

    Each entry maps display slot to canonical index. The ordinary plan has
    2..64 choices; mirrored plans have 3..32 choices with two cycles.
    """
    if type(size) is not int:
        raise TypeError("size must be an integer")
    if type(mirrored) is not bool:
        raise TypeError("mirrored must be a bool")
    return _native("_choice_orbit_orders")(size, mirrored=mirrored)


def zspace_choice_orbit(
    rows: Sequence[Sequence[float]],
    *,
    orders: Sequence[Sequence[int]] | None = None,
    input_kind: str = "weights",
) -> dict[str, Any]:
    """Align score rows and compute the squared-Hellinger barycenter in Rust.

    Provide lists or tuples, one per view. Without orders, supply one view per
    choice in choice_orbit_orders order. With explicit permutations repeated
    views count repeatedly. For the same three options displayed three times
    WITHOUT rotation pass orders=[[0, 1, 2]] * 3. Ties abstain (selected=None).
    Only "logits" yields d(dispersion)/d(rows), not a hosted-model gradient.
    """
    return _native("_zspace_choice_orbit")(
        {"rows": rows, "orders": orders, "input": input_kind}
    )


def choice_orbit_penalty(
    logits: Sequence[Sequence[float]],
    target: int,
    *,
    consistency: float,
    alignment: float,
    orders: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Local additive penalty and its derivative, not cross-entropy.

    Supply one example with a logit row per presentation in display order.
    The target here is the original canonical index, unlike the per-display
    slot targets of nn.ChoiceOrbitCrossEntropy. No provider is called.
    """
    return _native("_choice_orbit_penalty")({
        "logits": logits, "target": target, "orders": orders,
        "consistency": consistency, "alignment": alignment,
    })


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate choice key")
    return result


def _scores(trace: ApiLLMTrace, labels: str) -> tuple[int, ...]:
    from .api_llm_runtime import _finish_reason_completed

    if trace.finish_reason is None or not _finish_reason_completed(trace.finish_reason.lower()):
        raise ValueError("choice response requires a completed finish reason")
    if len(trace.text) > 4096:
        raise ValueError("choice response too long")
    try:
        values = json.loads(trace.text, object_pairs_hook=_unique_pairs)
    except (ValueError, RecursionError):
        raise ValueError("expected one JSON object with unique choice keys") from None
    if not isinstance(values, dict) or set(values) != set(labels):
        raise ValueError("choice response must include exactly the displayed labels")
    row = tuple(values[label] for label in labels)
    if any(type(x) is not int or not 0 <= x <= 100 for x in row) or not any(row):
        raise ValueError("expected integer weights in [0, 100] with positive total")
    return row


@dataclass(frozen=True)
class ChoiceOrbitView:
    """One local presentation, without having to parse the model-facing text."""

    order: tuple[int, ...]
    displayed: tuple[str, ...]
    prompt: str


@dataclass(frozen=True)
class ApiLLMChoiceOrbit:
    """One completed experiment. All indices in the decision refer to choices."""

    choices: tuple[str, ...]
    scores: tuple[tuple[int, ...], ...]
    traces: tuple[ApiLLMTrace, ...]
    readout: dict[str, Any]

    @classmethod
    def from_traces(
        cls,
        question: str,
        choices: Sequence[str],
        traces: Sequence[ApiLLMTrace],
        *,
        mirrored: bool = False,
    ) -> ApiLLMChoiceOrbit:
        """Replay recorded views in cyclic order without a provider call.

        Check the recorded prompts and provider/model labels, not the
        authenticity of a remote response. The caller owns request options.
        """
        options = _options(question, choices)
        views = choice_orbit_views(question, options, mirrored=mirrored)
        captured = tuple(traces)
        if len(captured) != len(views):
            raise ValueError("one trace is required for each choice presentation")
        scores = tuple(
            _checked_scores(trace, index, views[index], captured[0])
            for index, trace in enumerate(captured)
        )
        readout = zspace_choice_orbit(scores, orders=[v.order for v in views])
        return cls(options, scores, captured, readout)

    @property
    def choice(self) -> str | None:
        index = self.readout["selected"]
        return None if index is None else self.choices[index]

    @property
    def orientation_choice(self) -> str | None:
        """Only return a winner supported by both orientations, if measured."""
        contrast = self.readout["orientation"]
        index = contrast["stable_selected"] if contrast is not None else None
        return None if index is None else self.choices[index]

    def partial(self) -> ZSpacePartialBundle:
        """Explicitly carry coherence into another inference, never the answer key."""
        return ZSpacePartialBundle(
            metrics=dict(self.readout["coherence"]["partial"]),
            origin="api_llm:choice_orbit",
            telemetry={
                "choice_orbit.dispersion": self.readout["dispersion"],
                "choice_orbit.margin": self.readout["margin"],
            },
        )


def _options(question: str, choices: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a nonempty string")
    if isinstance(choices, (str, bytes)) or not isinstance(choices, Sequence):
        raise TypeError("choices must be a sequence of strings")
    if not 2 <= len(choices) <= len(ascii_uppercase):
        raise ValueError("provide 2..26 choices")
    options = tuple(choices)
    if not 2 <= len(options) <= len(ascii_uppercase):
        raise ValueError("provide 2..26 choices")
    if any(not isinstance(c, str) or not c.strip() for c in options):
        raise ValueError("each choice must be a nonempty string")
    if len({c.strip() for c in options}) != len(options):
        raise ValueError("choices must be distinct")
    return options


def choice_orbit_views(
    question: str, choices: Sequence[str], *, mirrored: bool = False,
) -> tuple[ChoiceOrbitView, ...]:
    """Prepare 2..26 labeled options for a local scorer or hosted prompts."""
    options = _options(question, choices)
    orders = choice_orbit_orders(len(options), mirrored=mirrored)
    labels = ascii_uppercase[:len(options)]
    views = []
    for order in orders:
        displayed = tuple(options[i] for i in order)
        display = dict(zip(labels, displayed))
        prompt = (
            question + "\nChoices: " + json.dumps(display, ensure_ascii=False)
            + "\nReturn only a JSON object with exactly those letter keys. "
            "Give each choice an integer plausibility weight from 0 to 100. "
            "At least one weight must be positive. Higher means more plausible."
        )
        views.append(ChoiceOrbitView(tuple(order), displayed, prompt))
    return tuple(views)


def choice_orbit_prompts(
    question: str, choices: Sequence[str], *, mirrored: bool = False,
) -> tuple[str, ...]:
    """Preview the unconditioned prompts without invoking a provider."""
    return tuple(v.prompt for v in choice_orbit_views(question, choices, mirrored=mirrored))


def _checked_scores(
    trace: ApiLLMTrace,
    index: int,
    view: ChoiceOrbitView,
    first: ApiLLMTrace,
) -> tuple[int, ...]:
    if trace.prompt != view.prompt:
        raise ValueError(f"choice prompt mismatch at view {index}")
    if (trace.provider, trace.model) != (first.provider, first.model):
        raise ValueError(f"choice provider or model changed at view {index}")
    try:
        return _scores(trace, ascii_uppercase[:len(view.displayed)])
    except ValueError as exc:
        raise ValueError(f"invalid choice response at view {index}: {exc}") from exc


def _run_choice_orbit(
    runtime: ApiLLMZSpaceRuntime,
    invoke: Callable[..., Any],
    question: str,
    choices: Sequence[str],
    *,
    max_calls: int,
    mirrored: bool,
    runtime_adapter: Any,
    context_prompt: bool,
) -> ApiLLMChoiceOrbit:
    from .api_llm_runtime import _runtime_call_inputs

    options = _options(question, choices)
    views = choice_orbit_views(question, options, mirrored=mirrored)
    if type(max_calls) is not int or max_calls < len(views):
        raise ValueError("max_calls must cover the entire orbit")
    bundles, request = _runtime_call_inputs(None, runtime_adapter, {})
    if {"prompt", "input", "messages"} & request.keys():
        raise ValueError("choice adapter must not override the presentation")
    _native("_zspace_choice_orbit")
    traces = []
    rows = []
    for index, view in enumerate(views):
        trace = runtime.call(
            invoke,
            view.prompt,
            context_partials=bundles,
            runtime_adapter={"request": request},
            context_prompt=context_prompt,
        )
        traces.append(trace)
        rows.append(_checked_scores(trace, index, view, traces[0]))
    readout = zspace_choice_orbit(rows, orders=[v.order for v in views])
    return ApiLLMChoiceOrbit(options, tuple(rows), tuple(traces), readout)
