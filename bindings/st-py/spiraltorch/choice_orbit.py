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


def choice_orbit_orders(size: int) -> list[list[int]]:
    """Return all left rotations. Each entry maps display slot to canonical index."""
    if type(size) is not int:
        raise TypeError("size must be an integer")
    return _native("_choice_orbit_orders")(size)


def zspace_choice_orbit(
    rows: Sequence[Sequence[float]],
    *,
    orders: Sequence[Sequence[int]] | None = None,
    input_kind: str = "weights",
) -> dict[str, Any]:
    """Align score rows and compute the squared-Hellinger barycenter in Rust.

    Provide lists or tuples, one per view. Without orders, supply one view per
    choice in choice_orbit_orders order. With explicit permutations repeated
    views count repeatedly. Ties abstain (selected=None). Only "logits" yields
    d(dispersion)/d(rows), not a gradient through a hosted model.
    """
    return _native("_zspace_choice_orbit")(
        {"rows": rows, "orders": orders, "input": input_kind}
    )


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
    ) -> ApiLLMChoiceOrbit:
        """Replay recorded views in cyclic order without a provider call.

        Check the recorded prompts and provider/model labels, not the
        authenticity of a remote response. The caller owns request options.
        """
        options = _options(question, choices)
        prompts = choice_orbit_prompts(question, options)
        if len(traces) != len(prompts):
            raise ValueError("one trace is required for each choice presentation")
        captured = tuple(traces)
        scores = tuple(
            _checked_scores(trace, view, prompts, captured[0])
            for view, trace in enumerate(captured)
        )
        return cls(options, scores, captured, zspace_choice_orbit(scores))

    @property
    def choice(self) -> str | None:
        index = self.readout["selected"]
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
    if any(not isinstance(c, str) or not c.strip() for c in options):
        raise ValueError("each choice must be a nonempty string")
    if len({c.strip() for c in options}) != len(options):
        raise ValueError("choices must be distinct")
    return options


def choice_orbit_prompts(question: str, choices: Sequence[str]) -> tuple[str, ...]:
    """Preview exactly the unconditioned prompts without invoking a provider."""
    options = _options(question, choices)
    orders = choice_orbit_orders(len(options))
    labels = ascii_uppercase[:len(options)]
    prompts = []
    for order in orders:
        display = {label: options[i] for label, i in zip(labels, order)}
        prompts.append(
            question + "\nChoices: " + json.dumps(display, ensure_ascii=False)
            + "\nReturn only a JSON object with exactly those letter keys. "
            "Give each choice an integer plausibility weight from 0 to 100. "
            "At least one weight must be positive. Higher means more plausible."
        )
    return tuple(prompts)


def _checked_scores(
    trace: ApiLLMTrace,
    view: int,
    prompts: tuple[str, ...],
    first: ApiLLMTrace,
) -> tuple[int, ...]:
    if trace.prompt != prompts[view]:
        raise ValueError(f"choice prompt mismatch at view {view}")
    if (trace.provider, trace.model) != (first.provider, first.model):
        raise ValueError(f"choice provider or model changed at view {view}")
    try:
        return _scores(trace, ascii_uppercase[:len(prompts)])
    except ValueError as exc:
        raise ValueError(f"invalid choice response at view {view}: {exc}") from exc


def _run_choice_orbit(
    runtime: ApiLLMZSpaceRuntime,
    invoke: Callable[..., Any],
    question: str,
    choices: Sequence[str],
    *,
    max_calls: int,
    runtime_adapter: Any,
    context_prompt: bool,
) -> ApiLLMChoiceOrbit:
    options = _options(question, choices)
    if type(max_calls) is not int or max_calls < len(options):
        raise ValueError("max_calls must cover the entire orbit")
    _native("_zspace_choice_orbit")
    prompts = choice_orbit_prompts(question, options)
    traces = []
    rows = []
    for view, prompt in enumerate(prompts):
        trace = runtime.call(
            invoke,
            prompt,
            runtime_adapter=runtime_adapter,
            context_prompt=context_prompt,
        )
        traces.append(trace)
        rows.append(_checked_scores(trace, view, prompts, traces[0]))
    readout = zspace_choice_orbit(rows)
    return ApiLLMChoiceOrbit(options, tuple(rows), tuple(traces), readout)
