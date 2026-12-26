"""Rotate the presentation of finite choices, then compare them in one frame.

The model reports relative weights, not hidden logits or calibrated confidences.
Only the Rust core defines the action, the readout and its logit pullback.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
import json
from string import ascii_uppercase
import time
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ._choice_evidence import evidence, event_trace, receipt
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

    if not isinstance(trace.finish_reason, str) or not _finish_reason_completed(trace.finish_reason.lower()):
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
        runtime_adapter: Any = None,
        context_prompt: bool = False,
    ) -> ApiLLMChoiceOrbit:
        """Replay traces from call_choice_orbit without invoking the provider.

        Supply the original adapter for context-prefixed prompts. Checks
        consistency, not authenticity. Use zspace_choice_orbit for bare scores.
        """
        from .api_llm_runtime import _runtime_call_inputs

        options = _options(question, choices)
        views = choice_orbit_views(question, options, mirrored=mirrored)
        captured = tuple(islice(traces, len(views) + 1))
        if len(captured) != len(views):
            raise ValueError("one trace is required for each choice presentation")
        bundles, _ = _runtime_call_inputs(None, runtime_adapter, {})
        prompts = _effective_prompts(views, bundles, context_prompt)
        scores = tuple(
            _checked_scores(trace, index, prompts[index], len(options), captured[0], mirrored)
            for index, trace in enumerate(captured)
        )
        readout = zspace_choice_orbit(scores, orders=[v.order for v in views])
        return cls(options, scores, captured, readout)

    @classmethod
    def from_events(
        cls, question: str, choices: Sequence[str], events: Sequence[Mapping[str, Any]],
        *, mirrored: bool = False, runtime_adapter: Any = None, context_prompt: bool = False,
    ) -> ApiLLMChoiceOrbit:
        """Read a contiguous orbit from load_api_llm_trace_events, not a posterior."""
        records = tuple(islice(events, 2 * len(ascii_uppercase) + 1))
        captured = tuple(event_trace(event) for event in records)
        if any(event["step"] != records[0]["step"] + i for i, event in enumerate(records)):
            raise ValueError("non-contiguous choice trace events")
        return cls.from_traces(
            question, choices, captured, mirrored=mirrored,
            runtime_adapter=runtime_adapter, context_prompt=context_prompt,
        )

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
            metrics={k: v for k, v in self.readout["coherence"]["partial"].items()
                     if k != "coherence_dominant"},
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
    options = tuple(islice(choices, len(ascii_uppercase) + 1))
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


def _effective_prompts(
    views: Sequence[ChoiceOrbitView], bundles: Sequence[ZSpacePartialBundle], context_prompt: bool,
) -> tuple[str, ...]:
    from .api_llm_runtime import format_api_llm_context_prompt

    if type(context_prompt) is not bool:
        raise TypeError("context_prompt must be a bool")
    return tuple(
        format_api_llm_context_prompt(view.prompt, bundles) if context_prompt else view.prompt
        for view in views
    )


def _checked_scores(
    trace: ApiLLMTrace,
    index: int,
    prompt: str,
    size: int,
    first: ApiLLMTrace,
    mirrored: bool,
) -> tuple[int, ...]:
    try:
        planned = size * (2 if mirrored else 1)
        identity = evidence(trace, index, planned, mirrored)
        if trace.prompt != prompt:
            raise ValueError("choice prompt mismatch")
        if identity != evidence(first, 0, planned, mirrored):
            raise ValueError("choice run, endpoint, provider or model changed")
        return _scores(trace, ascii_uppercase[:size])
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
    from .api_llm_runtime import (
        _HostedInvoke, _call_model, _runtime_call_inputs, api_llm_partial_from_response,
    )

    options = _options(question, choices)
    views = choice_orbit_views(question, options, mirrored=mirrored)
    if type(max_calls) is not int or max_calls < len(views):
        raise ValueError("max_calls must cover the entire orbit")
    bundles, request = _runtime_call_inputs(None, runtime_adapter, {})
    if {"prompt", "input", "messages", "extra_body"} & request.keys():
        raise ValueError("choice adapter must not override the presentation")
    _native("_zspace_choice_orbit")
    runtime.pipeline._validate_partials([*bundles, api_llm_partial_from_response(
        {"output_text": "{}", "status": "completed"}, gradient_dim=runtime.gradient_dim,
    )])
    prompts = _effective_prompts(views, bundles, context_prompt)
    runtime_model = runtime.model
    if isinstance(invoke, _HostedInvoke):
        endpoint = invoke.family
        send, model = invoke.prepare_orbit(request, runtime_model)
        requested = model
    else:
        endpoint = "callback"
        model = _call_model(invoke, request, runtime_model)
        requested = request.get("model")

        def send(prompt: str) -> Any:
            return invoke(prompt, **request)

    run = uuid4().hex
    traces = []
    rows = []
    for index, prompt in enumerate(prompts):
        start = time.perf_counter()
        response = send(prompt)
        latency_ms = (time.perf_counter() - start) * 1000.0
        trace = runtime.record_response(
            response, prompt=prompt, model=model, context_partials=bundles, latency_ms=latency_ms,
            _choice_receipt=receipt(
                response, prompt, run=run, endpoint=endpoint, model=requested,
                runtime_model=runtime_model,
                view=index, planned=len(prompts), mirrored=mirrored,
            ),
        )
        traces.append(trace)
        rows.append(_checked_scores(trace, index, prompt, len(options), traces[0], mirrored))
    readout = zspace_choice_orbit(rows, orders=[v.order for v in views])
    return ApiLLMChoiceOrbit(options, tuple(rows), tuple(traces), readout)
