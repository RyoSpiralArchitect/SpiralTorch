"""Bridge API-model LLM inference into the SpiralTorch Z-space runtime.

The helpers in this module intentionally avoid hard dependencies on hosted LLM
SDKs.  Callers can pass an already materialised response mapping, an SDK
response object, or a callable that performs the API request.  SpiralTorch then
derives a bounded Z-space partial observation from text, usage, latency, and
probability-like fields.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from .choice_orbit import ApiLLMChoiceOrbit, _run_choice_orbit
from .zspace_inference import (
    ZSpaceInferencePipeline,
    ZSpacePartialBundle,
    topos_control_partial,
    topos_control_signal,
    topos_inference_plan,
    topos_runtime_profile,
    topos_runtime_route,
    zspace_metric_gradient_projection,
)

__all__ = [
    "ApiLLMChoiceOrbit",
    "ApiLLMTrace",
    "ApiLLMZSpaceRuntime",
    "api_llm_geometry_context_partials",
    "api_llm_zspace_inference_distortion_adapter",
    "api_llm_partial_from_response",
    "api_llm_text_from_response",
    "api_llm_trace_from_response",
    "api_llm_usage_from_response",
    "api_llm_wasm_context_partials",
    "compare_api_llm_matrix_reports",
    "compare_api_llm_trace_runs",
    "compare_api_llm_topos_sweep_reports",
    "api_llm_topos_route_policy_selection",
    "api_llm_topos_sweep_route_rewards",
    "format_api_llm_context_prompt",
    "load_api_llm_trace_events",
    "make_anthropic_messages_invoke",
    "make_openai_chat_invoke",
    "make_openai_responses_invoke",
    "run_api_llm_prompt_suite",
    "run_api_llm_prompt_suite_matrix",
    "run_api_llm_topos_sweep",
    "summarize_api_llm_trace_events",
    "api_llm_topos_sweep_report",
    "train_stagent_topos_route_policy",
    "topos_api_llm_request_kwargs",
    "topos_api_llm_request_plan",
    "topos_runtime_adapter",
    "topos_runtime_request",
    "topos_runtime_route",
    "write_api_llm_trace_jsonl",
]


_OPENAI_INSTALL_HINT = "pip install openai"
_ANTHROPIC_INSTALL_HINT = "pip install anthropic"
_API_LLM_TRACE_SCHEMA = "spiraltorch.api_llm_trace.v2"
_SELECTION_PROFILES = ("balanced", "quality", "grounded", "efficiency", "latency")
_API_LLM_ROUTE_POLICY_CONTRACT_VERSION = "spiraltorch.api_llm_route_policy.v1"
_API_LLM_ROUTE_POLICY_SCORE_FORMULA_VERSION = (
    "spiraltorch.api_llm_route_policy.score.v1"
)
_API_LLM_ROUTE_POLICY_KIND = "spiraltorch.api_llm_route_policy"
_API_LLM_ROUTE_POLICY_SEMANTIC_OWNER = "st-core::runtime::api_llm_route_policy"
_TOPOS_ROUTE_POLICY_CONTRACT_VERSION = "spiraltorch.topos_route_policy.v2"
_TOPOS_ROUTE_POLICY_SCORE_FORMULA_VERSION = "spiraltorch.topos_route_policy.score.v2"
_TOPOS_ROUTE_POLICY_KIND = "spiraltorch.topos_route_policy"
_TOPOS_ROUTE_REWARDS_KIND = "spiraltorch.topos_route_rewards"
_TOPOS_ROUTE_POLICY_RESOLUTION_KIND = "spiraltorch.topos_route_policy_resolution"
_TOPOS_ROUTE_POLICY_SEMANTIC_OWNER = "st-core::runtime::topos_route_policy"
_API_LLM_MAX_GRADIENT_DIM = 4_096
_TOPOS_SWEEP_SIGNAL_KEYS = frozenset(
    {
        "curvature",
        "tolerance",
        "saturation",
        "max_depth",
        "max_volume",
        "porosity",
        "observed_depth",
        "visited_volume",
    }
)
_TOPOS_SWEEP_REQUEST_KEYS = frozenset(
    {
        "gain",
        "base_temperature",
        "base_top_p",
        "min_temperature",
        "max_temperature",
        "min_top_p",
        "max_top_p",
        "include_temperature",
        "include_top_p",
        "include_penalties",
        "base_frequency_penalty",
        "base_presence_penalty",
    }
)
_TOPOS_SWEEP_ADAPTER_KEYS = frozenset(
    {
        "bundle_weight",
        "training_gain",
        "origin",
        "telemetry_prefix",
        "gradient_dim",
    }
)
_TOPOS_SWEEP_SPEC_OPTION_KEYS = frozenset(
    {
        "topos",
        "signal_options",
        "request_options",
        "adapter_options",
    }
)
_TOPOS_SWEEP_RESERVED_KEYS = (
    _TOPOS_SWEEP_SIGNAL_KEYS
    | _TOPOS_SWEEP_REQUEST_KEYS
    | _TOPOS_SWEEP_ADAPTER_KEYS
    | _TOPOS_SWEEP_SPEC_OPTION_KEYS
)
_REPORT_ROUTE_METRICS = (
    "route_score",
    "quality_score",
    "text_quality_score",
    "efficiency_score",
    "completion_rate",
    "latency_ms_mean",
    "total_tokens",
    "empty_text_rate",
    "refusal_rate",
    "wasm_context_observed_rate",
    "wasm_loss_mean",
    "wasm_stability_hint_mean",
    "wasm_webgpu_device_ready_rate",
    "topos_context_observed_rate",
    "topos_closure_pressure_mean",
    "topos_training_gradient_bias_scale_mean",
    "topos_optimizer_rate_scale_mean",
    "topos_optimizer_raw_rate_scale_mean",
    "topos_optimizer_effective_gradient_bias_scale_mean",
    "topos_optimizer_effective_momentum_damping_mean",
    "topos_inference_plan_temperature_mean",
    "topos_inference_plan_top_p_mean",
    "topos_inference_context_weight_mean",
    "topos_runtime_control_energy_mean",
    "topos_runtime_closure_risk_mean",
    "topos_runtime_exploration_budget_mean",
    "topos_runtime_route_score_mean",
)
_TEXT_QUALITY_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "give",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "name",
        "of",
        "on",
        "one",
        "or",
        "should",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)


def _value(source: Any, key: str, default: Any = None) -> Any:
    if source is None:
        return default
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def _maybe_mapping(source: Any) -> Mapping[str, Any] | None:
    if isinstance(source, Mapping):
        return source
    for name in ("model_dump", "dict", "as_dict"):
        fn = getattr(source, name, None)
        if not callable(fn):
            continue
        try:
            payload = fn()
        except Exception:
            continue
        if isinstance(payload, Mapping):
            return payload
    return None


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    return numeric


def _finite_float(value: Any) -> float | None:
    numeric = _as_float(value)
    if numeric is None:
        return None
    return numeric if math.isfinite(numeric) else None


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _unit_or_default(value: Any, default: float) -> float:
    numeric = _finite_float(value)
    if numeric is None:
        return _clamp(float(default), 0.0, 1.0)
    return _clamp(float(numeric), 0.0, 1.0)


def _non_negative_or_default(value: Any, default: float) -> float:
    numeric = _finite_float(value)
    if numeric is None:
        return max(0.0, float(default))
    return max(0.0, float(numeric))


def topos_runtime_request(
    topos: Any | None = None,
    *,
    gain: float = 1.0,
    base_temperature: float = 1.0,
    base_top_p: float = 1.0,
    min_temperature: float = 0.0,
    max_temperature: float = 2.0,
    min_top_p: float = 0.05,
    max_top_p: float = 1.0,
    include_temperature: bool = True,
    include_top_p: bool = True,
    include_penalties: bool = False,
    base_frequency_penalty: float = 0.0,
    base_presence_penalty: float = 0.0,
    **signal_options: Any,
) -> dict[str, float]:
    """Map topological runtime hints into hosted-LLM request overrides."""

    signal = topos_control_signal(topos, **signal_options)
    plan = topos_inference_plan(
        signal,
        gain=gain,
        base_temperature=base_temperature,
        base_top_p=base_top_p,
        min_temperature=min_temperature,
        max_temperature=max_temperature,
        min_top_p=min_top_p,
        max_top_p=max_top_p,
        base_frequency_penalty=base_frequency_penalty,
        base_presence_penalty=base_presence_penalty,
    )
    request: dict[str, float] = {}

    if include_temperature:
        request["temperature"] = float(plan["temperature"])
    if include_top_p:
        request["top_p"] = float(plan["top_p"])
    if include_penalties:
        request["frequency_penalty"] = float(plan["frequency_penalty"])
        request["presence_penalty"] = float(plan["presence_penalty"])
    return request


def topos_runtime_adapter(
    topos: Any | None = None,
    *,
    bundle_weight: float = 1.0,
    training_gain: float = 1.0,
    origin: str | None = "topos:runtime",
    telemetry_prefix: str = "topos",
    gradient_dim: int = 6,
    request_options: Mapping[str, Any] | None = None,
    **signal_options: Any,
) -> dict[str, Any]:
    """Build a serializable topological adapter for API-model inference."""

    signal = topos_control_signal(topos, **signal_options)
    request_options_map = dict(request_options or {})
    partial = topos_control_partial(
        signal,
        bundle_weight=bundle_weight,
        origin=origin,
        telemetry_prefix=telemetry_prefix,
        gradient_dim=gradient_dim,
    )
    request = topos_runtime_request(signal, **request_options_map)
    plan_keys = {
        "gain",
        "base_temperature",
        "base_top_p",
        "min_temperature",
        "max_temperature",
        "min_top_p",
        "max_top_p",
        "base_frequency_penalty",
        "base_presence_penalty",
    }
    profile_options = {
        key: value for key, value in request_options_map.items() if key in plan_keys
    }
    inference_plan = topos_inference_plan(signal, **profile_options)

    def _profile_option_float(key: str, default: float) -> float:
        numeric = _finite_float(profile_options.get(key))
        return default if numeric is None else numeric

    profile = topos_runtime_profile(
        signal,
        training_gain=training_gain,
        inference_gain=_profile_option_float("gain", 1.0),
        base_temperature=_profile_option_float("base_temperature", 1.0),
        base_top_p=_profile_option_float("base_top_p", 1.0),
        min_temperature=_profile_option_float("min_temperature", 0.0),
        max_temperature=_profile_option_float("max_temperature", 2.0),
        min_top_p=_profile_option_float("min_top_p", 0.05),
        max_top_p=_profile_option_float("max_top_p", 1.0),
        base_frequency_penalty=_profile_option_float("base_frequency_penalty", 0.0),
        base_presence_penalty=_profile_option_float("base_presence_penalty", 0.0),
    )
    route = topos_runtime_route(runtime_profile=profile)
    telemetry = dict(partial.telemetry_payload() or {})
    route_prefix = f"{telemetry_prefix}.runtime_route."
    telemetry = {
        key: value
        for key, value in telemetry.items()
        if not str(key).startswith(route_prefix)
    }
    for key, value in inference_plan.items():
        numeric = _finite_float(value)
        if numeric is not None:
            telemetry[f"{telemetry_prefix}.inference_plan.{key}"] = numeric
    for key, value in profile.items():
        numeric = _finite_float(value)
        if numeric is not None:
            telemetry[f"{telemetry_prefix}.runtime_profile.{key}"] = numeric
    telemetry[f"{telemetry_prefix}.runtime_route.mode_id"] = float(route["mode_id"])
    telemetry[f"{telemetry_prefix}.runtime_route.score"] = float(route["score"])
    for key, value in route.get("scores", {}).items():
        numeric = _finite_float(value)
        if numeric is not None:
            telemetry[f"{telemetry_prefix}.runtime_route.{key}_score"] = numeric
            telemetry[f"{telemetry_prefix}.runtime_route.scores.{key}"] = numeric
    return {
        "kind": "spiraltorch.topos_runtime_adapter",
        "signal": signal,
        "inference_plan": inference_plan,
        "runtime_profile": profile,
        "runtime_route": route,
        "request": request,
        "context_partial": {
            "origin": partial.origin,
            "weight": float(partial.weight),
            "metrics": partial.resolved(),
            "telemetry": telemetry,
        },
    }


def topos_api_llm_request_plan(
    topos: Any | None = None,
    *,
    request: Mapping[str, Any] | None = None,
    request_options: Mapping[str, Any] | None = None,
    bundle_weight: float = 1.0,
    training_gain: float = 1.0,
    origin: str | None = "topos:runtime",
    telemetry_prefix: str = "topos",
    gradient_dim: int = 6,
    **signal_options: Any,
) -> dict[str, Any]:
    """Build merged hosted-LLM request kwargs plus the traced topos adapter."""

    base_request = dict(request or {})
    adapter = topos_runtime_adapter(
        topos,
        bundle_weight=bundle_weight,
        training_gain=training_gain,
        origin=origin,
        telemetry_prefix=telemetry_prefix,
        gradient_dim=gradient_dim,
        request_options=request_options,
        **signal_options,
    )
    request_overrides = dict(adapter.get("request") or {})
    merged_request = dict(base_request)
    merged_request.update(request_overrides)
    return {
        "kind": "spiraltorch.topos_api_llm_request_plan",
        "base_request": base_request,
        "request_overrides": request_overrides,
        "request": merged_request,
        "adapter": adapter,
        "signal": adapter.get("signal"),
        "inference_plan": adapter.get("inference_plan"),
        "runtime_profile": adapter.get("runtime_profile"),
        "runtime_route": adapter.get("runtime_route"),
        "context_partial": adapter.get("context_partial"),
    }


def topos_api_llm_request_kwargs(
    topos: Any | None = None,
    *,
    request: Mapping[str, Any] | None = None,
    request_options: Mapping[str, Any] | None = None,
    bundle_weight: float = 1.0,
    training_gain: float = 1.0,
    origin: str | None = "topos:runtime",
    telemetry_prefix: str = "topos",
    gradient_dim: int = 6,
    **signal_options: Any,
) -> dict[str, Any]:
    """Return only merged hosted-LLM request kwargs from a topos plan."""

    return dict(
        topos_api_llm_request_plan(
            topos,
            request=request,
            request_options=request_options,
            bundle_weight=bundle_weight,
            training_gain=training_gain,
            origin=origin,
            telemetry_prefix=telemetry_prefix,
            gradient_dim=gradient_dim,
            **signal_options,
        )["request"]
    )


def api_llm_zspace_inference_distortion_adapter(
    *,
    desire_pressure: float | None = None,
    desire_stability: float | None = None,
    psi_total: float | None = None,
    coherence: float | None = None,
    distortion_strength: float = 1.0,
    bundle_weight: float = 1.0,
    origin: str | None = "zspace:inference_distortion",
    telemetry_prefix: str = "zspace",
    gradient_dim: int = 6,
    base_temperature: float = 1.0,
    base_top_p: float = 1.0,
    min_temperature: float = 0.05,
    max_temperature: float = 2.0,
    min_top_p: float = 0.05,
    max_top_p: float = 1.0,
    include_temperature: bool = True,
    include_top_p: bool = True,
    include_penalties: bool = False,
    base_frequency_penalty: float = 0.0,
    base_presence_penalty: float = 0.0,
    top_k: int = 64,
    curvature: float = -0.04,
    entropy_target: float | None = 3.0,
    entropy_gain: float = 0.5,
    repression_window: int = 32,
    base_repression_strength: float = 0.75,
    base_last_token_repression: float = 0.25,
    ngram_size: int = 3,
    ngram_window: int = 96,
    base_ngram_repression_strength: float = 0.5,
    ngram_decay: float = 0.9,
    use_native_zspace: bool = True,
    activation_name_contains: Sequence[str] | None = None,
    activation_module_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build a shared Z-space distortion adapter for local HF and API inference.

    Hosted API models cannot expose logits directly, so the adapter translates
    the same desire/psi pressure into request controls plus context telemetry.
    Local HF callers can also pass ``logits_processor_kwargs`` to
    ``ZSpaceRepressionLogitsProcessor`` and ``activation_hook`` to
    ``ZSpaceActivationProbeHook``.
    """

    pressure = _unit_or_default(desire_pressure, 0.5)
    stability = _unit_or_default(desire_stability, 0.65)
    psi = _unit_or_default(psi_total, 0.5)
    coherence_value = _unit_or_default(coherence, stability)
    strength = _non_negative_or_default(distortion_strength, 1.0)
    bundle_weight_value = _non_negative_or_default(bundle_weight, 1.0)
    closure = 1.0 - stability
    distortion_energy = _clamp(
        strength
        * (0.42 * pressure + 0.35 * psi + 0.23 * closure)
        * (1.0 - 0.25 * coherence_value),
        0.0,
        1.0,
    )

    base_temperature_value = max(0.0, float(base_temperature))
    base_top_p_value = _clamp(float(base_top_p), min_top_p, max_top_p)
    temperature = _clamp(
        base_temperature_value * (1.0 + 0.65 * distortion_energy),
        min_temperature,
        max_temperature,
    )
    top_p = _clamp(
        base_top_p_value * (1.0 - 0.35 * distortion_energy + 0.08 * coherence_value),
        min_top_p,
        max_top_p,
    )
    frequency_penalty = _clamp(
        base_frequency_penalty + 0.6 * distortion_energy,
        -2.0,
        2.0,
    )
    presence_penalty = _clamp(
        base_presence_penalty + 0.25 * max(pressure, closure),
        -2.0,
        2.0,
    )

    request: dict[str, float] = {}
    if include_temperature:
        request["temperature"] = float(temperature)
    if include_top_p:
        request["top_p"] = float(top_p)
    if include_penalties:
        request["frequency_penalty"] = float(frequency_penalty)
        request["presence_penalty"] = float(presence_penalty)

    logits_temperature = _clamp(temperature, 0.05, 10.0)
    logits_processor_kwargs = {
        "top_k": int(max(1, top_k)),
        "curvature": float(curvature),
        "temperature": float(logits_temperature),
        "entropy_target": (
            None
            if entropy_target is None
            else max(0.0, float(entropy_target) + distortion_energy)
        ),
        "entropy_gain": float(max(0.0, entropy_gain)),
        "repression_window": int(max(0, repression_window)),
        "repression_strength": float(
            max(0.0, base_repression_strength + 1.25 * distortion_energy)
        ),
        "last_token_repression": float(
            max(0.0, base_last_token_repression + 0.75 * closure)
        ),
        "ngram_size": int(max(0, ngram_size)),
        "ngram_window": int(max(0, ngram_window)),
        "ngram_repression_strength": float(
            max(0.0, base_ngram_repression_strength + distortion_energy)
        ),
        "ngram_decay": _clamp(float(ngram_decay), 0.0, 1.0),
        "use_native_zspace": bool(use_native_zspace),
    }
    activation_hook = {
        "module_names": list(activation_module_names or []),
        "name_contains": list(activation_name_contains or []),
        "intervention_scale": float(_clamp(1.0 - 0.12 * distortion_energy, 0.5, 1.5)),
        "intervention_bias": 0.0,
        "origin": "hf:activation_probe:zspace_distortion",
    }
    metrics = {
        "speed": _clamp(1.0 - 0.35 * distortion_energy, 0.0, 1.0),
        "memory": distortion_energy,
        "stability": stability,
        "frac": psi,
        "drs": pressure - psi,
    }
    gradient_projection = zspace_metric_gradient_projection(
        metrics,
        gradient_dim=gradient_dim,
    )
    metrics["gradient"] = list(gradient_projection["gradient"])
    telemetry = _prefixed(
        {
            "desire.pressure": pressure,
            "desire.stability": stability,
            "psi.total": psi,
            "coherence": coherence_value,
            "distortion.strength": strength,
            "distortion.energy": distortion_energy,
            "request.temperature": temperature,
            "request.top_p": top_p,
            "request.frequency_penalty": frequency_penalty,
            "request.presence_penalty": presence_penalty,
            "logits.repression_strength": logits_processor_kwargs[
                "repression_strength"
            ],
            "logits.ngram_repression_strength": logits_processor_kwargs[
                "ngram_repression_strength"
            ],
            "activation.intervention_scale": activation_hook["intervention_scale"],
        },
        telemetry_prefix,
    )
    return {
        "kind": "spiraltorch.zspace_inference_distortion_adapter",
        "desire": {"pressure": pressure, "stability": stability},
        "psi": {"total": psi},
        "coherence": coherence_value,
        "distortion_energy": distortion_energy,
        "request": request,
        "logits_processor_kwargs": logits_processor_kwargs,
        "activation_hook": activation_hook,
        "context_partial": {
            "origin": origin,
            "weight": bundle_weight_value,
            "metrics": metrics,
            "gradient_basis": gradient_projection["basis"],
            "telemetry": telemetry,
        },
    }


def _is_topos_runtime_adapter(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("kind") == "spiraltorch.topos_runtime_adapter"
    )


def _is_single_topos_sweep_spec(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    if _is_topos_runtime_adapter(value):
        return True
    if any(key in value for key in _TOPOS_SWEEP_SPEC_OPTION_KEYS):
        return True
    return any(key in value for key in _TOPOS_SWEEP_SIGNAL_KEYS)


def _topos_sweep_entries(
    topos_profiles: Any,
    *,
    labels: Sequence[str] | None = None,
) -> list[tuple[str, Any]]:
    if topos_profiles is None:
        raise ValueError("topos_profiles must contain at least one profile")

    label_list = [str(label) for label in labels] if labels is not None else None
    if isinstance(topos_profiles, Mapping) and not _is_single_topos_sweep_spec(
        topos_profiles
    ):
        raw_entries = [(str(label), spec) for label, spec in topos_profiles.items()]
    elif isinstance(topos_profiles, (str, bytes, bytearray)):
        raise TypeError("topos_profiles must be mappings or sequences, not text")
    else:
        try:
            iterator = iter(topos_profiles)
        except TypeError:
            raw_entries = [("topos", topos_profiles)]
        else:
            if _is_single_topos_sweep_spec(topos_profiles):
                raw_entries = [("topos", topos_profiles)]
            else:
                raw_entries = [
                    (
                        label_list[index]
                        if label_list is not None and index < len(label_list)
                        else f"topos-{index}",
                        spec,
                    )
                    for index, spec in enumerate(iterator)
                ]

    if label_list is not None and not (
        isinstance(topos_profiles, Mapping)
        and not _is_single_topos_sweep_spec(topos_profiles)
    ):
        raw_entries = [
            (
                label_list[index] if index < len(label_list) else label,
                spec,
            )
            for index, (label, spec) in enumerate(raw_entries)
        ]
    if not raw_entries:
        raise ValueError("topos_profiles must contain at least one profile")
    return raw_entries


def _merge_mapping_option(
    target: dict[str, Any],
    value: Any,
    *,
    label: str,
) -> None:
    if value is None:
        return
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    target.update(dict(value))


def _topos_adapter_from_sweep_spec(
    spec: Any,
    *,
    label: str,
    request_options: Mapping[str, Any] | None,
    signal_options: Mapping[str, Any] | None,
    adapter_options: Mapping[str, Any] | None,
    gradient_dim: int | None = None,
) -> dict[str, Any]:
    if _is_topos_runtime_adapter(spec):
        return dict(spec)

    profile_request = dict(request_options or {})
    profile_signal = dict(signal_options or {})
    profile_adapter = dict(adapter_options or {})
    topos = spec

    if isinstance(spec, Mapping):
        payload = dict(spec)
        if _is_single_topos_sweep_spec(payload):
            topos = payload.get("topos", None)
            if "topos" not in payload:
                topos = {
                    key: value
                    for key, value in payload.items()
                    if key not in _TOPOS_SWEEP_RESERVED_KEYS
                }
                if not topos:
                    topos = None
            _merge_mapping_option(
                profile_signal,
                payload.get("signal_options"),
                label="signal_options",
            )
            _merge_mapping_option(
                profile_request,
                payload.get("request_options"),
                label="request_options",
            )
            _merge_mapping_option(
                profile_adapter,
                payload.get("adapter_options"),
                label="adapter_options",
            )
            for key in _TOPOS_SWEEP_SIGNAL_KEYS:
                if key in payload:
                    profile_signal[key] = payload[key]
            for key in _TOPOS_SWEEP_REQUEST_KEYS:
                if key in payload:
                    profile_request[key] = payload[key]
            for key in _TOPOS_SWEEP_ADAPTER_KEYS:
                if key in payload:
                    profile_adapter[key] = payload[key]
        else:
            topos = payload

    adapter_request = dict(profile_request)
    inline_request = profile_adapter.pop("request_options", None)
    _merge_mapping_option(
        adapter_request,
        inline_request,
        label="adapter_options.request_options",
    )
    profile_adapter.setdefault("origin", f"topos:sweep:{label}")
    if gradient_dim is not None:
        profile_adapter.setdefault("gradient_dim", gradient_dim)
    profile_adapter["request_options"] = adapter_request
    return topos_runtime_adapter(topos, **profile_adapter, **profile_signal)


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, bytes):
        return content.decode("utf-8", "replace")
    if isinstance(content, Mapping):
        for key in ("text", "output_text", "content"):
            text = _content_text(content.get(key))
            if text:
                return text
        if content.get("type"):
            return ""
        return ""
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        return "".join(_content_text(part) for part in content)
    for key in ("text", "output_text", "content"):
        candidate = getattr(content, key, None)
        if candidate is None or candidate is content:
            continue
        text = _content_text(candidate)
        if text:
            return text
    if getattr(content, "type", None):
        return ""
    if type(content).__name__.lower().endswith("config"):
        return ""
    return str(content)


def _first_choice(response: Any) -> Any:
    choices = _value(response, "choices")
    if isinstance(choices, Sequence) and choices:
        return choices[0]
    return None


def _response_message_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    # Named tuples can be SDK records, not lists of displayable strings.
    # Resolve record fields before traversing plain sequence containers.
    if _value(item, "type") not in (None, "message", "output_text", "text"):
        return ""
    if _value(item, "role") not in (None, "assistant"):
        return ""
    serialized = _maybe_mapping(item)
    if serialized is not None:
        item = serialized
    elif (
        isinstance(item, Sequence)
        and not isinstance(item, (bytes, bytearray))
        and not hasattr(item, "_fields")
        and _value(item, "type") is None
        and _value(item, "role") is None
    ):
        return "".join(_response_message_text(part) for part in item)
    if _value(item, "type") not in (None, "message", "output_text", "text"):
        return ""
    if _value(item, "role") not in (None, "assistant"):
        return ""
    for key in ("text", "output_text", "content"):
        part = _value(item, key)
        if part is not None and part is not item:
            text = _response_message_text(part)
            if text:
                return text
    return ""


def api_llm_text_from_response(response: Any) -> str:
    """Extract message text, not reasoning or tool items in Responses output."""

    output = _value(response, "output")
    if (
        isinstance(output, Sequence)
        and not isinstance(output, (str, bytes, bytearray))
        and output
    ):
        # A non-message item can also have text/content. Do not fall back to
        # concatenated fields when only non-message output was returned.
        return _response_message_text(output)
    text = _content_text(_value(response, "output_text"))
    if text:
        return text

    choice = _first_choice(response)
    if choice is not None:
        message = _value(choice, "message")
        for candidate in (
            _value(message, "content") if message is not None else None,
            _value(choice, "text"),
            _value(choice, "content"),
            _value(choice, "delta"),
        ):
            text = _content_text(candidate)
            if text:
                return text

    for key in ("text", "content", "message"):
        text = _content_text(_value(response, key))
        if text:
            return text
    return ""


def api_llm_usage_from_response(
    response: Any, *, derive_total: bool = True,
) -> dict[str, float]:
    """Normalize token counters, preserving explicitly reported zeroes.

    Set derive_total=False to return only reported counters. By default, a
    missing total is the sum of available input and output counters (zero if
    both are absent). Only derive_total=False includes separate cache counters;
    they are not added implicitly.
    """

    counts, _ = _usage_evidence(response)
    if derive_total:
        counts.pop("cache_creation_input_tokens", None)
        counts.pop("cache_read_input_tokens", None)
        counts.setdefault("total_tokens", counts.get("prompt_tokens", 0.) + counts.get("completion_tokens", 0.))
    return counts


def _usage_evidence(response: Any) -> tuple[dict[str, float], bool]:
    """Return observed counters and whether an uncached sum is defensible."""
    usage = _value(response, "usage")
    envelope = _maybe_mapping(response)
    outer = _maybe_mapping(_value(envelope, "usage")) if envelope is not response else None
    records = [r for r in (outer, _maybe_mapping(usage)) if r is not None] or [usage]

    def counter(source: Any, *names: str) -> float | None:
        for name in names:
            raw = _value(source, name)
            if isinstance(raw, bool):
                continue
            try:
                value = _as_float(raw)
            except OverflowError:
                continue
            if value is not None and value >= 0 and value.is_integer():
                return value
        return None

    result: dict[str, float] = {}
    infer = True
    for key, aliases in (
        ("prompt_tokens", ("input_tokens", "prompt")),
        ("completion_tokens", ("output_tokens", "completion")),
        ("total_tokens", ("total",)),
        ("cache_creation_input_tokens", ()),
        ("cache_read_input_tokens", ()),
    ):
        # A compatibility property can be an estimate, even when positive.
        # Trust explicit wire counters, not a synthetic SDK total.
        observed = {counter(source, key, *aliases) for source in records}
        observed.discard(None)
        if len(observed) > 1:
            infer = False
            continue
        if observed:
            result[key] = observed.pop()
        if not aliases:
            # A positive cache attribute prevents a sum, but cannot replace
            # an explicit wire zero. Some clients omit extension counters.
            extra = counter(usage, key)
            if extra:
                result.setdefault(key, extra)
            if extra or result.get(key):
                infer = False
    return result, infer


def _trace_usage(response: Any, details: Mapping[str, Any]) -> dict[str, float]:
    # Unlike telemetry estimates, a partial sum is not an observed route cost.
    counts, infer = _usage_evidence(response)
    if details.get("category") == "client_error":
        return counts
    # A provider may count cache hits separately or in its input total.
    # Never infer a route cost when the accounting basis is unclear.
    if (
        "total_tokens" not in counts
        and "prompt_tokens" in counts
        and "completion_tokens" in counts
        and infer
    ):
        counts["total_tokens"] = counts["prompt_tokens"] + counts["completion_tokens"]
    return counts


def _observed_usage(event: Mapping[str, Any]) -> dict[str, float]:
    # Older matrix traces stored estimated word counts on transport errors.
    metadata = _mapping_at(event, "response_metadata")
    if _mapping_at(metadata, "stop_details").get("category") == "client_error":
        return {}
    counts = api_llm_usage_from_response(event, derive_total=False)
    # v1 synthesized a total even if one or both components were missing.
    # Keep the original payload intact; don't use ambiguous sums as prices.
    if (
        event.get("schema") == "spiraltorch.api_llm_trace.v1"
        and not {"prompt_tokens", "completion_tokens"} <= counts.keys()
        and counts.get("total_tokens") == counts.get("prompt_tokens", 0) + counts.get("completion_tokens", 0)
    ):
        counts.pop("total_tokens", None)
    return counts


def _sdk_views(value: Any) -> Iterable[Any]:
    if value is None:
        return
    yield value
    mapped = _maybe_mapping(value)
    if mapped is not None and mapped is not value:
        yield mapped


def _named_record(views: list[Any]) -> list[list[Any]]:
    # A singular SDK field can be split across its attribute and dump.
    # Conflicting ids/indices mean even that pairing is not justified.
    for key in ("id", "index"):
        ids = [_value(v, key) for v in views if _value(v, key) is not None]
        if ids and any(value != ids[0] for value in ids[1:]):
            return [[v] for v in views]
    return [views] if views else []


def _ordered_views(records: Sequence[list[Any]]) -> list[tuple[Any, list[Any]]]:
    return [(v, record) for record in records for v in record]


def _child_records(
    parents: Sequence[tuple[Any, list[Any]]], key: str,
) -> tuple[list[list[Any]], list[tuple[Any, list[Any]]]]:
    # Keep reason traversal in SDK order, independent of how stop details
    # are paired. A partial dump can filter or reorder an entire sequence.
    records: list[list[Any]] = []
    ordered: list[tuple[Any, list[Any]]] = []
    indexed: dict[tuple[int, str], list[tuple[int, list[Any]]]] = {}
    for pos, (parent, parent_record) in enumerate(parents):
        items = _value(parent, key)
        if isinstance(items, Sequence) and not isinstance(items, (str, bytes, bytearray)):
            for item in items:
                for record in _named_record(list(_sdk_views(item))):
                    records.append(record)
                    ordered.extend((v, record) for v in record)
                    ident = next((_value(v, "id") for v in record if _value(v, "id")), None)
                    if isinstance(ident, str):
                        indexed.setdefault((id(parent_record), ident), []).append((pos, record))
    aliases: dict[int, list[Any]] = {}
    for matches in indexed.values():
        # A unique id under one parent is evidence of identity. Never
        # splice different outputs, or two occurrences in the same list.
        if len(matches) < 2 or len({pos for pos, _ in matches}) != len(matches):
            continue
        merged = [v for _, record in matches for v in record]
        if len(_named_record(merged)) != 1:
            continue
        first = matches[0][1]
        first[:] = merged
        for _, record in matches[1:]:
            aliases[id(record)] = first
    unique = [record for record in records if id(record) not in aliases]
    return unique, [(v, aliases.get(id(record), record)) for v, record in ordered]


def _record_stop(views: Sequence[Any], *, envelope: bool) -> dict[str, Any]:
    by_category: dict[str, dict[str, Any]] = {}
    for view in views:
        for stop in _sdk_views(_value(view, "stop_details")):
            raw = _value(stop, "category")
            category = raw if isinstance(raw, str) else ""
            fields = by_category.setdefault(category, {})
            if envelope and isinstance(stop, Mapping):
                for key, value in stop.items():
                    if key != "category" and value is not None:
                        fields.setdefault(key, value)
            explanation = _value(stop, "explanation")
            if isinstance(explanation, str):
                fields.setdefault("explanation", explanation)

    # A partial SDK view may contribute a missing detail only when there
    # is no ambiguity about which category it describes.
    extra = by_category.pop("", {})
    if not by_category:
        return extra
    selected = "client_error" if "client_error" in by_category else next(iter(by_category))
    return {
        **(extra if len(by_category) == 1 else {}),
        **by_category[selected],
        "category": selected,
    }


def _response_outcome(response: Any) -> tuple[str | None, dict[str, Any]]:
    envelopes = list(_sdk_views(response))
    choices = [
        group for source in envelopes
        for group in _named_record(list(_sdk_views(_first_choice(source))))
    ]
    roots = _named_record(envelopes)
    sources = choices + roots
    nested = [
        group
        for record in sources
        for group in _named_record([
            item for view in record for item in _sdk_views(_value(view, "message"))
        ])
    ]
    outer = _ordered_views(sources)
    messages = _ordered_views(nested)
    outputs, output_order = _child_records(_ordered_views(roots), "output")
    blocks, block_order = _child_records(outer + messages + output_order, "content")
    records = sources + nested + outputs + blocks
    details = max(
        (_record_stop(record, envelope=len(choices) <= i < len(sources))
         for i, record in enumerate(records)),
        key=lambda d: (d.get("category") == "client_error", bool(d.get("category")), bool(d)),
        default={},
    )
    reason = None
    refused = False
    failure = "incomplete" if details.get("category") == "client_error" else None
    for i, (item, _) in enumerate(outer + messages + output_order + block_order):
        is_outer = i < len(outer)
        if _value(item, "error") is not None:
            return "failed", details
        if _value(item, "incomplete_details") is not None:
            failure = failure or "incomplete"
        if _value(item, "type") == "refusal" or _value(item, "refusal"):
            refused = True
        for key in ("finish_reason", "stop_reason", "status"):
            raw = _value(item, key)
            if not raw:
                continue
            label = str(raw)
            if label.lower() == "refusal":
                refused = True
            elif not _finish_reason_completed(label.lower()):
                if failure is None or failure == "incomplete":
                    failure = label
            elif is_outer and reason is None:
                # Completion of a reasoning/tool block is not completion
                # of the enclosing request.
                reason = label
    return failure or ("refusal" if refused else reason), details


def _response_metadata(response: Any, details: Mapping[str, Any]) -> dict[str, Any]:
    metadata = _maybe_mapping(response) or {}
    payload = {
        key: value
        for key, value in metadata.items()
        if key in {"id", "created", "object", "system_fingerprint"}
    }
    if details:
        payload["stop_details"] = dict(details)
    return payload


def _logprob_to_probability(logprob: Any) -> float | None:
    numeric = _as_float(logprob)
    if numeric is None:
        return None
    if 0.0 <= numeric <= 1.0:
        return numeric
    try:
        return max(0.0, min(1.0, math.exp(numeric)))
    except OverflowError:
        return None


def _top_probability_from_response(response: Any) -> float | None:
    candidates: list[Any] = [response, _first_choice(response)]
    for source in candidates:
        if source is None:
            continue
        for key in ("top_probability", "probability", "confidence"):
            prob = _logprob_to_probability(_value(source, key))
            if prob is not None:
                return prob
        logprobs = _value(source, "logprobs")
        if isinstance(logprobs, Mapping):
            content = logprobs.get("content")
            if isinstance(content, Sequence) and content:
                first = content[0]
                top = _value(first, "top_logprobs")
                if isinstance(top, Sequence) and top:
                    values = [
                        _logprob_to_probability(_value(item, "logprob"))
                        for item in top
                    ]
                    values = [value for value in values if value is not None]
                    if values:
                        return max(values)
                prob = _logprob_to_probability(_value(first, "logprob"))
                if prob is not None:
                    return prob
    return None


def _text_stats(text: str) -> dict[str, float]:
    chars = float(len(text))
    words = float(len([part for part in text.split() if part]))
    if not text:
        return {
            "chars": 0.0,
            "words": 0.0,
            "unique_chars": 0.0,
            "entropy": 0.0,
            "entropy_norm": 0.0,
        }
    counts: dict[str, int] = {}
    for char in text:
        counts[char] = counts.get(char, 0) + 1
    entropy = 0.0
    for count in counts.values():
        probability = count / len(text)
        entropy -= probability * math.log2(probability)
    max_entropy = math.log2(max(2, len(counts)))
    return {
        "chars": chars,
        "words": words,
        "unique_chars": float(len(counts)),
        "entropy": entropy,
        "entropy_norm": entropy / max_entropy if max_entropy > 0.0 else 0.0,
    }


def _word_tokens(value: Any) -> list[str]:
    text = str(value or "").lower()
    tokens: list[str] = []
    current: list[str] = []
    for char in text:
        if char.isalnum():
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current.clear()
    if current:
        tokens.append("".join(current))
    return tokens


def _significant_tokens(value: Any) -> list[str]:
    return [
        token
        for token in _word_tokens(value)
        if token not in _TEXT_QUALITY_STOPWORDS
        and (len(token) > 2 or token in {"ai", "api", "llm", "z"})
    ]


def _trace_text_quality(event: Mapping[str, Any]) -> dict[str, float | None]:
    prompt_tokens = set(_significant_tokens(event.get("prompt")))
    text_tokens = _significant_tokens(event.get("text"))
    text_token_set = set(text_tokens)
    raw_text_token_count = len(_word_tokens(event.get("text")))
    text_token_count = len(text_tokens)
    if text_token_count == 0:
        response_signal_rate = 0.0
        repetition_rate = 1.0
    else:
        response_signal_rate = text_token_count / max(1, raw_text_token_count)
        repetition_rate = 1.0 - (len(text_token_set) / text_token_count)

    prompt_coverage: float | None
    prompt_echo_rate: float | None
    if prompt_tokens:
        overlap = len(prompt_tokens & text_token_set)
        prompt_coverage = overlap / len(prompt_tokens)
        prompt_echo_rate = overlap / max(1, text_token_count)
    else:
        prompt_coverage = None
        prompt_echo_rate = None

    repetition_reward = 1.0 - max(0.0, min(1.0, repetition_rate))
    if prompt_coverage is None:
        text_quality_score = 0.65 * response_signal_rate + 0.35 * repetition_reward
    else:
        text_quality_score = (
            0.60 * prompt_coverage
            + 0.25 * response_signal_rate
            + 0.15 * repetition_reward
        )
    return {
        "prompt_coverage": prompt_coverage,
        "prompt_echo_rate": prompt_echo_rate,
        "response_signal_rate": response_signal_rate,
        "repetition_rate": repetition_rate,
        "text_quality_score": max(0.0, min(1.0, text_quality_score)),
    }


def _estimate_tokens(text: str) -> float:
    if not text:
        return 0.0
    return max(1.0, len(text) / 4.0)


def _runtime_metrics(
    *,
    prompt: str | None,
    text: str,
    usage: Mapping[str, float],
    latency_ms: float | None,
    finish_reason: str | None,
    top_probability: float | None,
) -> tuple[dict[str, float], dict[str, float]]:
    stats = _text_stats(text)
    prompt_tokens = float(usage.get("prompt_tokens", _estimate_tokens(prompt or "")))
    completion_tokens = float(usage.get("completion_tokens", _estimate_tokens(text)))
    total_tokens = float(usage.get("total_tokens", prompt_tokens + completion_tokens))
    latency_seconds = max(0.0, float(latency_ms or 0.0) / 1000.0)
    tokens_per_second = (
        completion_tokens / max(latency_seconds, 1e-6)
        if latency_ms is not None
        else completion_tokens
    )

    finish = (finish_reason or "").lower()
    if finish in {"stop", "completed", "complete", "success", "end_turn", "stop_sequence"}:
        stop_stability = 0.95
    elif finish in {"length", "max_tokens", "incomplete"}:
        stop_stability = 0.45
    elif finish in {"content_filter", "safety"}:
        stop_stability = 0.15
    else:
        stop_stability = 0.65

    probability = top_probability if top_probability is not None else 0.65
    probability = max(0.0, min(1.0, float(probability)))
    speed = math.tanh(tokens_per_second / 64.0)
    memory = math.tanh(total_tokens / 2048.0)
    stability = max(0.0, min(1.0, 0.65 * stop_stability + 0.35 * probability))
    frac = max(0.0, min(1.0, stats["entropy_norm"]))
    drs = math.tanh((completion_tokens - prompt_tokens) / max(1.0, total_tokens))
    telemetry = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "latency_ms": float(latency_ms) if latency_ms is not None else 0.0,
        "tokens_per_second": tokens_per_second,
        "response_chars": stats["chars"],
        "response_words": stats["words"],
        "response_unique_chars": stats["unique_chars"],
        "response_entropy": stats["entropy"],
        "response_entropy_norm": stats["entropy_norm"],
        "top_probability": probability,
    }
    metrics = {
        "speed": speed,
        "memory": memory,
        "stability": stability,
        "frac": frac,
        "drs": drs,
    }
    return metrics, telemetry


def _prefixed(payload: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    if not prefix:
        return dict(payload)
    return {f"{prefix}.{key}": value for key, value in payload.items()}


def _response_model(response: Any) -> str | None:
    value = _value(response, "model")
    return str(value) if value else None


def _create_openai_client(
    *,
    client: Any | None,
    client_factory: Callable[..., Any] | None,
    client_kwargs: Mapping[str, Any] | None,
) -> Any:
    if client is not None:
        return client
    if client_factory is None:
        try:
            from openai import OpenAI  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover - depends on optional SDK.
            raise RuntimeError(
                "OpenAI SDK is required for the OpenAI adapter; "
                f"install it with `{_OPENAI_INSTALL_HINT}` or pass a client."
            ) from exc
        client_factory = OpenAI
    return client_factory(**dict(client_kwargs or {}))


def _create_anthropic_client(
    *,
    client: Any | None,
    client_factory: Callable[..., Any] | None,
    client_kwargs: Mapping[str, Any] | None,
) -> Any:
    if client is not None:
        return client
    if client_factory is None:
        try:
            from anthropic import Anthropic  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover - depends on optional SDK.
            raise RuntimeError(
                "Anthropic SDK is required for the Anthropic adapter; "
                f"install it with `{_ANTHROPIC_INSTALL_HINT}` or pass a client."
            ) from exc
        client_factory = Anthropic
    return client_factory(**dict(client_kwargs or {}))


def _resolve_create(root: Any, path: Sequence[str]) -> Callable[..., Any]:
    target = root
    for name in path:
        target = _value(target, name)
        if target is None:
            dotted = ".".join(path)
            raise AttributeError(f"client does not expose {dotted}.create")
    create = _value(target, "create")
    if not callable(create):
        dotted = ".".join(path)
        raise AttributeError(f"client does not expose callable {dotted}.create")
    return create


def _merge_request(
    defaults: Mapping[str, Any],
    overrides: Mapping[str, Any],
    *,
    model: str | None,
) -> dict[str, Any]:
    request = dict(defaults)
    request.update(overrides)
    if model is not None:
        request.setdefault("model", model)
    return request


def _filter_supported_request_kwargs(
    create: Callable[..., Any],
    request: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        signature = inspect.signature(create)
    except (TypeError, ValueError):
        return dict(request)
    parameters = signature.parameters
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        return dict(request)
    accepted = {
        name
        for name, param in parameters.items()
        if param.kind
        in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }
    }
    if not accepted:
        return dict(request)
    return {key: value for key, value in request.items() if key in accepted}


def _request_filter_report(
    original: Mapping[str, Any],
    filtered: Mapping[str, Any],
    *,
    retry_dropped_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    dropped = sorted(str(key) for key in set(original) - set(filtered))
    report = {
        "original_key_count": len(original),
        "sent_key_count": len(filtered),
        "sent_keys": sorted(str(key) for key in filtered),
        "dropped_keys": dropped,
        "dropped_key_count": len(dropped),
    }
    retry_dropped = sorted(set(str(key) for key in retry_dropped_keys or []))
    if retry_dropped:
        report["retry_dropped_keys"] = retry_dropped
        report["retry_dropped_key_count"] = len(retry_dropped)
    return report


def _unsupported_request_param(exc: Exception, request: Mapping[str, Any]) -> str | None:
    candidates: list[Any] = [getattr(exc, "param", None)]
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        error = body.get("error")
        if isinstance(error, Mapping):
            candidates.append(error.get("param"))
        candidates.append(body.get("param"))
    response = getattr(exc, "response", None)
    json_method = getattr(response, "json", None)
    if callable(json_method):
        try:
            payload = json_method()
        except Exception:
            payload = None
        if isinstance(payload, Mapping):
            error = payload.get("error")
            if isinstance(error, Mapping):
                candidates.append(error.get("param"))
            candidates.append(payload.get("param"))

    for candidate in candidates:
        if isinstance(candidate, str) and candidate in request:
            return candidate

    message = str(exc)
    if "Unsupported parameter" not in message and "unsupported parameter" not in message:
        return None
    for quote in ("'", '"'):
        marker = f"parameter: {quote}"
        start = message.find(marker)
        if start >= 0:
            start += len(marker)
            end = message.find(quote, start)
            if end > start:
                candidate = message[start:end]
                if candidate in request:
                    return candidate
    for key in request:
        if str(key) in message:
            return str(key)
    return None


def _create_with_unsupported_param_retry(
    create: Callable[..., Any],
    request: Mapping[str, Any],
    *,
    max_retries: int = 8,
) -> tuple[Any, dict[str, Any], list[str]]:
    filtered = _filter_supported_request_kwargs(create, request)
    required = {"input", "messages", "model", "prompt"} & request.keys()
    if not required.issubset(filtered):
        raise TypeError("client does not accept a required request field")
    retry_dropped: list[str] = []
    while True:
        try:
            return create(**filtered), filtered, retry_dropped
        except Exception as exc:
            param = _unsupported_request_param(exc, filtered)
            if (
                param is None
                or param not in filtered
                or param in required
                or len(retry_dropped) >= max(0, int(max_retries))
            ):
                raise
            retry_dropped.append(param)
            filtered = {key: value for key, value in filtered.items() if key != param}


class _HostedInvoke:
    """Keep normal SDK compatibility separate from fixed, single-attempt views."""

    def __init__(
        self, family: str, client: Any, client_factory: Callable[..., Any] | None,
        client_kwargs: Mapping[str, Any] | None, model: str | None,
        defaults: Mapping[str, Any], *, input_key: str = "input",
        strict_request: bool = False, system: str | None = None,
        messages: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self.family = family
        self._client = client
        self._factory = client_factory
        self._client_kwargs = dict(client_kwargs or {})
        self._model = model
        self._defaults = defaults
        self._input_key = input_key
        self._strict = strict_request
        self._system = system
        self._messages = messages
        self.last_request_filter: dict[str, Any] | None = None

    def _create(self, *, orbit: bool) -> Callable[..., Any]:
        kwargs = dict(self._client_kwargs)
        if orbit:
            if kwargs.setdefault("max_retries", 0) != 0:
                raise ValueError("choice orbits require max_retries=0")
        factory = (
            _create_anthropic_client if self.family == "messages" else _create_openai_client
        )
        client = factory(client=self._client, client_factory=self._factory, client_kwargs=kwargs)
        if orbit and _value(client, "max_retries") != 0:
            raise ValueError("choice orbits require a client with max_retries=0")
        if not orbit:
            self._client = client
        path = ("chat", "completions") if self.family == "chat" else (self.family,)
        return _resolve_create(client, path)

    def _request(self, overrides: Mapping[str, Any]) -> dict[str, Any]:
        request = _merge_request(self._defaults, overrides, model=self._model)
        if self.family == "messages" and self._system is not None:
            request.setdefault("system", self._system)
        return request

    def _send(
        self, create: Callable[..., Any], prompt: str, request: dict[str, Any],
        *, strict: bool, messages: Sequence[Mapping[str, Any]] | None,
    ) -> Any:
        self.last_request_filter = None
        if self.family == "responses":
            if strict and self._input_key in request:
                raise ValueError("strict_request does not allow overriding the prompt")
            request.setdefault(self._input_key, prompt)
        else:
            prior = request.pop("messages", None)
            request["messages"] = _chat_messages(
                prompt, system=self._system if self.family == "chat" else None,
                messages=prior if prior is not None else messages,
            )
        if strict:
            response, filtered, dropped = create(**request), request, []
        else:
            response, filtered, dropped = _create_with_unsupported_param_retry(create, request)
        self.last_request_filter = _request_filter_report(
            request, filtered, retry_dropped_keys=dropped,
        )
        return response

    def __call__(self, prompt: str, **overrides: Any) -> Any:
        self.last_request_filter = None
        return self._send(
            self._create(orbit=False), prompt, self._request(overrides),
            strict=self._strict, messages=self._messages,
        )

    def prepare_orbit(
        self, overrides: Mapping[str, Any], model: str | None,
    ) -> tuple[Callable[[str], Any], str]:
        self.last_request_filter = None
        request = deepcopy(self._request(overrides))
        if self._input_key != "input" or {"input", "messages", "prompt", "extra_body"} & request.keys():
            raise ValueError("choice adapter must not override the presentation")
        if request.get("stream") or request.get("n", 1) != 1:
            raise ValueError("choice adapter requires one non-streaming response")
        requested = request.setdefault("model", model)
        if not isinstance(requested, str) or not requested.strip():
            raise ValueError("choice adapter needs a model")
        if any(m is not None and m != requested for m in (model, self._model)):
            raise ValueError("choice adapter and runtime model disagree")
        messages = deepcopy(self._messages)
        create = self._create(orbit=True)

        def send(prompt: str) -> Any:
            return self._send(
                create, prompt, deepcopy(request), strict=True, messages=deepcopy(messages),
            )

        return send, requested


def make_openai_responses_invoke(
    *,
    client: Any | None = None,
    client_factory: Callable[..., Any] | None = None,
    client_kwargs: Mapping[str, Any] | None = None,
    model: str | None = None,
    input_key: str = "input",
    strict_request: bool = False,
    **request_defaults: Any,
) -> Callable[..., Any]:
    """Return a callable that sends prompts through OpenAI's Responses API.

    The returned callable is compatible with :meth:`ApiLLMZSpaceRuntime.call`.
    It imports ``openai`` lazily, so SpiralTorch remains usable without the SDK
    until this adapter is invoked. With strict_request=True, never remove an
    argument or retry a rejected request. SDK-level retries are independent:
    use client_kwargs={"max_retries": 0} or an equivalent configured client.
    """

    return _HostedInvoke(
        "responses", client, client_factory, client_kwargs, model, request_defaults,
        input_key=input_key, strict_request=strict_request,
    )


def make_anthropic_messages_invoke(
    *,
    client: Any | None = None,
    client_factory: Callable[..., Any] | None = None,
    client_kwargs: Mapping[str, Any] | None = None,
    model: str | None = None,
    system: str | None = None,
    messages: Sequence[Mapping[str, Any]] | None = None,
    **request_defaults: Any,
) -> Callable[..., Any]:
    """Return a callable that sends prompts through Anthropic Messages."""

    return _HostedInvoke(
        "messages", client, client_factory, client_kwargs, model, request_defaults,
        system=system, messages=messages,
    )


def _chat_messages(
    prompt: str,
    *,
    system: str | None,
    messages: Sequence[Mapping[str, Any]] | None,
) -> list[Mapping[str, Any]]:
    result: list[Mapping[str, Any]] = []
    if system:
        result.append({"role": "system", "content": system})
    if messages:
        result.extend(dict(message) for message in messages)
    result.append({"role": "user", "content": prompt})
    return result


def make_openai_chat_invoke(
    *,
    client: Any | None = None,
    client_factory: Callable[..., Any] | None = None,
    client_kwargs: Mapping[str, Any] | None = None,
    model: str | None = None,
    system: str | None = None,
    messages: Sequence[Mapping[str, Any]] | None = None,
    **request_defaults: Any,
) -> Callable[..., Any]:
    """Return a callable that sends prompts through OpenAI chat completions."""

    return _HostedInvoke(
        "chat", client, client_factory, client_kwargs, model, request_defaults,
        system=system, messages=messages,
    )


def api_llm_partial_from_response(
    response: Any,
    *,
    prompt: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    latency_ms: float | None = None,
    bundle_weight: float = 1.0,
    origin: str | None = "api_llm",
    telemetry_prefix: str = "api_llm",
    gradient_dim: int = 4,
) -> ZSpacePartialBundle:
    """Convert an API-model LLM response into a Z-space partial bundle."""

    text = api_llm_text_from_response(response)
    usage = api_llm_usage_from_response(response, derive_total=False)
    finish_reason, _ = _response_outcome(response)
    top_probability = _top_probability_from_response(response)
    metrics, telemetry = _runtime_metrics(
        prompt=prompt,
        text=text,
        usage=usage,
        latency_ms=latency_ms,
        finish_reason=finish_reason,
        top_probability=top_probability,
    )
    gradient_projection = zspace_metric_gradient_projection(
        metrics,
        gradient_dim=gradient_dim,
    )
    metrics["gradient"] = list(gradient_projection["gradient"])

    numeric_telemetry: dict[str, Any] = dict(telemetry)
    if provider:
        numeric_telemetry["provider_present"] = 1.0
    if model or _response_model(response):
        numeric_telemetry["model_present"] = 1.0
    if finish_reason:
        finish = finish_reason.lower()
        numeric_telemetry["finish_reason_stop"] = 1.0 if finish == "stop" else 0.0
        numeric_telemetry["finish_reason_refusal"] = 1.0 if finish == "refusal" else 0.0
    numeric_telemetry["empty_text"] = 1.0 if not text.strip() else 0.0

    return ZSpacePartialBundle(
        metrics,
        weight=max(0.0, float(bundle_weight)),
        origin=origin,
        telemetry=_prefixed(numeric_telemetry, telemetry_prefix),
        gradient_basis=gradient_projection["basis"],
    )


@dataclass(frozen=True)
class ApiLLMTrace:
    """Serializable trace of an API LLM response fused into Z-space."""

    provider: str | None
    model: str | None
    prompt: str | None
    text: str
    finish_reason: str | None
    latency_ms: float | None
    usage: Mapping[str, float]
    metrics: Mapping[str, Any]
    telemetry: Mapping[str, Any]
    inference: Any | None = None
    device_preflight: Mapping[str, Any] | None = None
    response_metadata: Mapping[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        inference_payload = None
        if self.inference is not None:
            as_dict = getattr(self.inference, "as_dict", None)
            inference_payload = as_dict() if callable(as_dict) else self.inference
        telemetry = dict(self.telemetry)
        telemetry.update(_inference_telemetry_payload(inference_payload))
        return {
            "provider": self.provider,
            "model": self.model,
            "prompt": self.prompt,
            "text": self.text,
            "finish_reason": self.finish_reason,
            "latency_ms": self.latency_ms,
            "usage": dict(self.usage),
            "metrics": dict(self.metrics),
            "telemetry": telemetry,
            "inference": inference_payload,
            "device_preflight": (
                None
                if self.device_preflight is None
                else dict(self.device_preflight)
            ),
            "response_metadata": (
                None
                if self.response_metadata is None
                else dict(self.response_metadata)
            ),
        }


def _inference_telemetry_payload(inference: Any) -> dict[str, Any]:
    if not isinstance(inference, Mapping):
        return {}
    telemetry = inference.get("telemetry")
    if not isinstance(telemetry, Mapping):
        return {}
    payload = telemetry.get("payload")
    if isinstance(payload, Mapping):
        return dict(payload)
    return dict(telemetry)


def api_llm_trace_from_response(
    response: Any,
    *,
    prompt: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    latency_ms: float | None = None,
    bundle_weight: float = 1.0,
    telemetry_prefix: str = "api_llm",
    inference: Any | None = None,
    device_preflight: Mapping[str, Any] | None = None,
    gradient_dim: int = 4,
) -> ApiLLMTrace:
    """Build a serializable trace without owning the runtime lifecycle."""

    bundle = api_llm_partial_from_response(
        response,
        prompt=prompt,
        provider=provider,
        model=model,
        latency_ms=latency_ms,
        bundle_weight=bundle_weight,
        telemetry_prefix=telemetry_prefix,
        gradient_dim=gradient_dim,
    )
    finish_reason, details = _response_outcome(response)
    return ApiLLMTrace(
        provider=provider,
        model=model or _response_model(response),
        prompt=prompt,
        text=api_llm_text_from_response(response),
        finish_reason=finish_reason,
        latency_ms=latency_ms,
        usage=_trace_usage(response, details),
        metrics=bundle.resolved(),
        telemetry=bundle.telemetry_payload() or {},
        inference=inference,
        device_preflight=device_preflight,
        response_metadata=_response_metadata(response, details),
    )


def _trace_payload(trace: ApiLLMTrace | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(trace, ApiLLMTrace):
        return trace.as_dict()
    return dict(trace)


def _context_gradient_basis(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("context partial gradient_basis must be a string")
    return value


def _context_bundle_from_mapping(mapping: Mapping[str, Any]) -> ZSpacePartialBundle:
    context = mapping.get("context_partial")
    if isinstance(context, Mapping):
        return _context_bundle_from_mapping(context)
    metrics = mapping.get("metrics")
    if isinstance(metrics, Mapping):
        return ZSpacePartialBundle(
            metrics,
            weight=float(1.0 if mapping.get("weight") is None else mapping["weight"]),
            origin=None if mapping.get("origin") is None else str(mapping.get("origin")),
            telemetry=(
                dict(mapping.get("telemetry"))
                if isinstance(mapping.get("telemetry"), Mapping)
                else None
            ),
            gradient_basis=_context_gradient_basis(mapping.get("gradient_basis")),
        )
    return ZSpacePartialBundle(mapping)


def _normalise_context_partials(context_partials: Any) -> list[ZSpacePartialBundle]:
    if context_partials is None:
        return []
    if isinstance(context_partials, ZSpacePartialBundle):
        return [context_partials]
    if isinstance(context_partials, Mapping):
        return [_context_bundle_from_mapping(context_partials)]
    if isinstance(context_partials, (str, bytes, bytearray)):
        raise TypeError(
            "context_partials must be partial mappings or ZSpacePartialBundle values"
        )

    bundles: list[ZSpacePartialBundle] = []
    try:
        iterator = iter(context_partials)
    except TypeError as exc:
        raise TypeError(
            "context_partials must be partial mappings or ZSpacePartialBundle values"
        ) from exc
    for partial in iterator:
        if partial is None:
            continue
        if isinstance(partial, ZSpacePartialBundle):
            bundles.append(partial)
        elif isinstance(partial, Mapping):
            bundles.append(_context_bundle_from_mapping(partial))
        else:
            raise TypeError(
                "context_partials must contain partial mappings or ZSpacePartialBundle values"
            )
    return bundles


def _iter_runtime_adapters(runtime_adapter: Any) -> list[Mapping[str, Any]]:
    if runtime_adapter is None:
        return []
    if isinstance(runtime_adapter, Mapping):
        return [runtime_adapter]
    if isinstance(runtime_adapter, (str, bytes, bytearray)):
        raise TypeError("runtime_adapter must be a mapping or sequence of mappings")
    try:
        iterator = iter(runtime_adapter)
    except TypeError as exc:
        raise TypeError("runtime_adapter must be a mapping or sequence of mappings") from exc
    adapters: list[Mapping[str, Any]] = []
    for adapter in iterator:
        if adapter is None:
            continue
        if not isinstance(adapter, Mapping):
            raise TypeError("runtime_adapter sequences must contain mappings")
        adapters.append(adapter)
    return adapters


def _runtime_call_inputs(
    context_partials: Any, runtime_adapter: Any, overrides: Mapping[str, Any],
) -> tuple[list[ZSpacePartialBundle], dict[str, Any]]:
    """Consume even a single-pass adapter sequence once, before invoking the provider."""
    bundles = _normalise_context_partials(context_partials)
    request: dict[str, Any] = {}
    for adapter in _iter_runtime_adapters(runtime_adapter):
        payload = adapter.get("request")
        if payload is not None:
            if not isinstance(payload, Mapping):
                raise TypeError("runtime_adapter request must be a mapping")
            request.update(payload)
        context = {k: v for k, v in adapter.items() if k != "request"}
        if context:
            bundles.append(_context_bundle_from_mapping(context))
    request.update(overrides)
    return [bundle._replayable() for bundle in bundles], request


def _call_model(
    invoke: Callable[..., Any], request: dict[str, Any], model: str | None,
) -> str | None:
    """Keep the request and trace on a single model, including suite calls."""
    candidates = [model]
    if "model" in request:
        if not isinstance(request["model"], str) or not request["model"].strip():
            raise ValueError("invalid requested model")
        candidates.append(request["model"])
    if isinstance(invoke, _HostedInvoke):
        candidates.append(invoke._model)
        if any(isinstance(body, Mapping) and "model" in body for body in (
            invoke._defaults.get("extra_body"), request.get("extra_body"),
        )):
            raise ValueError("model must not be overridden via extra_body")
    resolved = next((name for name in candidates if name is not None), None)
    if any(name is not None and name != resolved for name in candidates):
        raise ValueError("adapter and runtime model disagree")
    if isinstance(invoke, _HostedInvoke) and resolved is not None:
        request["model"] = resolved
    return resolved


def _format_prompt_scalar(value: Any, *, precision: int = 6) -> str | None:
    number = _finite_float(value)
    if number is not None:
        return f"{number:.{max(1, int(precision))}g}"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str) and value:
        return value[:80]
    return None


def _format_prompt_sequence(
    values: Any,
    *,
    max_items: int,
    precision: int,
) -> str | None:
    if isinstance(values, (str, bytes, bytearray)):
        return None
    try:
        iterator = iter(values)
    except TypeError:
        return None
    rendered: list[str] = []
    for value in iterator:
        scalar = _format_prompt_scalar(value, precision=precision)
        if scalar is None:
            continue
        rendered.append(scalar)
        if len(rendered) >= max(0, int(max_items)):
            break
    if not rendered:
        return None
    return "[" + ", ".join(rendered) + "]"


def _format_prompt_mapping(
    values: Mapping[str, Any],
    *,
    max_items: int,
    precision: int,
) -> str:
    parts: list[str] = []
    for key in sorted(values):
        value = values[key]
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            rendered = _format_prompt_sequence(
                value,
                max_items=6,
                precision=precision,
            )
        else:
            rendered = _format_prompt_scalar(value, precision=precision)
        if rendered is None:
            continue
        parts.append(f"{key}={rendered}")
        if len(parts) >= max(0, int(max_items)):
            break
    return ", ".join(parts)


def format_api_llm_context_prompt(
    prompt: str,
    context_partials: Any,
    *,
    header: str = "SpiralTorch Z-space context",
    max_partials: int = 4,
    max_metrics: int = 8,
    max_telemetry: int = 16,
    precision: int = 6,
) -> str:
    """Prepend bounded Z-space context details to an API-model prompt.

    The formatter is intentionally plain text and opt-in: it lets callers hand
    context partial telemetry to a hosted model while the runtime still records
    the original user prompt in traces.
    """

    bundles = [b for b in _normalise_context_partials(context_partials) if b.weight > 0]
    if not bundles:
        return prompt

    lines = [f"{header}:"]
    for index, bundle in enumerate(bundles[: max(0, int(max_partials))], start=1):
        origin = bundle.origin or "partial"
        lines.append(f"- partial {index}: origin={origin} weight={bundle.weight:.6g}")
        metrics = bundle.resolved()
        metric_line = _format_prompt_mapping(
            metrics,
            max_items=max_metrics,
            precision=precision,
        )
        if metric_line:
            lines.append(f"  metrics: {metric_line}")
        telemetry = bundle.telemetry_payload()
        if telemetry:
            telemetry_line = _format_prompt_mapping(
                dict(telemetry),
                max_items=max_telemetry,
                precision=precision,
            )
            if telemetry_line:
                lines.append(f"  telemetry: {telemetry_line}")
    if len(bundles) > max(0, int(max_partials)):
        lines.append(f"- omitted_partials={len(bundles) - max(0, int(max_partials))}")
    lines.append("Use only the context above when referring to SpiralTorch telemetry.")
    lines.append("")
    lines.append(f"User prompt: {prompt}")
    return "\n".join(lines)


def _iter_wasm_report_inputs(reports: Any) -> list[tuple[str | None, Any]]:
    if reports is None:
        return []
    if isinstance(reports, (str, os.PathLike)):
        return [(None, reports)]
    if isinstance(reports, Mapping):
        if "schema" in reports or "kind" in reports:
            return [(None, reports)]
        return [(str(label), report) for label, report in reports.items()]
    if isinstance(reports, (bytes, bytearray)):
        raise TypeError("wasm reports must be paths, mappings, or sequences")
    try:
        return [(None, report) for report in reports]
    except TypeError as exc:
        raise TypeError("wasm reports must be paths, mappings, or sequences") from exc


def api_llm_wasm_context_partials(
    reports: Any,
    *,
    bundle_weight: float = 1.0,
    origin: str | None = None,
    telemetry_prefix: str = "wasm",
    gradient_dim: int = 8,
) -> list[ZSpacePartialBundle]:
    """Convert one or more WASM reports into API-LLM runtime context partials."""

    from .wasm_reports import wasm_report_to_zspace_partial

    partials: list[ZSpacePartialBundle] = []
    for label, report in _iter_wasm_report_inputs(reports):
        partial_origin = origin
        if partial_origin is None and label:
            partial_origin = f"wasm:{label}"
        partials.append(
            wasm_report_to_zspace_partial(
                report,
                bundle_weight=bundle_weight,
                origin=partial_origin,
                telemetry_prefix=telemetry_prefix,
                gradient_dim=gradient_dim,
            )
        )
    return partials


def api_llm_geometry_context_partials(
    probes: Any,
    *,
    max_probes: int | None = None,
    bundle_weight: float = 1.0,
    telemetry_prefix: str = "geometry",
    gradient_dim: int = 8,
    include_consensus: bool = False,
    consensus_only: bool = False,
    consensus_weight: float | None = None,
    consensus_strategy: str = "mean",
    consensus_origin: str = "geometry:consensus",
) -> list[ZSpacePartialBundle]:
    """Convert WASM geometry probes into API-LLM runtime context partials."""

    from .geometry_context import build_geometry_probe_context

    partials, _metadata = build_geometry_probe_context(
        probes,
        max_probes=max_probes,
        bundle_weight=bundle_weight,
        telemetry_prefix=telemetry_prefix,
        gradient_dim=gradient_dim,
        include_consensus=include_consensus,
        consensus_only=consensus_only,
        consensus_weight=consensus_weight,
        consensus_strategy=consensus_strategy,
        consensus_origin=consensus_origin,
    )
    return partials


def write_api_llm_trace_jsonl(
    traces: Iterable[ApiLLMTrace | Mapping[str, Any]],
    path: str | Path,
    *,
    event_type: str = "ApiLLMTrace",
) -> str:
    """Write API LLM Z-space traces as JSONL events."""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for step, trace in enumerate(traces):
            payload = _trace_payload(trace)
            record = {
                "event_type": event_type,
                "schema": _API_LLM_TRACE_SCHEMA,
                "step": step,
                "ts": time.time(),
                "payload": payload,
            }
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    return str(out_path)


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                yield row


def _normalise_trace_record(
    record: Mapping[str, Any],
    *,
    event_type: str,
) -> dict[str, Any] | None:
    payload = record.get("payload")
    record_type = record.get("event_type") or record.get("type") or record.get("kind")
    if isinstance(payload, Mapping) and (record_type in {event_type, None}):
        event = dict(payload)
        telemetry = dict(_mapping_at(event, "telemetry"))
        telemetry.update(_inference_telemetry_payload(event.get("inference")))
        if telemetry:
            event["telemetry"] = telemetry
        for key in ("step", "ts", "schema"):
            if key in record and key not in event:
                event[key] = record[key]
        return event
    if {"text", "metrics", "usage"}.issubset(record.keys()):
        event = dict(record)
        telemetry = dict(_mapping_at(event, "telemetry"))
        telemetry.update(_inference_telemetry_payload(event.get("inference")))
        if telemetry:
            event["telemetry"] = telemetry
        return event
    return None


def load_api_llm_trace_events(
    path: str | Path,
    *,
    event_type: str = "ApiLLMTrace",
) -> list[dict[str, Any]]:
    """Load API LLM Z-space trace JSONL rows written by SpiralTorch."""

    events: list[dict[str, Any]] = []
    for record in _iter_jsonl(Path(path)):
        event = _normalise_trace_record(record, event_type=event_type)
        if event is not None:
            events.append(event)
    return events


def _count_labels(values: Iterable[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        if value is None or value == "":
            continue
        label = str(value)
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def _stats(values: Iterable[Any]) -> dict[str, float]:
    numeric = [value for value in (_finite_float(item) for item in values) if value is not None]
    if not numeric:
        return {"count": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "last": 0.0}
    return {
        "count": float(len(numeric)),
        "min": min(numeric),
        "max": max(numeric),
        "mean": sum(numeric) / len(numeric),
        "last": numeric[-1],
    }


def _mapping_at(source: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = source.get(key)
    return value if isinstance(value, Mapping) else {}


def _trace_confidence(event: Mapping[str, Any]) -> float | None:
    inference = _mapping_at(event, "inference")
    return _finite_float(inference.get("confidence"))


def _trace_runtime_status(event: Mapping[str, Any]) -> str | None:
    preflight = _mapping_at(event, "device_preflight")
    for key in (
        "runtime_status",
        "effective_backend_runtime_status",
        "requested_backend_runtime_status",
    ):
        value = preflight.get(key)
        if value:
            return str(value)
    return None


def _trace_runtime_ready(event: Mapping[str, Any]) -> bool | None:
    preflight = _mapping_at(event, "device_preflight")
    value = preflight.get("runtime_ready")
    if isinstance(value, bool):
        return value
    value = preflight.get("effective_backend_runtime_ready")
    return value if isinstance(value, bool) else None


def _preview(value: Any, *, limit: int = 160) -> str | None:
    if value is None:
        return None
    text = str(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def _trace_step(event: Mapping[str, Any]) -> int | None:
    step = event.get("step")
    if isinstance(step, bool):
        return None
    if isinstance(step, (int, float)):
        return int(step)
    return None


def _finish_reason_label(event: Mapping[str, Any]) -> str:
    if _trace_stop_details_category(event) == "client_error":
        return "incomplete"
    value = event.get("finish_reason")
    return str(value).lower() if value else ""


def _trace_has_text(event: Mapping[str, Any]) -> bool:
    return bool(str(event.get("text") or "").strip())


def _trace_stop_details_category(event: Mapping[str, Any]) -> str | None:
    metadata = _mapping_at(event, "response_metadata")
    stop_details = metadata.get("stop_details")
    if not isinstance(stop_details, Mapping):
        return None
    category = stop_details.get("category")
    return str(category) if category not in {None, ""} else None


def _wasm_ready_summary(
    rows: Sequence[Mapping[str, Any]],
    key: str,
) -> dict[str, float]:
    values = [_finite_float(row.get(key)) for row in rows]
    observed = [value for value in values if value is not None]
    ready_count = sum(1 for value in observed if value > 0.0)
    return {
        "observed_count": float(len(observed)),
        "ready_count": float(ready_count),
        "ready_rate": ready_count / len(observed) if observed else 0.0,
    }


def _summarize_wasm_context_telemetry(
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize browser-side WASM telemetry fused into API LLM traces."""

    rows = [
        _mapping_at(event, "telemetry")
        for event in events
        if any(str(key).startswith("wasm.") for key in _mapping_at(event, "telemetry"))
    ]
    families: dict[str, int] = {}
    for row in rows:
        for key, value in row.items():
            key_text = str(key)
            if not key_text.startswith("wasm.family_"):
                continue
            if (_finite_float(value) or 0.0) <= 0.0:
                continue
            family = key_text.removeprefix("wasm.family_")
            families[family] = families.get(family, 0) + 1
    return {
        "observed_count": len(rows),
        "observed_rate": len(rows) / len(events) if events else 0.0,
        "families": dict(sorted(families.items())),
        "loss": _stats(row.get("wasm.loss") for row in rows),
        "stability_hint": _stats(row.get("wasm.stability_hint") for row in rows),
        "work_units": _stats(row.get("wasm.work_units") for row in rows),
        "webgpu_available": _wasm_ready_summary(rows, "wasm.webgpu_available"),
        "webgpu_device_ready": _wasm_ready_summary(
            rows,
            "wasm.webgpu_device_ready",
        ),
    }


def _summarize_topos_context_telemetry(
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize open-topos hints fused into API LLM traces."""

    rows = [
        _mapping_at(event, "telemetry")
        for event in events
        if any(str(key).startswith("topos.") for key in _mapping_at(event, "telemetry"))
    ]
    return {
        "observed_count": len(rows),
        "observed_rate": len(rows) / len(events) if events else 0.0,
        "closure_pressure": _stats(row.get("topos.closure_pressure") for row in rows),
        "openness": _stats(row.get("topos.openness") for row in rows),
        "guard_strength": _stats(row.get("topos.guard_strength") for row in rows),
        "learning_rate_scale": _stats(
            row.get("topos.learning_rate_scale") for row in rows
        ),
        "temperature_scale": _stats(
            row.get("topos.temperature_scale") for row in rows
        ),
        "training_gradient_bias_scale": _stats(
            row.get("topos.training_hints.gradient_bias_scale") for row in rows
        ),
        "training_clip_scale": _stats(
            row.get("topos.training_hints.clip_scale") for row in rows
        ),
        "training_momentum_damping": _stats(
            row.get("topos.training_hints.momentum_damping") for row in rows
        ),
        "training_plan_rate_scale": _stats(
            row.get("topos.training_plan.rate_scale") for row in rows
        ),
        "training_plan_effective_gradient_bias_scale": _stats(
            row.get("topos.training_plan.effective_gradient_bias_scale") for row in rows
        ),
        "training_plan_effective_momentum_damping": _stats(
            row.get("topos.training_plan.effective_momentum_damping") for row in rows
        ),
        "optimizer_rate_scale": _stats(
            row.get("topos.optimizer_effect.rate_scale") for row in rows
        ),
        "optimizer_raw_rate_scale": _stats(
            row.get("topos.optimizer_effect.raw_rate_scale") for row in rows
        ),
        "optimizer_effective_gradient_bias_scale": _stats(
            row.get("topos.optimizer_effect.effective_gradient_bias_scale") for row in rows
        ),
        "optimizer_effective_momentum_damping": _stats(
            row.get("topos.optimizer_effect.effective_momentum_damping") for row in rows
        ),
        "optimizer_hyper_learning_rate": _stats(
            row.get("topos.optimizer_effect.hyper_learning_rate") for row in rows
        ),
        "optimizer_real_learning_rate": _stats(
            row.get("topos.optimizer_effect.real_learning_rate") for row in rows
        ),
        "inference_plan_temperature": _stats(
            row.get("topos.inference_plan.temperature") for row in rows
        ),
        "inference_plan_top_p": _stats(
            row.get("topos.inference_plan.top_p") for row in rows
        ),
        "inference_plan_frequency_penalty": _stats(
            row.get("topos.inference_plan.frequency_penalty") for row in rows
        ),
        "inference_plan_presence_penalty": _stats(
            row.get("topos.inference_plan.presence_penalty") for row in rows
        ),
        "inference_plan_context_weight": _stats(
            row.get("topos.inference_plan.context_weight") for row in rows
        ),
        "inference_top_p_scale": _stats(
            row.get("topos.inference_hints.top_p_scale") for row in rows
        ),
        "inference_context_weight": _stats(
            row.get("topos.inference_hints.context_weight") for row in rows
        ),
        "inference_frequency_penalty_bias": _stats(
            row.get("topos.inference_hints.frequency_penalty_bias") for row in rows
        ),
        "inference_presence_penalty_bias": _stats(
            row.get("topos.inference_hints.presence_penalty_bias") for row in rows
        ),
        "runtime_profile_control_energy": _stats(
            row.get("topos.runtime_profile.control_energy") for row in rows
        ),
        "runtime_profile_closure_risk": _stats(
            row.get("topos.runtime_profile.closure_risk") for row in rows
        ),
        "runtime_profile_exploration_budget": _stats(
            row.get("topos.runtime_profile.exploration_budget") for row in rows
        ),
        "runtime_profile_training_rate_scale": _stats(
            row.get("topos.runtime_profile.training_rate_scale") for row in rows
        ),
        "runtime_profile_training_gradient_bias_scale": _stats(
            row.get("topos.runtime_profile.training_gradient_bias_scale") for row in rows
        ),
        "runtime_profile_inference_temperature": _stats(
            row.get("topos.runtime_profile.inference_temperature") for row in rows
        ),
        "runtime_profile_inference_context_weight": _stats(
            row.get("topos.runtime_profile.inference_context_weight") for row in rows
        ),
        "runtime_profile_learning_inference_balance": _stats(
            row.get("topos.runtime_profile.learning_inference_balance") for row in rows
        ),
        "runtime_route_mode_id": _stats(
            row.get("topos.runtime_route.mode_id") for row in rows
        ),
        "runtime_route_score": _stats(
            row.get("topos.runtime_route.score") for row in rows
        ),
        "runtime_route_training_score": _stats(
            row.get(
                "topos.runtime_route.training_score",
                row.get("topos.runtime_route.scores.training"),
            )
            for row in rows
        ),
        "runtime_route_inference_score": _stats(
            row.get(
                "topos.runtime_route.inference_score",
                row.get("topos.runtime_route.scores.inference"),
            )
            for row in rows
        ),
        "runtime_route_guard_score": _stats(
            row.get(
                "topos.runtime_route.guard_score",
                row.get("topos.runtime_route.scores.guard"),
            )
            for row in rows
        ),
        "runtime_route_exploration_score": _stats(
            row.get(
                "topos.runtime_route.exploration_score",
                row.get("topos.runtime_route.scores.exploration"),
            )
            for row in rows
        ),
        "runtime_route_context_score": _stats(
            row.get(
                "topos.runtime_route.context_score",
                row.get("topos.runtime_route.scores.context"),
            )
            for row in rows
        ),
    }


def summarize_api_llm_trace_events(
    path: str | Path,
    *,
    event_type: str = "ApiLLMTrace",
) -> dict[str, Any]:
    """Summarize API LLM Z-space trace JSONL rows for experiment comparison."""

    events = load_api_llm_trace_events(path, event_type=event_type)
    usage_rows = [_observed_usage(event) for event in events]
    metric_rows = [_mapping_at(event, "metrics") for event in events]
    text_quality_rows = [_trace_text_quality(event) for event in events]
    confidence_values = [_trace_confidence(event) for event in events]
    runtime_ready_values = [_trace_runtime_ready(event) for event in events]
    ready_observed = [value for value in runtime_ready_values if value is not None]
    ready_count = sum(1 for value in ready_observed if value)
    text_lengths = [len(str(event.get("text") or "")) for event in events]
    empty_text_count = sum(1 for event in events if not _trace_has_text(event))
    refusal_count = sum(1 for event in events if _finish_reason_label(event) == "refusal")
    incomplete_count = sum(
        1
        for event in events
        if _finish_reason_label(event) in {"incomplete", "length", "max_tokens"}
    )
    completed_count = sum(
        1
        for event in events
        if _finish_reason_label(event)
        in {"stop", "completed", "complete", "success", "end_turn", "stop_sequence"}
    )

    metric_keys = sorted(
        {
            key
            for row in metric_rows
            for key, value in row.items()
            if key != "gradient" and _finite_float(value) is not None
        }
    )
    metrics = {
        key: _stats(row.get(key) for row in metric_rows)
        for key in metric_keys
    }
    usage = {
        "prompt_tokens": _stats(row.get("prompt_tokens") for row in usage_rows),
        "completion_tokens": _stats(row.get("completion_tokens") for row in usage_rows),
        "total_tokens": _stats(row.get("total_tokens") for row in usage_rows),
    }
    # Keep partial statistics but never rank a subtotal as the cost of a run.
    total_tokens = (
        sum(float(row["total_tokens"]) for row in usage_rows)
        if usage_rows and usage["total_tokens"]["count"] == len(usage_rows)
        else None
    )
    latency = _stats(event.get("latency_ms") for event in events)
    first = events[0] if events else {}
    last = events[-1] if events else {}
    return {
        "event_type": event_type,
        "schema": _API_LLM_TRACE_SCHEMA,
        "count": len(events),
        "first_step": _trace_step(first),
        "last_step": _trace_step(last),
        "first_text_preview": _preview(first.get("text")),
        "last_text_preview": _preview(last.get("text")),
        "providers": _count_labels(event.get("provider") for event in events),
        "models": _count_labels(event.get("model") for event in events),
        "finish_reasons": _count_labels(event.get("finish_reason") for event in events),
        "stop_detail_categories": _count_labels(
            _trace_stop_details_category(event) for event in events
        ),
        "empty_text_count": empty_text_count,
        "empty_text_rate": empty_text_count / len(events) if events else 0.0,
        "refusal_count": refusal_count,
        "refusal_rate": refusal_count / len(events) if events else 0.0,
        "incomplete_count": incomplete_count,
        "incomplete_rate": incomplete_count / len(events) if events else 0.0,
        "completed_count": completed_count,
        "completion_rate": completed_count / len(events) if events else 0.0,
        "runtime_statuses": _count_labels(_trace_runtime_status(event) for event in events),
        "runtime_ready_count": ready_count,
        "runtime_ready_observed_count": len(ready_observed),
        "runtime_ready_rate": ready_count / len(ready_observed) if ready_observed else 0.0,
        "usage": usage,
        "total_tokens": total_tokens,
        "latency_ms": latency,
        "text_chars": _stats(text_lengths),
        "text_quality": {
            "prompt_coverage": _stats(
                row.get("prompt_coverage") for row in text_quality_rows
            ),
            "prompt_echo_rate": _stats(
                row.get("prompt_echo_rate") for row in text_quality_rows
            ),
            "response_signal_rate": _stats(
                row.get("response_signal_rate") for row in text_quality_rows
            ),
            "repetition_rate": _stats(
                row.get("repetition_rate") for row in text_quality_rows
            ),
            "text_quality_score": _stats(
                row.get("text_quality_score") for row in text_quality_rows
            ),
        },
        "confidence": _stats(confidence_values),
        "metrics": metrics,
        "wasm_context": _summarize_wasm_context_telemetry(events),
        "topos_context": _summarize_topos_context_telemetry(events),
    }


def _summary_stat(
    summary: Mapping[str, Any],
    section: str,
    *,
    key: str | None = None,
    stat: str = "mean",
) -> float | None:
    source = summary.get(section)
    if key is not None and isinstance(source, Mapping):
        source = source.get(key)
    if isinstance(source, Mapping):
        if (_finite_float(source.get("count")) or 0.0) <= 0.0:
            return None
        numeric = _finite_float(source.get(stat))
        return numeric
    return _finite_float(source)


def _summary_metric(
    summary: Mapping[str, Any],
    metric: str,
    *,
    stat: str = "mean",
) -> float | None:
    metrics = summary.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    source = metrics.get(metric)
    if not isinstance(source, Mapping):
        return None
    if (_finite_float(source.get("count")) or 0.0) <= 0.0:
        return None
    numeric = _finite_float(source.get(stat))
    return numeric


def _summary_total_tokens(summary: Mapping[str, Any]) -> float | None:
    usage = summary.get("usage")
    if not isinstance(usage, Mapping):
        return None
    total_tokens = usage.get("total_tokens")
    if not isinstance(total_tokens, Mapping):
        return None
    if (_finite_float(total_tokens.get("count")) or 0.0) <= 0.0:
        return None
    return _finite_float(summary.get("total_tokens"))


def _wasm_context_stat(
    summary: Mapping[str, Any],
    section: str,
    *,
    stat: str = "mean",
) -> float | None:
    wasm_context = summary.get("wasm_context")
    if not isinstance(wasm_context, Mapping):
        return None
    source = wasm_context.get(section)
    if not isinstance(source, Mapping):
        return None
    if (_finite_float(source.get("count")) or 0.0) <= 0.0:
        return None
    return _finite_float(source.get(stat))


def _wasm_context_ready_rate(
    summary: Mapping[str, Any],
    section: str,
) -> float | None:
    wasm_context = summary.get("wasm_context")
    if not isinstance(wasm_context, Mapping):
        return None
    source = wasm_context.get(section)
    if not isinstance(source, Mapping):
        return None
    if (_finite_float(source.get("observed_count")) or 0.0) <= 0.0:
        return None
    return _finite_float(source.get("ready_rate"))


def _topos_context_stat(
    summary: Mapping[str, Any],
    section: str,
    *,
    stat: str = "mean",
) -> float | None:
    topos_context = summary.get("topos_context")
    if not isinstance(topos_context, Mapping):
        return None
    source = topos_context.get(section)
    if not isinstance(source, Mapping):
        return None
    if (_finite_float(source.get("count")) or 0.0) <= 0.0:
        return None
    return _finite_float(source.get(stat))


def _dominant_label(counts: Any) -> str | None:
    if not isinstance(counts, Mapping) or not counts:
        return None
    return max(
        ((str(label), int(count)) for label, count in counts.items()),
        key=lambda item: (item[1], item[0]),
    )[0]


def _trace_entries(
    traces: Mapping[str, str | Path] | Sequence[str | Path] | str | Path,
    *,
    labels: Sequence[str] | None,
) -> list[tuple[str, Path]]:
    if isinstance(traces, Mapping):
        return [(str(label), Path(path)) for label, path in traces.items()]
    if isinstance(traces, (str, Path)):
        path = Path(traces)
        return [(path.stem or "run_0", path)]
    paths = list(traces)
    explicit = list(labels or [])
    entries: list[tuple[str, Path]] = []
    for index, raw_path in enumerate(paths):
        path = Path(raw_path)
        label = explicit[index] if index < len(explicit) else path.stem
        entries.append((label or f"run_{index}", path))
    return entries


def _safe_trace_label(label: str, *, fallback: str) -> str:
    safe = "".join(
        char if char.isalnum() or char in {"-", "_", "."} else "-"
        for char in label
    )
    safe = safe.strip(".-_")
    return safe or fallback


def _comparison_row(label: str, path: Path, summary: Mapping[str, Any]) -> dict[str, Any]:
    wasm_context = summary.get("wasm_context")
    wasm_context_map = wasm_context if isinstance(wasm_context, Mapping) else {}
    topos_context = summary.get("topos_context")
    topos_context_map = topos_context if isinstance(topos_context, Mapping) else {}
    row: dict[str, Any] = {
        "label": label,
        "path": str(path),
        "count": int(summary.get("count") or 0),
        "provider": _dominant_label(summary.get("providers")),
        "model": _dominant_label(summary.get("models")),
        "runtime_status": _dominant_label(summary.get("runtime_statuses")),
        "runtime_ready_rate": (
            _finite_float(summary.get("runtime_ready_rate"))
            if int(summary.get("runtime_ready_observed_count") or 0) > 0
            else None
        ),
        "completion_rate": _finite_float(summary.get("completion_rate")),
        "incomplete_rate": _finite_float(summary.get("incomplete_rate")),
        "empty_text_rate": _finite_float(summary.get("empty_text_rate")),
        "refusal_rate": _finite_float(summary.get("refusal_rate")),
        "stop_detail_category": _dominant_label(summary.get("stop_detail_categories")),
        "client_error_count": _mapping_at(summary, "stop_detail_categories").get("client_error", 0),
        "total_tokens_count": _mapping_at(_mapping_at(summary, "usage"), "total_tokens").get("count"),
        "total_tokens": _summary_total_tokens(summary),
        "latency_ms_mean": _response_route_stat(summary, "latency_ms"),
        "latency_ms_count": _mapping_at(summary, "latency_ms").get("count"),
        "confidence_mean": _summary_stat(summary, "confidence"),
        "text_chars_mean": _summary_stat(summary, "text_chars"),
        "prompt_coverage_mean": _summary_stat(
            summary,
            "text_quality",
            key="prompt_coverage",
        ),
        "prompt_echo_rate_mean": _summary_stat(
            summary,
            "text_quality",
            key="prompt_echo_rate",
        ),
        "response_signal_rate_mean": _summary_stat(
            summary,
            "text_quality",
            key="response_signal_rate",
        ),
        "repetition_rate_mean": _summary_stat(
            summary,
            "text_quality",
            key="repetition_rate",
        ),
        "text_quality_score": _summary_stat(
            summary,
            "text_quality",
            key="text_quality_score",
        ),
        "prompt_tokens_mean": _summary_stat(summary, "usage", key="prompt_tokens"),
        "completion_tokens_mean": _summary_stat(summary, "usage", key="completion_tokens"),
        "stability_mean": _summary_metric(summary, "stability"),
        "speed_mean": _summary_metric(summary, "speed"),
        "memory_mean": _summary_metric(summary, "memory"),
        "frac_mean": _summary_metric(summary, "frac"),
        "drs_mean": _summary_metric(summary, "drs"),
        "wasm_context_observed_count": int(
            _finite_float(wasm_context_map.get("observed_count")) or 0
        ),
        "wasm_context_observed_rate": _finite_float(
            wasm_context_map.get("observed_rate")
        )
        or 0.0,
        "wasm_family": _dominant_label(wasm_context_map.get("families")),
        "wasm_loss_mean": _wasm_context_stat(summary, "loss"),
        "wasm_loss_last": _wasm_context_stat(summary, "loss", stat="last"),
        "wasm_stability_hint_mean": _wasm_context_stat(summary, "stability_hint"),
        "wasm_work_units_mean": _wasm_context_stat(summary, "work_units"),
        "wasm_webgpu_available_rate": _wasm_context_ready_rate(
            summary,
            "webgpu_available",
        ),
        "wasm_webgpu_device_ready_rate": _wasm_context_ready_rate(
            summary,
            "webgpu_device_ready",
        ),
        "topos_context_observed_count": int(
            _finite_float(topos_context_map.get("observed_count")) or 0
        ),
        "topos_context_observed_rate": _finite_float(
            topos_context_map.get("observed_rate")
        )
        or 0.0,
        "topos_closure_pressure_mean": _topos_context_stat(
            summary,
            "closure_pressure",
        ),
        "topos_openness_mean": _topos_context_stat(summary, "openness"),
        "topos_learning_rate_scale_mean": _topos_context_stat(
            summary,
            "learning_rate_scale",
        ),
        "topos_temperature_scale_mean": _topos_context_stat(
            summary,
            "temperature_scale",
        ),
        "topos_training_gradient_bias_scale_mean": _topos_context_stat(
            summary,
            "training_gradient_bias_scale",
        ),
        "topos_training_clip_scale_mean": _topos_context_stat(
            summary,
            "training_clip_scale",
        ),
        "topos_training_plan_rate_scale_mean": _topos_context_stat(
            summary,
            "training_plan_rate_scale",
        ),
        "topos_training_plan_effective_gradient_bias_scale_mean": _topos_context_stat(
            summary,
            "training_plan_effective_gradient_bias_scale",
        ),
        "topos_training_plan_effective_momentum_damping_mean": _topos_context_stat(
            summary,
            "training_plan_effective_momentum_damping",
        ),
        "topos_optimizer_rate_scale_mean": _topos_context_stat(
            summary,
            "optimizer_rate_scale",
        ),
        "topos_optimizer_raw_rate_scale_mean": _topos_context_stat(
            summary,
            "optimizer_raw_rate_scale",
        ),
        "topos_optimizer_effective_gradient_bias_scale_mean": _topos_context_stat(
            summary,
            "optimizer_effective_gradient_bias_scale",
        ),
        "topos_optimizer_effective_momentum_damping_mean": _topos_context_stat(
            summary,
            "optimizer_effective_momentum_damping",
        ),
        "topos_optimizer_hyper_learning_rate_mean": _topos_context_stat(
            summary,
            "optimizer_hyper_learning_rate",
        ),
        "topos_optimizer_real_learning_rate_mean": _topos_context_stat(
            summary,
            "optimizer_real_learning_rate",
        ),
        "topos_inference_plan_temperature_mean": _topos_context_stat(
            summary,
            "inference_plan_temperature",
        ),
        "topos_inference_plan_top_p_mean": _topos_context_stat(
            summary,
            "inference_plan_top_p",
        ),
        "topos_inference_plan_frequency_penalty_mean": _topos_context_stat(
            summary,
            "inference_plan_frequency_penalty",
        ),
        "topos_inference_plan_presence_penalty_mean": _topos_context_stat(
            summary,
            "inference_plan_presence_penalty",
        ),
        "topos_inference_plan_context_weight_mean": _topos_context_stat(
            summary,
            "inference_plan_context_weight",
        ),
        "topos_inference_top_p_scale_mean": _topos_context_stat(
            summary,
            "inference_top_p_scale",
        ),
        "topos_inference_context_weight_mean": _topos_context_stat(
            summary,
            "inference_context_weight",
        ),
        "topos_runtime_control_energy_mean": _topos_context_stat(
            summary,
            "runtime_profile_control_energy",
        ),
        "topos_runtime_closure_risk_mean": _topos_context_stat(
            summary,
            "runtime_profile_closure_risk",
        ),
        "topos_runtime_exploration_budget_mean": _topos_context_stat(
            summary,
            "runtime_profile_exploration_budget",
        ),
        "topos_runtime_training_rate_scale_mean": _topos_context_stat(
            summary,
            "runtime_profile_training_rate_scale",
        ),
        "topos_runtime_training_gradient_bias_scale_mean": _topos_context_stat(
            summary,
            "runtime_profile_training_gradient_bias_scale",
        ),
        "topos_runtime_inference_temperature_mean": _topos_context_stat(
            summary,
            "runtime_profile_inference_temperature",
        ),
        "topos_runtime_inference_context_weight_mean": _topos_context_stat(
            summary,
            "runtime_profile_inference_context_weight",
        ),
        "topos_runtime_learning_inference_balance_mean": _topos_context_stat(
            summary,
            "runtime_profile_learning_inference_balance",
        ),
        "topos_runtime_route_mode_id_mean": _topos_context_stat(
            summary,
            "runtime_route_mode_id",
        ),
        "topos_runtime_route_score_mean": _topos_context_stat(
            summary,
            "runtime_route_score",
        ),
        "topos_runtime_route_training_score_mean": _topos_context_stat(
            summary,
            "runtime_route_training_score",
        ),
        "topos_runtime_route_inference_score_mean": _topos_context_stat(
            summary,
            "runtime_route_inference_score",
        ),
        "topos_runtime_route_guard_score_mean": _topos_context_stat(
            summary,
            "runtime_route_guard_score",
        ),
        "topos_runtime_route_exploration_score_mean": _topos_context_stat(
            summary,
            "runtime_route_exploration_score",
        ),
        "topos_runtime_route_context_score_mean": _topos_context_stat(
            summary,
            "runtime_route_context_score",
        ),
        "last_text_preview": summary.get("last_text_preview"),
    }
    return row


def _winner(
    rows: Sequence[Mapping[str, Any]],
    key: str,
    *,
    higher_is_better: bool = True,
) -> str | None:
    candidates: list[tuple[float, str]] = []
    for row in rows:
        if int(row.get("count") or 0) <= 0:
            continue
        value = _finite_float(row.get(key))
        label = row.get("label")
        if value is not None and label is not None:
            score = value if higher_is_better else -value
            candidates.append((score, str(label)))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


_API_LLM_ROUTE_POLICY_ROW_KEYS = (
    "label",
    "count",
    "runtime_ready_rate",
    "completion_rate",
    "incomplete_rate",
    "empty_text_rate",
    "refusal_rate",
    "total_tokens",
    "latency_ms_mean",
    "confidence_mean",
    "text_quality_score",
    "stability_mean",
    "frac_mean",
    "wasm_loss_mean",
    "wasm_stability_hint_mean",
    "wasm_webgpu_device_ready_rate",
    "topos_context_observed_rate",
    "topos_closure_pressure_mean",
    "topos_openness_mean",
    "topos_training_gradient_bias_scale_mean",
    "topos_optimizer_effective_gradient_bias_scale_mean",
    "topos_training_clip_scale_mean",
    "topos_training_plan_rate_scale_mean",
    "topos_optimizer_rate_scale_mean",
    "topos_optimizer_raw_rate_scale_mean",
    "topos_inference_context_weight_mean",
    "topos_inference_plan_context_weight_mean",
    "topos_inference_plan_temperature_mean",
    "topos_runtime_control_energy_mean",
    "topos_runtime_closure_risk_mean",
    "topos_runtime_exploration_budget_mean",
    "topos_runtime_route_score_mean",
    "topos_runtime_route_guard_score_mean",
    "topos_runtime_route_exploration_score_mean",
    "topos_runtime_route_context_score_mean",
)
_API_LLM_ROUTE_POLICY_PROJECTION_KEYS = (
    "quality_score",
    "latency_cost",
    "token_cost",
    "health_penalty",
    "efficiency_score",
    "route_score",
    "selection_scores",
    "selection_evidence",
)


def _api_llm_route_policy_contract(
    rows: Sequence[Mapping[str, Any]],
    *,
    near_best_tolerance: float,
) -> dict[str, Any]:
    package = sys.modules.get(__package__ or "spiraltorch")
    native = getattr(package, "_rs", None)
    function = getattr(native, "_api_llm_route_policy_evaluate", None)
    if not callable(function):
        raise RuntimeError(
            "API LLM route-policy semantics require the compiled Rust core; "
            "rebuild or reinstall SpiralTorch with _api_llm_route_policy_evaluate"
        )
    request_rows = [
        {key: row.get(key) for key in _API_LLM_ROUTE_POLICY_ROW_KEYS}
        for row in rows
    ]
    payload = function(
        {
            "rows": request_rows,
            "near_best_tolerance": near_best_tolerance,
        }
    )
    if not isinstance(payload, Mapping):
        raise RuntimeError("native API LLM route-policy core returned a non-mapping payload")
    contract = dict(payload)
    if (
        contract.get("kind") != _API_LLM_ROUTE_POLICY_KIND
        or contract.get("contract_version")
        != _API_LLM_ROUTE_POLICY_CONTRACT_VERSION
        or contract.get("semantic_owner") != _API_LLM_ROUTE_POLICY_SEMANTIC_OWNER
        or contract.get("semantic_backend") != "rust"
        or contract.get("score_formula_version")
        != _API_LLM_ROUTE_POLICY_SCORE_FORMULA_VERSION
    ):
        raise RuntimeError("native API LLM route-policy core returned an untrusted contract")

    native_rows = contract.get("rows")
    if not isinstance(native_rows, Sequence) or isinstance(
        native_rows, (str, bytes, bytearray)
    ):
        raise RuntimeError("native API LLM route-policy core returned invalid rows")
    if len(native_rows) != len(rows) or any(
        not isinstance(row, Mapping) for row in native_rows
    ):
        raise RuntimeError("native API LLM route-policy core returned inconsistent rows")
    source_labels = [str(row.get("label")) for row in rows]
    source_label_set = set(source_labels)
    active_label_set = {
        str(row.get("label")) for row in rows if int(row.get("count") or 0) > 0
    }
    native_labels = [str(row.get("label")) for row in native_rows]
    if (
        len(source_label_set) != len(source_labels)
        or set(native_labels) != source_label_set
    ):
        raise RuntimeError("native API LLM route-policy core returned inconsistent labels")
    if (
        contract.get("row_count") != len(rows)
        or contract.get("active_row_count") != len(active_label_set)
        or contract.get("inactive_row_count") != len(rows) - len(active_label_set)
    ):
        raise RuntimeError("native API LLM route-policy core returned an inconsistent row count")
    contract_tolerance = _finite_float(contract.get("near_best_tolerance"))
    if contract_tolerance is None or contract_tolerance != float(near_best_tolerance):
        raise RuntimeError(
            "native API LLM route-policy core returned an inconsistent tolerance"
        )

    profiles = contract.get("profiles")
    if not isinstance(profiles, Mapping) or set(profiles) != set(_SELECTION_PROFILES):
        raise RuntimeError("native API LLM route-policy core returned invalid profiles")
    if any(
        not isinstance(winner, Mapping)
        or (
            winner.get("label") is not None
            and str(winner.get("label")) not in active_label_set
        )
        for winner in profiles.values()
    ):
        raise RuntimeError("native API LLM route-policy core returned invalid profile winners")
    winners = contract.get("winners")
    if not isinstance(winners, Mapping):
        raise RuntimeError("native API LLM route-policy core returned invalid winners")
    if any(
        label is not None and str(label) not in active_label_set
        for label in winners.values()
    ):
        raise RuntimeError("native API LLM route-policy core returned invalid winner labels")
    ranked_labels = contract.get("ranked_labels")
    if not isinstance(ranked_labels, Sequence) or isinstance(
        ranked_labels, (str, bytes, bytearray)
    ):
        raise RuntimeError("native API LLM route-policy core returned invalid ranking")
    ranked_label_values = [str(label) for label in ranked_labels]
    if (
        len(set(ranked_label_values)) != len(ranked_label_values)
        or set(ranked_label_values) != active_label_set
        or (
            ranked_label_values
            and winners.get("best_score") != ranked_label_values[0]
        )
    ):
        raise RuntimeError("native API LLM route-policy core returned inconsistent ranking")
    near_best = contract.get("near_best")
    if not isinstance(near_best, Sequence) or isinstance(
        near_best, (str, bytes, bytearray)
    ):
        raise RuntimeError("native API LLM route-policy core returned invalid near-best rows")
    near_best_labels = [
        str(witness.get("label"))
        for witness in near_best
        if isinstance(witness, Mapping)
    ]
    if (
        len(near_best_labels) != len(near_best)
        or len(set(near_best_labels)) != len(near_best_labels)
        or any(label not in active_label_set for label in near_best_labels)
    ):
        raise RuntimeError("native API LLM route-policy core returned invalid near-best labels")
    return contract


def _api_llm_route_policy_rows(
    rows: Sequence[Mapping[str, Any]],
    contract: Mapping[str, Any],
) -> list[dict[str, Any]]:
    source_by_label = {str(row.get("label")): row for row in rows}
    projected: list[dict[str, Any]] = []
    for native_row in contract["rows"]:
        label = str(native_row.get("label"))
        row = dict(source_by_label[label])
        for key in _API_LLM_ROUTE_POLICY_PROJECTION_KEYS:
            if key not in native_row:
                raise RuntimeError(
                    f"native API LLM route-policy core omitted projection {key}"
                )
            row[key] = native_row[key]
        projected.append(row)
    return projected


def _api_llm_route_policy_near_best(
    rows: Sequence[Mapping[str, Any]],
    contract: Mapping[str, Any],
) -> list[dict[str, Any]]:
    by_label = {str(row.get("label")): row for row in rows}
    near: list[dict[str, Any]] = []
    for witness in contract["near_best"]:
        if not isinstance(witness, Mapping):
            raise RuntimeError("native API LLM route-policy core returned invalid near-best rows")
        label = str(witness.get("label"))
        row = by_label.get(label)
        if row is None:
            raise RuntimeError(
                "native API LLM route-policy core returned inconsistent near-best labels"
            )
        near.append(
            {
                "label": label,
                "route_score": witness.get("route_score"),
                "route_score_delta": witness.get("route_score_delta"),
                "quality_score": row.get("quality_score"),
                "text_quality_score": row.get("text_quality_score"),
                "prompt_coverage_mean": row.get("prompt_coverage_mean"),
                "efficiency_score": row.get("efficiency_score"),
                "latency_ms_mean": row.get("latency_ms_mean"),
                "total_tokens": row.get("total_tokens"),
                "completion_rate": row.get("completion_rate"),
                "empty_text_rate": row.get("empty_text_rate"),
                "refusal_rate": row.get("refusal_rate"),
                "wasm_family": row.get("wasm_family"),
                "wasm_loss_mean": row.get("wasm_loss_mean"),
                "wasm_webgpu_device_ready_rate": row.get(
                    "wasm_webgpu_device_ready_rate"
                ),
                "topos_context_observed_rate": row.get(
                    "topos_context_observed_rate"
                ),
                "topos_closure_pressure_mean": row.get(
                    "topos_closure_pressure_mean"
                ),
                "topos_inference_context_weight_mean": row.get(
                    "topos_inference_context_weight_mean"
                ),
                "topos_optimizer_rate_scale_mean": row.get(
                    "topos_optimizer_rate_scale_mean"
                ),
            }
        )
    return near


def _api_llm_route_policy_semantics(contract: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: contract.get(key)
        for key in (
            "kind",
            "contract_version",
            "semantic_owner",
            "semantic_backend",
            "row_count",
            "active_row_count",
            "inactive_row_count",
            "score_formula_version",
            "score_formula",
            "score_prior_mean",
            "score_prior_strength",
        )
    }


def _comparison_wasm_context(
    rows: Sequence[Mapping[str, Any]],
    *,
    winners: Mapping[str, Any],
) -> dict[str, Any]:
    observed = [
        row
        for row in rows
        if int(row.get("count") or 0) > 0
        and int(row.get("wasm_context_observed_count") or 0) > 0
    ]
    families: dict[str, int] = {}
    for row in observed:
        family = row.get("wasm_family")
        if family in {None, ""}:
            continue
        family_text = str(family)
        families[family_text] = families.get(family_text, 0) + 1
    return {
        "observed_runs": len(observed),
        "observed_run_rate": len(observed) / len(rows) if rows else 0.0,
        "families": dict(sorted(families.items())),
        "lowest_loss": winners.get("lowest_wasm_loss"),
        "highest_stability_hint": winners.get("highest_wasm_stability_hint"),
        "highest_webgpu_device_ready": winners.get(
            "highest_wasm_webgpu_device_ready"
        ),
    }


def _comparison_topos_context(
    rows: Sequence[Mapping[str, Any]],
    *,
    winners: Mapping[str, Any],
) -> dict[str, Any]:
    observed = [
        row
        for row in rows
        if int(row.get("count") or 0) > 0
        and int(row.get("topos_context_observed_count") or 0) > 0
    ]
    return {
        "observed_runs": len(observed),
        "observed_run_rate": len(observed) / len(rows) if rows else 0.0,
        "lowest_closure_pressure": winners.get("lowest_topos_closure_pressure"),
        "highest_openness": winners.get("highest_topos_openness"),
        "highest_training_gradient_bias": winners.get(
            "highest_topos_training_gradient_bias"
        ),
        "highest_effective_training_gradient_bias": winners.get(
            "highest_topos_effective_training_gradient_bias"
        ),
        "lowest_training_clip_scale": winners.get(
            "lowest_topos_training_clip_scale"
        ),
        "lowest_training_plan_rate_scale": winners.get(
            "lowest_topos_training_plan_rate_scale"
        ),
        "highest_inference_context_weight": winners.get(
            "highest_topos_inference_context_weight"
        ),
        "highest_inference_plan_context_weight": winners.get(
            "highest_topos_inference_plan_context_weight"
        ),
        "lowest_inference_plan_temperature": winners.get(
            "lowest_topos_inference_plan_temperature"
        ),
        "highest_runtime_control_energy": winners.get(
            "highest_topos_runtime_control_energy"
        ),
        "lowest_runtime_closure_risk": winners.get(
            "lowest_topos_runtime_closure_risk"
        ),
        "highest_runtime_exploration_budget": winners.get(
            "highest_topos_runtime_exploration_budget"
        ),
        "highest_runtime_route_score": winners.get(
            "highest_topos_runtime_route_score"
        ),
        "highest_runtime_route_guard_score": winners.get(
            "highest_topos_runtime_route_guard_score"
        ),
        "highest_runtime_route_exploration_score": winners.get(
            "highest_topos_runtime_route_exploration_score"
        ),
        "highest_runtime_route_context_score": winners.get(
            "highest_topos_runtime_route_context_score"
        ),
        "lowest_optimizer_rate_scale": winners.get(
            "lowest_topos_optimizer_rate_scale"
        ),
        "lowest_optimizer_raw_rate_scale": winners.get(
            "lowest_topos_optimizer_raw_rate_scale"
        ),
        "temperature_scale": _numeric_stats_with_range(
            row.get("topos_temperature_scale_mean") for row in observed
        ),
        "inference_plan_temperature": _numeric_stats_with_range(
            row.get("topos_inference_plan_temperature_mean") for row in observed
        ),
        "inference_plan_top_p": _numeric_stats_with_range(
            row.get("topos_inference_plan_top_p_mean") for row in observed
        ),
        "inference_top_p_scale": _numeric_stats_with_range(
            row.get("topos_inference_top_p_scale_mean") for row in observed
        ),
        "training_gradient_bias_scale": _numeric_stats_with_range(
            row.get("topos_training_gradient_bias_scale_mean") for row in observed
        ),
        "effective_training_gradient_bias_scale": _numeric_stats_with_range(
            row.get("topos_optimizer_effective_gradient_bias_scale_mean")
            for row in observed
        ),
        "optimizer_rate_scale": _numeric_stats_with_range(
            row.get("topos_optimizer_rate_scale_mean") for row in observed
        ),
        "optimizer_raw_rate_scale": _numeric_stats_with_range(
            row.get("topos_optimizer_raw_rate_scale_mean") for row in observed
        ),
        "runtime_control_energy": _numeric_stats_with_range(
            row.get("topos_runtime_control_energy_mean") for row in observed
        ),
        "runtime_closure_risk": _numeric_stats_with_range(
            row.get("topos_runtime_closure_risk_mean") for row in observed
        ),
        "runtime_exploration_budget": _numeric_stats_with_range(
            row.get("topos_runtime_exploration_budget_mean") for row in observed
        ),
        "runtime_route_score": _numeric_stats_with_range(
            row.get("topos_runtime_route_score_mean") for row in observed
        ),
        "runtime_route_guard_score": _numeric_stats_with_range(
            row.get("topos_runtime_route_guard_score_mean") for row in observed
        ),
        "runtime_route_exploration_score": _numeric_stats_with_range(
            row.get("topos_runtime_route_exploration_score_mean") for row in observed
        ),
        "runtime_route_context_score": _numeric_stats_with_range(
            row.get("topos_runtime_route_context_score_mean") for row in observed
        ),
    }


def _read_json_mapping(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return payload


def _report_entries(
    reports: Mapping[str, str | Path] | Sequence[str | Path] | str | Path,
    *,
    labels: Sequence[str] | None,
) -> list[tuple[str, Path]]:
    if isinstance(reports, Mapping):
        return [(str(label), Path(path)) for label, path in reports.items()]
    if isinstance(reports, (str, Path)):
        path = Path(reports)
        return [(path.parent.name or path.stem or "report_0", path)]
    paths = list(reports)
    explicit = list(labels or [])
    entries: list[tuple[str, Path]] = []
    for index, raw_path in enumerate(paths):
        path = Path(raw_path)
        label = explicit[index] if index < len(explicit) else path.parent.name or path.stem
        entries.append((str(label or f"report_{index}"), path))
    return entries


def _report_profile_winners(
    selection_profiles: Mapping[str, Any],
) -> tuple[dict[str, str | None], dict[str, float]]:
    winners: dict[str, str | None] = {}
    scores: dict[str, float] = {}
    for profile in _SELECTION_PROFILES:
        payload = selection_profiles.get(profile)
        if isinstance(payload, Mapping):
            label = payload.get("label")
            winners[profile] = str(label) if label not in {None, ""} else None
            scores[profile] = _finite_float(payload.get("score")) or 0.0
        else:
            winners[profile] = None
            scores[profile] = 0.0
    return winners, scores


def _counts_from_sequence(values: Any) -> dict[str, int]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        return {}
    counts: dict[str, int] = {}
    for value in values:
        if value is None:
            continue
        label = str(value)
        if not label:
            continue
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def _list_from_sequence(values: Any) -> list[Any]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        return []
    return list(values)


def _wasm_context_report_rows(wasm_context: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    reports = wasm_context.get("reports")
    if not isinstance(reports, Sequence) or isinstance(reports, (str, bytes, bytearray)):
        return []
    return [row for row in reports if isinstance(row, Mapping)]


def _wasm_context_report_count(wasm_context: Mapping[str, Any]) -> int:
    count = _finite_float(wasm_context.get("report_count"))
    if count is not None:
        return int(count)
    return len(_wasm_context_report_rows(wasm_context))


def _wasm_context_families(wasm_context: Mapping[str, Any]) -> dict[str, int]:
    comparison = wasm_context.get("comparison")
    comparison_map = comparison if isinstance(comparison, Mapping) else {}
    families = comparison_map.get("families")
    if isinstance(families, Mapping):
        result: dict[str, int] = {}
        for label, count in families.items():
            numeric = _finite_float(count)
            if numeric is not None and numeric > 0.0:
                result[str(label)] = int(numeric)
        if result:
            return dict(sorted(result.items()))

    result: dict[str, int] = {}
    for row in _wasm_context_report_rows(wasm_context):
        family = row.get("family")
        if family in {None, ""}:
            continue
        family_text = str(family)
        result[family_text] = result.get(family_text, 0) + 1
    return dict(sorted(result.items()))


def _wasm_context_best_value(
    wasm_context: Mapping[str, Any],
    key: str,
    *,
    comparison_key: str,
    higher_is_better: bool,
) -> float | None:
    comparison = wasm_context.get("comparison")
    comparison_map = comparison if isinstance(comparison, Mapping) else {}
    row = comparison_map.get(comparison_key)
    if isinstance(row, Mapping):
        value = _finite_float(row.get(key))
        if value is not None:
            return value

    values = [
        value
        for value in (
            _finite_float(row.get(key))
            for row in _wasm_context_report_rows(wasm_context)
        )
        if value is not None
    ]
    if not values:
        return None
    return max(values) if higher_is_better else min(values)


def _wasm_context_ready_rate_from_reports(wasm_context: Mapping[str, Any]) -> float | None:
    values = [
        row.get("webgpu_device_ready")
        for row in _wasm_context_report_rows(wasm_context)
        if row.get("webgpu_device_ready") is not None
    ]
    if not values:
        return None
    ready = sum(1 for value in values if bool(value))
    return ready / len(values)


def _matrix_report_row(label: str, path: Path, report: Mapping[str, Any]) -> dict[str, Any]:
    comparison = report.get("comparison")
    comparison_map = comparison if isinstance(comparison, Mapping) else {}
    winners = comparison_map.get("winners")
    winners_map = winners if isinstance(winners, Mapping) else {}
    selection_profiles = comparison_map.get("selection_profiles")
    selection_map = selection_profiles if isinstance(selection_profiles, Mapping) else {}
    profile_winners, profile_scores = _report_profile_winners(selection_map)
    skipped = report.get("skipped")
    skipped_map = dict(skipped) if isinstance(skipped, Mapping) else {}
    client_errors = report.get("client_errors")
    client_error_count = (
        len(client_errors)
        if isinstance(client_errors, Sequence) and not isinstance(client_errors, (str, bytes))
        else int(_finite_float(report.get("client_error_count")) or 0)
    )
    near_best = comparison_map.get("near_best")
    wasm_context = report.get("wasm_context")
    wasm_context_map = wasm_context if isinstance(wasm_context, Mapping) else {}
    return {
        "label": label,
        "path": str(path),
        "kind": report.get("kind"),
        "created_at": report.get("created_at"),
        "prompt_count": int(_finite_float(report.get("prompt_count")) or 0),
        "route_count": int(_finite_float(report.get("route_count")) or 0),
        "near_best_tolerance": _finite_float(report.get("near_best_tolerance")) or 0.0,
        "best_score": winners_map.get("best_score"),
        "highest_quality": winners_map.get("highest_quality"),
        "highest_text_quality": winners_map.get("highest_text_quality"),
        "highest_efficiency": winners_map.get("highest_efficiency"),
        "lowest_latency": winners_map.get("lowest_latency"),
        "lowest_total_tokens": winners_map.get("lowest_total_tokens"),
        "profile_winners": profile_winners,
        "profile_scores": profile_scores,
        "near_best_count": len(near_best) if isinstance(near_best, Sequence) else 0,
        "skipped": skipped_map,
        "skipped_count": len(skipped_map),
        "client_error_count": client_error_count,
        "wasm_report_count": _wasm_context_report_count(wasm_context_map),
        "wasm_context_origins": _list_from_sequence(
            wasm_context_map.get("context_origins")
        ),
        "wasm_context_origin_counts": _counts_from_sequence(
            wasm_context_map.get("context_origins")
        ),
        "wasm_families": _wasm_context_families(wasm_context_map),
        "wasm_best_loss": _wasm_context_best_value(
            wasm_context_map,
            "loss",
            comparison_key="best_loss",
            higher_is_better=False,
        ),
        "wasm_best_stability": _wasm_context_best_value(
            wasm_context_map,
            "stability",
            comparison_key="best_stability",
            higher_is_better=True,
        ),
        "wasm_webgpu_device_ready_rate": _wasm_context_ready_rate_from_reports(
            wasm_context_map
        ),
    }


def _matrix_report_winner(
    rows: Sequence[Mapping[str, Any]],
    key: str,
    *,
    higher_is_better: bool = True,
) -> str | None:
    candidates: list[tuple[float, str]] = []
    for row in rows:
        if int(row.get("wasm_report_count") or 0) <= 0:
            continue
        value = _finite_float(row.get(key))
        label = row.get("label")
        if value is None or label in {None, ""}:
            continue
        score = value if higher_is_better else -value
        candidates.append((score, str(label)))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _sorted_mapping_signature(value: Any) -> tuple[tuple[str, int], ...]:
    if not isinstance(value, Mapping):
        return ()
    items: list[tuple[str, int]] = []
    for key, raw_count in value.items():
        numeric = int(_finite_float(raw_count) or 0)
        if numeric > 0:
            items.append((str(key), numeric))
    return tuple(sorted(items))


def _numeric_stats_with_range(values: Iterable[Any]) -> dict[str, float]:
    stats = _stats(values)
    stats["range"] = stats["max"] - stats["min"] if stats["count"] > 0.0 else 0.0
    return stats


def _wasm_context_consistency(
    observed: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    family_signatures = {
        _sorted_mapping_signature(row.get("wasm_families")) for row in observed
    }
    origin_signatures = {
        _sorted_mapping_signature(row.get("wasm_context_origin_counts"))
        for row in observed
    }
    report_counts = {int(row.get("wasm_report_count") or 0) for row in observed}
    best_loss = _numeric_stats_with_range(
        row.get("wasm_best_loss") for row in observed
    )
    best_stability = _numeric_stats_with_range(
        row.get("wasm_best_stability") for row in observed
    )
    webgpu_device_ready = _numeric_stats_with_range(
        row.get("wasm_webgpu_device_ready_rate") for row in observed
    )
    consistent_families = len(family_signatures) <= 1
    consistent_origins = len(origin_signatures) <= 1
    consistent_report_count = len(report_counts) <= 1
    has_loss_variation = best_loss["range"] > 0.0
    if not observed:
        status = "missing"
    elif not (consistent_families and consistent_origins and consistent_report_count):
        status = "mixed_context"
    elif has_loss_variation:
        status = "varied_selected_reports"
    else:
        status = "consistent"
    return {
        "status": status,
        "consistent_families": consistent_families,
        "consistent_context_origins": consistent_origins,
        "consistent_report_count": consistent_report_count,
        "family_signature_count": len(family_signatures),
        "context_origin_signature_count": len(origin_signatures),
        "report_count_values": sorted(report_counts),
        "best_loss": best_loss,
        "best_stability": best_stability,
        "webgpu_device_ready_rate": webgpu_device_ready,
    }


def _matrix_reports_wasm_context(
    report_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    observed = [
        row
        for row in report_rows
        if int(row.get("wasm_report_count") or 0) > 0
    ]
    family_counts: dict[str, int] = {}
    origin_counts: dict[str, int] = {}
    for row in observed:
        families = row.get("wasm_families")
        if isinstance(families, Mapping):
            for family, count in families.items():
                numeric = int(_finite_float(count) or 0)
                if numeric > 0:
                    family_text = str(family)
                    family_counts[family_text] = (
                        family_counts.get(family_text, 0) + numeric
                    )
        origins = row.get("wasm_context_origin_counts")
        if isinstance(origins, Mapping):
            for origin, count in origins.items():
                numeric = int(_finite_float(count) or 0)
                if numeric > 0:
                    origin_text = str(origin)
                    origin_counts[origin_text] = (
                        origin_counts.get(origin_text, 0) + numeric
                    )

    return {
        "observed_reports": len(observed),
        "observed_report_rate": (
            len(observed) / len(report_rows) if report_rows else 0.0
        ),
        "total_wasm_report_count": sum(
            int(row.get("wasm_report_count") or 0) for row in observed
        ),
        "families": dict(sorted(family_counts.items())),
        "context_origins": dict(sorted(origin_counts.items())),
        "consistency": _wasm_context_consistency(observed),
        "lowest_best_loss": _matrix_report_winner(
            report_rows,
            "wasm_best_loss",
            higher_is_better=False,
        ),
        "highest_best_stability": _matrix_report_winner(
            report_rows,
            "wasm_best_stability",
        ),
        "highest_webgpu_device_ready": _matrix_report_winner(
            report_rows,
            "wasm_webgpu_device_ready_rate",
        ),
    }


def _report_run_rows(report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    comparison = report.get("comparison")
    if not isinstance(comparison, Mapping):
        return []
    runs = comparison.get("runs")
    if not isinstance(runs, Sequence) or isinstance(runs, (str, bytes)):
        return []
    return [row for row in runs if isinstance(row, Mapping)]


def _profile_winner_summary(
    report_rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    total_reports = max(1, len(report_rows))
    result: dict[str, list[dict[str, Any]]] = {}
    for profile in _SELECTION_PROFILES:
        counts: dict[str, int] = {}
        scores: dict[str, list[float]] = {}
        observed_reports = 0
        for row in report_rows:
            winners = row.get("profile_winners")
            profile_scores = row.get("profile_scores")
            label = winners.get(profile) if isinstance(winners, Mapping) else None
            if label in {None, ""}:
                continue
            observed_reports += 1
            label_value = str(label)
            counts[label_value] = counts.get(label_value, 0) + 1
            if isinstance(profile_scores, Mapping):
                score = _finite_float(profile_scores.get(profile))
                if score is not None:
                    scores.setdefault(label_value, []).append(score)
        result[profile] = [
            {
                "label": label,
                "wins": wins,
                "observed_reports": observed_reports,
                "report_coverage": observed_reports / total_reports,
                "win_rate": wins / max(1, observed_reports),
                "score_mean": _stats(scores.get(label, []))["mean"],
            }
            for label, wins in sorted(
                counts.items(),
                key=lambda item: (item[1], item[0]),
                reverse=True,
            )
        ]
    return result


def _route_report_summary(
    report_pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    route_values: dict[str, dict[str, list[float]]] = {}
    best_wins: dict[str, int] = {}
    profile_wins: dict[str, dict[str, int]] = {}
    appearances: dict[str, int] = {}
    for report_row, report in report_pairs:
        best = report_row.get("best_score")
        if best not in {None, ""}:
            best_label = str(best)
            best_wins[best_label] = best_wins.get(best_label, 0) + 1
        winners = report_row.get("profile_winners")
        if isinstance(winners, Mapping):
            for profile, route_label in winners.items():
                if route_label in {None, ""}:
                    continue
                route_value = str(route_label)
                profile_wins.setdefault(route_value, {})
                profile_wins[route_value][str(profile)] = (
                    profile_wins[route_value].get(str(profile), 0) + 1
                )
        for run_row in _report_run_rows(report):
            route_label = run_row.get("label")
            if route_label in {None, ""}:
                continue
            route_value = str(route_label)
            appearances[route_value] = appearances.get(route_value, 0) + 1
            metrics = route_values.setdefault(route_value, {})
            for metric in _REPORT_ROUTE_METRICS:
                value = _finite_float(run_row.get(metric))
                if value is not None:
                    metrics.setdefault(metric, []).append(value)

    summaries: list[dict[str, Any]] = []
    for route_label, metrics in route_values.items():
        profile_win_counts = {
            profile: profile_wins.get(route_label, {}).get(profile, 0)
            for profile in _SELECTION_PROFILES
        }
        row: dict[str, Any] = {
            "label": route_label,
            "appearances": appearances.get(route_label, 0),
            "best_score_wins": best_wins.get(route_label, 0),
            "profile_wins": profile_win_counts,
            "profile_win_total": sum(profile_win_counts.values()),
        }
        for metric in _REPORT_ROUTE_METRICS:
            stats = _stats(metrics.get(metric, []))
            prefix = metric[:-5] if metric.endswith("_mean") else metric
            cost = metric in {"total_tokens", "latency_ms_mean"}
            if cost:
                row[f"{prefix}_count"] = int(stats["count"])
            for stat in ("mean", "min", "max"):
                row[f"{prefix}_{stat}"] = stats[stat] if not cost or stats["count"] else None
        summaries.append(row)
    summaries.sort(
        key=lambda row: (
            int(row.get("best_score_wins") or 0),
            int(row.get("profile_win_total") or 0),
            _finite_float(row.get("route_score_mean")) or 0.0,
            str(row.get("label")),
        ),
        reverse=True,
    )
    return summaries


def compare_api_llm_matrix_reports(
    reports: Mapping[str, str | Path] | Sequence[str | Path] | str | Path,
    *,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare multiple live API LLM provider-matrix report JSON files."""

    entries = _report_entries(reports, labels=labels)
    # Display labels (often just the parent directory) need not be unique.
    report_pairs = []
    for label, path in entries:
        report = _read_json_mapping(path)
        report_pairs.append((_matrix_report_row(label, path, report), report))

    report_rows = [row for row, _ in report_pairs]
    profile_winners = _profile_winner_summary(report_rows)
    route_summaries = _route_report_summary(report_pairs)
    wasm_context = _matrix_reports_wasm_context(report_rows)
    recommendations: list[str] = []
    if route_summaries:
        best_route = route_summaries[0]
        recommendations.append(
            f"prefer {best_route['label']} when stability across matrix reports matters"
        )
    if wasm_context["observed_reports"]:
        recommendations.append(
            f"{wasm_context['observed_reports']} matrix reports carry WASM context "
            f"({wasm_context['total_wasm_report_count']} selected browser reports)"
        )
        consistency = wasm_context.get("consistency")
        consistency_map = consistency if isinstance(consistency, Mapping) else {}
        status = consistency_map.get("status")
        if status == "mixed_context":
            recommendations.append(
                "audit mixed WASM context before treating matrix-report winners as comparable"
            )
        elif status == "varied_selected_reports":
            best_loss = consistency_map.get("best_loss")
            best_loss_map = best_loss if isinstance(best_loss, Mapping) else {}
            recommendations.append(
                "review selected WASM report variation "
                f"(best-loss range {(_finite_float(best_loss_map.get('range')) or 0.0):.6g})"
            )
    lowest_wasm_loss = wasm_context.get("lowest_best_loss")
    if lowest_wasm_loss:
        recommendations.append(
            f"inspect {lowest_wasm_loss} for the lowest selected WASM report loss"
        )
    for profile, winners in profile_winners.items():
        if not winners:
            continue
        leader = winners[0]
        if leader["win_rate"] >= 1.0 and leader.get("report_coverage") == 1.0:
            recommendations.append(
                f"{profile} profile is stable on {leader['label']} across all reports"
            )
        elif leader["win_rate"] >= 1.0:
            recommendations.append(
                f"{profile} profile is stable on {leader['label']} across "
                f"observed reports ({leader['observed_reports']}/{len(report_rows)} reports)"
            )
        elif leader["win_rate"] >= 0.5:
            recommendations.append(
                f"{profile} profile leans toward {leader['label']} "
                f"({leader['wins']}/{leader['observed_reports']} observed reports)"
            )

    return {
        "kind": "spiraltorch.api_llm_matrix_report_comparison",
        "count": len(report_rows),
        "reports": report_rows,
        "profile_winners": profile_winners,
        "routes": route_summaries,
        "wasm_context": wasm_context,
        "recommendations": recommendations,
    }


def compare_api_llm_trace_runs(
    traces: Mapping[str, str | Path] | Sequence[str | Path] | str | Path,
    *,
    labels: Sequence[str] | None = None,
    event_type: str = "ApiLLMTrace",
    near_best_tolerance: float = 0.02,
) -> dict[str, Any]:
    """Compare multiple API LLM Z-space trace runs.

    The comparison is intentionally lightweight: it consumes JSONL traces already
    written by :func:`write_api_llm_trace_jsonl` or ``runtime.write_jsonl(...)``
    and returns compact per-run rows plus common winners for notebooks and CI.
    """

    entries = _trace_entries(traces, labels=labels)
    rows: list[dict[str, Any]] = []
    for label, path in entries:
        summary = summarize_api_llm_trace_events(path, event_type=event_type)
        rows.append(_comparison_row(label, path, summary))
    contract = _api_llm_route_policy_contract(
        rows,
        near_best_tolerance=near_best_tolerance,
    )
    rows = _api_llm_route_policy_rows(rows, contract)
    winners = dict(contract["winners"])
    best = winners.get("best_score")
    near_best_tolerance_value = float(contract["near_best_tolerance"])
    near_best = _api_llm_route_policy_near_best(rows, contract)
    selection_profiles = {
        str(profile): dict(payload)
        for profile, payload in contract["profiles"].items()
    }
    wasm_context = _comparison_wasm_context(rows, winners=winners)
    topos_context = _comparison_topos_context(rows, winners=winners)
    recommendations: list[str] = []
    if best:
        recommendations.append(f"prefer {best} for the highest aggregate API LLM route score")
    if len(near_best) > 1:
        labels_text = ", ".join(str(row["label"]) for row in near_best[:4])
        recommendations.append(
            f"compare near-best routes within {near_best_tolerance_value:.3f}: {labels_text}"
        )
    if winners.get("lowest_latency") and winners["lowest_latency"] != best:
        recommendations.append(
            f"inspect {winners['lowest_latency']} for latency-sensitive routing"
        )
    if winners.get("highest_efficiency") and winners["highest_efficiency"] != best:
        recommendations.append(
            f"inspect {winners['highest_efficiency']} for cost-sensitive routing"
        )
    if winners.get("highest_text_quality") and winners["highest_text_quality"] != best:
        recommendations.append(
            f"inspect {winners['highest_text_quality']} for stronger prompt-text coverage"
        )
    if winners.get("lowest_refusal") and winners["lowest_refusal"] != best:
        recommendations.append(f"inspect {winners['lowest_refusal']} for fewer refusals")
    grounded_label = selection_profiles.get("grounded", {}).get("label")
    if grounded_label and grounded_label != best:
        recommendations.append(f"use {grounded_label} for grounded prompt-following routes")
    lowest_wasm_loss = winners.get("lowest_wasm_loss")
    if lowest_wasm_loss and lowest_wasm_loss != best:
        recommendations.append(
            f"inspect {lowest_wasm_loss} for the lowest browser-side WASM context loss"
        )
    elif lowest_wasm_loss:
        recommendations.append(
            f"{lowest_wasm_loss} also carries the lowest browser-side WASM context loss"
        )
    if topos_context["observed_runs"]:
        recommendations.append(
            f"{topos_context['observed_runs']} trace runs carry open-topos runtime hints"
        )
    lowest_topos_closure = winners.get("lowest_topos_closure_pressure")
    if lowest_topos_closure and lowest_topos_closure != best:
        recommendations.append(
            f"inspect {lowest_topos_closure} for the lowest open-topos closure pressure"
        )
    highest_topos_weight = winners.get("highest_topos_inference_context_weight")
    if highest_topos_weight and highest_topos_weight != best:
        recommendations.append(
            f"inspect {highest_topos_weight} for the strongest open-topos context weight"
        )
    highest_topos_route = winners.get("highest_topos_runtime_route_score")
    if highest_topos_route and highest_topos_route != best:
        recommendations.append(
            f"inspect {highest_topos_route} for the strongest open-topos runtime route score"
        )
    return {
        "kind": "spiraltorch.api_llm_trace_comparison",
        "event_type": event_type,
        "count": len(rows),
        "runs": rows,
        "near_best_tolerance": near_best_tolerance_value,
        "near_best": near_best,
        "selection_profiles": selection_profiles,
        "selection_semantics": _api_llm_route_policy_semantics(contract),
        "wasm_context": wasm_context,
        "topos_context": topos_context,
        "winners": winners,
        "recommendations": recommendations,
    }


def _session_from_spiraltorch(
    backend: str | None,
    session_factory: Callable[..., Any] | None,
) -> tuple[Any | None, dict[str, Any] | None, str | None]:
    if backend is None:
        return None, None, None
    try:
        if session_factory is None:
            module = sys.modules.get("spiraltorch")
            session_factory = getattr(module, "SpiralSession", None) if module is not None else None
        if not callable(session_factory):
            return None, None, "SpiralSession is unavailable"
        session = session_factory(backend=backend)
        report = getattr(session, "device_preflight", None)
        return session, dict(report) if isinstance(report, Mapping) else None, None
    except Exception as exc:  # pragma: no cover - backend availability varies.
        return None, None, f"{exc.__class__.__name__}: {exc}"


def _validated_api_llm_gradient_dim(gradient_dim: int) -> int:
    resolved = int(gradient_dim)
    if not 1 <= resolved <= _API_LLM_MAX_GRADIENT_DIM:
        raise ValueError(
            f"gradient_dim must be in 1..={_API_LLM_MAX_GRADIENT_DIM}, got {resolved}"
        )
    return resolved


def _api_llm_gradient_dim(
    z_state: Sequence[float],
    gradient_dim: int | None,
) -> int:
    return _validated_api_llm_gradient_dim(
        len(z_state) if gradient_dim is None else gradient_dim
    )


class ApiLLMZSpaceRuntime:
    """Runtime bridge for hosted LLM inference plus Z-space observations."""

    def __init__(
        self,
        z_state: Sequence[float],
        *,
        backend: str | None = "auto",
        provider: str | None = None,
        model: str | None = None,
        session: Any | None = None,
        session_factory: Callable[..., Any] | None = None,
        create_session: bool = True,
        alpha: float = 0.35,
        smoothing: float = 0.35,
        strategy: str = "mean",
        gradient_dim: int | None = None,
        gradient_alignment: str = "strict",
    ) -> None:
        self.provider = provider
        self.model = model
        self.requested_backend = backend
        self.gradient_dim = _api_llm_gradient_dim(z_state, gradient_dim)
        self.gradient_alignment = gradient_alignment
        self.pipeline = ZSpaceInferencePipeline(
            z_state,
            alpha=alpha,
            smoothing=smoothing,
            strategy=strategy,
            gradient_alignment=gradient_alignment,
            metric_gradient_dimension=self.gradient_dim,
        )
        self.session_error: str | None = None
        self.session = session
        self.device_preflight: dict[str, Any] | None = None
        if session is not None:
            report = getattr(session, "device_preflight", None)
            self.device_preflight = dict(report) if isinstance(report, Mapping) else None
        elif create_session:
            self.session, self.device_preflight, self.session_error = _session_from_spiraltorch(
                backend,
                session_factory,
            )
        self.traces: list[ApiLLMTrace] = []

    def record_response(
        self,
        response: Any,
        *,
        prompt: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        latency_ms: float | None = None,
        bundle_weight: float = 1.0,
        telemetry_prefix: str = "api_llm",
        gradient_dim: int | None = None,
        context_partials: Any = None,
        clear: bool = True,
        _choice_receipt: Mapping[str, Any] | None = None,
    ) -> ApiLLMTrace:
        """Record an API response, fuse it into Z-space, and return a trace."""

        resolved_gradient_dim = (
            self.gradient_dim
            if gradient_dim is None
            else _validated_api_llm_gradient_dim(gradient_dim)
        )
        if resolved_gradient_dim != self.gradient_dim:
            raise ValueError(
                "record_response gradient_dim must match the runtime contract "
                f"({self.gradient_dim}), got {resolved_gradient_dim}"
            )
        provider_value = provider or self.provider
        model_value = model or self.model or _response_model(response)
        bundle = api_llm_partial_from_response(
            response,
            prompt=prompt,
            provider=provider_value,
            model=model_value,
            latency_ms=latency_ms,
            bundle_weight=bundle_weight,
            telemetry_prefix=telemetry_prefix,
            gradient_dim=resolved_gradient_dim,
        )
        contexts = _normalise_context_partials(context_partials)
        inference = self.pipeline._infer_with_partials([*contexts, bundle], clear=clear)
        trace = api_llm_trace_from_response(
            response,
            prompt=prompt,
            provider=provider_value,
            model=model_value,
            latency_ms=latency_ms,
            inference=inference,
            device_preflight=self.device_preflight,
            bundle_weight=bundle_weight,
            telemetry_prefix=telemetry_prefix,
            gradient_dim=resolved_gradient_dim,
        )
        if _choice_receipt is not None:
            trace = replace(trace, response_metadata={
                **(trace.response_metadata or {}), "choice_orbit": dict(_choice_receipt),
            })
        self.traces.append(trace)
        return trace

    def _preflight_request(
        self, bundles: Sequence[ZSpacePartialBundle], provider: str | None = None,
    ) -> None:
        # Only the model can be supplied by the response.
        sample = api_llm_partial_from_response(
            {"output_text": "{}", "status": "completed"}, gradient_dim=self.gradient_dim,
            provider=provider or self.provider, model="preflight",
        )
        self.pipeline._validate_partials([*bundles, sample])

    def call(
        self,
        invoke: Callable[..., Any],
        prompt: str,
        *args: Any,
        provider: str | None = None,
        model: str | None = None,
        context_partials: Any = None,
        runtime_adapter: Any = None,
        context_prompt: bool = False,
        context_prompt_options: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> ApiLLMTrace:
        """Call an API-model function and immediately record the Z-space trace."""

        context_bundles, request_kwargs = _runtime_call_inputs(
            context_partials, runtime_adapter, kwargs,
        )
        model = _call_model(invoke, request_kwargs, model or self.model)
        request_prompt = (
            format_api_llm_context_prompt(
                prompt,
                context_bundles,
                **dict(context_prompt_options or {}),
            )
            if context_prompt
            else prompt
        )
        self._preflight_request(context_bundles, provider)
        start = time.perf_counter()
        response = invoke(request_prompt, *args, **request_kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return self.record_response(
            response,
            prompt=prompt,
            provider=provider,
            model=model,
            latency_ms=latency_ms,
            context_partials=context_bundles,
        )

    def call_choice_orbit(
        self,
        invoke: Callable[..., Any],
        question: str,
        choices: Sequence[str],
        *,
        max_calls: int,
        mirrored: bool = False,
        runtime_adapter: Any = None,
        context_prompt: bool = False,
    ) -> ApiLLMChoiceOrbit:
        """Ask once per rotation; the Rust readout abstains on tied choices.

        mirrored=True runs a second cycle with the ring reversed (2n calls).
        The three built-in adapters require a single-attempt client and do not
        filter or retry. For custom callbacks max_calls only bounds invocations;
        the caller owns transport and prompt integrity. The first bad response
        stops the run, preserving recorded traces but yielding no decision.
        Use result.partial() explicitly to condition subsequent inference.
        """
        return _run_choice_orbit(
            self, invoke, question, choices, max_calls=max_calls,
            mirrored=mirrored, runtime_adapter=runtime_adapter, context_prompt=context_prompt,
        )

    def run_prompts(
        self,
        prompts: Iterable[str],
        invoke: Callable[..., Any],
        *args: Any,
        provider: str | None = None,
        model: str | None = None,
        jsonl_out: str | Path | None = None,
        context_partials: Any = None,
        runtime_adapter: Any = None,
        context_prompt: bool = False,
        context_prompt_options: Mapping[str, Any] | None = None,
        clear: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run a prompt suite through one runtime and return trace artifacts."""

        traces: list[ApiLLMTrace] = []
        context_bundles, request_kwargs = _runtime_call_inputs(
            context_partials, runtime_adapter, kwargs,
        )
        model = _call_model(invoke, request_kwargs, model or self.model)
        for prompt in prompts:
            request_prompt = (
                format_api_llm_context_prompt(
                    prompt,
                    context_bundles,
                    **dict(context_prompt_options or {}),
                )
                if context_prompt
                else prompt
            )
            self._preflight_request(context_bundles, provider)
            start = time.perf_counter()
            response = invoke(request_prompt, *args, **request_kwargs)
            latency_ms = (time.perf_counter() - start) * 1000.0
            traces.append(
                self.record_response(
                    response,
                    prompt=prompt,
                    provider=provider,
                    model=model,
                    latency_ms=latency_ms,
                    context_partials=context_bundles,
                    clear=clear,
                )
            )

        result: dict[str, Any] = {
            "kind": "spiraltorch.api_llm_prompt_suite",
            "count": len(traces),
            "runtime_trace_count": len(self.traces),
            "provider": provider or self.provider,
            "model": model or self.model,
            "requested_backend": self.requested_backend,
            "gradient_dim": self.gradient_dim,
            "gradient_alignment": self.gradient_alignment,
            "metric_gradient_dimension": self.pipeline.metric_gradient_dimension,
            "device_preflight": self.device_preflight,
            "summary": self.summary(),
            "traces": [trace.as_dict() for trace in traces],
        }
        if jsonl_out is not None:
            result["jsonl"] = self.write_jsonl(jsonl_out)
        return result

    def call_openai_responses(
        self,
        prompt: str,
        *,
        client: Any | None = None,
        client_factory: Callable[..., Any] | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
        model: str | None = None,
        input_key: str = "input",
        strict_request: bool = False,
        provider: str | None = "openai",
        context_partials: Any = None,
        runtime_adapter: Any = None,
        context_prompt: bool = False,
        context_prompt_options: Mapping[str, Any] | None = None,
        **request: Any,
    ) -> ApiLLMTrace:
        """Call OpenAI's Responses API and record the resulting Z-space trace."""

        model_value = model or self.model
        invoke = make_openai_responses_invoke(
            client=client,
            client_factory=client_factory,
            client_kwargs=client_kwargs,
            model=model_value,
            input_key=input_key,
            strict_request=strict_request,
        )
        return self.call(
            invoke,
            prompt,
            provider=provider,
            model=model_value,
            context_partials=context_partials,
            runtime_adapter=runtime_adapter,
            context_prompt=context_prompt,
            context_prompt_options=context_prompt_options,
            **request,
        )

    def call_openai_chat(
        self,
        prompt: str,
        *,
        client: Any | None = None,
        client_factory: Callable[..., Any] | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
        model: str | None = None,
        system: str | None = None,
        messages: Sequence[Mapping[str, Any]] | None = None,
        provider: str | None = "openai",
        context_partials: Any = None,
        runtime_adapter: Any = None,
        context_prompt: bool = False,
        context_prompt_options: Mapping[str, Any] | None = None,
        **request: Any,
    ) -> ApiLLMTrace:
        """Call OpenAI chat completions and record the resulting Z-space trace."""

        model_value = model or self.model
        invoke = make_openai_chat_invoke(
            client=client,
            client_factory=client_factory,
            client_kwargs=client_kwargs,
            model=model_value,
            system=system,
            messages=messages,
        )
        return self.call(
            invoke,
            prompt,
            provider=provider,
            model=model_value,
            context_partials=context_partials,
            runtime_adapter=runtime_adapter,
            context_prompt=context_prompt,
            context_prompt_options=context_prompt_options,
            **request,
        )

    def call_anthropic_messages(
        self,
        prompt: str,
        *,
        client: Any | None = None,
        client_factory: Callable[..., Any] | None = None,
        client_kwargs: Mapping[str, Any] | None = None,
        model: str | None = None,
        system: str | None = None,
        messages: Sequence[Mapping[str, Any]] | None = None,
        provider: str | None = "anthropic",
        context_partials: Any = None,
        runtime_adapter: Any = None,
        context_prompt: bool = False,
        context_prompt_options: Mapping[str, Any] | None = None,
        **request: Any,
    ) -> ApiLLMTrace:
        """Call Anthropic Messages and record the resulting Z-space trace."""

        model_value = model or self.model
        invoke = make_anthropic_messages_invoke(
            client=client,
            client_factory=client_factory,
            client_kwargs=client_kwargs,
            model=model_value,
            system=system,
            messages=messages,
        )
        return self.call(
            invoke,
            prompt,
            provider=provider,
            model=model_value,
            context_partials=context_partials,
            runtime_adapter=runtime_adapter,
            context_prompt=context_prompt,
            context_prompt_options=context_prompt_options,
            **request,
        )

    def summary(self) -> dict[str, Any]:
        """Summarize traces already recorded by this runtime instance."""

        trace_dicts = [trace.as_dict() for trace in self.traces]
        usage_rows = [_observed_usage(trace) for trace in trace_dicts]
        metric_rows = [_mapping_at(trace, "metrics") for trace in trace_dicts]
        text_quality_rows = [_trace_text_quality(trace) for trace in trace_dicts]
        ready_values = [_trace_runtime_ready(trace) for trace in trace_dicts]
        ready_observed = [value for value in ready_values if value is not None]
        ready_count = sum(1 for value in ready_observed if value)
        empty_text_count = sum(1 for trace in trace_dicts if not _trace_has_text(trace))
        refusal_count = sum(
            1 for trace in trace_dicts if _finish_reason_label(trace) == "refusal"
        )
        incomplete_count = sum(
            1
            for trace in trace_dicts
            if _finish_reason_label(trace) in {"incomplete", "length", "max_tokens"}
        )
        completed_count = sum(
            1
            for trace in trace_dicts
            if _finish_reason_label(trace)
            in {"stop", "completed", "complete", "success", "end_turn", "stop_sequence"}
        )
        metric_keys = sorted(
            {
                key
                for row in metric_rows
                for key, value in row.items()
                if key != "gradient" and _finite_float(value) is not None
            }
        )
        return {
            "count": len(trace_dicts),
            "providers": _count_labels(trace.get("provider") for trace in trace_dicts),
            "models": _count_labels(trace.get("model") for trace in trace_dicts),
            "finish_reasons": _count_labels(
                trace.get("finish_reason") for trace in trace_dicts
            ),
            "stop_detail_categories": _count_labels(
                _trace_stop_details_category(trace) for trace in trace_dicts
            ),
            "empty_text_count": empty_text_count,
            "empty_text_rate": empty_text_count / len(trace_dicts) if trace_dicts else 0.0,
            "refusal_count": refusal_count,
            "refusal_rate": refusal_count / len(trace_dicts) if trace_dicts else 0.0,
            "incomplete_count": incomplete_count,
            "incomplete_rate": incomplete_count / len(trace_dicts) if trace_dicts else 0.0,
            "completed_count": completed_count,
            "completion_rate": completed_count / len(trace_dicts) if trace_dicts else 0.0,
            "runtime_statuses": _count_labels(
                _trace_runtime_status(trace) for trace in trace_dicts
            ),
            "runtime_ready_count": ready_count,
            "runtime_ready_rate": ready_count / len(ready_observed) if ready_observed else 0.0,
            "usage": {
                "prompt_tokens": _stats(row.get("prompt_tokens") for row in usage_rows),
                "completion_tokens": _stats(
                    row.get("completion_tokens") for row in usage_rows
                ),
                "total_tokens": _stats(row.get("total_tokens") for row in usage_rows),
            },
            "latency_ms": _stats(trace.get("latency_ms") for trace in trace_dicts),
            "text_quality": {
                "prompt_coverage": _stats(
                    row.get("prompt_coverage") for row in text_quality_rows
                ),
                "prompt_echo_rate": _stats(
                    row.get("prompt_echo_rate") for row in text_quality_rows
                ),
                "response_signal_rate": _stats(
                    row.get("response_signal_rate") for row in text_quality_rows
                ),
                "repetition_rate": _stats(
                    row.get("repetition_rate") for row in text_quality_rows
                ),
                "text_quality_score": _stats(
                    row.get("text_quality_score") for row in text_quality_rows
                ),
            },
            "confidence": _stats(_trace_confidence(trace) for trace in trace_dicts),
            "metrics": {
                key: _stats(row.get(key) for row in metric_rows)
                for key in metric_keys
            },
        }

    def write_jsonl(
        self,
        path: str | Path,
        *,
        event_type: str = "ApiLLMTrace",
    ) -> str:
        """Persist recorded traces as JSONL events."""

        return write_api_llm_trace_jsonl(
            self.traces,
            path,
            event_type=event_type,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "requested_backend": self.requested_backend,
            "gradient_dim": self.gradient_dim,
            "gradient_alignment": self.gradient_alignment,
            "metric_gradient_dimension": self.pipeline.metric_gradient_dimension,
            "session_error": self.session_error,
            "device_preflight": self.device_preflight,
            "summary": self.summary(),
            "traces": [trace.as_dict() for trace in self.traces],
        }


def run_api_llm_prompt_suite(
    prompts: Iterable[str],
    invoke: Callable[..., Any],
    *args: Any,
    z_state: Sequence[float],
    backend: str | None = "auto",
    provider: str | None = None,
    model: str | None = None,
    session: Any | None = None,
    session_factory: Callable[..., Any] | None = None,
    create_session: bool = True,
    alpha: float = 0.35,
    smoothing: float = 0.35,
    strategy: str = "mean",
    gradient_dim: int | None = None,
    gradient_alignment: str = "strict",
    jsonl_out: str | Path | None = None,
    context_partials: Any = None,
    runtime_adapter: Any = None,
    context_prompt: bool = False,
    context_prompt_options: Mapping[str, Any] | None = None,
    clear: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run multiple hosted/API-model prompts through a fresh Z-space runtime."""

    runtime = ApiLLMZSpaceRuntime(
        z_state,
        backend=backend,
        provider=provider,
        model=model,
        session=session,
        session_factory=session_factory,
        create_session=create_session,
        alpha=alpha,
        smoothing=smoothing,
        strategy=strategy,
        gradient_dim=gradient_dim,
        gradient_alignment=gradient_alignment,
    )
    return runtime.run_prompts(
        prompts,
        invoke,
        *args,
        provider=provider,
        model=model,
        jsonl_out=jsonl_out,
        context_partials=context_partials,
        runtime_adapter=runtime_adapter,
        context_prompt=context_prompt,
        context_prompt_options=context_prompt_options,
        clear=clear,
        **kwargs,
    )


def run_api_llm_prompt_suite_matrix(
    prompts: Iterable[str],
    invokes: Mapping[str, Callable[..., Any]],
    *args: Any,
    z_state: Sequence[float],
    backend: str | None = "auto",
    providers: Mapping[str, str | None] | None = None,
    models: Mapping[str, str | None] | None = None,
    session: Any | None = None,
    session_factory: Callable[..., Any] | None = None,
    create_session: bool = True,
    alpha: float = 0.35,
    smoothing: float = 0.35,
    strategy: str = "mean",
    gradient_dim: int | None = None,
    gradient_alignment: str = "strict",
    jsonl_dir: str | Path | None = None,
    context_partials: Any = None,
    runtime_adapter: Any = None,
    context_prompt: bool = False,
    context_prompt_options: Mapping[str, Any] | None = None,
    request_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    near_best_tolerance: float = 0.02,
    clear: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run the same prompt suite through multiple API-model callables.

    ``kwargs`` are shared across all routes.  Use ``request_kwargs`` when each
    route needs a provider-specific request shape, such as Anthropic effort
    controls versus OpenAI response token limits.
    """

    prompt_list = list(prompts)
    resolved_gradient_dim = _api_llm_gradient_dim(z_state, gradient_dim)
    provider_map = dict(providers or {})
    model_map = dict(models or {})
    # Keep adapter defaults separate: suite and per-route kwargs still override them.
    shared, defaults = _runtime_call_inputs(context_partials, runtime_adapter, {})
    request_kwargs_map = dict(request_kwargs or {})
    out_dir = Path(jsonl_dir) if jsonl_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    suites: dict[str, dict[str, Any]] = {}
    trace_paths: dict[str, str] = {}
    for index, (label, invoke) in enumerate(invokes.items()):
        label_value = str(label)
        jsonl_out: Path | None = None
        if out_dir is not None:
            safe_label = _safe_trace_label(label_value, fallback=f"run-{index}")
            filename = f"{index:02d}-{safe_label}.jsonl"
            jsonl_out = out_dir / filename
        route_kwargs = dict(kwargs)
        route_kwargs.update(dict(request_kwargs_map.get(label_value, {})))
        suite = run_api_llm_prompt_suite(
            prompt_list,
            invoke,
            *args,
            z_state=z_state,
            backend=backend,
            provider=provider_map.get(label_value, label_value),
            model=model_map.get(label_value),
            session=session,
            session_factory=session_factory,
            create_session=create_session,
            alpha=alpha,
            smoothing=smoothing,
            strategy=strategy,
            gradient_dim=resolved_gradient_dim,
            gradient_alignment=gradient_alignment,
            jsonl_out=jsonl_out,
            context_partials=shared,
            runtime_adapter={"request": defaults},
            context_prompt=context_prompt,
            context_prompt_options=context_prompt_options,
            clear=clear,
            **route_kwargs,
        )
        suites[label_value] = suite
        path = suite.get("jsonl")
        if isinstance(path, str):
            trace_paths[label_value] = path

    comparison = (
        compare_api_llm_trace_runs(trace_paths, near_best_tolerance=near_best_tolerance)
        if trace_paths
        else None
    )
    return {
        "kind": "spiraltorch.api_llm_prompt_suite_matrix",
        "count": len(suites),
        "prompt_count": len(prompt_list),
        "gradient_dim": resolved_gradient_dim,
        "gradient_alignment": gradient_alignment,
        "metric_gradient_dimension": resolved_gradient_dim,
        "labels": list(suites.keys()),
        "jsonl_dir": str(out_dir) if out_dir is not None else None,
        "trace_paths": trace_paths,
        "suites": suites,
        "comparison": comparison,
    }


def _mapping_or_empty(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _topos_adapter_report_row(label: str, adapter: Mapping[str, Any]) -> dict[str, Any]:
    signal = _mapping_or_empty(adapter.get("signal"))
    request = _mapping_or_empty(adapter.get("request"))
    profile = _mapping_or_empty(adapter.get("runtime_profile"))
    route = _mapping_or_empty(adapter.get("runtime_route"))
    scores = _mapping_or_empty(route.get("scores"))
    inference_plan = _mapping_or_empty(adapter.get("inference_plan"))
    context_partial = _mapping_or_empty(adapter.get("context_partial"))
    return {
        "label": label,
        "count": 1,
        "origin": context_partial.get("origin"),
        "mode": route.get("mode"),
        "mode_id": _finite_float(route.get("mode_id")),
        "score_key": route.get("score_key"),
        "learning_action": route.get("learning_action"),
        "inference_action": route.get("inference_action"),
        "runtime_route_score": _finite_float(route.get("score")),
        "runtime_route_training_score": _finite_float(scores.get("training")),
        "runtime_route_inference_score": _finite_float(scores.get("inference")),
        "runtime_route_guard_score": _finite_float(scores.get("guard")),
        "runtime_route_exploration_score": _finite_float(scores.get("exploration")),
        "runtime_route_context_score": _finite_float(scores.get("context")),
        "request_temperature": _finite_float(request.get("temperature")),
        "request_top_p": _finite_float(request.get("top_p")),
        "request_frequency_penalty": _finite_float(request.get("frequency_penalty")),
        "request_presence_penalty": _finite_float(request.get("presence_penalty")),
        "inference_plan_temperature": _finite_float(inference_plan.get("temperature")),
        "inference_plan_top_p": _finite_float(inference_plan.get("top_p")),
        "inference_plan_context_weight": _finite_float(
            inference_plan.get("context_weight")
        ),
        "closure_pressure": _finite_float(signal.get("closure_pressure")),
        "openness": _finite_float(signal.get("openness")),
        "guard_strength": _finite_float(signal.get("guard_strength")),
        "exploration_hint": _finite_float(signal.get("exploration_hint")),
        "learning_rate_scale": _finite_float(signal.get("learning_rate_scale")),
        "temperature_scale": _finite_float(signal.get("temperature_scale")),
        "runtime_control_energy": _finite_float(profile.get("control_energy")),
        "runtime_closure_risk": _finite_float(profile.get("closure_risk")),
        "runtime_exploration_budget": _finite_float(profile.get("exploration_budget")),
        "runtime_training_rate_scale": _finite_float(profile.get("training_rate_scale")),
        "runtime_inference_temperature": _finite_float(
            profile.get("inference_temperature")
        ),
        "runtime_inference_context_weight": _finite_float(
            profile.get("inference_context_weight")
        ),
    }


def _topos_sweep_adapter_winners(rows: Sequence[Mapping[str, Any]]) -> dict[str, str | None]:
    return {
        "highest_runtime_route_score": _winner(rows, "runtime_route_score"),
        "highest_guard_score": _winner(rows, "runtime_route_guard_score"),
        "highest_exploration_score": _winner(rows, "runtime_route_exploration_score"),
        "highest_context_score": _winner(rows, "runtime_route_context_score"),
        "lowest_closure_pressure": _winner(
            rows,
            "closure_pressure",
            higher_is_better=False,
        ),
        "highest_openness": _winner(rows, "openness"),
        "lowest_request_temperature": _winner(
            rows,
            "request_temperature",
            higher_is_better=False,
        ),
        "highest_request_temperature": _winner(rows, "request_temperature"),
        "highest_context_weight": _winner(rows, "inference_plan_context_weight"),
    }


def _topos_sweep_report_recommendations(
    rows: Sequence[Mapping[str, Any]],
    *,
    trace_comparison: Mapping[str, Any],
    adapter_winners: Mapping[str, str | None],
    response_winners: Mapping[str, str | None] | None = None,
    selection_profiles: Mapping[str, Any] | None = None,
) -> list[str]:
    recommendations: list[str] = []
    response_winners = _mapping_or_empty(response_winners)
    selection_profiles = _mapping_or_empty(selection_profiles)
    trace_winners = _mapping_or_empty(trace_comparison.get("winners"))
    best_trace = trace_winners.get("best_score")
    if best_trace:
        recommendations.append(f"prefer {best_trace} for the highest traced route score")
    best_adapter = adapter_winners.get("highest_runtime_route_score")
    if best_adapter and best_adapter != best_trace:
        recommendations.append(
            f"inspect {best_adapter} for the strongest topological route posture"
        )
    mode_counts = _count_labels(row.get("mode") for row in rows)
    if len(mode_counts) > 1:
        modes = ", ".join(f"{mode}:{count}" for mode, count in mode_counts.items())
        recommendations.append(f"sweep covered multiple runtime modes ({modes})")
    lowest_closure = adapter_winners.get("lowest_closure_pressure")
    if lowest_closure and lowest_closure != best_trace:
        recommendations.append(
            f"inspect {lowest_closure} for lower open-topos closure pressure"
        )
    hottest = adapter_winners.get("highest_request_temperature")
    coolest = adapter_winners.get("lowest_request_temperature")
    if hottest and coolest and hottest != coolest:
        recommendations.append(
            f"compare sampling spread between cool {coolest} and hot {hottest}"
        )
    response_quality = response_winners.get("highest_text_quality_score")
    if response_quality and response_quality != best_trace:
        recommendations.append(
            f"inspect {response_quality} for stronger bounded response text quality"
        )
    response_latency = response_winners.get("lowest_latency_ms")
    if response_latency and response_latency not in {best_trace, response_quality}:
        recommendations.append(f"inspect {response_latency} for lower response latency")
    response_tokens = response_winners.get("lowest_total_tokens")
    if response_tokens and response_tokens not in {
        best_trace,
        response_quality,
        response_latency,
    }:
        recommendations.append(f"inspect {response_tokens} for lower token use")
    balanced = _mapping_or_empty(selection_profiles.get("balanced")).get("label")
    quality = _mapping_or_empty(selection_profiles.get("quality")).get("label")
    grounded = _mapping_or_empty(selection_profiles.get("grounded")).get("label")
    latency = _mapping_or_empty(selection_profiles.get("latency")).get("label")
    if balanced and balanced != best_trace:
        recommendations.append(f"balanced selection profile chooses {balanced}")
    if quality and quality not in {best_trace, balanced}:
        recommendations.append(f"quality selection profile chooses {quality}")
    if grounded and grounded not in {best_trace, balanced, quality}:
        recommendations.append(f"grounded selection profile chooses {grounded}")
    if latency and latency not in {best_trace, balanced, quality, grounded}:
        recommendations.append(f"latency selection profile chooses {latency}")
    return recommendations


def _topos_sweep_suite_events(
    label: str,
    sweep: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    suites = _mapping_or_empty(sweep.get("suites"))
    suite = _mapping_or_empty(suites.get(label))
    traces = suite.get("traces")
    if isinstance(traces, Sequence) and not isinstance(
        traces,
        (str, bytes, bytearray),
    ):
        return [
            _trace_payload(trace)
            for trace in traces
            if isinstance(trace, (ApiLLMTrace, Mapping))
        ]
    path = _mapping_or_empty(sweep.get("trace_paths")).get(label)
    if isinstance(path, (str, Path)):
        try:
            return load_api_llm_trace_events(path)
        except (OSError, ValueError, json.JSONDecodeError):
            return []
    return []


def _sample_preview(value: Any, *, limit: int) -> str | None:
    if limit <= 0:
        return None
    return _preview(value, limit=limit)


def _topos_sweep_response_sample_row(
    label: str,
    event: Mapping[str, Any],
    *,
    index: int,
    max_text_chars: int,
) -> dict[str, Any]:
    usage = _observed_usage(event)
    telemetry = _mapping_at(event, "telemetry")
    text_quality = _trace_text_quality(event)
    text = str(event.get("text") or "")
    return {
        "label": label,
        "index": index,
        "prompt_index": index,
        "provider": event.get("provider"),
        "model": event.get("model"),
        "finish_reason": _finish_reason_label(event) or None,
        "prompt_preview": _sample_preview(
            event.get("prompt"),
            limit=max_text_chars,
        ),
        "text_preview": _sample_preview(text, limit=max_text_chars),
        "text_chars": len(text),
        "latency_ms": _finite_float(event.get("latency_ms")),
        "prompt_tokens": _finite_float(usage.get("prompt_tokens")),
        "completion_tokens": _finite_float(usage.get("completion_tokens")),
        "total_tokens": _finite_float(usage.get("total_tokens")),
        "confidence": _trace_confidence(event),
        "text_quality_score": _finite_float(text_quality.get("text_quality_score")),
        "prompt_coverage": _finite_float(text_quality.get("prompt_coverage")),
        "topos_runtime_route_score": _finite_float(
            telemetry.get("topos.runtime_route.score")
        ),
        "topos_closure_pressure": _finite_float(telemetry.get("topos.closure_pressure")),
        "topos_openness": _finite_float(telemetry.get("topos.openness")),
        "topos_inference_context_weight": _finite_float(
            telemetry.get(
                "topos.inference_plan.context_weight",
                telemetry.get("topos.runtime_profile.inference_context_weight"),
            )
        ),
    }


def _topos_sweep_response_data(
    sweep: Mapping[str, Any],
    labels: Sequence[Any],
    *,
    max_samples_per_route: int,
    max_text_chars: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sample_limit = max(0, int(max_samples_per_route))
    text_limit = max(0, int(max_text_chars))
    samples: list[dict[str, Any]] = []
    routes: list[dict[str, Any]] = []
    for label in labels:
        label_value = str(label)
        events = _topos_sweep_suite_events(label_value, sweep)
        # A preview cap must not hide missing usage from the route policy.
        observations = [
            _topos_sweep_response_sample_row(
                label_value,
                event,
                index=index,
                max_text_chars=text_limit if index < sample_limit else 0,
            )
            for index, event in enumerate(events)
        ]
        routes.append(_topos_sweep_response_route_row(label_value, observations))
        samples.extend(observations[:sample_limit])
    return samples, routes


def _finish_reason_completed(label: str) -> bool:
    return label in {
        "stop",
        "completed",
        "complete",
        "success",
        "end_turn",
        "stop_sequence",
    }


def _finish_reason_incomplete(label: str) -> bool:
    return label in {"incomplete", "length", "max_tokens"}


def _topos_sweep_response_route_row(
    label: str,
    observations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    count = len(observations)
    reasons = [_finish_reason_label(row) for row in observations]
    completed = sum(_finish_reason_completed(reason) for reason in reasons)
    incomplete = sum(_finish_reason_incomplete(reason) for reason in reasons)
    metrics = (
        "text_chars", "latency_ms", "prompt_tokens", "completion_tokens",
        "total_tokens", "confidence", "text_quality_score", "prompt_coverage",
        "topos_runtime_route_score", "topos_closure_pressure", "topos_openness",
        "topos_inference_context_weight",
    )
    return {
        "label": label,
        "count": count,
        "finish_reasons": _count_labels(reasons),
        "completion_rate": completed / count if count else 0.0,
        "incomplete_rate": incomplete / count if count else 0.0,
        **{key: _stats(row.get(key) for row in observations) for key in metrics},
    }


def _sample_index(sample: Mapping[str, Any]) -> int | None:
    value = _finite_float(sample.get("prompt_index", sample.get("index")))
    if value is None:
        return None
    return int(value)


def _sample_text_overlap(left: Mapping[str, Any], right: Mapping[str, Any]) -> float | None:
    if left.get("text_preview") is None or right.get("text_preview") is None:
        return None
    left_tokens = set(_significant_tokens(left.get("text_preview")))
    right_tokens = set(_significant_tokens(right.get("text_preview")))
    if not left_tokens and not right_tokens:
        return None
    union = left_tokens | right_tokens
    if not union:
        return 0.0
    return len(left_tokens & right_tokens) / len(union)


def _sample_numeric_delta(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    key: str,
) -> float | None:
    left_value = _finite_float(left.get(key))
    right_value = _finite_float(right.get(key))
    if left_value is None or right_value is None:
        return None
    return right_value - left_value


def _topos_sweep_response_pair_rows(
    samples: Sequence[Mapping[str, Any]],
    labels: Sequence[Any],
    *,
    max_pair_rows: int,
) -> list[dict[str, Any]]:
    pair_limit = max(0, int(max_pair_rows))
    if pair_limit <= 0:
        return []
    label_values = [str(label) for label in labels]
    by_label_index: dict[tuple[str, int], Mapping[str, Any]] = {}
    prompt_indices: set[int] = set()
    for sample in samples:
        label = str(sample.get("label"))
        index = _sample_index(sample)
        if label and index is not None:
            by_label_index[(label, index)] = sample
            prompt_indices.add(index)

    pairs: list[dict[str, Any]] = []
    for index in sorted(prompt_indices):
        for left_position, left_label in enumerate(label_values):
            left = by_label_index.get((left_label, index))
            if left is None:
                continue
            for right_label in label_values[left_position + 1 :]:
                right = by_label_index.get((right_label, index))
                if right is None:
                    continue
                pairs.append(
                    {
                        "prompt_index": index,
                        "left_label": left_label,
                        "right_label": right_label,
                        "pair": f"{left_label}->{right_label}",
                        "left_finish_reason": left.get("finish_reason"),
                        "right_finish_reason": right.get("finish_reason"),
                        "text_overlap": _sample_text_overlap(left, right),
                        "right_minus_left_text_chars": _sample_numeric_delta(
                            left,
                            right,
                            "text_chars",
                        ),
                        "right_minus_left_latency_ms": _sample_numeric_delta(
                            left,
                            right,
                            "latency_ms",
                        ),
                        "right_minus_left_total_tokens": _sample_numeric_delta(
                            left,
                            right,
                            "total_tokens",
                        ),
                        "right_minus_left_completion_tokens": _sample_numeric_delta(
                            left,
                            right,
                            "completion_tokens",
                        ),
                        "right_minus_left_confidence": _sample_numeric_delta(
                            left,
                            right,
                            "confidence",
                        ),
                        "right_minus_left_text_quality_score": _sample_numeric_delta(
                            left,
                            right,
                            "text_quality_score",
                        ),
                        "right_minus_left_topos_runtime_route_score": (
                            _sample_numeric_delta(
                                left,
                                right,
                                "topos_runtime_route_score",
                            )
                        ),
                        "right_minus_left_topos_closure_pressure": _sample_numeric_delta(
                            left,
                            right,
                            "topos_closure_pressure",
                        ),
                        "right_minus_left_topos_openness": _sample_numeric_delta(
                            left,
                            right,
                            "topos_openness",
                        ),
                        "right_minus_left_topos_context_weight": _sample_numeric_delta(
                            left,
                            right,
                            "topos_inference_context_weight",
                        ),
                        "left_text_preview": left.get("text_preview"),
                        "right_text_preview": right.get("text_preview"),
                    }
                )
                if len(pairs) >= pair_limit:
                    return pairs
    return pairs


def _response_route_stat(
    row: Mapping[str, Any],
    key: str,
    *,
    stat: str = "mean",
) -> float | None:
    value = row.get(key)
    if isinstance(value, Mapping):
        if "count" in value:
            observed = _finite_float(value["count"]) or 0
            if observed <= 0 or (
                key in {"total_tokens", "latency_ms"}
                and observed != _finite_float(row.get("count"))
            ):
                return None
        return _finite_float(value.get(stat))
    return _finite_float(value)


def _topos_sweep_response_winner_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    winner_rows: list[dict[str, Any]] = []
    for row in rows:
        label = row.get("label")
        count = int(_finite_float(row.get("count")) or 0)
        winner_rows.append(
            {
                "label": label,
                "count": count,
                "completion_rate": _finite_float(row.get("completion_rate")),
                "incomplete_rate": _finite_float(row.get("incomplete_rate")),
                "text_chars_mean": _response_route_stat(row, "text_chars"),
                "latency_ms_mean": _response_route_stat(row, "latency_ms"),
                "prompt_tokens_mean": _response_route_stat(row, "prompt_tokens"),
                "completion_tokens_mean": _response_route_stat(
                    row,
                    "completion_tokens",
                ),
                "total_tokens_mean": _response_route_stat(row, "total_tokens"),
                "confidence_mean": _response_route_stat(row, "confidence"),
                "text_quality_score_mean": _response_route_stat(
                    row,
                    "text_quality_score",
                ),
                "prompt_coverage_mean": _response_route_stat(row, "prompt_coverage"),
                "topos_runtime_route_score_mean": _response_route_stat(
                    row,
                    "topos_runtime_route_score",
                ),
                "topos_closure_pressure_mean": _response_route_stat(
                    row,
                    "topos_closure_pressure",
                ),
                "topos_openness_mean": _response_route_stat(row, "topos_openness"),
                "topos_inference_context_weight_mean": _response_route_stat(
                    row,
                    "topos_inference_context_weight",
                ),
            }
        )
    return winner_rows


def _topos_sweep_response_winners(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, str | None]:
    winner_rows = _topos_sweep_response_winner_rows(rows)
    return {
        "highest_completion_rate": _winner(winner_rows, "completion_rate"),
        "lowest_incomplete_rate": _winner(
            winner_rows,
            "incomplete_rate",
            higher_is_better=False,
        ),
        "highest_text_quality_score": _winner(
            winner_rows,
            "text_quality_score_mean",
        ),
        "highest_prompt_coverage": _winner(winner_rows, "prompt_coverage_mean"),
        "lowest_latency_ms": _winner(
            winner_rows,
            "latency_ms_mean",
            higher_is_better=False,
        ),
        "lowest_total_tokens": _winner(
            winner_rows,
            "total_tokens_mean",
            higher_is_better=False,
        ),
        "highest_confidence": _winner(winner_rows, "confidence_mean"),
        "highest_topos_runtime_route_score": _winner(
            winner_rows,
            "topos_runtime_route_score_mean",
        ),
        "lowest_topos_closure_pressure": _winner(
            winner_rows,
            "topos_closure_pressure_mean",
            higher_is_better=False,
        ),
        "highest_topos_openness": _winner(winner_rows, "topos_openness_mean"),
        "highest_topos_context_weight": _winner(
            winner_rows,
            "topos_inference_context_weight_mean",
        ),
    }


def _topos_sweep_trace_rows(
    trace_comparison: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    runs = trace_comparison.get("runs")
    if not isinstance(runs, Sequence) or isinstance(runs, (str, bytes, bytearray)):
        return {}
    return {
        str(row.get("label")): row
        for row in runs
        if isinstance(row, Mapping) and row.get("label") not in {None, ""}
    }


def _checked_trace_costs(row: Mapping[str, Any]) -> Mapping[str, Any]:
    # A dominant stop category cannot rule out a minority of transport
    # failures. Older writers sometimes charged for those estimates.
    count = _finite_float(row.get("count")) or 0
    complete = count > 0 and count.is_integer() and not isinstance(row.get("count"), bool)
    invalid_tokens = row.get("total_tokens") is not None and not (
        complete and row.get("total_tokens_count") == count and row.get("client_error_count") == 0
        and not isinstance(row.get("total_tokens_count"), bool)
        and not isinstance(row.get("client_error_count"), bool)
        and row.get("stop_detail_category") != "client_error"
    )
    invalid_latency = row.get("latency_ms_mean") is not None and not (
        complete and row.get("latency_ms_count") == count
        and not isinstance(row.get("latency_ms_count"), bool)
    )
    if not invalid_tokens and not invalid_latency:
        return row
    checked = dict(row)
    if invalid_tokens:
        checked["total_tokens"] = checked["token_cost"] = None
    if invalid_latency:
        checked["latency_ms_mean"] = checked["latency_cost"] = None
    # The cost contributions can't be recovered from a composite score.
    checked["route_score"] = checked["efficiency_score"] = None
    checked.pop("selection_scores", None)
    checked.pop("selection_evidence", None)
    return checked


def _checked_trace_comparison(comparison: Mapping[str, Any]) -> Mapping[str, Any]:
    runs = [r for r in _list_from_sequence(comparison.get("runs")) if isinstance(r, Mapping)]
    checked = [_checked_trace_costs(r) for r in runs]
    if all(before is after for before, after in zip(runs, checked)):
        return comparison
    # Rankings, profile recommendations and near-best lists include the
    # rejected scores too. Keep only a winner supported by surviving rows.
    return {
        **{k: comparison[k] for k in ("kind", "event_type", "count") if k in comparison},
        "runs": checked,
        "winners": {"best_score": _winner(checked, "route_score")},
    }


def _topos_sweep_selection_row(
    label: str,
    *,
    adapter: Mapping[str, Any],
    response: Mapping[str, Any],
    trace: Mapping[str, Any],
) -> dict[str, Any]:
    response_count = int(_finite_float(response.get("count")) or 0)
    trace_count = int(_finite_float(trace.get("count")) or 0)
    adapter_count = int(_finite_float(adapter.get("count")) or 0)
    count = max(response_count, trace_count, adapter_count)
    trace = _checked_trace_costs(trace)
    total_tokens = latency = None
    if count and response_count == count:
        total_tokens = _response_route_stat(response, "total_tokens")
        latency = _response_route_stat(response, "latency_ms")
    elif not response_count and count and trace_count == count:
        latency = _finite_float(trace.get("latency_ms_mean"))
        trace_total = _finite_float(trace.get("total_tokens"))
        if trace_total is not None:
            total_tokens = trace_total / trace_count
    return {
        "label": label,
        "count": count,
        "trace_route_score": _finite_float(trace.get("route_score")),
        "trace_quality_score": _finite_float(trace.get("quality_score")),
        "trace_efficiency_score": _finite_float(trace.get("efficiency_score")),
        "trace_text_quality_score": _finite_float(trace.get("text_quality_score")),
        "response_text_quality_score": _response_route_stat(
            response,
            "text_quality_score",
        ),
        "response_prompt_coverage": _response_route_stat(response, "prompt_coverage"),
        "response_completion_rate": _finite_float(response.get("completion_rate")),
        "response_incomplete_rate": _finite_float(response.get("incomplete_rate")),
        "response_confidence": _response_route_stat(response, "confidence"),
        "latency_ms_mean": latency,
        "total_tokens": total_tokens,
        "adapter_runtime_route_score": _finite_float(
            adapter.get("runtime_route_score")
        ),
        "adapter_guard_score": _finite_float(adapter.get("runtime_route_guard_score")),
        "adapter_exploration_score": _finite_float(
            adapter.get("runtime_route_exploration_score")
        ),
        "adapter_context_score": _finite_float(
            adapter.get("runtime_route_context_score")
        ),
        "closure_pressure": _finite_float(adapter.get("closure_pressure")),
        "openness": _finite_float(adapter.get("openness")),
        "context_weight": _finite_float(adapter.get("inference_plan_context_weight")),
        "request_temperature": _finite_float(adapter.get("request_temperature")),
        "mode": adapter.get("mode"),
    }


def _native_topos_route_policy_contract(
    function_name: str,
    request: Mapping[str, Any],
    *,
    expected_kind: str,
) -> dict[str, Any] | None:
    package = sys.modules.get(__package__ or "spiraltorch")
    native = getattr(package, "_rs", None)
    function = getattr(native, function_name, None)
    if not callable(function):
        return None
    payload = function(dict(request))
    if not isinstance(payload, Mapping):
        raise RuntimeError("native Topos route-policy core returned a non-mapping payload")
    contract = dict(payload)
    if (
        contract.get("kind") != expected_kind
        or contract.get("contract_version")
        != _TOPOS_ROUTE_POLICY_CONTRACT_VERSION
        or contract.get("semantic_owner") != _TOPOS_ROUTE_POLICY_SEMANTIC_OWNER
        or contract.get("semantic_backend") != "rust"
        or contract.get("score_formula_version")
        != _TOPOS_ROUTE_POLICY_SCORE_FORMULA_VERSION
    ):
        raise RuntimeError("native Topos route-policy core returned an untrusted contract")
    return contract


def _topos_route_policy_contract(
    function_name: str,
    request: Mapping[str, Any],
    *,
    expected_kind: str,
) -> dict[str, Any]:
    contract = _native_topos_route_policy_contract(
        function_name,
        request,
        expected_kind=expected_kind,
    )
    if contract is not None:
        return contract
    raise RuntimeError(
        "Topos route-policy semantics require the compiled Rust core; "
        f"rebuild or reinstall SpiralTorch with {function_name}"
    )


def _topos_sweep_selection_contract(
    labels: Sequence[Any],
    adapter_rows: Sequence[Mapping[str, Any]],
    response_route_rows: Sequence[Mapping[str, Any]],
    trace_comparison: Mapping[str, Any],
) -> dict[str, Any]:
    adapters = {str(row.get("label")): row for row in adapter_rows if row.get("label")}
    responses = {
        str(row.get("label")): row for row in response_route_rows if row.get("label")
    }
    traces = _topos_sweep_trace_rows(trace_comparison)
    rows: list[dict[str, Any]] = []
    for label in labels:
        label_value = str(label)
        rows.append(
            _topos_sweep_selection_row(
                label_value,
                adapter=_mapping_or_empty(adapters.get(label_value)),
                response=_mapping_or_empty(responses.get(label_value)),
                trace=_mapping_or_empty(traces.get(label_value)),
            )
        )
    result = _topos_route_policy_contract(
        "_topos_route_policy_evaluate",
        {"rows": rows},
        expected_kind=_TOPOS_ROUTE_POLICY_KIND,
    )
    # Older cores replaced unobserved winner costs with zero. Reject a
    # mismatched core rather than publishing a different cost from its row.
    by_label = {row["label"]: row for row in rows}
    for winner in result["profiles"].values():
        original = by_label.get(winner.get("label"), {})
        for key in ("total_tokens", "latency_ms_mean"):
            if winner.get(key) != original.get(key):
                raise RuntimeError(f"native Topos winner {key} mismatch; rebuild SpiralTorch")
    return result


def _topos_sweep_report_or_self(
    payload: Mapping[str, Any], *, for_rewards: bool,
) -> Mapping[str, Any]:
    if payload.get("kind") == "spiraltorch.api_llm_topos_sweep":
        return api_llm_topos_sweep_report(payload)
    comparison = _mapping_or_empty(payload.get("comparison"))
    if _checked_trace_comparison(comparison) is not comparison:
        if not for_rewards:
            # Selection resolves the policy's own rewards. It can still
            # attach the adapter, but not a stale selection row.
            return {**payload, "selection_rows": []}
        # A compact report can contain only the first few responses.
        # Its selection rows embed the old scores, and cannot be repaired
        # from those previews before calling the Rust reward contract.
        raise ValueError("uncertified trace costs: regenerate the report from the original sweep")
    return payload


def _topos_row_by_label(
    rows: Any,
    label: str | None,
) -> dict[str, Any] | None:
    if label is None:
        return None
    for row in _list_from_sequence(rows):
        if isinstance(row, Mapping) and str(row.get("label")) == label:
            return dict(row)
    return None


def api_llm_topos_sweep_route_rewards(
    report: Mapping[str, Any],
    *,
    profile: str = "balanced",
) -> list[dict[str, Any]]:
    """Convert a topos sweep report into bounded route rewards for stAgent."""

    report = _topos_sweep_report_or_self(report, for_rewards=True)
    rows = [
        row
        for row in _list_from_sequence(report.get("selection_rows"))
        if isinstance(row, Mapping)
    ]
    contract = _topos_route_policy_contract(
        "_topos_route_policy_rewards",
        {"rows": [dict(row) for row in rows], "profile": str(profile)},
        expected_kind=_TOPOS_ROUTE_REWARDS_KIND,
    )
    rewards = contract.get("rewards")
    if not isinstance(rewards, Sequence) or isinstance(
        rewards, (str, bytes, bytearray)
    ):
        raise RuntimeError("native Topos route-policy core returned invalid rewards")
    if any(not isinstance(row, Mapping) for row in rewards):
        raise RuntimeError("native Topos route-policy core returned invalid reward rows")
    reward_count = contract.get("reward_count")
    if not isinstance(reward_count, int) or reward_count != len(rewards):
        raise RuntimeError("native Topos route-policy core returned inconsistent rewards")
    return [dict(row) for row in rewards]


def _topos_route_policy_resolution(
    policy: Mapping[str, Any],
    selected_label: Any,
    selected_index: Any,
) -> dict[str, Any]:
    rows = [
        dict(row)
        for row in _list_from_sequence(policy.get("route_rewards"))
        if isinstance(row, Mapping)
    ]
    request: dict[str, Any] = {
        "rewards": rows,
        "selected_label": selected_label,
    }
    if selected_index is not None:
        request["selected_index"] = selected_index
    return _topos_route_policy_contract(
        "_topos_route_policy_resolve",
        request,
        expected_kind=_TOPOS_ROUTE_POLICY_RESOLUTION_KIND,
    )


def _topos_profile_entry_by_label(
    topos_profiles: Any,
    label: str,
) -> tuple[str, Any] | None:
    if topos_profiles is None:
        return None
    for candidate_label, spec in _topos_sweep_entries(topos_profiles):
        if str(candidate_label) == label:
            return str(candidate_label), spec
    return None


def api_llm_topos_route_policy_selection(
    policy: Mapping[str, Any],
    *,
    report: Mapping[str, Any] | None = None,
    topos_profiles: Any = None,
    request_options: Mapping[str, Any] | None = None,
    signal_options: Mapping[str, Any] | None = None,
    adapter_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Turn a trained stAgent topos policy into a reusable route selection."""

    if not isinstance(policy, Mapping):
        raise TypeError("policy must be a mapping")

    raw_index = policy.get("selected_index")
    selected_label = policy.get("selected_label")
    resolution = _topos_route_policy_resolution(
        policy,
        selected_label,
        raw_index,
    )
    route_reward_value = resolution.get("route_reward")
    route_reward = (
        dict(route_reward_value) if isinstance(route_reward_value, Mapping) else None
    )
    selected_position = resolution.get("selected_position")
    selected_index = int(selected_position) if selected_position is not None else 0
    if route_reward is not None:
        selected_label = route_reward.get("label")
    if selected_label is None or str(selected_label) == "":
        raise ValueError("policy does not contain a selected topos route label")
    label_value = str(selected_label)

    report_map = (
        _topos_sweep_report_or_self(report, for_rewards=False)
        if isinstance(report, Mapping) else {}
    )
    selection_row = _topos_row_by_label(report_map.get("selection_rows"), label_value)
    adapter_row = _topos_row_by_label(report_map.get("adapter_rows"), label_value)
    response_route_row = _topos_row_by_label(
        report_map.get("response_route_rows"),
        label_value,
    )

    adapter: dict[str, Any] | None = None
    profile_entry = _topos_profile_entry_by_label(topos_profiles, label_value)
    if profile_entry is not None:
        _, spec = profile_entry
        adapter = _topos_adapter_from_sweep_spec(
            spec,
            label=label_value,
            request_options=request_options,
            signal_options=signal_options,
            adapter_options=adapter_options,
        )
    elif isinstance(report, Mapping):
        adapters = _mapping_or_empty(report.get("adapters"))
        report_adapter = adapters.get(label_value)
        if isinstance(report_adapter, Mapping) and _is_topos_runtime_adapter(
            report_adapter
        ):
            adapter = dict(report_adapter)

    route_reward_map = route_reward or {}
    selected_reward = _finite_float(route_reward_map.get("reward"))
    selected_profile = route_reward_map.get("profile", policy.get("profile"))
    return {
        "kind": "spiraltorch.api_llm_topos_route_policy_selection",
        "selected_label": label_value,
        "selected_index": selected_index,
        "selected_reward": selected_reward,
        "profile": selected_profile,
        "selection_trace": dict(_mapping_or_empty(policy.get("selection_trace"))),
        "resolution_semantics": {
            key: resolution.get(key)
            for key in (
                "kind",
                "contract_version",
                "semantic_owner",
                "semantic_backend",
                "score_formula_version",
                "resolution",
                "selected_position",
                "selected_label",
                "selected_reward",
            )
        },
        "route_reward": dict(route_reward_map),
        "selection_row": selection_row,
        "adapter_row": adapter_row,
        "response_route_row": response_route_row,
        "adapter": adapter,
        "request": dict(_mapping_or_empty(adapter.get("request"))) if adapter else {},
        "runtime_route": (
            dict(_mapping_or_empty(adapter.get("runtime_route"))) if adapter else {}
        ),
        "has_adapter": adapter is not None,
        "has_request": bool(adapter and _mapping_or_empty(adapter.get("request"))),
    }


def _agent_policy_report(agent: Any, state: int) -> dict[str, Any]:
    policy_report = getattr(agent, "policy_report", None)
    if not callable(policy_report):
        return {}
    result = policy_report(state)
    return dict(result) if isinstance(result, Mapping) else {}


def _agent_set_epsilon(agent: Any, epsilon: float | None) -> None:
    if epsilon is None:
        return
    setter = getattr(agent, "set_epsilon", None)
    if callable(setter):
        setter(float(max(0.0, min(1.0, epsilon))))


def _agent_select_action_trace(
    agent: Any,
    state: int,
    policy_after: Mapping[str, Any],
) -> dict[str, Any]:
    select_action_trace = getattr(agent, "select_action_trace", None)
    if callable(select_action_trace):
        result = select_action_trace(state)
        return dict(result) if isinstance(result, Mapping) else {"action": result}

    q_values = [
        float(value)
        for value in (
            _finite_float(value)
            for value in _list_from_sequence(policy_after.get("q_values"))
        )
        if value is not None
    ]
    if q_values:
        action = max(range(len(q_values)), key=lambda index: q_values[index])
        return {
            "state": state,
            "action": action,
            "q_values": q_values,
            "greedy_action": action,
            "explored": False,
            "source": "policy_report",
        }

    raise AttributeError(
        "agent must expose select_action_trace() or policy_report().q_values"
    )


def train_stagent_topos_route_policy(
    report: Mapping[str, Any],
    agent: Any,
    *,
    profile: str = "balanced",
    episodes: int = 3,
    state: int = 0,
    selection_epsilon: float | None = 0.0,
    max_update_events: int = 32,
) -> dict[str, Any]:
    """Train an stAgent-like bandit policy from topos sweep route rewards."""

    route_rewards = api_llm_topos_sweep_route_rewards(report, profile=profile)
    if not route_rewards:
        raise ValueError("topos sweep report does not contain selection route rewards")

    policy_before = _agent_policy_report(agent, state)
    q_values = _list_from_sequence(policy_before.get("q_values"))
    if q_values and len(q_values) != len(route_rewards):
        raise ValueError(
            "agent action dimension does not match route rewards "
            f"({len(q_values)} != {len(route_rewards)})"
        )

    update_events: list[dict[str, Any]] = []
    update_count = 0
    bounded_episodes = max(1, int(episodes))
    for episode in range(bounded_episodes):
        for row in route_rewards:
            action = int(row["index"])
            reward = float(row["reward"])
            agent.update(state, action, reward, state)
            update_count += 1
            if len(update_events) < max(0, int(max_update_events)):
                update_events.append(
                    {
                        "episode": episode,
                        "state": state,
                        "action": action,
                        "label": row["label"],
                        "reward": reward,
                    }
                )

    _agent_set_epsilon(agent, selection_epsilon)
    policy_after = _agent_policy_report(agent, state)
    trace = _agent_select_action_trace(agent, state, policy_after)
    if "action" not in trace:
        raise ValueError("agent selection trace must include an action")
    resolution = _topos_route_policy_resolution(
        {"route_rewards": route_rewards},
        None,
        trace["action"],
    )
    selected_row_value = resolution.get("route_reward")
    selected_row = (
        dict(selected_row_value) if isinstance(selected_row_value, Mapping) else None
    )
    selected_position = resolution.get("selected_position")
    if selected_position is None:
        raise RuntimeError("native Topos route-policy core did not select an active reward")
    selected_index = int(selected_position)
    resolved_profile = (
        selected_row.get("profile") if selected_row else route_rewards[0].get("profile")
    )
    return {
        "kind": "spiraltorch.api_llm_topos_sweep_stagent_route_policy",
        "profile": resolved_profile,
        "state": state,
        "episodes": bounded_episodes,
        "labels": [row["label"] for row in route_rewards],
        "route_rewards": route_rewards,
        "policy_before": policy_before,
        "policy_after": policy_after,
        "selection_trace": trace,
        "resolution_semantics": {
            key: resolution.get(key)
            for key in (
                "kind",
                "contract_version",
                "semantic_owner",
                "semantic_backend",
                "score_formula_version",
                "resolution",
                "selected_position",
                "selected_label",
                "selected_reward",
            )
        },
        "selected_index": selected_index,
        "selected_label": selected_row.get("label") if selected_row else None,
        "selected_reward": selected_row.get("reward") if selected_row else None,
        "selected_route_reward": dict(selected_row) if selected_row else None,
        "update_count": update_count,
        "update_events": update_events,
        "truncated_update_events": update_count > len(update_events),
    }


def api_llm_topos_sweep_report(
    sweep: Mapping[str, Any],
    *,
    created_at: str | None = None,
    max_samples_per_route: int = 2,
    max_text_chars: int = 360,
    max_pair_rows: int = 24,
) -> dict[str, Any]:
    """Summarize every response; apply preview limits to all displayed copies."""

    adapters = _mapping_or_empty(sweep.get("adapters"))
    rows = [
        _topos_adapter_report_row(str(label), adapter)
        for label, adapter in adapters.items()
        if isinstance(adapter, Mapping)
    ]
    comparison = dict(_checked_trace_comparison(_mapping_or_empty(sweep.get("comparison"))))
    if "runs" in comparison:
        # The comparison carries the *last* response, while samples take the
        # first N. Do not leak it when the last response is outside that window.
        run_fields = _comparison_row("", Path("."), {}).keys() | set(_API_LLM_ROUTE_POLICY_PROJECTION_KEYS)
        runs = []
        for run in _list_from_sequence(comparison["runs"]):
            if not isinstance(run, Mapping):
                continue
            # Only comparison fields belong here, never a full trace or a
            # summary's first_text_preview, even when supplied as a run.
            row = {k: v for k, v in run.items() if k in run_fields}
            count = _finite_float(row.get("count"))
            if "last_text_preview" in row:
                visible = count is not None and 0 < count <= int(max_samples_per_route)
                row["last_text_preview"] = _sample_preview(
                    row["last_text_preview"], limit=int(max_text_chars) if visible else 0,
                )
            runs.append(row)
        comparison["runs"] = runs
    adapter_winners = _topos_sweep_adapter_winners(rows)
    mode_counts = _count_labels(row.get("mode") for row in rows)
    labels = [str(label) for label in _list_from_sequence(sweep.get("labels"))]
    if not labels:
        labels = [str(label) for label in adapters.keys()]
    response_samples, response_route_rows = _topos_sweep_response_data(
        sweep,
        labels,
        max_samples_per_route=max_samples_per_route,
        max_text_chars=max_text_chars,
    )
    response_pair_rows = _topos_sweep_response_pair_rows(
        response_samples,
        labels,
        max_pair_rows=max_pair_rows,
    )
    response_winners = _topos_sweep_response_winners(response_route_rows)
    selection_contract = _topos_sweep_selection_contract(
        labels,
        rows,
        response_route_rows,
        comparison,
    )
    selection_rows = [
        dict(row)
        for row in _list_from_sequence(selection_contract.get("rows"))
        if isinstance(row, Mapping)
    ]
    selection_profiles = {
        str(profile): dict(winner)
        for profile, winner in _mapping_or_empty(
            selection_contract.get("profiles")
        ).items()
        if isinstance(winner, Mapping)
    }
    report = {
        "kind": "spiraltorch.api_llm_topos_sweep_report",
        "source_kind": sweep.get("kind"),
        "created_at": created_at,
        "prompt_count": int(_finite_float(sweep.get("prompt_count")) or 0),
        "route_count": len(rows),
        "labels": labels,
        "jsonl_dir": sweep.get("jsonl_dir"),
        "trace_paths": dict(_mapping_or_empty(sweep.get("trace_paths"))),
        "mode_counts": mode_counts,
        "adapter_rows": rows,
        "adapter_winners": adapter_winners,
        "response_sample_count": len(response_samples),
        "response_samples": response_samples,
        "response_route_rows": response_route_rows,
        "response_winners": response_winners,
        "response_pair_count": len(response_pair_rows),
        "response_pair_rows": response_pair_rows,
        "selection_rows": selection_rows,
        "selection_profiles": selection_profiles,
        "selection_semantics": {
            key: selection_contract.get(key)
            for key in (
                "kind",
                "contract_version",
                "semantic_owner",
                "semantic_backend",
                "row_count",
                "active_row_count",
                "score_formula_version",
                "score_formula",
                "score_prior_mean",
                "score_prior_strength",
            )
        },
        "comparison": dict(comparison),
    }
    report["recommendations"] = _topos_sweep_report_recommendations(
        rows,
        trace_comparison=comparison,
        adapter_winners=adapter_winners,
        response_winners=response_winners,
        selection_profiles=selection_profiles,
    )
    return report


def _topos_sweep_report_rows(report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = report.get("adapter_rows")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        return []
    return [row for row in rows if isinstance(row, Mapping)]


def _topos_sweep_report_response_route_rows(
    report: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    rows = report.get("response_route_rows")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        return []
    return [row for row in rows if isinstance(row, Mapping)]


def _topos_sweep_report_pair_rows(report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = report.get("response_pair_rows")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        return []
    return [row for row in rows if isinstance(row, Mapping)]


def _topos_sweep_report_row(label: str, path: Path, report: Mapping[str, Any]) -> dict[str, Any]:
    rows = _topos_sweep_report_rows(report)
    response_route_rows = _topos_sweep_report_response_route_rows(report)
    response_winner_rows = _topos_sweep_response_winner_rows(response_route_rows)
    pair_rows = _topos_sweep_report_pair_rows(report)
    original = _mapping_or_empty(report.get("comparison"))
    comparison = _checked_trace_comparison(original)
    trace_winners = _mapping_or_empty(comparison.get("winners"))
    response_winners = _mapping_or_empty(report.get("response_winners"))
    selection_profiles = (
        _mapping_or_empty(report.get("selection_profiles")) if comparison is original else {}
    )
    selection_winners, selection_scores = _report_profile_winners(selection_profiles)
    selection_scores = {key: value for key, value in selection_scores.items() if selection_winners[key]}
    comparison_rows = [
        row for row in _list_from_sequence(comparison.get("runs")) if isinstance(row, Mapping)
    ]
    route_scores = [
        value
        for value in (
            _finite_float(row.get("route_score")) for row in comparison_rows
        )
        if value is not None
    ]
    temperatures = [
        value
        for value in (_finite_float(row.get("request_temperature")) for row in rows)
        if value is not None
    ]
    mode_counts = report.get("mode_counts")
    mode_counts_map = dict(mode_counts) if isinstance(mode_counts, Mapping) else {}
    response_text_overlap = _stats(row.get("text_overlap") for row in pair_rows)
    return {
        "label": label,
        "path": str(path),
        "count": int(_finite_float(report.get("route_count")) or len(rows)),
        "prompt_count": int(_finite_float(report.get("prompt_count")) or 0),
        "route_count": int(_finite_float(report.get("route_count")) or len(rows)),
        "response_sample_count": int(
            _finite_float(report.get("response_sample_count")) or 0
        ),
        "response_pair_count": int(_finite_float(report.get("response_pair_count")) or 0),
        "response_text_overlap_mean": (
            response_text_overlap["mean"] if response_text_overlap["count"] else None
        ),
        "best_response_text_quality_route": response_winners.get(
            "highest_text_quality_score"
        ),
        "best_response_latency_route": response_winners.get("lowest_latency_ms"),
        "best_response_total_tokens_route": response_winners.get("lowest_total_tokens"),
        "best_response_completion_route": response_winners.get(
            "highest_completion_rate"
        ),
        "selection_profiles": dict(selection_profiles),
        "selection_profile_winners": selection_winners,
        "selection_profile_scores": selection_scores,
        "selection_balanced_route": selection_winners.get("balanced"),
        "selection_quality_route": selection_winners.get("quality"),
        "selection_grounded_route": selection_winners.get("grounded"),
        "selection_efficiency_route": selection_winners.get("efficiency"),
        "selection_latency_route": selection_winners.get("latency"),
        "selection_balanced_score": selection_scores.get("balanced"),
        "selection_quality_score": selection_scores.get("quality"),
        "selection_grounded_score": selection_scores.get("grounded"),
        "selection_efficiency_score": selection_scores.get("efficiency"),
        "selection_latency_score": selection_scores.get("latency"),
        "best_response_text_quality_score": (
            _stats(row.get("text_quality_score_mean") for row in response_winner_rows)[
                "max"
            ]
            if response_winner_rows
            else None
        ),
        "lowest_response_latency_ms": min(
            (row["latency_ms_mean"] for row in response_winner_rows if row["latency_ms_mean"] is not None),
            default=None,
        ),
        "lowest_response_total_tokens": min(
            (row["total_tokens_mean"] for row in response_winner_rows if row["total_tokens_mean"] is not None),
            default=None,
        ),
        "best_response_completion_rate": (
            _stats(row.get("completion_rate") for row in response_winner_rows)["max"]
            if response_winner_rows
            else None
        ),
        "mode_counts": mode_counts_map,
        "mode_count": len(mode_counts_map),
        "best_trace_route": trace_winners.get("best_score") if route_scores else None,
        "best_adapter_route": _mapping_or_empty(report.get("adapter_winners")).get(
            "highest_runtime_route_score"
        ),
        "best_trace_route_score": max(route_scores, default=None),
        "adapter_runtime_route_score_mean": _stats(
            row.get("runtime_route_score") for row in rows
        )["mean"],
        "adapter_runtime_route_score_max": _stats(
            row.get("runtime_route_score") for row in rows
        )["max"],
        "closure_pressure_min": _stats(row.get("closure_pressure") for row in rows)[
            "min"
        ],
        "openness_max": _stats(row.get("openness") for row in rows)["max"],
        "request_temperature_min": min(temperatures) if temperatures else 0.0,
        "request_temperature_max": max(temperatures) if temperatures else 0.0,
        "request_temperature_range": (
            max(temperatures) - min(temperatures) if temperatures else 0.0
        ),
    }


def compare_api_llm_topos_sweep_reports(
    reports: Mapping[str, str | Path] | Sequence[str | Path] | str | Path,
    *,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare compact reports written by API LLM topos sweeps."""

    entries = _report_entries(reports, labels=labels)
    rows: list[dict[str, Any]] = []
    for label, path in entries:
        rows.append(_topos_sweep_report_row(label, path, _read_json_mapping(path)))
    rows.sort(
        key=lambda row: (
            _finite_float(row.get("best_trace_route_score")) or 0.0,
            _finite_float(row.get("adapter_runtime_route_score_mean")) or 0.0,
            str(row.get("label")),
        ),
        reverse=True,
    )
    winners = {
        "highest_best_trace_route_score": _winner(rows, "best_trace_route_score"),
        "highest_adapter_runtime_route_score": _winner(
            rows,
            "adapter_runtime_route_score_mean",
        ),
        "lowest_closure_pressure": _winner(
            rows,
            "closure_pressure_min",
            higher_is_better=False,
        ),
        "highest_openness": _winner(rows, "openness_max"),
        "widest_temperature_range": _winner(rows, "request_temperature_range"),
        "most_runtime_modes": _winner(rows, "mode_count"),
        "highest_response_text_overlap": _winner(rows, "response_text_overlap_mean"),
        "highest_response_text_quality_score": _winner(
            rows,
            "best_response_text_quality_score",
        ),
        "lowest_response_latency_ms": _winner(
            rows,
            "lowest_response_latency_ms",
            higher_is_better=False,
        ),
        "lowest_response_total_tokens": _winner(
            rows,
            "lowest_response_total_tokens",
            higher_is_better=False,
        ),
        "highest_response_completion_rate": _winner(
            rows,
            "best_response_completion_rate",
        ),
        "highest_selection_balanced_score": _winner(
            rows,
            "selection_balanced_score",
        ),
        "highest_selection_quality_score": _winner(rows, "selection_quality_score"),
        "highest_selection_grounded_score": _winner(
            rows,
            "selection_grounded_score",
        ),
        "highest_selection_efficiency_score": _winner(
            rows,
            "selection_efficiency_score",
        ),
        "highest_selection_latency_score": _winner(rows, "selection_latency_score"),
    }
    recommendations: list[str] = []
    best = winners.get("highest_best_trace_route_score")
    if best:
        recommendations.append(f"prefer {best} for the strongest traced topos sweep")
    topology_best = winners.get("highest_adapter_runtime_route_score")
    if topology_best and topology_best != best:
        recommendations.append(
            f"inspect {topology_best} for stronger adapter-side route posture"
        )
    widest = winners.get("widest_temperature_range")
    if widest:
        recommendations.append(f"{widest} spans the widest sampling-control range")
    overlap = winners.get("highest_response_text_overlap")
    if overlap:
        recommendations.append(f"{overlap} has the most similar bounded route samples")
    response_quality = winners.get("highest_response_text_quality_score")
    if response_quality and response_quality != best:
        recommendations.append(f"{response_quality} has the strongest response samples")
    response_latency = winners.get("lowest_response_latency_ms")
    if response_latency and response_latency not in {best, response_quality}:
        recommendations.append(f"{response_latency} has the lowest response latency")
    return {
        "kind": "spiraltorch.api_llm_topos_sweep_report_comparison",
        "count": len(rows),
        "rows": rows,
        "winners": winners,
        "recommendations": recommendations,
    }


def run_api_llm_topos_sweep(
    prompts: Iterable[str],
    invoke: Callable[..., Any],
    *args: Any,
    z_state: Sequence[float],
    topos_profiles: Any,
    backend: str | None = "auto",
    provider: str | None = None,
    model: str | None = None,
    session: Any | None = None,
    session_factory: Callable[..., Any] | None = None,
    create_session: bool = True,
    alpha: float = 0.35,
    smoothing: float = 0.35,
    strategy: str = "mean",
    gradient_dim: int | None = None,
    gradient_alignment: str = "strict",
    jsonl_dir: str | Path | None = None,
    context_partials: Any = None,
    context_prompt: bool = False,
    context_prompt_options: Mapping[str, Any] | None = None,
    request_options: Mapping[str, Any] | None = None,
    signal_options: Mapping[str, Any] | None = None,
    adapter_options: Mapping[str, Any] | None = None,
    request_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    labels: Sequence[str] | None = None,
    near_best_tolerance: float = 0.02,
    report_out: str | Path | None = None,
    report_options: Mapping[str, Any] | None = None,
    clear: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run one API-model prompt suite through multiple topological adapters.

    ``topos_profiles`` may be a label-to-profile mapping, a sequence of profile
    mappings, an already-built ``topos_runtime_adapter`` payload, or raw topos
    parameters.  Each profile gets its own fresh runtime so trace comparisons
    reflect the adapter's request/context differences rather than accumulated
    state from another route.
    """

    prompt_list = list(prompts)
    resolved_gradient_dim = _api_llm_gradient_dim(z_state, gradient_dim)
    entries = _topos_sweep_entries(topos_profiles, labels=labels)
    shared, _ = _runtime_call_inputs(context_partials, None, {})
    request_kwargs_map = dict(request_kwargs or {})
    out_dir = Path(jsonl_dir) if jsonl_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    adapters: dict[str, dict[str, Any]] = {}
    suites: dict[str, dict[str, Any]] = {}
    trace_paths: dict[str, str] = {}

    for index, (label, spec) in enumerate(entries):
        label_value = str(label)
        adapter = _topos_adapter_from_sweep_spec(
            spec,
            label=label_value,
            request_options=request_options,
            signal_options=signal_options,
            adapter_options=adapter_options,
            gradient_dim=resolved_gradient_dim,
        )
        adapters[label_value] = adapter

        jsonl_out: Path | None = None
        if out_dir is not None:
            safe_label = _safe_trace_label(label_value, fallback=f"topos-{index}")
            jsonl_out = out_dir / f"{index:02d}-{safe_label}.jsonl"

        route_kwargs = dict(kwargs)
        route_kwargs.update(dict(request_kwargs_map.get(label_value, {})))
        suite = run_api_llm_prompt_suite(
            prompt_list,
            invoke,
            *args,
            z_state=z_state,
            backend=backend,
            provider=provider,
            model=model,
            session=session,
            session_factory=session_factory,
            create_session=create_session,
            alpha=alpha,
            smoothing=smoothing,
            strategy=strategy,
            gradient_dim=resolved_gradient_dim,
            gradient_alignment=gradient_alignment,
            jsonl_out=jsonl_out,
            context_partials=shared,
            runtime_adapter=adapter,
            context_prompt=context_prompt,
            context_prompt_options=context_prompt_options,
            clear=clear,
            **route_kwargs,
        )
        suites[label_value] = suite
        path = suite.get("jsonl")
        if isinstance(path, str):
            trace_paths[label_value] = path

    comparison = (
        compare_api_llm_trace_runs(trace_paths, near_best_tolerance=near_best_tolerance)
        if trace_paths
        else None
    )
    result = {
        "kind": "spiraltorch.api_llm_topos_sweep",
        "count": len(suites),
        "prompt_count": len(prompt_list),
        "gradient_dim": resolved_gradient_dim,
        "gradient_alignment": gradient_alignment,
        "metric_gradient_dimension": resolved_gradient_dim,
        "labels": list(suites.keys()),
        "jsonl_dir": str(out_dir) if out_dir is not None else None,
        "trace_paths": trace_paths,
        "adapters": adapters,
        "suites": suites,
        "comparison": comparison,
    }
    if report_out is not None:
        report = api_llm_topos_sweep_report(result, **dict(report_options or {}))
        report_path = Path(report_out)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        result["report"] = report
        result["report_path"] = str(report_path)
    return result
