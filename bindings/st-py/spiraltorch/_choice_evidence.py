"""Validate one complete answer and bind it to a particular presentation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .api_llm_runtime import ApiLLMTrace


def _list(value: Any) -> bool:
    return (isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
            and not hasattr(value, "_fields"))


def _forbidden(item: Any) -> bool:
    from .api_llm_runtime import _value

    return (
        _value(item, "type") in ("refusal", "function_call", "tool_use", "tool_call")
        or _value(item, "function_call") is not None
        or _value(item, "error") is not None
        or _value(item, "incomplete_details") is not None
        or _value(_value(item, "stop_details"), "category") == "client_error"
        or bool(_value(item, "refusal") or _value(item, "tool_calls"))
    )


_ANSWER_FIELDS = (
    "role", "type", "status", "finish_reason", "stop_reason", "stop_details",
    "category", "error", "incomplete_details", "refusal", "tool_calls",
    "function_call", "output", "choices", "message", "delta", "text",
    "content", "output_text",
)


def _consistent_answer(value: Any, wire: Any, depth: int = 0) -> bool:
    """A partial SDK dump may omit fields, but cannot contradict an answer."""
    from .api_llm_runtime import _value

    if wire is None:
        return True
    if isinstance(wire, Mapping) and _forbidden(wire):
        return False
    if value is wire:
        return True
    if depth > 8 or value is None:
        return False
    if _list(wire):
        return _list(value) and len(value) == len(wire) and all(
            _consistent_answer(x, y, depth + 1) for x, y in zip(value, wire)
        )
    if isinstance(wire, Mapping):
        return not isinstance(value, (str, bytes)) and not _list(value) and all(
            _consistent_answer(_value(value, key), wire[key], depth + 1)
            for key in _ANSWER_FIELDS if key in wire
        )
    return value == wire


def _answer_family(response: Any) -> str | None:
    """Reject mixed, truncated, tool or refusal envelopes even if they contain JSON."""
    from .api_llm_runtime import _maybe_mapping, _value as get, api_llm_text_from_response

    def matches(text: Any, *aliases: Any, responses: bool = False) -> bool:
        if not isinstance(text, str) or text != api_llm_text_from_response(response):
            return False
        # A trace keeps just one answer. Don't certify a lossy choice between
        # competing answers, even if the generic extractor prefers one of them.
        for other in (get(response, "message"), *aliases):
            if other is not None and (not isinstance(other, str) or other != text):
                return False
        alias = get(response, "text")
        if alias is None or isinstance(alias, str):
            return alias is None or alias == text
        # Responses.text describes output formatting, not a second answer.
        # Keep rejecting competing answer fields, including nested text.
        if not responses or any(get(alias, k) is not None for k in (
            "text", "output_text", "content", "message", "output", "choices", "refusal",
        )):
            return False
        if isinstance(alias, Mapping):
            return set(alias) <= {"format", "verbosity"}
        return type(alias).__name__ == "ResponseTextConfig" or hasattr(alias, "format")

    def valid(item: Any) -> bool:
        return (
            not _forbidden(item)
            and _consistent_answer(item, _maybe_mapping(item))
            and get(item, "status") in (None, "completed")
            and get(item, "finish_reason") in (None, "stop")
            and get(item, "stop_reason") in (None, "end_turn", "stop_sequence")
        )

    if not valid(response) or get(response, "role", "assistant") != "assistant":
        return None
    output = get(response, "output")
    choices = get(response, "choices")
    content = get(response, "content")
    direct = get(response, "output_text")
    if sum(field is not None for field in (output, choices, content)) > 1:
        return None

    if choices is not None:
        if not _list(choices) or len(choices) != 1 or direct is not None:
            return None
        choice = choices[0]
        message = get(choice, "message")
        if (
            valid(choice) and get(choice, "finish_reason") == "stop" and valid(message)
            and get(message, "role", "assistant") == "assistant"
            and get(choice, "delta") is None
            and matches(
                get(message, "content"), get(message, "text"), get(message, "output_text"),
                get(choice, "text"), get(choice, "content"), get(choice, "output_text"),
            )
        ):
            return "chat"
        return None

    if content is not None:
        if direct is not None or not _list(content) or get(response, "role", "assistant") != "assistant":
            return None
        blocks = [part for part in content if get(part, "type") not in ("thinking", "redacted_thinking")]
        if (
            get(response, "stop_reason") in ("end_turn", "stop_sequence")
            and all(valid(part) for part in content)
            and len(blocks) == 1 and get(blocks[0], "type") == "text"
            and matches(get(blocks[0], "text"), get(blocks[0], "output_text"), get(blocks[0], "content"))
        ):
            return "messages"
        return None

    if (get(response, "status") != "completed"
            or get(response, "type") not in (None, "response", "message", "output_text")):
        return None
    if output is None:
        return "responses" if matches(direct, responses=True) else None
    if not _list(output) or not all(valid(item) for item in output):
        return None
    messages = [item for item in output if get(item, "type") != "reasoning"]
    if len(messages) != 1:
        return None
    message = messages[0]
    parts = get(message, "content")
    if (
        get(message, "type") != "message" or get(message, "role") != "assistant"
        or get(message, "status") != "completed" or not _list(parts) or len(parts) != 1
        or not valid(parts[0]) or get(parts[0], "type") != "output_text"
    ):
        return None
    text = get(parts[0], "text")
    if not matches(
        text, direct, get(message, "text"), get(message, "output_text"),
        get(parts[0], "output_text"), get(parts[0], "content"), responses=True,
    ):
        return None
    return "responses"


def _digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def receipt(
    response: Any, prompt: str, *, run: str, endpoint: str, model: str | None,
    runtime_model: str | None, view: int, planned: int, mirrored: bool,
) -> dict[str, Any]:
    from .api_llm_runtime import _value, api_llm_text_from_response

    return {
        "run": run,
        "view": view,
        "planned": planned,
        "mirrored": mirrored,
        "endpoint": endpoint,
        "runtime_model": runtime_model,
        "requested_model": model,
        "observed_model": _value(response, "model"),
        "answer_family": _answer_family(response),
        "prompt_sha256": _digest(prompt),
        "text_sha256": _digest(api_llm_text_from_response(response)),
    }


def evidence(trace: ApiLLMTrace, view: int, planned: int, mirrored: bool) -> tuple[Any, ...]:
    from .api_llm_runtime import ApiLLMTrace

    if not isinstance(trace, ApiLLMTrace) or not isinstance(trace.response_metadata, Mapping):
        raise ValueError("expected a recorded choice trace")
    stop = trace.response_metadata.get("stop_details")
    if isinstance(stop, Mapping) and stop.get("category") == "client_error":
        raise ValueError("incomplete or contradictory choice envelope")
    entry = trace.response_metadata.get("choice_orbit")
    if not isinstance(entry, Mapping) or not all(k in entry for k in ("requested_model", "observed_model")):
        raise ValueError("missing choice evidence")
    if (
        entry.get("mirrored") is not mirrored
        or type(entry.get("view")) is not int or entry["view"] != view
        or type(entry.get("planned")) is not int or entry["planned"] != planned
    ):
        raise ValueError("choice plan does not match the recorded view")
    run, endpoint, family = (entry.get(k) for k in ("run", "endpoint", "answer_family"))
    if family not in ("responses", "chat", "messages") or endpoint not in (family, "callback"):
        raise ValueError("incomplete or contradictory choice envelope")
    requested, observed = entry["requested_model"], entry["observed_model"]
    # Older receipts did not distinguish a callback's runtime label.
    runtime_model = entry.get("runtime_model")
    if (
        not isinstance(run, str) or not run
        or any(m is not None and (not isinstance(m, str) or not m.strip())
               for m in (runtime_model, requested, observed))
        or (requested is not None and runtime_model is not None and requested != runtime_model)
        or (requested is None and endpoint != "callback")
        or trace.model != (requested or runtime_model or observed)
        or not isinstance(trace.prompt, str) or _digest(trace.prompt) != entry.get("prompt_sha256")
        or not isinstance(trace.text, str) or _digest(trace.text) != entry.get("text_sha256")
    ):
        raise ValueError("inconsistent choice evidence")
    return run, endpoint, family, runtime_model, requested, observed, trace.provider


def event_trace(event: Mapping[str, Any]) -> ApiLLMTrace:
    """Restore only the readout inputs from a load_api_llm_trace_events row."""
    from .api_llm_runtime import ApiLLMTrace, _API_LLM_TRACE_SCHEMA

    if not isinstance(event, Mapping) or event.get("schema") != _API_LLM_TRACE_SCHEMA:
        raise ValueError("expected a current choice trace event")
    if (
        type(event.get("step")) is not int or event["step"] < 0
        or any(not isinstance(event.get(k), Mapping) for k in ("usage", "metrics", "telemetry", "response_metadata"))
        or any(not isinstance(event.get(k), str) for k in ("text", "prompt", "finish_reason"))
        or any(k not in event or (event[k] is not None and not isinstance(event[k], str))
               for k in ("provider", "model"))
    ):
        raise ValueError("invalid choice trace event")
    return ApiLLMTrace(
        provider=event["provider"], model=event["model"], prompt=event["prompt"],
        text=event["text"], finish_reason=event["finish_reason"], latency_ms=None,
        usage=event["usage"], metrics=event["metrics"], telemetry=event["telemetry"],
        response_metadata=event["response_metadata"],
    )
