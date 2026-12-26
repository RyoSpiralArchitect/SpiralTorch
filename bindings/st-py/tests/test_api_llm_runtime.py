from __future__ import annotations

import json
import math
from collections import UserList, namedtuple
from types import SimpleNamespace

import pytest

st = pytest.importorskip("spiraltorch")


def test_api_llm_runtime_exports_from_top_level() -> None:
    assert "ApiLLMZSpaceRuntime" in st.__all__
    assert "api_llm_geometry_context_partials" in st.__all__
    assert "api_llm_partial_from_response" in st.__all__
    assert "api_llm_zspace_inference_distortion_adapter" in st.__all__
    assert "api_llm_topos_sweep_report" in st.__all__
    assert "api_llm_topos_route_policy_selection" in st.__all__
    assert "api_llm_topos_sweep_route_rewards" in st.__all__
    assert "api_llm_wasm_context_partials" in st.__all__
    assert "compare_api_llm_matrix_reports" in st.__all__
    assert "compare_api_llm_trace_runs" in st.__all__
    assert "compare_api_llm_topos_sweep_reports" in st.__all__
    assert "format_api_llm_context_prompt" in st.__all__
    assert "load_api_llm_trace_events" in st.__all__
    assert "make_anthropic_messages_invoke" in st.__all__
    assert "make_openai_chat_invoke" in st.__all__
    assert "make_openai_responses_invoke" in st.__all__
    assert "run_api_llm_prompt_suite" in st.__all__
    assert "run_api_llm_prompt_suite_matrix" in st.__all__
    assert "run_api_llm_topos_sweep" in st.__all__
    assert "summarize_api_llm_trace_events" in st.__all__
    assert "train_stagent_topos_route_policy" in st.__all__
    assert "topos_api_llm_request_kwargs" in st.__all__
    assert "topos_api_llm_request_plan" in st.__all__
    assert "topos_runtime_adapter" in st.__all__
    assert "topos_runtime_request" in st.__all__
    assert "topos_runtime_route" in st.__all__
    assert "write_api_llm_trace_jsonl" in st.__all__


class _FakeResponses:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, **request: object) -> dict[str, object]:
        self.calls.append(dict(request))
        return {
            "id": "resp-test",
            "object": "response",
            "model": request.get("model", "response-model-test"),
            "output_text": "Adapter response entered Z-space.",
            "status": "completed",
            "usage": {"input_tokens": 7, "output_tokens": 5, "total_tokens": 12},
        }


class _FakeResponsesClient:
    def __init__(self) -> None:
        self.responses = _FakeResponses()


class _FakeCompletions:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, **request: object) -> dict[str, object]:
        self.calls.append(dict(request))
        return {
            "id": "chat-test",
            "object": "chat.completion",
            "model": request.get("model", "chat-model-test"),
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Chat adapter entered Z-space.",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": 5,
                "total_tokens": 14,
            },
        }


class _FakeChat:
    def __init__(self) -> None:
        self.completions = _FakeCompletions()


class _FakeChatClient:
    def __init__(self) -> None:
        self.chat = _FakeChat()


class _FakeAnthropicMessages:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, **request: object) -> dict[str, object]:
        self.calls.append(dict(request))
        return {
            "id": "msg-test",
            "type": "message",
            "role": "assistant",
            "model": request.get("model", "claude-test"),
            "content": [
                {
                    "type": "text",
                    "text": "Anthropic message entered bipolar Z-space geometry.",
                }
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 8, "output_tokens": 7},
        }


class _FakeAnthropicClient:
    def __init__(self) -> None:
        self.messages = _FakeAnthropicMessages()


class _SdkTextBlock:
    type = "text"

    def __init__(self, text: str) -> None:
        self.text = text


class _SdkThinkingBlock:
    type = "thinking"

    def __init__(self, thinking: str) -> None:
        self.thinking = thinking


def _chat_response() -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "api-model-test",
        "choices": [
            {
                "message": {"role": "assistant", "content": "Z-space runtime is awake."},
                "finish_reason": "stop",
                "logprobs": {
                    "content": [
                        {
                            "token": "Z",
                            "logprob": -0.2,
                            "top_logprobs": [
                                {"token": "Z", "logprob": -0.2},
                                {"token": "The", "logprob": -1.6},
                            ],
                        }
                    ]
                },
            }
        ],
        "usage": {
            "prompt_tokens": 6,
            "completion_tokens": 5,
            "total_tokens": 11,
        },
    }


def _geometry_log_z_probe() -> dict[str, object]:
    return {
        "kind": "spiraltorch.wasm_log_z_series_probe",
        "source_crate": "st-frac::cosmology",
        "mode": "log_z_series",
        "log_lattice": {"log_start": 0.0, "log_step": 0.25, "len": 4},
        "options": {"window": "hann", "normalisation": "l1"},
        "sample_count": 4,
        "sample_stats": {"count": 4, "mean": 2.5, "min": 1.0, "max": 4.0, "energy": 7.5},
        "weight_stats": {"count": 4, "mean": 0.25, "min": 0.0, "max": 0.5, "energy": 0.125},
        "z_count": 2,
        "projection": {
            "count": 2,
            "mean_abs": 1.1,
            "max_abs": 1.4,
            "energy": 1.25,
            "phase_drift": 0.1,
            "stability_score": 0.9,
            "preview_count": 1,
            "preview": [{"index": 0, "re": 1.0, "im": 0.0, "abs": 1.0}],
        },
    }


def _canvas_wasm_report(
    *,
    last_loss: float = 0.05,
    stability: float = 0.9,
    webgpu_device_ready: bool = True,
) -> dict[str, object]:
    return {
        "schema": "spiraltorch.wasm.canvas_hypertrain_report.v1",
        "kind": "canvas-hypertrain-training",
        "runtime": {
            "wasm": True,
            "webgpuAvailable": True,
            "webgpuDeviceReady": webgpu_device_ready,
        },
        "currentFrame": {
            "width": 4,
            "height": 4,
            "relationStats": {"count": 16, "finiteCount": 16, "rms": 0.2},
            "desire": {"balance": 0.5, "stability": stability, "saturation": 0.1},
            "gradients": {"hypergradRms": 0.12, "realgradRms": 0.08},
            "learningControl": {"operatorMix": 0.4, "operatorGain": 0.7},
        },
        "metrics": {
            "step": 2,
            "historyLength": 2,
            "last": {"loss": last_loss},
            "lossStats": {"count": 2, "finiteCount": 2, "mean": 0.08, "rms": 0.09},
        },
    }


class _FakeToposRouteAgent:
    def __init__(self, action_dim: int) -> None:
        self.q_values = [0.0 for _ in range(action_dim)]
        self.epsilon = 0.25
        self.updates: list[tuple[int, int, float, int]] = []

    def policy_report(self, state: int) -> dict[str, object]:
        return {"state": state, "q_values": list(self.q_values), "epsilon": self.epsilon}

    def set_epsilon(self, epsilon: float) -> None:
        self.epsilon = epsilon

    def update(self, state: int, action: int, reward: float, next_state: int) -> None:
        self.updates.append((state, action, reward, next_state))
        self.q_values[action] += 0.5 * (reward - self.q_values[action])

    def select_action_trace(self, state: int) -> dict[str, object]:
        action = max(range(len(self.q_values)), key=lambda index: self.q_values[index])
        return {
            "state": state,
            "action": action,
            "q_values": list(self.q_values),
            "epsilon_before": self.epsilon,
            "epsilon_after": self.epsilon,
            "explored": False,
        }


class _FakeToposRoutePolicyOnlyAgent(_FakeToposRouteAgent):
    select_action_trace = None


def test_api_llm_text_from_chat_completion_shape() -> None:
    assert st.api_llm_text_from_response(_chat_response()) == "Z-space runtime is awake."


def test_api_llm_text_from_responses_shape() -> None:
    response = {
        "model": "api-response-test",
        "output": [
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "Spiral "},
                    {"type": "output_text", "text": "route"},
                ],
            }
        ],
        "usage": {"input_tokens": 4, "output_tokens": 2},
    }

    assert st.api_llm_text_from_response(response) == "Spiral route"
    usage = st.api_llm_usage_from_response(response)
    assert usage["prompt_tokens"] == 4
    assert usage["completion_tokens"] == 2
    assert usage["total_tokens"] == 6


@pytest.mark.parametrize("shape", [dict, SimpleNamespace])
@pytest.mark.parametrize("fields", [
    {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    {"input_tokens": 0, "output_tokens": 0, "total": 0},
    {"prompt": 0, "completion": 0, "total": 0},
])
def test_usage_zeroes_survive_normalization_and_metrics(shape, fields):
    response = shape(usage=shape(**fields), output_text="not empty")
    expected = {"prompt_tokens": 0.0, "completion_tokens": 0.0, "total_tokens": 0.0}
    assert st.api_llm_usage_from_response(response) == expected
    assert st.api_llm_usage_from_response(response, derive_total=False) == expected
    partial = st.api_llm_partial_from_response(response, prompt="a question")
    for key in expected:
        assert partial.telemetry[f"api_llm.{key}"] == 0.0


def test_usage_missing_counters_and_alias_precedence():
    usage = st.api_llm_usage_from_response
    assert usage({}) == {"total_tokens": 0.0}
    assert usage({}, derive_total=False) == {}
    assert usage({"usage": {"prompt_tokens": 11}}, derive_total=False) == {"prompt_tokens": 11}
    raw = {"prompt_tokens": 11, "completion_tokens": 0, "output_tokens": 8}
    assert usage({"usage": raw}) == {
        "prompt_tokens": 11, "completion_tokens": 0, "total_tokens": 11,
    }
    assert usage({"usage": dict(raw, total_tokens=0, total=17)})["total_tokens"] == 0


@pytest.mark.parametrize("shape", [dict, SimpleNamespace])
def test_response_output_keeps_only_assistant_text(shape):
    hidden = shape(type="reasoning_text", text="draft")
    not_messages = [
        shape(type="reasoning", content=[hidden]),
        shape(type="function_call", text="call"),
        shape(type="message", role="user", content="not an answer"),
    ]
    assert st.api_llm_text_from_response(shape(output=not_messages, text="config")) == ""
    message = shape(type="message", role="assistant", content=[
        shape(type="output_text", text="blue"), hidden, shape(type="output_text", text=" tide"),
    ])
    reply = shape(output=not_messages + [message, shape(content="!")])
    assert st.api_llm_text_from_response(reply) == "blue tide!"
    trace = st.api_llm_trace_from_response(reply)
    assert trace.text == "blue tide!"
    assert trace.telemetry["api_llm.response_chars"] == len(trace.text)


def test_response_sequence_records_and_dump_only_blocks():
    Item = namedtuple("Item", ["type", "arguments"])
    Message = namedtuple("Message", ["type", "role", "content"])
    dump_only = SimpleNamespace(model_dump=lambda: {"type": "output_text", "text": "OK"})
    assert st.api_llm_text_from_response({"output": [
        Item("function_call", "tool data"),
        Item("reasoning", "draft"),
        Message("message", "user", "question"),
    ]}) == ""
    reply = {"output_text": "progress OK", "output": [
        Message("message", "assistant", [dump_only]),
    ]}
    assert st.api_llm_text_from_response(reply) == "OK"
    hidden = SimpleNamespace(type="reasoning", model_dump=lambda: {"text": "draft"})
    assert st.api_llm_text_from_response({"output": UserList([hidden, {"text": "OK"}])}) == "OK"


def test_usage_prefers_reported_counters_over_default_sdk_attributes():
    usage = SimpleNamespace(
        prompt_tokens=0, model_dump=lambda: {"input_tokens": 11, "output_tokens": 2},
    )
    assert st.api_llm_usage_from_response({"usage": usage}) == {
        "prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13,
    }


@pytest.mark.parametrize("bad", [-1, 0.1, True, float("inf"), float("nan"), 10 ** 400])
def test_invalid_token_counts_are_not_observed_costs(bad):
    trace = st.api_llm_trace_from_response({"usage": {"input_tokens": bad, "output_tokens": 0}})
    assert trace.usage == {"completion_tokens": 0}


def test_separate_cache_usage_is_preserved_without_guessing_a_total():
    usage = {"input_tokens": 2, "output_tokens": 1, "cache_read_input_tokens": 8}
    assert st.api_llm_usage_from_response({"usage": usage}) == {
        "prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3,
    }
    trace = st.api_llm_trace_from_response({"usage": usage})
    assert trace.usage == st.api_llm_usage_from_response({"usage": usage}, derive_total=False)
    assert trace.usage == {
        "prompt_tokens": 2, "completion_tokens": 1, "cache_read_input_tokens": 8,
    }
    trace = st.api_llm_trace_from_response({"usage": dict(usage, total_tokens=11)})
    assert trace.usage["total_tokens"] == 11


def test_trace_costs_require_complete_observations(tmp_path):
    observed = {"input_tokens": 4, "output_tokens": 2}
    paths = {}
    for label, inputs in {
        "unknown": [{}], "partial": [{"prompt_tokens": 2}],
        "mixed": [observed, {}], "complete": [observed],
        "zero": [{"prompt_tokens": 0, "completion_tokens": 0}],
    }.items():
        traces = [
            st.api_llm_trace_from_response(
                {"output_text": "abcdefgh", "usage": usage}, prompt="abcd",
            )
            for usage in inputs
        ]
        path = tmp_path / f"{label}.jsonl"
        paths[label] = path
        st.write_api_llm_trace_jsonl(traces, path)
        if label == "unknown":
            assert traces[0].telemetry["api_llm.total_tokens"] > 0
            assert traces[0].usage == {}
        if label == "partial":
            assert traces[0].usage == {"prompt_tokens": 2}
        summary = st.summarize_api_llm_trace_events(path)
        assert summary["usage"]["total_tokens"]["count"] == int(label in {"mixed", "complete", "zero"})
        assert summary["total_tokens"] == {"complete": 6, "zero": 0}.get(label)
    comparison = st.compare_api_llm_trace_runs(paths)
    for run in comparison["runs"]:
        assert run["total_tokens"] == {"complete": 6, "zero": 0}.get(run["label"])
    assert comparison["winners"]["lowest_total_tokens"] == "zero"


@pytest.mark.parametrize("usage", [{"total_tokens": 0}, {"prompt_tokens": 3, "total_tokens": 3}])
def test_legacy_partial_usage_is_preserved_but_ambiguous_for_ranking(tmp_path, usage):
    previous = tmp_path / "previous.jsonl"
    entry = {
        "event_type": "ApiLLMTrace", "schema": "spiraltorch.api_llm_trace.v1",
        "payload": {"text": "OK", "usage": usage},
    }
    previous.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    assert st.load_api_llm_trace_events(previous)[0]["usage"] == usage
    assert st.summarize_api_llm_trace_events(previous)["total_tokens"] is None
    current = tmp_path / "current.jsonl"
    st.write_api_llm_trace_jsonl([entry["payload"]], current)
    assert st.load_api_llm_trace_events(current)[0]["schema"] == "spiraltorch.api_llm_trace.v2"
    assert st.summarize_api_llm_trace_events(current)["total_tokens"] == usage["total_tokens"]


def test_sweep_and_matrix_do_not_rank_missing_cost_as_zero(tmp_path):
    from spiraltorch import api_llm_runtime as runtime

    def row(label, observed, mean):
        return {
            "label": label, "count": 2,
            "total_tokens": {"count": observed, "mean": mean},
            "latency_ms": {"count": observed, "mean": mean},
        }

    partial = [row("missing", 0, 0), row("partial", 1, 2)]
    assert runtime._topos_sweep_response_winners(partial)["lowest_total_tokens"] is None
    complete = partial + [row("observed", 2, 6)]
    winners = runtime._topos_sweep_response_winners(complete)
    assert winners["lowest_total_tokens"] == winners["lowest_latency_ms"] == "observed"
    report = runtime._topos_sweep_report_row("one", tmp_path, {"response_route_rows": partial})
    assert report["lowest_response_total_tokens"] is None
    assert report["lowest_response_latency_ms"] is None

    path = tmp_path / "matrix.json"
    path.write_text(json.dumps({"comparison": {"runs": [
        {"label": "missing", "total_tokens": None}, {"label": "zero", "total_tokens": 0},
    ]}}), encoding="utf-8")
    rows = {r["label"]: r for r in st.compare_api_llm_matrix_reports(path)["routes"]}
    assert rows["missing"]["total_tokens_count"] == 0
    assert rows["zero"]["total_tokens_count"] == 1
    for stat in ("mean", "min", "max"):
        assert rows["missing"][f"total_tokens_{stat}"] is None
        assert rows["zero"][f"total_tokens_{stat}"] == 0.0


@pytest.mark.parametrize(("samples", "chars"), [(0, 0), (0, 60), (1, 4), (2, 0), (2, 4)])
def test_sweep_limits_cover_jsonl_comparison_copies(tmp_path, samples, chars):
    rt = st.ApiLLMZSpaceRuntime([0.3, -0.1, 0.1, 0.3], create_session=False)
    for text in ("first_reply", "sensitive_reply"):
        rt.record_response({"output_text": text, "status": "completed"}, prompt="question")
    path = tmp_path / "one.jsonl"
    rt.write_jsonl(path)
    comparison = st.compare_api_llm_trace_runs({"one": path})
    sweep = {
        "labels": ["one"], "trace_paths": {"one": str(path)}, "jsonl_dir": str(tmp_path),
        "comparison": comparison,
    }
    original = json.dumps(comparison)
    assert "sensitive_reply" in original
    report = st.api_llm_topos_sweep_report(sweep, max_samples_per_route=samples, max_text_chars=chars)
    assert "sensitive_reply" not in json.dumps(report)
    for run in report["comparison"]["runs"]:
        preview = run.get("last_text_preview")
        assert len(preview or "") <= (chars if samples >= 2 else 0)
    assert json.dumps(comparison) == original


def test_sweep_profile_missing_cost_is_not_a_measured_zero():
    for cost in (None, 0.0, 12.0):
        trace = {"text": "ok", "latency_ms": cost, "usage": {"total_tokens": cost}}
        sweep = {"labels": ["only"], "suites": {"only": {"traces": [trace]}}}
        report = st.api_llm_topos_sweep_report(sweep)
        assert report["selection_profiles"]
        for winner in report["selection_profiles"].values():
            assert winner["label"] == "only"
            for key in ("total_tokens", "latency_ms_mean"):
                assert winner[key] == report["selection_rows"][0][key] == cost


def test_sweep_trace_fallback_uses_cost_per_response():
    from spiraltorch import api_llm_runtime as runtime

    for count, expected in [(0, None), (3, 5)]:
        row = runtime._topos_sweep_selection_row(
            "only", adapter={}, response={}, trace={
                "count": count, "total_tokens": 15, "total_tokens_count": count,
                "client_error_count": 0,
            },
        )
        assert row["total_tokens"] == expected


def test_client_error_estimates_are_not_route_costs(tmp_path):
    import runpy
    from pathlib import Path

    demo = runpy.run_path(str(Path(__file__).parents[1] / "examples/api_llm_live_provider_matrix.py"))
    errors = []

    def offline(prompt):
        raise TimeoutError

    failure = demo["_guarded"]("test", "example", offline, errors)("two words")
    assert len(errors) == 1
    rt = st.ApiLLMZSpaceRuntime([0.3, -0.1, 0.1, 0.3], create_session=False)
    trace = rt.record_response(failure, prompt="two words")
    assert not trace.usage
    path = tmp_path / "failure.jsonl"
    rt.write_jsonl(path)
    assert st.compare_api_llm_trace_runs({"only": path})["winners"]["lowest_total_tokens"] is None


def test_legacy_client_error_usage_cannot_win(tmp_path):
    rt = st.ApiLLMZSpaceRuntime([0.3, -0.1, 0.1, 0.3], create_session=False)
    rt.record_response({"status": "incomplete", "stop_details": {"category": "client_error"}})
    path = tmp_path / "legacy.jsonl"
    rt.write_jsonl(path)
    events = st.load_api_llm_trace_events(path)
    events[0]["usage"] = {"prompt_tokens": 2, "completion_tokens": 0, "total_tokens": 2}
    legacy = tmp_path / "estimates.jsonl"
    st.write_api_llm_trace_jsonl(events, legacy)
    assert st.summarize_api_llm_trace_events(legacy)["total_tokens"] is None
    assert events[0]["usage"]["total_tokens"] == 2


@pytest.mark.parametrize("kind", ["single", "suite", "wrapped"])
def test_preflight_all_calls_before_first_request(kind):
    calls = []

    def answer(*args, **kwargs):
        calls.append((args, kwargs))
        return {"output_text": "ok", "status": "completed"}

    rt = st.ApiLLMZSpaceRuntime([0.3, -0.1, 0.1, 0.3], create_session=False, smoothing=1.5)
    with pytest.raises((ValueError, RuntimeError), match="smoothing"):
        if kind == "single":
            rt.call(answer, "test")
        elif kind == "suite":
            rt.run_prompts(["test", "second"], answer)
        else:
            client = SimpleNamespace(responses=SimpleNamespace(create=answer))
            rt.call_openai_responses("test", client=client, model="mock")
    assert not calls and not rt.traces


@pytest.mark.parametrize(("reply", "reason"), [
    ({"output": [{"type": "reasoning", "status": "completed"}], "error": {"message": "failed"}}, "failed"),
    ({"output": [{"type": "reasoning", "status": "completed"}]}, None),
    ({"status": "completed", "message": {"status": "incomplete", "content": "partial"}}, "incomplete"),
    ({"status": "completed", "incomplete_details": {"reason": "max_output_tokens"}}, "incomplete"),
    ({"status": "completed", "output": [
        SimpleNamespace(model_dump=lambda: {"type": "message", "status": "incomplete"}),
    ]}, "incomplete"),
])
def test_provider_envelope_nested_status_cannot_promote_success(reply, reason):
    trace = st.api_llm_trace_from_response(reply)
    assert trace.finish_reason == reason


@pytest.mark.parametrize("counts", [
    {"input_tokens": 11, "output_tokens": 2}, {"input_tokens": 11}, {},
])
def test_reported_usage_ignores_absent_sdk_defaults(counts):
    usage = SimpleNamespace(total_tokens=0, completion_tokens=0, model_dump=lambda: counts)
    trace = st.api_llm_trace_from_response({"usage": usage, "output_text": "test"})
    assert trace.usage.get("total_tokens") == (13 if "output_tokens" in counts else None)
    if "output_tokens" not in counts:
        assert "completion_tokens" not in trace.usage


def test_sweep_summary_preview_limit(tmp_path):
    rt = st.ApiLLMZSpaceRuntime([0.3, -0.1, 0.1, 0.3], create_session=False)
    rt.record_response({"output_text": "first_secret", "status": "completed"})
    path = tmp_path / "response.jsonl"
    rt.write_jsonl(path)
    run = {"label": "r", **st.summarize_api_llm_trace_events(path)}
    report = st.api_llm_topos_sweep_report(
        {"labels": ["r"], "comparison": {"runs": [run]}},
        max_samples_per_route=0, max_text_chars=0,
    )
    assert "first_secret" not in json.dumps(report)


def test_trace_latency_needs_all_measurements(tmp_path):
    from spiraltorch import api_llm_runtime as runtime

    paths = {}
    for label, delays in [("partial", [1., None]), ("whole", [2., 2.])]:
        path = tmp_path / (label + ".jsonl")
        paths[label] = path
        rt = st.ApiLLMZSpaceRuntime([0.3, -0.1, 0.1, 0.3], create_session=False)
        for delay in delays:
            rt.record_response({"output_text": "test", "status": "completed"}, latency_ms=delay)
        rt.write_jsonl(path)
    comparison = st.compare_api_llm_trace_runs(paths)
    assert comparison["winners"]["lowest_latency"] == "whole"
    for row in comparison["runs"]:
        expected = 2 if row["label"] == "whole" else None
        assert row["latency_ms_mean"] == expected
        recovered = runtime._topos_sweep_selection_row(
            row["label"], adapter={}, response={}, trace=row,
        )
        assert recovered["latency_ms_mean"] == expected


@pytest.mark.parametrize("kind", ["single", "suite", "orbit"])
def test_preflight_has_room_for_provider_telemetry(kind):
    calls = []

    def answer(prompt):
        calls.append(prompt)
        return {"output_text": '{"A":1,"B":2}', "model": "m", "status": "completed"}

    bundle = {"metrics": {"speed": .4}, "telemetry": {f"field{i}": 1. for i in range(16370)}}
    rt = st.ApiLLMZSpaceRuntime([.2, .4, .6, .8], provider="p", model="m", create_session=False)
    with pytest.raises((ValueError, RuntimeError), match="telemetry"):
        if kind == "single":
            rt.call(answer, "test", context_partials=bundle)
        elif kind == "suite":
            rt.run_prompts(["test"], answer, context_partials=bundle)
        else:
            rt.call_choice_orbit(
                answer, "test", ["x", "y"], max_calls=2, runtime_adapter={"context_partial": bundle},
            )
    assert calls == []


@pytest.mark.parametrize(("provider", "available"), [("p", 16368), (None, 16369)])
def test_preflight_at_exact_provider_limit_keeps_the_request(provider, available):
    calls = []

    def answer(prompt):
        calls.append(prompt)
        return {"output_text": "ok", "model": "m", "status": "completed"}

    bundle = {"metrics": {"speed": .4}, "telemetry": {f"field{i}": 1. for i in range(available)}}
    rt = st.ApiLLMZSpaceRuntime([.2, .4, .6, .8], provider=provider, model="m", create_session=False)
    trace = rt.call(answer, "test", context_partials=bundle)
    assert calls == ["test"] and rt.traces == [trace]
    assert len(trace.inference.fusion["telemetry"]["payload"]) == 16384
    if not provider:
        with pytest.raises((ValueError, RuntimeError), match="telemetry"):
            rt.run_prompts(["test"], answer, provider="p", context_partials=bundle)
        assert calls == ["test"]


def test_partial_sdk_dump_cannot_conceal_negative_evidence():
    response = SimpleNamespace(
        status="completed", refusal="declined", model_dump=lambda: {"status": "completed"},
    )
    assert st.api_llm_trace_from_response(response).finish_reason == "refusal"


def test_partial_sdk_dump_cannot_conceal_cache_reads():
    usage = SimpleNamespace(
        cache_read_input_tokens=8, total_tokens=0,
        model_dump=lambda: {"input_tokens": 2, "output_tokens": 1},
    )
    assert st.api_llm_trace_from_response({"usage": usage}).usage == {
        "prompt_tokens": 2, "completion_tokens": 1, "cache_read_input_tokens": 8,
    }


def test_client_error_retains_provider_counters_without_ranking_them(tmp_path):
    rt = st.ApiLLMZSpaceRuntime([.2, .4, .6, .8], create_session=False)
    trace = rt.record_response({
        "stop_details": {"category": "client_error"}, "status": "completed",
        "usage": {"total_tokens": 5},
    })
    path = tmp_path / "failure.jsonl"
    rt.write_jsonl(path)
    assert trace.usage == {"total_tokens": 5}
    assert rt.summary()["usage"]["total_tokens"]["count"] == 0
    assert st.summarize_api_llm_trace_events(path)["total_tokens"] is None
    assert st.compare_api_llm_trace_runs({"only": path})["winners"]["lowest_total_tokens"] is None


@pytest.mark.parametrize("cache", [{}, {"cache_read_input_tokens": None}])
def test_sdk_conflict_does_not_infer_cost_from_compatibility_total(cache):
    usage = SimpleNamespace(
        cache_read_input_tokens=8, total_tokens=3,
        model_dump=lambda: {"input_tokens": 2, "output_tokens": 1, **cache},
    )
    assert st.api_llm_trace_from_response({"usage": usage}).usage == {
        "prompt_tokens": 2, "completion_tokens": 1, "cache_read_input_tokens": 8,
    }


@pytest.mark.parametrize("serialized", [False, True])
def test_sdk_conflict_preserves_client_error_in_jsonl(tmp_path, serialized):
    details = {"category": "client_error"}
    reply = SimpleNamespace(usage={"total_tokens": 5}, status="completed")
    if serialized:
        reply.model_dump = lambda: {"stop_details": details}
        reply.stop_details = {"category": "other"}
    else:
        reply.stop_details = SimpleNamespace(**details)
    rt = st.ApiLLMZSpaceRuntime([.2, .4, .6, .8], create_session=False)
    trace = rt.record_response(reply)
    path = tmp_path / "transport.jsonl"
    rt.write_jsonl(path)
    assert trace.usage == {"total_tokens": 5}
    assert st.compare_api_llm_trace_runs({"only": path})["winners"]["lowest_total_tokens"] is None
    events = st.load_api_llm_trace_events(path)
    assert events[0]["response_metadata"]["stop_details"]["category"] == "client_error"
    events[0]["finish_reason"] = "completed"
    legacy = tmp_path / "contradiction.jsonl"
    st.write_api_llm_trace_jsonl(events, legacy)
    assert st.summarize_api_llm_trace_events(legacy)["completion_rate"] == 0.0


def test_sdk_wire_total_on_outer_record_survives_empty_usage_dump():
    reply = SimpleNamespace(
        usage=SimpleNamespace(total_tokens=5, model_dump=lambda: {}),
        model_dump=lambda: {"usage": {"total_tokens": 5}},
    )
    assert st.api_llm_trace_from_response(reply).usage == {"total_tokens": 5}


def test_sdk_wire_nested_client_error_does_not_win(tmp_path):
    rt = st.ApiLLMZSpaceRuntime([.2, .4, .6, .8], create_session=False)
    trace = rt.record_response({
        "status": "completed", "message": {"stop_details": {"category": "client_error"}},
        "usage": {"total_tokens": 1},
    })
    assert trace.finish_reason == "incomplete"
    path = tmp_path / "nested.jsonl"
    rt.write_jsonl(path)
    assert st.compare_api_llm_trace_runs({"only": path})["winners"]["lowest_total_tokens"] is None


def test_sdk_wire_legacy_comparison_client_error_estimates_are_not_used():
    from spiraltorch import api_llm_runtime as runtime

    trace = {"label": "r", "count": 1, "stop_detail_category": "client_error", "total_tokens": 2}
    row = runtime._topos_sweep_selection_row("r", adapter={}, response={}, trace=trace)
    assert row["total_tokens"] is None


@pytest.mark.parametrize("field", ["latency_ms_mean", "trace_efficiency_score", "trace_route_score"])
def test_sdk_wire_old_error_prices_do_not_discard_real_latency(field):
    from spiraltorch import api_llm_runtime as runtime

    trace = {
        "label": "r", "count": 2, "stop_detail_category": "client_error",
        "total_tokens": 2, "route_score": .95, "efficiency_score": .8,
        "latency_ms_count": 2, "latency_ms_mean": 150,
    }
    row = runtime._topos_sweep_selection_row("r", adapter={}, response={}, trace=trace)
    assert row[field] == (150 if field == "latency_ms_mean" else None)
    assert row["total_tokens"] is None


def test_sdk_wire_stop_explanation_belongs_to_the_chosen_category():
    inner = {"category": "client_error", "explanation": "TimeoutError"}
    reply = {
        "stop_details": {"category": "policy", "explanation": "outer"},
        "message": {"stop_details": dict(inner, private_body="not a stop reason")},
    }
    trace = st.api_llm_trace_from_response(reply)
    assert trace.response_metadata["stop_details"] == inner


@pytest.mark.parametrize("location", ["stop", "message", "response", "separate"])
def test_sdk_wire_merges_only_views_of_the_same_stop(location):
    complete = {"category": "client_error", "explanation": "TimeoutError"}
    expected = complete
    category = {"category": "client_error"}
    detail = {"explanation": "TimeoutError"}
    if location == "stop":
        reply = {"stop_details": SimpleNamespace(
            category="policy", explanation="outer", model_dump=lambda: complete,
        )}
    elif location == "message":
        reply = {"message": SimpleNamespace(
            stop_details=category, model_dump=lambda: {"stop_details": detail},
        )}
    elif location == "response":
        reply = SimpleNamespace(
            message={"stop_details": detail},
            model_dump=lambda: {"message": {"stop_details": category}},
        )
    else:
        reply = {"output": [{"stop_details": detail}, {"stop_details": category}]}
        expected = category
    trace = st.api_llm_trace_from_response(reply)
    assert trace.finish_reason == "incomplete"
    assert trace.response_metadata["stop_details"] == expected


def test_sdk_wire_legacy_latency_must_not_return_through_composite_scores():
    from spiraltorch import api_llm_runtime as runtime

    trace = {"count": 2, "latency_ms_mean": 1, "route_score": .9, "efficiency_score": .7}
    row = runtime._topos_sweep_selection_row("r", adapter={}, response={}, trace=trace)
    assert row["latency_ms_mean"] is row["trace_route_score"] is row["trace_efficiency_score"] is None


def test_sdk_wire_conflicting_ids_prevent_cross_message_explanation():
    a = {"id": "a", "stop_details": {"explanation": "only A"}}
    b = {"id": "b", "stop_details": {"category": "client_error"}}
    reply = SimpleNamespace(output=[a, b], model_dump=lambda: {"output": [b]})
    assert st.api_llm_trace_from_response(reply).response_metadata["stop_details"] == b["stop_details"]


@pytest.mark.parametrize("view", ["complete", "detail", "different", "separate"])
def test_sdk_wire_only_the_first_selected_output_can_supply_its_explanation(view):
    a = {"id": "a", "stop_details": {"category": "client_error"}}
    complete = {"category": "client_error", "explanation": "TimeoutError"}
    b = {
        "id": "b" if view in {"different", "separate"} else "a",
        "stop_details": {"explanation": "TimeoutError"} if view == "detail" else complete,
    }
    reply = ({"output": [a, b]} if view == "separate"
             else SimpleNamespace(output=[a], model_dump=lambda: {"output": [b]}))
    expected = a["stop_details"] if view in {"different", "separate"} else complete
    assert st.api_llm_trace_from_response(reply).response_metadata["stop_details"] == expected


def test_sdk_wire_nested_details_stay_with_their_own_output_across_reordering():
    def item(name, details):
        return {"id": name, "content": [{"id": "block", "stop_details": details}]}

    error = {"category": "client_error"}
    expected = dict(error, explanation="timeout")
    other = item("a", {"explanation": "not the same block"})
    reply = SimpleNamespace(
        output=[other, item("b", error)],
        model_dump=lambda: {"output": [item("b", {"explanation": "timeout"}), other]},
    )
    assert st.api_llm_trace_from_response(reply).response_metadata["stop_details"] == expected


def test_sdk_wire_reason_precedence_is_independent_of_position_grouping():
    tail = {"id": "tail", "finish_reason": "length"}
    reply = SimpleNamespace(
        output=[{"id": "first"}, tail],
        model_dump=lambda: {"output": [{"id": "first", "status": "failed"}, tail]},
    )
    assert st.api_llm_trace_from_response(reply).finish_reason == "length"


def test_sdk_wire_dominant_category_is_not_evidence_of_complete_cost(tmp_path):
    from spiraltorch import api_llm_runtime as runtime

    rt = st.ApiLLMZSpaceRuntime([.2, .4, .6, .8], create_session=False)
    for kind, tokens in [("client_error", 2), ("policy", 12)]:
        rt.record_response({"stop_details": {"category": kind}, "usage": {"total_tokens": tokens}})
    path = tmp_path / "mixed.jsonl"
    rt.write_jsonl(path)
    legacy = {"count": 2, "stop_detail_category": "policy", "total_tokens": 14, "route_score": .95}
    row = runtime._topos_sweep_selection_row("r", adapter={}, response={}, trace=legacy)
    assert row["total_tokens"] is row["trace_route_score"] is None
    actual = st.compare_api_llm_trace_runs({"r": path})["runs"][0]
    assert actual["client_error_count"] == 1
    assert actual["total_tokens_count"] == 1
    assert actual["total_tokens"] is None


def test_sdk_wire_legacy_sweep_must_not_train_from_an_obsolete_composite():
    # A saved compact report retains the former trace composite in a second
    # location, in addition to the comparison. Neither is reusable for training.
    trace = {"label": "r", "count": 1, "total_tokens": 18, "route_score": .2}
    sweep = {
        "kind": "spiraltorch.api_llm_topos_sweep",
        "labels": ["r"], "suites": {"r": {"traces": [
            {"text": "", "finish_reason": "refusal", "usage": {"total_tokens": 18}},
        ]}},
        "comparison": {"runs": [trace], "winners": {"best_score": "r"}},
    }
    fresh = st.api_llm_topos_sweep_report(sweep)
    rewards = st.api_llm_topos_sweep_route_rewards(sweep, profile="latency")
    assert rewards == st.api_llm_topos_sweep_route_rewards(fresh, profile="latency")
    assert fresh["selection_rows"][0]["trace_route_score"] is None
    old = dict(fresh, comparison=sweep["comparison"], selection_rows=[
        dict(fresh["selection_rows"][0], trace_route_score=.2),
    ])
    with pytest.raises(ValueError, match="regenerate.*sweep"):
        st.api_llm_topos_sweep_route_rewards(old, profile="latency")
    policy = {"selected_label": "r", "route_rewards": rewards}
    selected = st.api_llm_topos_route_policy_selection(policy, report=old)
    assert selected["selected_reward"] == rewards[0]["reward"]
    assert selected["selected_label"] == "r"
    assert selected["selection_row"] is None
    clean = st.api_llm_topos_route_policy_selection(policy, report=fresh)
    assert clean["selection_row"] == fresh["selection_rows"][0]


def test_sdk_wire_report_comparison_never_resurrects_a_rejected_score(tmp_path):
    reports = {}
    for name, score, certified in [("obsolete", .95, False), ("current", .80, True)]:
        row = {"count": 2, "label": "r", "latency_ms_mean": 1, "route_score": score}
        if certified:
            row["latency_ms_count"] = 2
        comparison = {"runs": [row], "winners": {"best_score": "r"}}
        reports[name] = tmp_path / (name + ".json")
        reports[name].write_text(json.dumps({"route_count": 1, "comparison": comparison}))
    combined = st.compare_api_llm_topos_sweep_reports(reports)
    assert combined["winners"]["highest_best_trace_route_score"] == "current"
    stale = next(row for row in combined["rows"] if row["label"] == "obsolete")
    assert stale["best_trace_route"] is stale["best_trace_route_score"] is None
    assert not any("prefer obsolete" in x for x in combined["recommendations"])
    standalone = st.compare_api_llm_topos_sweep_reports({"obsolete": reports["obsolete"]})
    assert standalone["winners"]["highest_best_trace_route_score"] is None
    report = st.api_llm_topos_sweep_report({
        "labels": ["r"], "comparison": json.loads(reports["obsolete"].read_text())["comparison"],
    })
    assert report["comparison"]["winners"]["best_score"] is None
    assert not any("highest traced route score" in x for x in report["recommendations"])


def test_sdk_wire_usage_includes_envelope_only_costs():
    short = {"input_tokens": 2, "output_tokens": 1}
    complete = dict(short, total_tokens=11, cache_read_input_tokens=8)
    reply = SimpleNamespace(
        usage=SimpleNamespace(total_tokens=11, model_dump=lambda: short),
        model_dump=lambda: {"usage": complete},
    )
    assert st.api_llm_trace_from_response(reply).usage == {
        "prompt_tokens": 2, "completion_tokens": 1,
        "cache_read_input_tokens": 8, "total_tokens": 11,
    }


def test_sdk_wire_cache_zero_is_preserved_but_conflict_blocks_inference():
    usage = SimpleNamespace(
        cache_read_input_tokens=8,
        model_dump=lambda: {"input_tokens": 2, "output_tokens": 1, "cache_read_input_tokens": 0},
    )
    assert st.api_llm_trace_from_response({"usage": usage}).usage == {
        "prompt_tokens": 2, "completion_tokens": 1, "cache_read_input_tokens": 0,
    }


@pytest.mark.parametrize("nested", [False, True])
def test_sdk_wire_stop_details_keep_category_and_explanation(tmp_path, nested):
    stop = SimpleNamespace(
        category="client_error",
        model_dump=lambda: {"category": "client_error", "explanation": "TimeoutError"},
    )
    failure = {"stop_details": stop}
    reply = {"choices": [{"message": failure}]} if nested else failure
    rt = st.ApiLLMZSpaceRuntime([.2, .4, .6, .8], create_session=False)
    trace = rt.record_response({**reply, "usage": {"total_tokens": 5}})
    path = tmp_path / "failure.jsonl"
    rt.write_jsonl(path)
    assert trace.response_metadata["stop_details"] == stop.model_dump()
    assert st.compare_api_llm_trace_runs({"only": path})["winners"]["lowest_total_tokens"] is None


def test_sdk_wire_observations_must_cover_the_final_selection_count():
    from spiraltorch import api_llm_runtime as runtime

    partial = {"count": 1, "mean": 1}
    response = {"count": 1, "latency_ms": partial, "total_tokens": partial}
    trace = {"count": 2, "latency_ms_count": 1, "latency_ms_mean": 1}
    row = runtime._topos_sweep_selection_row("only", adapter={}, response=response, trace=trace)
    assert row["count"] == 2
    assert row["latency_ms_mean"] is row["total_tokens"] is None


@pytest.mark.parametrize("observed", [None, 1, 2])
def test_sweep_fallback_needs_complete_latency_evidence(observed):
    from spiraltorch import api_llm_runtime as runtime

    trace = {"count": 2, "latency_ms_mean": 1}
    if observed is not None:
        trace["latency_ms_count"] = observed
    row = runtime._topos_sweep_selection_row("only", adapter={}, response={}, trace=trace)
    assert row["latency_ms_mean"] == (1 if observed == 2 else None)


@pytest.mark.parametrize("limit", [0, 1])
def test_sweep_no_preview_is_not_identical_text(limit):
    sweep = {
        "labels": ["left", "right"],
        "suites": {k: {"traces": [{"text": k}]} for k in ("left", "right")},
    }
    report = st.api_llm_topos_sweep_report(sweep, max_text_chars=limit)
    assert report["response_pair_rows"][0]["text_overlap"] is None


def test_sweep_preview_limit_never_changes_route_evidence():
    def route(values):
        return {"traces": [
            {
                "prompt": f"prompt {i}",
                "text": f"output {i}",
                "finish_reason": "stop" if v is not None else "length",
                "usage": {} if v is None else {"total_tokens": v},
                "latency_ms": v,
            }
            for i, v in enumerate(values)
        ]}

    sweep = {
        "labels": ["partial", "complete"],
        "prompt_count": 3,
        "suites": {"partial": route([1, 1, None]), "complete": route([2, 2, 2])},
    }
    full = st.api_llm_topos_sweep_report(sweep, max_samples_per_route=3)
    for limit in (0, 1, 2):
        report = st.api_llm_topos_sweep_report(sweep, max_samples_per_route=limit)
        assert report["response_sample_count"] == 2 * limit
        assert report["response_pair_count"] == limit
        assert "output 2" not in json.dumps(report)
        assert "prompt 2" not in json.dumps(report)
        for key in ("response_route_rows", "response_winners", "selection_rows", "selection_profiles"):
            assert report[key] == full[key]
    partial = full["response_route_rows"][0]
    assert partial["count"] == 3 and partial["total_tokens"]["count"] == 2
    assert partial["completion_rate"] == pytest.approx(2 / 3)
    for metric in ("total_tokens", "latency_ms"):
        assert full["response_winners"][f"lowest_{metric}"] == "complete"
    selected = {row["label"]: row for row in full["selection_rows"]}
    assert selected["partial"]["total_tokens"] is None
    assert selected["partial"]["latency_ms_mean"] is None
    assert selected["complete"]["total_tokens"] == 2


def test_api_llm_text_from_responses_skips_text_config_object() -> None:
    class ResponseTextConfig:
        def __str__(self) -> str:
            return "ResponseTextConfig(format=ResponseFormatText(type='text'))"

    response = {
        "model": "api-response-test",
        "text": ResponseTextConfig(),
        "output": [{"type": "reasoning", "content": []}],
        "usage": {"input_tokens": 4, "output_tokens": 64},
    }

    assert st.api_llm_text_from_response(response) == ""


def test_api_llm_text_from_anthropic_messages_shape() -> None:
    response = {
        "model": "claude-test",
        "content": [
            {"type": "thinking", "thinking": "private route scratchpad"},
            {"type": "text", "text": "Bipolar geometry route "},
            _SdkThinkingBlock("sdk private route scratchpad"),
            _SdkTextBlock("entered SDK Z-space, "),
            {"type": "text", "text": "entered Z-space."},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 6, "output_tokens": 4},
    }

    assert st.api_llm_text_from_response(response) == (
        "Bipolar geometry route entered SDK Z-space, entered Z-space."
    )
    usage = st.api_llm_usage_from_response(response)
    assert usage["prompt_tokens"] == 6
    assert usage["completion_tokens"] == 4
    assert usage["total_tokens"] == 10


def test_api_llm_partial_derives_zspace_bundle() -> None:
    bundle = st.api_llm_partial_from_response(
        _chat_response(),
        prompt="Where does the runtime live?",
        provider="example",
        latency_ms=250.0,
        gradient_dim=6,
    )

    metrics = bundle.resolved()
    assert bundle.origin == "api_llm"
    assert 0.0 <= metrics["speed"] <= 1.0
    assert 0.0 <= metrics["memory"] <= 1.0
    assert metrics["stability"] > 0.7
    assert len(metrics["gradient"]) == 6
    assert bundle.gradient_basis == st.ZSPACE_CANONICAL_METRIC_GRADIENT_BASIS
    assert metrics["gradient"] == pytest.approx(
        [
            metrics["speed"],
            metrics["memory"],
            metrics["stability"],
            metrics["frac"],
            metrics["drs"],
            metrics["speed"],
        ]
    )
    telemetry = bundle.telemetry_payload()
    assert telemetry is not None
    assert telemetry["api_llm.total_tokens"] == 11
    assert telemetry["api_llm.provider_present"] == 1.0
    assert math.isclose(telemetry["api_llm.finish_reason_stop"], 1.0)


def test_api_llm_runtime_calls_callable_and_records_inference() -> None:
    runtime = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        create_session=False,
    )

    def fake_api(prompt: str) -> dict[str, object]:
        assert prompt == "trace the API model"
        return _chat_response()

    trace = runtime.call(fake_api, "trace the API model")
    payload = trace.as_dict()

    assert trace.text == "Z-space runtime is awake."
    assert trace.inference is not None
    assert payload["model"] == "api-model-test"
    assert payload["inference"]["confidence"] > 0.0
    assert payload["metrics"]["stability"] > 0.7
    assert runtime.as_dict()["traces"][0]["text"] == trace.text


def test_api_llm_runtime_owns_one_gradient_dimension_contract() -> None:
    runtime = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11, 0.2, -0.08],
        create_session=False,
    )

    trace = runtime.record_response(_chat_response())

    assert runtime.gradient_dim == 6
    assert runtime.gradient_alignment == "strict"
    assert len(trace.metrics["gradient"]) == 6
    assert runtime.as_dict()["gradient_dim"] == 6
    assert runtime.as_dict()["metric_gradient_dimension"] == 6
    assert trace.inference is not None
    assert trace.inference.fusion is not None
    assert trace.inference.fusion["gradient_source"] == "canonical_metrics"
    assert trace.inference.fusion["gradient_replaced_source_count"] == 1
    with pytest.raises(ValueError, match="must match the runtime contract"):
        runtime.record_response(_chat_response(), gradient_dim=4)


def test_request_only_adapters_and_single_pass_sequences():
    rt = st.ApiLLMZSpaceRuntime([0.3, -0.1, 0.1, 0.3], create_session=False)
    calls = []

    def invoke(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return _chat_response()

    adapter = {"request": {"temperature": 0.2}}
    rt.call(invoke, "one", runtime_adapter=iter([adapter]))
    rt.run_prompts(["two", "three"], invoke, runtime_adapter=iter([adapter]), temperature=0.1)
    assert calls == [("one", {"temperature": 0.2}), ("two", {"temperature": 0.1}),
                     ("three", {"temperature": 0.1})]
    with pytest.raises(TypeError, match="request must be a mapping"):
        rt.call(invoke, "bad", runtime_adapter={"request": 42})
    assert len(calls) == 3


def test_api_llm_runtime_blends_wasm_context_partials_for_each_prompt() -> None:
    context = st.api_llm_wasm_context_partials(_canvas_wasm_report(), gradient_dim=4)
    runtime = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        create_session=False,
    )

    result = runtime.run_prompts(
        ["first", "second"],
        lambda _prompt: _chat_response(),
        context_partials=context,
    )

    assert len(context) == 1
    assert context[0].origin == "wasm:canvas"
    assert result["count"] == 2
    for trace in result["traces"]:
        inference = trace["inference"]
        assert inference is not None
        telemetry = inference["telemetry"]["payload"]
        assert telemetry["wasm.family_canvas"] == pytest.approx(1.0)
        assert telemetry["wasm.webgpu_device_ready"] == pytest.approx(1.0)
        assert inference["confidence"] > 0.0


def test_api_llm_runtime_rejects_non_string_context_gradient_basis() -> None:
    runtime = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        create_session=False,
    )

    with pytest.raises(TypeError, match="gradient_basis must be a string"):
        runtime.record_response(
            _chat_response(),
            context_partials={
                "metrics": {"speed": 0.4, "gradient": [0.4]},
                "gradient_basis": 7,
            },
        )


def test_format_api_llm_context_prompt_includes_bounded_wasm_telemetry() -> None:
    context = st.api_llm_wasm_context_partials(
        _canvas_wasm_report(last_loss=0.0415, stability=0.86),
        gradient_dim=6,
    )

    prompt = st.format_api_llm_context_prompt(
        "Diagnose the run.",
        context,
        max_metrics=4,
        max_telemetry=8,
    )

    assert prompt.startswith("SpiralTorch Z-space context:")
    assert "origin=wasm:canvas" in prompt
    assert "wasm.loss=0.0415" in prompt
    assert "wasm.stability_hint=0.86" in prompt
    assert "User prompt: Diagnose the run." in prompt


def test_topos_runtime_request_scales_hosted_llm_controls() -> None:
    request = st.topos_runtime_request(
        {
            "curvature": -0.9,
            "porosity": 0.25,
            "max_depth": 10,
            "max_volume": 100,
        },
        observed_depth=4,
        visited_volume=25,
        base_temperature=0.8,
        base_top_p=0.9,
        include_penalties=True,
    )

    assert request["temperature"] == pytest.approx(0.68265)
    assert request["top_p"] == pytest.approx(0.8012469375)
    assert request["frequency_penalty"] > 0.0
    assert request["presence_penalty"] < request["frequency_penalty"]
    damped_request = st.topos_runtime_request(
        {"porosity": 0.25, "max_depth": 10, "max_volume": 100},
        observed_depth=4,
        visited_volume=25,
        gain=0.5,
        base_temperature=0.8,
    )
    assert damped_request["temperature"] == pytest.approx(0.741325)


def test_topos_runtime_request_uses_named_inference_hints() -> None:
    request = st.topos_runtime_request(
        {
            "curvature": -0.9,
            "max_depth": 10,
            "max_volume": 100,
            "inference_hints": {
                "temperature_scale": 0.5,
                "top_p_scale": 0.7,
                "frequency_penalty_bias": 0.3,
                "presence_penalty_bias": -0.1,
            },
        },
        observed_depth=4,
        visited_volume=25,
        base_temperature=0.8,
        base_top_p=0.9,
        include_penalties=True,
    )

    assert request["temperature"] == pytest.approx(0.4)
    assert request["top_p"] == pytest.approx(0.63)
    assert request["frequency_penalty"] == pytest.approx(0.3)
    assert request["presence_penalty"] == pytest.approx(-0.1)


def test_topos_runtime_request_rejects_derived_signal_overrides() -> None:
    with pytest.raises(ValueError, match="derived fields are Rust-owned"):
        st.topos_runtime_request(
            {
                "curvature": -0.9,
                "max_depth": 10,
                "max_volume": 100,
                "temperature_scale": 1.3,
            }
        )


def test_topos_runtime_adapter_is_serializable_context_payload() -> None:
    adapter = st.topos_runtime_adapter(
        {"porosity": 0.25, "max_depth": 10, "max_volume": 100},
        observed_depth=4,
        visited_volume=25,
        request_options={"base_temperature": 0.8, "include_penalties": True},
    )

    assert adapter["kind"] == "spiraltorch.topos_runtime_adapter"
    assert adapter["request"]["temperature"] == pytest.approx(0.68265)
    assert adapter["inference_plan"]["temperature"] == pytest.approx(0.68265)
    assert adapter["runtime_profile"]["control_energy"] == pytest.approx(0.3811704285714286)
    assert adapter["runtime_route"]["mode"] == "contextual"
    assert adapter["runtime_route"]["score"] == pytest.approx(0.6654185926761256)
    assert adapter["signal"]["sampling_focus"] == pytest.approx(0.668003125)
    assert adapter["signal"]["inference_hints"]["top_p_scale"] == pytest.approx(0.890274375)
    assert adapter["context_partial"]["origin"] == "topos:runtime"
    assert adapter["context_partial"]["telemetry"]["topos.temperature_scale"] == pytest.approx(
        0.8533125
    )
    assert adapter["context_partial"]["telemetry"][
        "topos.inference_hints.context_weight"
    ] == pytest.approx(0.9225)
    assert adapter["context_partial"]["telemetry"][
        "topos.inference_plan.temperature"
    ] == pytest.approx(0.68265)
    assert adapter["context_partial"]["telemetry"][
        "topos.runtime_profile.control_energy"
    ] == pytest.approx(0.3811704285714286)
    assert adapter["context_partial"]["telemetry"][
        "topos.runtime_route.mode_id"
    ] == pytest.approx(3.0)
    assert adapter["context_partial"]["telemetry"][
        "topos.runtime_route.context_score"
    ] == pytest.approx(0.6654185926761256)
    assert adapter["context_partial"]["telemetry"][
        "topos.runtime_route.scores.context"
    ] == pytest.approx(0.6654185926761256)


def test_topos_runtime_adapter_can_be_used_directly_as_prompt_context() -> None:
    adapter = st.topos_runtime_adapter(
        {"porosity": 0.25, "max_depth": 10, "max_volume": 100},
        observed_depth=4,
        visited_volume=25,
    )

    prompt = st.format_api_llm_context_prompt(
        "Route through the topos adapter.",
        adapter,
        max_telemetry=32,
    )

    assert "origin=topos:runtime" in prompt
    assert "topos.learning_rate_scale=0.891988" in prompt
    assert "User prompt: Route through the topos adapter." in prompt


def test_topos_api_llm_request_plan_merges_kwargs_and_adapter() -> None:
    plan = st.topos_api_llm_request_plan(
        {"porosity": 0.25, "max_depth": 10, "max_volume": 100},
        request={"model": "gpt-test", "temperature": 1.4, "max_tokens": 64},
        request_options={"base_temperature": 0.8, "include_penalties": True},
        observed_depth=4,
        visited_volume=25,
    )

    assert plan["kind"] == "spiraltorch.topos_api_llm_request_plan"
    assert plan["base_request"]["temperature"] == pytest.approx(1.4)
    assert plan["request"]["model"] == "gpt-test"
    assert plan["request"]["max_tokens"] == 64
    assert plan["request"]["temperature"] == pytest.approx(0.68265)
    assert plan["request_overrides"]["temperature"] == pytest.approx(0.68265)
    assert plan["adapter"]["kind"] == "spiraltorch.topos_runtime_adapter"
    assert plan["runtime_route"]["mode"] == "contextual"
    assert plan["context_partial"]["origin"] == "topos:runtime"


def test_topos_api_llm_request_plan_can_drive_runtime_adapter_request() -> None:
    calls: list[tuple[str, dict[str, object]]] = []
    plan = st.topos_api_llm_request_plan(
        {"porosity": 0.25, "max_depth": 10, "max_volume": 100},
        request_options={"base_temperature": 0.8},
        gradient_dim=4,
        observed_depth=4,
        visited_volume=25,
    )
    runtime = st.ApiLLMZSpaceRuntime([0.1, -0.2, 0.3, -0.4])

    def fake_api(prompt: str, **request_kwargs: object) -> dict[str, object]:
        calls.append((prompt, dict(request_kwargs)))
        return {
            "model": "topos-plan-test",
            "output_text": "Topos request plan reached the API runtime.",
            "usage": {"total_tokens": 8},
        }

    trace = runtime.call(
        fake_api,
        "Route with the request plan.",
        runtime_adapter=plan,
        context_prompt=True,
    )

    assert calls
    assert calls[0][1]["temperature"] == pytest.approx(0.68265)
    assert "origin=topos:runtime" in calls[0][0]
    assert trace.telemetry["api_llm.total_tokens"] == pytest.approx(8.0)
    assert trace.inference is not None


def test_topos_api_llm_request_kwargs_returns_merged_request_only() -> None:
    request = st.topos_api_llm_request_kwargs(
        {"porosity": 0.25, "max_depth": 10, "max_volume": 100},
        request={"model": "gpt-test", "temperature": 1.4},
        request_options={"base_temperature": 0.8, "include_top_p": False},
        observed_depth=4,
        visited_volume=25,
    )

    assert request["model"] == "gpt-test"
    assert request["temperature"] == pytest.approx(0.68265)
    assert "top_p" not in request


def test_zspace_inference_distortion_adapter_drives_api_runtime() -> None:
    adapter = st.api_llm_zspace_inference_distortion_adapter(
        desire_pressure=0.8,
        desire_stability=0.4,
        psi_total=0.7,
        coherence=0.35,
        distortion_strength=1.25,
        gradient_dim=6,
        base_temperature=0.7,
        include_penalties=True,
    )
    calls: list[tuple[str, dict[str, object]]] = []

    def fake_api(prompt: str, **request_kwargs: object) -> dict[str, object]:
        calls.append((prompt, dict(request_kwargs)))
        return {
            "model": "distorted-api",
            "output_text": "Distorted API route stayed coherent.",
            "usage": {"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14},
        }

    runtime = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        create_session=False,
    )
    trace = runtime.call(
        fake_api,
        "probe API distortion",
        runtime_adapter=adapter,
        context_prompt=True,
        context_prompt_options={"max_telemetry": 32},
    )

    assert adapter["kind"] == "spiraltorch.zspace_inference_distortion_adapter"
    assert len(adapter["context_partial"]["metrics"]["gradient"]) == 6
    assert adapter["context_partial"]["gradient_basis"] == (
        st.ZSPACE_CANONICAL_METRIC_GRADIENT_BASIS
    )
    assert adapter["request"]["temperature"] > 0.7
    assert adapter["request"]["top_p"] <= 1.0
    assert adapter["logits_processor_kwargs"]["repression_strength"] > 0.75
    assert calls[0][1]["temperature"] == pytest.approx(adapter["request"]["temperature"])
    assert calls[0][1]["frequency_penalty"] == pytest.approx(
        adapter["request"]["frequency_penalty"]
    )
    assert "origin=zspace:inference_distortion" in calls[0][0]
    assert "zspace.distortion.energy" in calls[0][0]
    inference = trace.as_dict()["inference"]
    telemetry = inference["telemetry"]["payload"]
    assert "gradient" not in inference["applied"]
    assert len(inference["gradient"]) == 4
    assert inference["control_gradient"]["dimension"] == 4
    assert inference["control_gradient"]["basis"] == (
        st.ZSPACE_CANONICAL_METRIC_GRADIENT_BASIS
    )
    fusion = inference["fusion"]
    assert fusion["gradient_source"] == "canonical_metrics"
    assert fusion["gradient_replaced_source_count"] == 2
    assert telemetry["zspace.distortion.energy"] == pytest.approx(
        adapter["distortion_energy"]
    )
    assert telemetry["zspace.request.temperature"] == pytest.approx(
        adapter["request"]["temperature"]
    )


def test_api_llm_prompt_suite_applies_topos_runtime_adapter_directly() -> None:
    calls: list[tuple[str, dict[str, object]]] = []
    adapter = st.topos_runtime_adapter(
        {"porosity": 0.25, "max_depth": 10, "max_volume": 100},
        gradient_dim=4,
        observed_depth=4,
        visited_volume=25,
        request_options={"base_temperature": 0.8},
    )

    def fake_api(prompt: str, **request_kwargs: object) -> dict[str, object]:
        calls.append((prompt, dict(request_kwargs)))
        return {
            "model": "topos-runtime-model",
            "output_text": "Direct adapter route entered Z-space.",
            "usage": {"prompt_tokens": 6, "completion_tokens": 7, "total_tokens": 13},
        }

    result = st.run_api_llm_prompt_suite(
        ["route with direct adapter"],
        fake_api,
        z_state=[0.2, -0.1, 0.4, 0.05],
        provider="topos-provider",
        model="topos-runtime-model",
        create_session=False,
        runtime_adapter=adapter,
        context_prompt=True,
        context_prompt_options={"max_telemetry": 32},
    )

    assert len(calls) == 1
    assert calls[0][1]["temperature"] == pytest.approx(adapter["request"]["temperature"])
    assert calls[0][1]["top_p"] == pytest.approx(adapter["request"]["top_p"])
    assert "origin=topos:runtime" in calls[0][0]
    telemetry = result["traces"][0]["inference"]["telemetry"]["payload"]
    assert telemetry["topos.temperature_scale"] == pytest.approx(0.8533125)
    assert telemetry["topos.inference_plan.temperature"] == pytest.approx(0.68265)
    assert telemetry["topos.runtime_profile.control_energy"] == pytest.approx(
        0.3811704285714286
    )
    assert telemetry["topos.runtime_route.score"] == pytest.approx(0.6654185926761256)
    assert telemetry["topos.runtime_route.scores.context"] == pytest.approx(
        0.6654185926761256
    )


def test_api_llm_trace_summary_surfaces_topos_runtime_hints(tmp_path) -> None:
    adapter = st.topos_runtime_adapter(
        {"porosity": 0.25, "max_depth": 10, "max_volume": 100},
        gradient_dim=4,
        observed_depth=4,
        visited_volume=25,
        request_options={"base_temperature": 0.8},
    )
    runtime = st.ApiLLMZSpaceRuntime(
        [0.2, -0.1, 0.4, 0.05],
        provider="topos-provider",
        model="topos-summary-model",
        create_session=False,
    )

    def fake_api(_prompt: str, **_request_kwargs: object) -> dict[str, object]:
        return {
            "model": "topos-summary-model",
            "output_text": "Topos runtime summary entered Z-space.",
            "status": "completed",
            "usage": {"prompt_tokens": 6, "completion_tokens": 7, "total_tokens": 13},
        }

    runtime.run_prompts(
        ["summarize direct topos runtime adapter"],
        fake_api,
        runtime_adapter=adapter,
    )
    path = tmp_path / "topos-runtime.jsonl"
    runtime.write_jsonl(path)

    summary = st.summarize_api_llm_trace_events(path)

    assert summary["topos_context"]["observed_count"] == 1
    assert summary["topos_context"]["observed_rate"] == pytest.approx(1.0)
    assert summary["topos_context"]["closure_pressure"]["mean"] == pytest.approx(0.4)
    assert summary["topos_context"]["training_gradient_bias_scale"]["mean"] == pytest.approx(
        0.0786561
    )
    assert summary["topos_context"]["training_clip_scale"]["mean"] == pytest.approx(0.871)
    assert summary["topos_context"]["inference_top_p_scale"]["mean"] == pytest.approx(
        0.890274375
    )
    assert summary["topos_context"]["inference_context_weight"]["mean"] == pytest.approx(
        0.9225
    )
    assert summary["topos_context"]["inference_plan_temperature"]["mean"] == pytest.approx(
        0.68265
    )
    assert summary["topos_context"]["runtime_profile_control_energy"]["mean"] == pytest.approx(
        0.3811704285714286
    )
    assert summary["topos_context"]["runtime_profile_closure_risk"]["mean"] == pytest.approx(
        0.4451
    )
    assert summary["topos_context"]["runtime_route_score"]["mean"] == pytest.approx(
        0.6654185926761256
    )
    assert summary["topos_context"]["runtime_route_context_score"]["mean"] == pytest.approx(
        0.6654185926761256
    )

    comparison = st.compare_api_llm_trace_runs({"topos": path}, near_best_tolerance=1.0)
    row = comparison["runs"][0]

    assert comparison["topos_context"]["observed_runs"] == 1
    assert comparison["topos_context"]["observed_run_rate"] == pytest.approx(1.0)
    assert comparison["winners"]["highest_topos_inference_context_weight"] == "topos"
    assert comparison["winners"]["lowest_topos_closure_pressure"] == "topos"
    assert row["topos_context_observed_rate"] == pytest.approx(1.0)
    assert row["topos_inference_context_weight_mean"] == pytest.approx(0.9225)
    assert row["topos_inference_plan_temperature_mean"] == pytest.approx(0.68265)
    assert row["topos_runtime_control_energy_mean"] == pytest.approx(0.3811704285714286)
    assert row["topos_runtime_route_score_mean"] == pytest.approx(0.6654185926761256)
    assert comparison["topos_context"]["highest_runtime_control_energy"] == "topos"
    assert comparison["topos_context"]["highest_runtime_route_score"] == "topos"
    assert comparison["winners"]["highest_topos_runtime_control_energy"] == "topos"
    assert comparison["winners"]["highest_topos_runtime_route_score"] == "topos"
    assert any("open-topos runtime hints" in item for item in comparison["recommendations"])


def test_api_llm_trace_summary_surfaces_topos_optimizer_effect(tmp_path) -> None:
    path = tmp_path / "topos-optimizer-effect.jsonl"
    st.write_api_llm_trace_jsonl(
        [
            {
                "provider": "fake",
                "model": "topos-optimizer-model",
                "prompt": "summarize optimizer pressure",
                "text": "Optimizer pressure was routed through Z-space.",
                "finish_reason": "stop",
                "latency_ms": 12.0,
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 8,
                    "total_tokens": 13,
                },
                "metrics": {"speed": 0.4, "memory": 0.2, "stability": 0.9},
                "telemetry": {
                    "topos.closure_pressure": 0.5,
                    "topos.optimizer_effect.rate_scale": 0.72,
                    "topos.optimizer_effect.raw_rate_scale": 0.8,
                    "topos.optimizer_effect.effective_gradient_bias_scale": 0.04,
                    "topos.optimizer_effect.effective_momentum_damping": 0.11,
                    "topos.optimizer_effect.hyper_learning_rate": 0.0288,
                    "topos.optimizer_effect.real_learning_rate": 0.0144,
                    "topos.inference_plan.temperature": 0.62,
                    "topos.inference_plan.top_p": 0.77,
                    "topos.inference_plan.context_weight": 0.95,
                },
            },
            {
                "provider": "fake",
                "model": "topos-optimizer-model",
                "prompt": "summarize optimizer pressure again",
                "text": "Optimizer pressure stayed bounded.",
                "finish_reason": "stop",
                "latency_ms": 10.0,
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 6,
                    "total_tokens": 11,
                },
                "metrics": {"speed": 0.45, "memory": 0.25, "stability": 0.88},
                "telemetry": {
                    "topos.closure_pressure": 0.25,
                    "topos.optimizer_effect.rate_scale": 0.84,
                    "topos.optimizer_effect.raw_rate_scale": 0.9,
                    "topos.optimizer_effect.effective_gradient_bias_scale": 0.02,
                    "topos.optimizer_effect.effective_momentum_damping": 0.07,
                    "topos.optimizer_effect.hyper_learning_rate": 0.0336,
                    "topos.optimizer_effect.real_learning_rate": 0.0168,
                    "topos.inference_plan.temperature": 0.74,
                    "topos.inference_plan.top_p": 0.88,
                    "topos.inference_plan.context_weight": 1.05,
                },
            },
        ],
        path,
    )

    summary = st.summarize_api_llm_trace_events(path)

    assert summary["topos_context"]["observed_count"] == 2
    assert summary["topos_context"]["optimizer_rate_scale"]["mean"] == pytest.approx(0.78)
    assert summary["topos_context"]["optimizer_raw_rate_scale"]["mean"] == pytest.approx(0.85)
    assert summary["topos_context"]["optimizer_effective_gradient_bias_scale"][
        "max"
    ] == pytest.approx(0.04)
    assert summary["topos_context"]["optimizer_effective_momentum_damping"][
        "last"
    ] == pytest.approx(0.07)
    assert summary["topos_context"]["optimizer_hyper_learning_rate"]["last"] == pytest.approx(
        0.0336
    )
    assert summary["topos_context"]["optimizer_real_learning_rate"]["min"] == pytest.approx(
        0.0144
    )
    assert summary["topos_context"]["inference_plan_temperature"]["mean"] == pytest.approx(0.68)
    assert summary["topos_context"]["inference_plan_top_p"]["last"] == pytest.approx(0.88)
    assert summary["topos_context"]["inference_plan_context_weight"]["mean"] == pytest.approx(1.0)

    comparison = st.compare_api_llm_trace_runs({"opt": path}, near_best_tolerance=1.0)
    row = comparison["runs"][0]

    assert row["topos_optimizer_rate_scale_mean"] == pytest.approx(0.78)
    assert row["topos_optimizer_raw_rate_scale_mean"] == pytest.approx(0.85)
    assert row["topos_optimizer_effective_gradient_bias_scale_mean"] == pytest.approx(0.03)
    assert row["topos_inference_plan_temperature_mean"] == pytest.approx(0.68)
    assert row["topos_inference_plan_top_p_mean"] == pytest.approx(0.825)
    assert comparison["winners"]["lowest_topos_optimizer_rate_scale"] == "opt"
    assert comparison["topos_context"]["lowest_optimizer_rate_scale"] == "opt"
    assert comparison["topos_context"]["lowest_optimizer_raw_rate_scale"] == "opt"
    assert comparison["topos_context"]["lowest_inference_plan_temperature"] == "opt"
    assert comparison["topos_context"]["optimizer_rate_scale"]["mean"] == pytest.approx(0.78)
    assert comparison["topos_context"]["optimizer_raw_rate_scale"]["mean"] == pytest.approx(0.85)


def test_provider_wrapper_runtime_adapter_allows_explicit_request_override() -> None:
    client = _FakeChatClient()
    runtime = st.ApiLLMZSpaceRuntime(
        [0.05, 0.15, -0.2, 0.31],
        create_session=False,
    )
    adapter = st.topos_runtime_adapter(
        {"porosity": 0.25, "max_depth": 10, "max_volume": 100},
        gradient_dim=4,
        observed_depth=4,
        visited_volume=25,
        request_options={"base_temperature": 0.8},
    )

    trace = runtime.call_openai_chat(
        "route through chat adapter",
        client=client,
        model="chat-model-test",
        runtime_adapter=adapter,
        context_prompt=True,
        context_prompt_options={"max_telemetry": 32},
        temperature=0.2,
    )

    request = client.chat.completions.calls[0]
    assert request["temperature"] == pytest.approx(0.2)
    assert request["top_p"] == pytest.approx(adapter["request"]["top_p"])
    assert "origin=topos:runtime" in request["messages"][-1]["content"]
    assert trace.inference is not None


def test_api_llm_prompt_suite_accepts_topos_runtime_request_and_context(tmp_path) -> None:
    calls: list[tuple[str, dict[str, object]]] = []
    topos_payload = {"porosity": 0.25, "max_depth": 10, "max_volume": 100}
    request = st.topos_runtime_request(
        topos_payload,
        observed_depth=4,
        visited_volume=25,
        base_temperature=0.8,
    )
    context = st.topos_control_partial(
        topos_payload,
        gradient_dim=4,
        observed_depth=4,
        visited_volume=25,
    )

    def fake_api(prompt: str, **request_kwargs: object) -> dict[str, object]:
        calls.append((prompt, dict(request_kwargs)))
        return {
            "model": "topos-runtime-model",
            "output_text": "Topos-guided API route entered Z-space.",
            "usage": {"prompt_tokens": 6, "completion_tokens": 7, "total_tokens": 13},
        }

    result = st.run_api_llm_prompt_suite(
        ["route with topos runtime hints"],
        fake_api,
        z_state=[0.2, -0.1, 0.4, 0.05],
        provider="topos-provider",
        model="topos-runtime-model",
        create_session=False,
        context_partials=context,
        context_prompt=True,
        context_prompt_options={"max_telemetry": 32},
        **request,
    )

    assert len(calls) == 1
    assert calls[0][1]["temperature"] == pytest.approx(request["temperature"])
    assert calls[0][1]["top_p"] == pytest.approx(request["top_p"])
    assert "topos.temperature_scale" in calls[0][0]
    telemetry = result["traces"][0]["inference"]["telemetry"]["payload"]
    assert telemetry["topos.learning_rate_scale"] == pytest.approx(0.8919875)
    assert telemetry["topos.runtime_route.score"] == pytest.approx(0.7176847612837576)
    assert telemetry["topos.runtime_route.scores.context"] == pytest.approx(
        0.7176847612837576
    )

    path = tmp_path / "topos-runtime-context.jsonl"
    st.write_api_llm_trace_jsonl(result["traces"], path)
    summary = st.summarize_api_llm_trace_events(path)

    assert summary["topos_context"]["runtime_route_score"]["mean"] == pytest.approx(
        0.7176847612837576
    )
    assert summary["topos_context"]["runtime_route_context_score"]["mean"] == pytest.approx(
        0.7176847612837576
    )


def test_api_llm_geometry_context_partials_feed_context_prompt() -> None:
    context = st.api_llm_geometry_context_partials(
        {"logz": _geometry_log_z_probe()},
        gradient_dim=5,
        include_consensus=True,
    )

    prompt = st.format_api_llm_context_prompt(
        "Use geometry context.",
        context,
        max_partials=2,
        max_telemetry=20,
    )

    assert len(context) == 2
    assert context[0].origin == "geometry:logz"
    assert context[1].origin == "geometry:consensus"
    assert "origin=geometry:logz" in prompt
    assert "origin=geometry:consensus" in prompt
    assert "geometry.log_z_series.1.projection_stability=0.9" in prompt
    assert "geometry.consensus.probe_count=1" in prompt
    assert "User prompt: Use geometry context." in prompt


def test_api_llm_geometry_context_partials_can_send_consensus_only() -> None:
    context = st.api_llm_geometry_context_partials(
        {"logz": _geometry_log_z_probe()},
        gradient_dim=5,
        consensus_only=True,
    )

    prompt = st.format_api_llm_context_prompt(
        "Use compact geometry context.",
        context,
        max_partials=1,
        max_telemetry=20,
    )

    assert len(context) == 1
    assert context[0].origin == "geometry:consensus"
    assert "origin=geometry:consensus" in prompt
    assert "origin=geometry:logz" not in prompt
    assert "geometry.consensus.probe_count=1" in prompt


def test_runtime_context_prompt_injection_keeps_trace_prompt_original() -> None:
    context = st.api_llm_wasm_context_partials(_canvas_wasm_report(), gradient_dim=4)
    runtime = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        create_session=False,
    )
    calls: list[str] = []

    def fake_api(prompt: str) -> dict[str, object]:
        calls.append(prompt)
        return _chat_response()

    trace = runtime.call(
        fake_api,
        "Use the browser report.",
        context_partials=iter(context),
        context_prompt=True,
        context_prompt_options={"max_telemetry": 8},
    )
    payload = trace.as_dict()

    assert len(calls) == 1
    assert calls[0] != "Use the browser report."
    assert "SpiralTorch Z-space context:" in calls[0]
    assert "wasm.loss=0.05" in calls[0]
    assert payload["prompt"] == "Use the browser report."
    assert payload["inference"]["telemetry"]["payload"]["wasm.loss"] == pytest.approx(0.05)


def test_make_openai_responses_invoke_uses_client_factory_lazily() -> None:
    created: list[dict[str, object]] = []
    client = _FakeResponsesClient()

    def factory(**kwargs: object) -> _FakeResponsesClient:
        created.append(dict(kwargs))
        return client

    invoke = st.make_openai_responses_invoke(
        client_factory=factory,
        client_kwargs={"api_key": "test-key"},
        model="response-model-test",
        max_output_tokens=12,
    )
    response = invoke("trace this response", temperature=0.1)

    assert created == [{"api_key": "test-key"}]
    assert st.api_llm_text_from_response(response) == "Adapter response entered Z-space."
    assert client.responses.calls == [
        {
            "max_output_tokens": 12,
            "temperature": 0.1,
            "model": "response-model-test",
            "input": "trace this response",
        }
    ]
    assert getattr(invoke, "last_request_filter")["dropped_key_count"] == 0


def test_make_openai_responses_invoke_drops_unsupported_strict_kwargs() -> None:
    class StrictResponses:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def create(
            self,
            *,
            model: str,
            input: str,
            max_output_tokens: int,
            temperature: float,
            top_p: float,
        ) -> dict[str, object]:
            request = {
                "model": model,
                "input": input,
                "max_output_tokens": max_output_tokens,
                "temperature": temperature,
                "top_p": top_p,
            }
            self.calls.append(request)
            return {
                "model": model,
                "output_text": "Strict response entered Z-space.",
                "usage": {"input_tokens": 4, "output_tokens": 4, "total_tokens": 8},
            }

    class StrictClient:
        def __init__(self) -> None:
            self.responses = StrictResponses()

    client = StrictClient()
    invoke = st.make_openai_responses_invoke(
        client=client,
        model="strict-response-model",
        max_output_tokens=12,
    )
    response = invoke(
        "distort this response",
        temperature=0.7,
        top_p=0.9,
        frequency_penalty=0.4,
        presence_penalty=0.2,
    )

    assert st.api_llm_text_from_response(response) == "Strict response entered Z-space."
    assert client.responses.calls == [
        {
            "model": "strict-response-model",
            "input": "distort this response",
            "max_output_tokens": 12,
            "temperature": 0.7,
            "top_p": 0.9,
        }
    ]
    assert getattr(invoke, "last_request_filter")["dropped_keys"] == [
        "frequency_penalty",
        "presence_penalty",
    ]


def test_make_openai_responses_invoke_retries_model_rejected_kwargs() -> None:
    class UnsupportedParamError(Exception):
        def __init__(self, param: str) -> None:
            super().__init__(f"Unsupported parameter: '{param}' is not supported")
            self.body = {"error": {"param": param}}

    class RetryResponses:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def create(self, **request: object) -> dict[str, object]:
            self.calls.append(dict(request))
            for key in ("temperature", "top_p", "frequency_penalty"):
                if key in request:
                    raise UnsupportedParamError(key)
            return {
                "model": request["model"],
                "output_text": "Retried response entered Z-space.",
                "usage": {"input_tokens": 4, "output_tokens": 5, "total_tokens": 9},
            }

    class RetryClient:
        def __init__(self) -> None:
            self.responses = RetryResponses()

    client = RetryClient()
    invoke = st.make_openai_responses_invoke(
        client=client,
        model="retry-response-model",
        max_output_tokens=12,
    )
    response = invoke(
        "distort this response safely",
        temperature=0.7,
        top_p=0.9,
        frequency_penalty=0.4,
    )
    request_filter = getattr(invoke, "last_request_filter")

    assert st.api_llm_text_from_response(response) == "Retried response entered Z-space."
    assert client.responses.calls == [
        {
            "max_output_tokens": 12,
            "temperature": 0.7,
            "top_p": 0.9,
            "frequency_penalty": 0.4,
            "model": "retry-response-model",
            "input": "distort this response safely",
        },
        {
            "max_output_tokens": 12,
            "top_p": 0.9,
            "frequency_penalty": 0.4,
            "model": "retry-response-model",
            "input": "distort this response safely",
        },
        {
            "max_output_tokens": 12,
            "frequency_penalty": 0.4,
            "model": "retry-response-model",
            "input": "distort this response safely",
        },
        {
            "max_output_tokens": 12,
            "model": "retry-response-model",
            "input": "distort this response safely",
        },
    ]
    assert request_filter["dropped_keys"] == [
        "frequency_penalty",
        "temperature",
        "top_p",
    ]
    assert request_filter["retry_dropped_keys"] == [
        "frequency_penalty",
        "temperature",
        "top_p",
    ]


def test_runtime_call_openai_responses_records_trace() -> None:
    client = _FakeResponsesClient()
    runtime = st.ApiLLMZSpaceRuntime(
        [0.2, -0.1, 0.4, 0.05],
        model="response-model-test",
        create_session=False,
    )

    trace = runtime.call_openai_responses(
        "route the hosted model",
        client=client,
        max_output_tokens=8,
    )

    assert trace.provider == "openai"
    assert trace.model == "response-model-test"
    assert trace.text == "Adapter response entered Z-space."
    assert trace.inference is not None
    assert client.responses.calls[0]["input"] == "route the hosted model"
    assert client.responses.calls[0]["model"] == "response-model-test"


def test_make_openai_chat_invoke_builds_messages() -> None:
    client = _FakeChatClient()
    invoke = st.make_openai_chat_invoke(
        client=client,
        model="chat-model-test",
        system="Answer in compact Z-space language.",
        max_tokens=10,
    )
    response = invoke("trace this chat", temperature=0.2)

    assert st.api_llm_text_from_response(response) == "Chat adapter entered Z-space."
    request = client.chat.completions.calls[0]
    assert request["model"] == "chat-model-test"
    assert request["max_tokens"] == 10
    assert request["temperature"] == 0.2
    assert request["messages"] == [
        {"role": "system", "content": "Answer in compact Z-space language."},
        {"role": "user", "content": "trace this chat"},
    ]


def test_runtime_call_openai_chat_records_trace() -> None:
    client = _FakeChatClient()
    runtime = st.ApiLLMZSpaceRuntime(
        [0.05, 0.15, -0.2, 0.31],
        create_session=False,
    )

    trace = runtime.call_openai_chat(
        "route the chat model",
        client=client,
        model="chat-model-test",
        messages=[{"role": "assistant", "content": "Prior trace acknowledged."}],
        max_tokens=6,
    )

    assert trace.provider == "openai"
    assert trace.model == "chat-model-test"
    assert trace.text == "Chat adapter entered Z-space."
    assert trace.inference is not None
    messages = client.chat.completions.calls[0]["messages"]
    assert messages[-2:] == [
        {"role": "assistant", "content": "Prior trace acknowledged."},
        {"role": "user", "content": "route the chat model"},
    ]


def test_make_anthropic_messages_invoke_builds_messages() -> None:
    client = _FakeAnthropicClient()
    invoke = st.make_anthropic_messages_invoke(
        client=client,
        model="claude-test",
        system="Reason in bipolar geometry coordinates.",
        max_tokens=16,
    )
    response = invoke("trace this Anthropic message", temperature=0.1)

    assert st.api_llm_text_from_response(response) == (
        "Anthropic message entered bipolar Z-space geometry."
    )
    request = client.messages.calls[0]
    assert request["model"] == "claude-test"
    assert request["system"] == "Reason in bipolar geometry coordinates."
    assert request["max_tokens"] == 16
    assert request["temperature"] == 0.1
    assert request["messages"] == [
        {"role": "user", "content": "trace this Anthropic message"}
    ]


def test_runtime_call_anthropic_messages_records_trace() -> None:
    client = _FakeAnthropicClient()
    runtime = st.ApiLLMZSpaceRuntime(
        [0.05, 0.15, -0.2, 0.31],
        model="claude-test",
        create_session=False,
    )

    trace = runtime.call_anthropic_messages(
        "route Anthropic through bipolar geometry",
        client=client,
        max_tokens=20,
    )

    assert trace.provider == "anthropic"
    assert trace.model == "claude-test"
    assert trace.text == "Anthropic message entered bipolar Z-space geometry."
    assert trace.finish_reason == "end_turn"
    assert trace.usage["total_tokens"] == 15
    assert trace.inference is not None
    assert client.messages.calls[0]["messages"] == [
        {"role": "user", "content": "route Anthropic through bipolar geometry"}
    ]


def test_api_llm_runtime_writes_loads_and_summarizes_jsonl(tmp_path) -> None:
    runtime = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        model="api-model-test",
        create_session=False,
    )

    runtime.record_response(
        _chat_response(),
        prompt="first trace",
        latency_ms=100.0,
    )
    runtime.record_response(
        {
            "model": "api-model-test",
            "output_text": "Second Z-space runtime trace.",
            "status": "completed",
            "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
        },
        prompt="second trace",
        latency_ms=200.0,
    )

    runtime_summary = runtime.summary()
    assert runtime_summary["count"] == 2
    assert runtime_summary["models"] == {"api-model-test": 2}
    assert runtime_summary["usage"]["total_tokens"]["mean"] == 9.0
    assert runtime_summary["empty_text_rate"] == 0.0
    assert runtime_summary["refusal_rate"] == 0.0
    assert runtime_summary["completion_rate"] == 1.0
    assert runtime_summary["text_quality"]["text_quality_score"]["mean"] > 0.0
    assert runtime.as_dict()["summary"]["count"] == 2

    path = tmp_path / "api-llm-trace.jsonl"
    assert runtime.write_jsonl(path) == str(path)

    events = st.load_api_llm_trace_events(path)
    assert len(events) == 2
    assert events[0]["step"] == 0
    assert events[1]["text"] == "Second Z-space runtime trace."

    summary = st.summarize_api_llm_trace_events(path)
    assert summary["count"] == 2
    assert summary["first_step"] == 0
    assert summary["last_step"] == 1
    assert summary["last_text_preview"] == "Second Z-space runtime trace."
    assert summary["models"] == {"api-model-test": 2}
    assert summary["total_tokens"] == 18.0
    assert summary["empty_text_count"] == 0
    assert summary["empty_text_rate"] == 0.0
    assert summary["refusal_count"] == 0
    assert summary["completion_rate"] == 1.0
    assert summary["latency_ms"]["max"] == 200.0
    assert summary["confidence"]["min"] > 0.0
    assert "stability" in summary["metrics"]
    assert summary["text_quality"]["text_quality_score"]["mean"] > 0.0
    assert summary["text_quality"]["response_signal_rate"]["mean"] > 0.0
    assert summary["text_quality"]["repetition_rate"]["max"] < 1.0


def test_api_llm_trace_health_penalizes_empty_refusals(tmp_path) -> None:
    healthy = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        model="healthy-model",
        create_session=False,
    )
    healthy.record_response(
        {
            "model": "healthy-model",
            "output_text": "A visible answer entered Z-space.",
            "status": "completed",
            "usage": {"input_tokens": 4, "output_tokens": 6, "total_tokens": 10},
        },
        prompt="visible route",
        latency_ms=100.0,
    )
    healthy_path = tmp_path / "healthy.jsonl"
    healthy.write_jsonl(healthy_path)

    refusal = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        model="refusal-model",
        create_session=False,
    )
    refusal.record_response(
        {
            "id": "refusal-test",
            "model": "refusal-model",
            "content": [{"type": "thinking", "thinking": "hidden route"}],
            "stop_reason": "refusal",
            "stop_details": {"category": "policy"},
            "usage": {"input_tokens": 4, "output_tokens": 8, "total_tokens": 12},
        },
        prompt="refusal route",
        latency_ms=100.0,
    )
    refusal_path = tmp_path / "refusal.jsonl"
    refusal.write_jsonl(refusal_path)

    summary = st.summarize_api_llm_trace_events(refusal_path)
    assert summary["empty_text_count"] == 1
    assert summary["empty_text_rate"] == 1.0
    assert summary["refusal_count"] == 1
    assert summary["refusal_rate"] == 1.0
    assert summary["completion_rate"] == 0.0
    assert summary["stop_detail_categories"] == {"policy": 1}

    event = st.load_api_llm_trace_events(refusal_path)[0]
    assert event["response_metadata"]["stop_details"] == {"category": "policy"}
    assert event["telemetry"]["api_llm.empty_text"] == 1.0
    assert event["telemetry"]["api_llm.finish_reason_refusal"] == 1.0

    comparison = st.compare_api_llm_trace_runs(
        {"healthy": healthy_path, "refusal": refusal_path}
    )
    rows = {row["label"]: row for row in comparison["runs"]}
    assert rows["refusal"]["empty_text_rate"] == 1.0
    assert rows["refusal"]["refusal_rate"] == 1.0
    assert rows["refusal"]["completion_rate"] == 0.0
    assert rows["refusal"]["stop_detail_category"] == "policy"
    assert rows["healthy"]["route_score"] > rows["refusal"]["route_score"]
    assert comparison["winners"]["lowest_empty_text"] == "healthy"
    assert comparison["winners"]["lowest_refusal"] == "healthy"


def test_api_llm_runtime_runs_prompt_suite_and_writes_jsonl(tmp_path) -> None:
    runtime = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="suite-provider",
        model="suite-model",
        create_session=False,
    )
    calls: list[str] = []

    def fake_api(prompt: str, *, suffix: str) -> dict[str, object]:
        calls.append(prompt)
        return {
            "model": "suite-model",
            "output_text": f"{prompt} {suffix}",
            "status": "completed",
            "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
        }

    path = tmp_path / "suite.jsonl"
    result = runtime.run_prompts(
        ["first route", "second route"],
        fake_api,
        suffix="entered Z-space.",
        jsonl_out=path,
    )

    assert calls == ["first route", "second route"]
    assert result["kind"] == "spiraltorch.api_llm_prompt_suite"
    assert result["count"] == 2
    assert result["runtime_trace_count"] == 2
    assert result["provider"] == "suite-provider"
    assert result["model"] == "suite-model"
    assert result["jsonl"] == str(path)
    assert result["summary"]["count"] == 2
    assert len(result["traces"]) == 2
    assert result["traces"][0]["prompt"] == "first route"

    events = st.load_api_llm_trace_events(path)
    assert [event["prompt"] for event in events] == ["first route", "second route"]
    summary = st.summarize_api_llm_trace_events(path)
    assert summary["count"] == 2
    assert summary["models"] == {"suite-model": 2}
    assert summary["total_tokens"] == 14.0


def test_run_api_llm_prompt_suite_creates_runtime(tmp_path) -> None:
    calls: list[tuple[str, float]] = []

    def fake_api(prompt: str, *, temperature: float) -> dict[str, object]:
        calls.append((prompt, temperature))
        return {
            "model": "top-level-suite",
            "output_text": "Top-level prompt suite entered Z-space.",
            "usage": {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11},
        }

    path = tmp_path / "top-level-suite.jsonl"
    result = st.run_api_llm_prompt_suite(
        ["route the API model"],
        fake_api,
        z_state=[0.2, -0.1, 0.4, 0.05],
        provider="suite-provider",
        model="top-level-suite",
        create_session=False,
        jsonl_out=path,
        temperature=0.2,
    )

    assert calls == [("route the API model", 0.2)]
    assert result["count"] == 1
    assert result["runtime_trace_count"] == 1
    assert result["requested_backend"] == "auto"
    assert result["device_preflight"] is None
    assert result["summary"]["models"] == {"top-level-suite": 1}
    assert result["jsonl"] == str(path)


def test_matrix_reuses_single_pass_adapter_and_respects_route_overrides():
    calls = []

    def send(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return {"output_text": "ok", "status": "completed"}

    st.run_api_llm_prompt_suite_matrix(
        ["test"], {"a": send, "b": send, "c": send},
        z_state=[0.2, -0.1, 0.4, 0.05], create_session=False,
        runtime_adapter=iter([{"request": {"temperature": 0, "limit": 1}}]),
        request_kwargs={"c": {"temperature": 0.5}}, limit=3,
    )
    assert calls == [("test", {"temperature": t, "limit": 3}) for t in (0, 0, 0.5)]


def test_matrix_reuses_nested_single_pass_context():
    sent = []

    def send(prompt):
        sent.append(prompt)
        return {"output_text": "ok", "status": "completed"}

    st.run_api_llm_prompt_suite_matrix(
        ["test"], {"a": send, "b": send},
        z_state=[0.2, -0.1, 0.4, 0.05], create_session=False,
        context_partials=iter([{"speed": 0.5, "gradient": iter([1, 2, 3, 4])}]),
        context_prompt=True,
    )
    assert len(sent) == 2 and sent[0] == sent[1] and sent[0] != "test"


def test_run_api_llm_prompt_suite_matrix_compares_providers(tmp_path) -> None:
    calls: list[tuple[str, str, str]] = []

    def fast_api(prompt: str, *, suffix: str) -> dict[str, object]:
        calls.append(("fast api", prompt, suffix))
        return {
            "model": "fast-model",
            "output_text": f"Fast bipolar route {suffix}",
            "status": "completed",
            "usage": {"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9},
        }

    def deep_api(prompt: str, *, suffix: str) -> dict[str, object]:
        calls.append(("deep/api", prompt, suffix))
        return {
            "model": "deep-model",
            "content": [
                {
                    "type": "text",
                    "text": f"Deep bipolar route with more generated tokens {suffix}",
                }
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 12, "output_tokens": 24},
        }

    result = st.run_api_llm_prompt_suite_matrix(
        ["first bipolar prompt", "second bipolar prompt"],
        {"fast api": fast_api, "deep/api": deep_api},
        z_state=[0.2, -0.1, 0.4, 0.05],
        providers={"fast api": "openai", "deep/api": "anthropic"},
        models={"fast api": "fast-model", "deep/api": "deep-model"},
        create_session=False,
        jsonl_dir=tmp_path,
        request_kwargs={
            "fast api": {"suffix": "entered fast Z-space."},
            "deep/api": {"suffix": "entered deep Z-space."},
        },
        near_best_tolerance=0.05,
        suffix="entered shared Z-space.",
    )

    assert calls == [
        ("fast api", "first bipolar prompt", "entered fast Z-space."),
        ("fast api", "second bipolar prompt", "entered fast Z-space."),
        ("deep/api", "first bipolar prompt", "entered deep Z-space."),
        ("deep/api", "second bipolar prompt", "entered deep Z-space."),
    ]
    assert result["kind"] == "spiraltorch.api_llm_prompt_suite_matrix"
    assert result["count"] == 2
    assert result["prompt_count"] == 2
    assert result["labels"] == ["fast api", "deep/api"]
    assert set(result["suites"]) == {"fast api", "deep/api"}
    assert result["suites"]["fast api"]["summary"]["models"] == {"fast-model": 2}
    assert result["suites"]["deep/api"]["summary"]["models"] == {"deep-model": 2}
    assert set(result["trace_paths"]) == {"fast api", "deep/api"}
    assert result["trace_paths"]["fast api"].endswith("00-fast-api.jsonl")
    assert result["trace_paths"]["deep/api"].endswith("01-deep-api.jsonl")

    comparison = result["comparison"]
    assert comparison["kind"] == "spiraltorch.api_llm_trace_comparison"
    assert comparison["count"] == 2
    assert comparison["near_best_tolerance"] == 0.05
    assert {row["label"] for row in comparison["runs"]} == {"fast api", "deep/api"}
    assert comparison["winners"]["lowest_total_tokens"] == "fast api"


def test_run_api_llm_topos_sweep_compares_runtime_routes(tmp_path) -> None:
    calls: list[tuple[str, dict[str, object]]] = []
    report_path = tmp_path / "topos-sweep-report.json"

    def fake_api(prompt: str, **request_kwargs: object) -> dict[str, object]:
        calls.append((prompt, dict(request_kwargs)))
        route_label = "guarded" if "topos:sweep:guarded" in prompt else "open"
        return {
            "model": "topos-sweep-model",
            "output_text": (
                f"{route_label} topos route temperature="
                f"{float(request_kwargs['temperature']):.3f}"
            ),
            "status": "completed",
            "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
        }

    result = st.run_api_llm_topos_sweep(
        ["steer one hosted model through the topos sweep"],
        fake_api,
        z_state=[0.2, -0.1, 0.4, 0.05],
        topos_profiles={
            "open": {
                "porosity": 0.7,
                "max_depth": 10,
                "max_volume": 100,
                "observed_depth": 1,
                "visited_volume": 8,
                "request_options": {
                    "base_temperature": 0.9,
                    "base_top_p": 0.95,
                    "include_penalties": True,
                },
            },
            "guarded": {
                "porosity": 0.02,
                "max_depth": 10,
                "max_volume": 100,
                "observed_depth": 9,
                "visited_volume": 95,
                "request_options": {
                    "base_temperature": 0.9,
                    "base_top_p": 0.95,
                    "include_penalties": True,
                },
            },
        },
        provider="topos-provider",
        model="topos-sweep-model",
        create_session=False,
        jsonl_dir=tmp_path,
        context_prompt=True,
        context_prompt_options={"max_telemetry": 64},
        near_best_tolerance=1.0,
        report_out=report_path,
    )

    assert result["kind"] == "spiraltorch.api_llm_topos_sweep"
    assert result["gradient_dim"] == 4
    assert result["gradient_alignment"] == "strict"
    assert result["labels"] == ["open", "guarded"]
    assert set(result["trace_paths"]) == {"open", "guarded"}
    assert result["trace_paths"]["open"].endswith("00-open.jsonl")
    assert result["trace_paths"]["guarded"].endswith("01-guarded.jsonl")
    assert len(calls) == 2
    assert "origin=topos:sweep:open" in calls[0][0]
    assert "origin=topos:sweep:guarded" in calls[1][0]

    open_request = result["adapters"]["open"]["request"]
    guarded_request = result["adapters"]["guarded"]["request"]
    assert calls[0][1]["temperature"] == pytest.approx(open_request["temperature"])
    assert calls[1][1]["temperature"] == pytest.approx(guarded_request["temperature"])
    assert "frequency_penalty" in calls[0][1]
    assert "presence_penalty" in calls[1][1]
    assert open_request["temperature"] != pytest.approx(guarded_request["temperature"])

    for label in ("open", "guarded"):
        assert len(result["adapters"][label]["context_partial"]["metrics"]["gradient"]) == 4
        route = result["adapters"][label]["runtime_route"]
        telemetry = result["suites"][label]["traces"][0]["inference"]["telemetry"][
            "payload"
        ]
        assert telemetry["topos.runtime_route.score"] == pytest.approx(route["score"])
        assert telemetry[
            f"topos.runtime_route.scores.{route['score_key']}"
        ] == pytest.approx(route["score"])

    comparison = result["comparison"]
    assert comparison["kind"] == "spiraltorch.api_llm_trace_comparison"
    assert comparison["count"] == 2
    assert comparison["topos_context"]["observed_run_rate"] == pytest.approx(1.0)
    assert result["report_path"] == str(report_path)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["kind"] == "spiraltorch.api_llm_topos_sweep_report"
    assert report["route_count"] == 2
    assert report["mode_counts"] == {"exploratory": 1, "guarded": 1}
    assert report["adapter_winners"]["highest_guard_score"] == "guarded"
    assert report["adapter_winners"]["highest_request_temperature"] == "open"
    assert report["response_sample_count"] == 2
    samples = {row["label"]: row for row in report["response_samples"]}
    assert "open topos route temperature=" in samples["open"]["text_preview"]
    assert "guarded topos route temperature=" in samples["guarded"]["text_preview"]
    assert samples["open"]["topos_openness"] == pytest.approx(
        result["adapters"]["open"]["signal"]["openness"]
    )
    assert samples["guarded"]["topos_closure_pressure"] == pytest.approx(
        result["adapters"]["guarded"]["signal"]["closure_pressure"]
    )
    assert report["response_winners"]["highest_topos_runtime_route_score"] == "open"
    assert report["response_winners"]["lowest_topos_closure_pressure"] == "open"
    assert report["response_winners"]["highest_topos_context_weight"] == "guarded"
    assert len(report["response_route_rows"]) == 2
    route_rows = {row["label"]: row for row in report["response_route_rows"]}
    assert route_rows["open"]["count"] == 1
    assert route_rows["guarded"]["completion_rate"] == pytest.approx(1.0)
    assert route_rows["open"]["topos_openness"]["mean"] == pytest.approx(
        result["adapters"]["open"]["signal"]["openness"]
    )
    assert report["response_pair_count"] == 1
    pair = report["response_pair_rows"][0]
    assert pair["pair"] == "open->guarded"
    assert pair["prompt_index"] == 0
    assert pair["text_overlap"] > 0.0
    assert pair["right_minus_left_topos_closure_pressure"] == pytest.approx(
        result["adapters"]["guarded"]["signal"]["closure_pressure"]
        - result["adapters"]["open"]["signal"]["closure_pressure"]
    )
    rows = {row["label"]: row for row in report["adapter_rows"]}
    assert rows["open"]["mode"] == "exploratory"
    assert rows["guarded"]["mode"] == "guarded"
    assert rows["open"]["request_temperature"] == pytest.approx(
        open_request["temperature"]
    )
    assert set(report["selection_profiles"]) == {
        "balanced",
        "quality",
        "grounded",
        "efficiency",
        "latency",
    }
    assert len(report["selection_rows"]) == 2
    selection_rows = {row["label"]: row for row in report["selection_rows"]}
    assert set(selection_rows) == {"open", "guarded"}
    assert report["selection_profiles"]["balanced"]["label"] in result["labels"]
    assert report["selection_profiles"]["quality"]["score"] > 0.0
    assert 0.0 <= selection_rows["open"]["selection_scores"]["balanced"] <= 1.0
    assert 0.0 <= selection_rows["guarded"]["selection_scores"]["grounded"] <= 1.0
    assert report["selection_semantics"] == {
        "kind": "spiraltorch.topos_route_policy",
        "contract_version": "spiraltorch.topos_route_policy.v2",
        "semantic_owner": "st-core::runtime::topos_route_policy",
        "semantic_backend": "rust",
        "row_count": 2,
        "active_row_count": 2,
        "score_formula_version": "spiraltorch.topos_route_policy.score.v2",
        "score_formula": (
            "raw=clamp(weighted_mean(profile_metric_or_0.5)+0.08*"
            "(0.5-incomplete_or_0.5),0,1);confidence=n/(n+1);score=0.5+"
            "confidence*(raw-0.5);count=0_inactive"
        ),
        "score_prior_mean": 0.5,
        "score_prior_strength": 1.0,
    }
    assert any("multiple runtime modes" in item for item in report["recommendations"])

    report_from_memory = st.api_llm_topos_sweep_report(result)
    assert report_from_memory["adapter_winners"] == report["adapter_winners"]
    assert report_from_memory["selection_profiles"] == report["selection_profiles"]
    report_comparison = st.compare_api_llm_topos_sweep_reports({"demo": report_path})
    assert report_comparison["kind"] == "spiraltorch.api_llm_topos_sweep_report_comparison"
    assert report_comparison["rows"][0]["label"] == "demo"
    assert report_comparison["rows"][0]["mode_count"] == 2
    assert report_comparison["rows"][0]["response_sample_count"] == 2
    assert report_comparison["rows"][0]["response_pair_count"] == 1
    assert (
        report_comparison["rows"][0]["selection_profile_winners"]["balanced"]
        in result["labels"]
    )
    assert report_comparison["rows"][0]["selection_balanced_score"] > 0.0
    assert report_comparison["rows"][0]["response_text_overlap_mean"] > 0.0
    assert report_comparison["rows"][0]["best_response_text_quality_score"] > 0.0
    assert report_comparison["winners"]["widest_temperature_range"] == "demo"
    assert report_comparison["winners"]["highest_response_text_overlap"] == "demo"
    assert report_comparison["winners"]["highest_response_text_quality_score"] == "demo"
    assert report_comparison["winners"]["highest_response_completion_rate"] == "demo"
    assert report_comparison["winners"]["highest_selection_balanced_score"] == "demo"
    assert report_comparison["winners"]["highest_selection_grounded_score"] == "demo"


def test_topos_sweep_route_rewards_train_stagent_policy() -> None:
    report = {
        "kind": "spiraltorch.api_llm_topos_sweep_report",
        "selection_rows": [
            {
                "label": "open",
                "count": 2,
                "trace_route_score": 0.4,
                "response_text_quality_score": 0.7,
                "response_completion_rate": 1.0,
                "response_incomplete_rate": 0.0,
                "adapter_runtime_route_score": 0.5,
                "selection_scores": {"balanced": 0.42, "grounded": 0.33},
            },
            {
                "label": "guarded",
                "count": 2,
                "trace_route_score": 0.8,
                "response_text_quality_score": 0.9,
                "response_completion_rate": 1.0,
                "response_incomplete_rate": 0.0,
                "adapter_runtime_route_score": 0.85,
                "selection_scores": {"balanced": 0.73, "grounded": 0.91},
            },
        ],
    }

    rewards = st.api_llm_topos_sweep_route_rewards(report, profile="grounded")
    assert [row["label"] for row in rewards] == ["open", "guarded"]
    assert rewards[0]["reward"] == pytest.approx(0.5933333333333334)
    assert rewards[1]["reward"] == pytest.approx(0.6266666666666667)
    assert rewards[0]["score_evidence"]["sample_confidence"] == pytest.approx(2 / 3)
    assert rewards[0]["source_row"]["label"] == "open"

    agent = _FakeToposRouteAgent(action_dim=len(rewards))
    policy = st.train_stagent_topos_route_policy(
        report,
        agent,
        profile="grounded",
        episodes=4,
        selection_epsilon=0.0,
        max_update_events=3,
    )

    assert policy["kind"] == "spiraltorch.api_llm_topos_sweep_stagent_route_policy"
    assert policy["selected_label"] == "guarded"
    assert policy["selected_reward"] == pytest.approx(0.6266666666666667)
    assert policy["selection_trace"]["action"] == 1
    assert policy["policy_after"]["q_values"][1] > policy["policy_after"]["q_values"][0]
    assert policy["update_count"] == 8
    assert len(policy["update_events"]) == 3
    assert policy["truncated_update_events"] is True
    assert agent.epsilon == pytest.approx(0.0)


def test_topos_route_policy_is_owned_by_rust_and_rejects_unknown_profiles() -> None:
    report = {
        "kind": "spiraltorch.api_llm_topos_sweep_report",
        "selection_rows": [
            {
                "label": "guarded",
                "count": 1,
                "trace_route_score": 0.8,
                "selection_scores": {"balanced": 0.7},
            }
        ],
    }

    rewards = st.api_llm_topos_sweep_route_rewards(report)
    assert rewards[0]["profile"] == "balanced"
    normalized = st.api_llm_topos_sweep_route_rewards(report, profile=" Grounded ")
    assert normalized[0]["profile"] == "grounded"
    assert normalized[0]["reward"] == pytest.approx(0.5)
    assert normalized[0]["reward"] != pytest.approx(0.7)
    assert normalized[0]["score_evidence"]["evidence_coverage"] == pytest.approx(0.0)
    assert (
        st.api_llm_topos_sweep_route_rewards(
            {
                "selection_rows": [
                    {
                        "label": "unobserved",
                        "count": 0,
                        "selection_scores": {"balanced": 1.0},
                    }
                ]
            }
        )
        == []
    )
    with pytest.raises(ValueError, match="unknown route-policy profile 'commander'"):
        st.api_llm_topos_sweep_route_rewards(report, profile="commander")


def test_topos_route_policy_requires_the_native_semantic_core(monkeypatch) -> None:
    monkeypatch.setattr(st, "_rs", None)
    report = {
        "kind": "spiraltorch.api_llm_topos_sweep_report",
        "selection_rows": [{"label": "guarded", "count": 1}],
    }

    with pytest.raises(RuntimeError, match="require the compiled Rust core"):
        st.api_llm_topos_sweep_route_rewards(report)


def test_topos_route_policy_rejects_native_formula_drift(monkeypatch) -> None:
    class _DriftedCore:
        @staticmethod
        def _topos_route_policy_rewards(_request):
            return {
                "kind": "spiraltorch.topos_route_rewards",
                "contract_version": "spiraltorch.topos_route_policy.v2",
                "semantic_owner": "st-core::runtime::topos_route_policy",
                "semantic_backend": "rust",
                "score_formula_version": "spiraltorch.topos_route_policy.score.v1",
                "reward_count": 0,
                "rewards": [],
            }

    monkeypatch.setattr(st, "_rs", _DriftedCore())
    with pytest.raises(RuntimeError, match="untrusted contract"):
        st.api_llm_topos_sweep_route_rewards({"selection_rows": []})


def test_topos_route_policy_selection_resolves_label_before_action_index() -> None:
    rewards = st.api_llm_topos_sweep_route_rewards(
        {
            "selection_rows": [
                {"label": "open", "count": 1, "trace_route_score": 0.2},
                {"label": "guarded", "count": 1, "trace_route_score": 0.8},
            ]
        }
    )
    policy = {
        "selected_index": 0,
        "selected_label": "guarded",
        "route_rewards": rewards,
    }

    selection = st.api_llm_topos_route_policy_selection(policy)
    assert selection["selected_label"] == "guarded"
    assert selection["selected_index"] == 1
    assert selection["route_reward"]["reward"] == pytest.approx(rewards[1]["reward"])
    assert selection["resolution_semantics"]["resolution"] == "label"
    with pytest.raises(ValueError, match="is not present in the reward set"):
        st.api_llm_topos_route_policy_selection(
            {
                **policy,
                "selected_label": "stale-route",
            }
        )


def test_topos_route_policy_selection_rejects_reward_identity_drift() -> None:
    rewards = st.api_llm_topos_sweep_route_rewards(
        {"selection_rows": [{"label": "guarded", "count": 1}]}
    )
    rewards[0]["index"] = 1
    policy = {
        "selected_index": 0,
        "route_rewards": rewards,
    }

    with pytest.raises(ValueError, match="declares index 1; expected 0"):
        st.api_llm_topos_route_policy_selection(policy)


def test_topos_route_policy_selection_explains_legacy_reward_migration() -> None:
    policy = {
        "selected_index": 0,
        "selected_label": "guarded",
        "route_rewards": [
            {
                "index": 0,
                "label": "guarded",
                "profile": "grounded",
                "reward": 0.8,
                "count": 1,
            }
        ],
    }

    with pytest.raises(ValueError, match="missing the v2 source-row/score-evidence witness"):
        st.api_llm_topos_route_policy_selection(policy)


def test_topos_route_policy_wire_integers_are_target_independent() -> None:
    report = {
        "kind": "spiraltorch.api_llm_topos_sweep_report",
        "selection_rows": [
            {"label": "wide", "count": 2**32, "trace_route_score": 0.8},
        ],
    }

    with pytest.raises(ValueError, match="expected u32"):
        st.api_llm_topos_sweep_route_rewards(report)


@pytest.mark.parametrize("selected_index", [0.5, -1, 2**32, True, "0"])
def test_topos_route_policy_selection_leaves_index_validation_to_rust(
    selected_index: object,
) -> None:
    rewards = st.api_llm_topos_sweep_route_rewards(
        {"selection_rows": [{"label": "guarded", "count": 1}]}
    )
    policy = {
        "selected_index": selected_index,
        "selected_label": "guarded",
        "route_rewards": rewards,
    }

    with pytest.raises(ValueError, match="expected u32"):
        st.api_llm_topos_route_policy_selection(policy)


def test_topos_route_policy_selection_rebuilds_selected_adapter() -> None:
    report = {
        "kind": "spiraltorch.api_llm_topos_sweep_report",
        "selection_rows": [
            {
                "label": "open",
                "count": 1,
                "trace_route_score": 0.4,
                "response_text_quality_score": 0.2,
                "response_completion_rate": 1.0,
            },
            {
                "label": " guarded ",
                "count": 1,
                "trace_route_score": 0.8,
                "response_text_quality_score": 0.9,
                "response_completion_rate": 1.0,
            },
        ],
        "adapter_rows": [
            {"label": "open", "mode": "exploratory", "request_temperature": 0.9},
            {"label": " guarded ", "mode": "guarded", "request_temperature": 0.4},
        ],
        "response_route_rows": [
            {"label": "open", "completion_rate": 1.0},
            {"label": " guarded ", "completion_rate": 1.0},
        ],
    }
    agent = _FakeToposRouteAgent(action_dim=2)
    policy = st.train_stagent_topos_route_policy(
        report,
        agent,
        profile="grounded",
        episodes=3,
    )

    selection = st.api_llm_topos_route_policy_selection(
        policy,
        report=report,
        topos_profiles={
            "open": {
                "porosity": 0.7,
                "max_depth": 10,
                "max_volume": 100,
                "observed_depth": 1,
                "visited_volume": 8,
            },
            " guarded ": {
                "porosity": 0.02,
                "max_depth": 10,
                "max_volume": 100,
                "observed_depth": 9,
                "visited_volume": 95,
            },
        },
        request_options={
            "base_temperature": 0.9,
            "base_top_p": 0.95,
            "include_penalties": True,
        },
    )

    assert selection["kind"] == "spiraltorch.api_llm_topos_route_policy_selection"
    assert selection["selected_label"] == " guarded "
    assert selection["selected_reward"] == pytest.approx(0.575)
    assert selection["route_reward"]["label"] == " guarded "
    assert selection["selection_row"]["trace_route_score"] == pytest.approx(0.8)
    assert selection["adapter_row"]["mode"] == "guarded"
    assert selection["response_route_row"]["completion_rate"] == pytest.approx(1.0)
    assert selection["has_adapter"] is True
    assert selection["has_request"] is True
    assert "temperature" in selection["request"]
    assert "top_p" in selection["request"]
    assert selection["runtime_route"]["mode"] == "guarded"


def test_topos_route_policy_selection_can_use_report_rows_without_profiles() -> None:
    report = {
        "kind": "spiraltorch.api_llm_topos_sweep_report",
        "selection_rows": [
            {"label": "open", "count": 1, "trace_route_score": 0.2},
            {"label": "guarded", "count": 1, "trace_route_score": 0.8},
        ],
        "adapter_rows": [{"label": "guarded", "mode": "guarded"}],
    }
    rewards = st.api_llm_topos_sweep_route_rewards(report)
    policy = {
        "kind": "spiraltorch.api_llm_topos_sweep_stagent_route_policy",
        "profile": "balanced",
        "selected_index": 1,
        "selected_label": "guarded",
        "selected_reward": 0.99,
        "selection_trace": {"action": 1, "q_values": [0.2, 0.8]},
        "route_rewards": rewards,
    }

    selection = st.api_llm_topos_route_policy_selection(policy, report=report)

    assert selection["selected_label"] == "guarded"
    assert selection["route_reward"]["reward"] == pytest.approx(rewards[1]["reward"])
    assert selection["selected_reward"] != pytest.approx(0.99)
    assert selection["adapter_row"]["mode"] == "guarded"
    assert selection["adapter"] is None
    assert selection["request"] == {}
    assert selection["has_adapter"] is False


def test_topos_sweep_route_policy_rejects_agent_action_mismatch() -> None:
    report = {
        "kind": "spiraltorch.api_llm_topos_sweep_report",
        "selection_rows": [
            {"label": "open", "count": 1, "trace_route_score": 0.4},
            {"label": "guarded", "count": 1, "trace_route_score": 0.7},
        ],
    }
    agent = _FakeToposRouteAgent(action_dim=3)

    with pytest.raises(ValueError, match="agent action dimension"):
        st.train_stagent_topos_route_policy(report, agent)


def test_topos_sweep_route_policy_can_derive_trace_from_policy_report() -> None:
    report = {
        "kind": "spiraltorch.api_llm_topos_sweep_report",
        "selection_rows": [
            {"label": "open", "count": 1, "trace_route_score": 0.2},
            {"label": "guarded", "count": 1, "trace_route_score": 0.8},
        ],
    }
    agent = _FakeToposRoutePolicyOnlyAgent(action_dim=2)

    policy = st.train_stagent_topos_route_policy(report, agent, episodes=2)

    assert policy["selected_label"] == "guarded"
    assert policy["selection_trace"]["source"] == "policy_report"
    assert policy["selection_trace"]["greedy_action"] == 1


def test_topos_sweep_route_policy_leaves_agent_action_validation_to_rust() -> None:
    report = {
        "selection_rows": [
            {"label": "open", "count": 1, "trace_route_score": 0.2},
            {"label": "guarded", "count": 1, "trace_route_score": 0.8},
        ]
    }
    agent = _FakeToposRouteAgent(action_dim=2)
    agent.select_action_trace = lambda _state: {"action": 0.5}  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="expected u32"):
        st.train_stagent_topos_route_policy(report, agent)


@pytest.mark.parametrize("labels", [None, ["same", "same"], ["first", "second"]])
def test_matrix_reports_keep_each_input_even_if_display_labels_collide(tmp_path, labels):
    paths = []
    for name, a, b in [("early", 0.875, 0.25), ("late", 0.5, 0.75)]:
        path = tmp_path / f"{name}.json"
        runs = [
            {"label": "A", "count": 4, "route_score": a},
            {"label": "B", "count": 4, "route_score": b},
        ]
        path.write_text(json.dumps({"comparison": {
            "runs": runs, "winners": {"best_score": "A" if a > b else "B"},
        }}), encoding="utf-8")
        paths.append(path)

    for entries in (paths, paths[::-1]):
        comparison = st.compare_api_llm_matrix_reports(entries, labels=labels)
        first, second = comparison["routes"]
        assert (first["label"], second["label"]) == ("A", "B")
        assert first["route_score_mean"] == 0.6875
        assert second["route_score_mean"] == 0.5
        assert first["appearances"] == second["appearances"] == 2
        assert first["best_score_wins"] == second["best_score_wins"] == 1
        assert comparison["recommendations"][0].startswith("prefer A ")


def test_compare_api_llm_matrix_reports_tracks_stable_profile_winners(tmp_path) -> None:
    def write_report(
        name: str,
        compact_score: float,
        expanded_score: float,
        *,
        wasm_loss: float,
        wasm_stability: float,
        webgpu_ready: bool,
    ) -> str:
        report = {
            "kind": "spiraltorch.api_llm_live_provider_matrix",
            "created_at": f"2026-07-06T00:00:0{len(name)}Z",
            "prompt_count": 24,
            "route_count": 2,
            "near_best_tolerance": 0.02,
            "skipped": {},
            "client_errors": [],
            "comparison": {
                "winners": {
                    "best_score": "openai-compact",
                    "highest_quality": "openai-expanded",
                    "highest_text_quality": "openai-expanded",
                    "highest_efficiency": "openai-compact",
                    "lowest_latency": "openai-compact",
                    "lowest_total_tokens": "openai-compact",
                },
                "selection_profiles": {
                    "balanced": {
                        "label": "openai-compact",
                        "score": compact_score,
                    },
                    "quality": {
                        "label": "openai-expanded",
                        "score": expanded_score,
                    },
                    "grounded": {
                        "label": "openai-expanded",
                        "score": expanded_score - 0.02,
                    },
                    "efficiency": {
                        "label": "openai-compact",
                        "score": compact_score - 0.05,
                    },
                    "latency": {
                        "label": "openai-compact",
                        "score": compact_score - 0.03,
                    },
                },
                "near_best": [{"label": "openai-compact"}, {"label": "openai-expanded"}],
                "runs": [
                    {
                        "label": "openai-compact",
                        "count": 24,
                        "route_score": compact_score,
                        "quality_score": 0.91,
                        "text_quality_score": 0.68,
                        "efficiency_score": 0.58,
                        "completion_rate": 1.0,
                        "latency_ms_mean": 2400.0,
                        "total_tokens": 4800.0,
                        "empty_text_rate": 0.0,
                        "refusal_rate": 0.0,
                    },
                    {
                        "label": "openai-expanded",
                        "count": 24,
                        "route_score": expanded_score,
                        "quality_score": 0.90,
                        "text_quality_score": 0.74,
                        "efficiency_score": 0.55,
                        "completion_rate": 1.0,
                        "latency_ms_mean": 3200.0,
                        "total_tokens": 5200.0,
                        "empty_text_rate": 0.0,
                        "refusal_rate": 0.0,
                    },
                ],
            },
            "wasm_context": {
                "report_count": 1,
                "context_origins": ["wasm:canvas"],
                "reports": [
                    {
                        "label": f"{name}-canvas",
                        "family": "canvas",
                        "loss": wasm_loss,
                        "stability": wasm_stability,
                        "webgpu_device_ready": webgpu_ready,
                    }
                ],
                "comparison": {
                    "families": {"canvas": 1},
                    "best_loss": {
                        "label": f"{name}-canvas",
                        "family": "canvas",
                        "loss": wasm_loss,
                        "stability": wasm_stability,
                    },
                    "best_stability": {
                        "label": f"{name}-canvas",
                        "family": "canvas",
                        "loss": wasm_loss,
                        "stability": wasm_stability,
                    },
                },
            },
        }
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        return str(path)

    first = write_report(
        "first",
        0.83,
        0.82,
        wasm_loss=0.05,
        wasm_stability=0.86,
        webgpu_ready=True,
    )
    second = write_report(
        "second",
        0.84,
        0.81,
        wasm_loss=0.02,
        wasm_stability=0.91,
        webgpu_ready=False,
    )

    comparison = st.compare_api_llm_matrix_reports(
        {"first": first, "second": second}
    )
    routes = {row["label"]: row for row in comparison["routes"]}

    assert comparison["kind"] == "spiraltorch.api_llm_matrix_report_comparison"
    assert comparison["count"] == 2
    assert comparison["profile_winners"]["balanced"][0]["label"] == "openai-compact"
    assert comparison["profile_winners"]["balanced"][0]["win_rate"] == 1.0
    assert comparison["profile_winners"]["quality"][0]["label"] == "openai-expanded"
    assert comparison["wasm_context"]["observed_reports"] == 2
    assert comparison["wasm_context"]["total_wasm_report_count"] == 2
    assert comparison["wasm_context"]["families"] == {"canvas": 2}
    assert comparison["wasm_context"]["context_origins"] == {"wasm:canvas": 2}
    assert comparison["wasm_context"]["lowest_best_loss"] == "second"
    assert comparison["wasm_context"]["highest_best_stability"] == "second"
    assert comparison["wasm_context"]["highest_webgpu_device_ready"] == "first"
    consistency = comparison["wasm_context"]["consistency"]
    assert consistency["status"] == "varied_selected_reports"
    assert consistency["consistent_families"] is True
    assert consistency["consistent_context_origins"] is True
    assert consistency["consistent_report_count"] is True
    assert consistency["best_loss"]["range"] == pytest.approx(0.03)
    report_rows = {row["label"]: row for row in comparison["reports"]}
    assert report_rows["second"]["wasm_best_loss"] == pytest.approx(0.02)
    assert report_rows["first"]["wasm_webgpu_device_ready_rate"] == pytest.approx(1.0)
    assert report_rows["second"]["wasm_webgpu_device_ready_rate"] == pytest.approx(0.0)
    assert routes["openai-compact"]["best_score_wins"] == 2
    assert routes["openai-compact"]["profile_wins"]["latency"] == 2
    assert routes["openai-expanded"]["profile_wins"]["grounded"] == 2
    assert routes["openai-compact"]["route_score_mean"] > routes["openai-expanded"][
        "route_score_mean"
    ]
    assert "balanced profile is stable on openai-compact" in " ".join(
        comparison["recommendations"]
    )
    assert "lowest selected WASM report loss" in " ".join(
        comparison["recommendations"]
    )
    assert "selected WASM report variation" in " ".join(
        comparison["recommendations"]
    )


def test_compare_api_llm_matrix_reports_flags_mixed_wasm_context(tmp_path) -> None:
    def write_report(name: str, *, family: str, origin: str) -> str:
        report = {
            "kind": "spiraltorch.api_llm_live_provider_matrix",
            "prompt_count": 1,
            "route_count": 0,
            "wasm_context": {
                "report_count": 1,
                "context_origins": [origin],
                "reports": [
                    {
                        "label": f"{name}-{family}",
                        "family": family,
                        "loss": 0.05,
                        "stability": 0.8,
                        "webgpu_device_ready": True,
                    }
                ],
                "comparison": {
                    "families": {family: 1},
                    "best_loss": {
                        "label": f"{name}-{family}",
                        "family": family,
                        "loss": 0.05,
                        "stability": 0.8,
                    },
                    "best_stability": {
                        "label": f"{name}-{family}",
                        "family": family,
                        "loss": 0.05,
                        "stability": 0.8,
                    },
                },
            },
        }
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        return str(path)

    comparison = st.compare_api_llm_matrix_reports(
        {
            "canvas-report": write_report(
                "canvas-report",
                family="canvas",
                origin="wasm:canvas",
            ),
            "mellin-report": write_report(
                "mellin-report",
                family="mellin",
                origin="wasm:mellin",
            ),
        }
    )
    consistency = comparison["wasm_context"]["consistency"]

    assert comparison["wasm_context"]["observed_reports"] == 2
    assert comparison["wasm_context"]["families"] == {"canvas": 1, "mellin": 1}
    assert consistency["status"] == "mixed_context"
    assert consistency["consistent_families"] is False
    assert consistency["consistent_context_origins"] is False
    assert "audit mixed WASM context" in " ".join(comparison["recommendations"])


def test_compare_api_llm_trace_runs_ranks_compact_artifacts(tmp_path) -> None:
    fast = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        model="fast-model",
        create_session=False,
    )
    fast.record_response(
        _chat_response(),
        prompt="fast route",
        model="fast-model",
        latency_ms=50.0,
    )
    fast_path = tmp_path / "fast.jsonl"
    fast.write_jsonl(fast_path)

    slow = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        model="slow-model",
        create_session=False,
    )
    slow.record_response(
        {
            "model": "slow-model",
            "output_text": "A slower API model response with more generated text.",
            "status": "completed",
            "usage": {"input_tokens": 64, "output_tokens": 96, "total_tokens": 160},
        },
        prompt="slow route",
        latency_ms=2500.0,
    )
    slow_path = tmp_path / "slow.jsonl"
    slow.write_jsonl(slow_path)

    comparison = st.compare_api_llm_trace_runs({"fast": fast_path, "slow": slow_path})

    assert comparison["kind"] == "spiraltorch.api_llm_trace_comparison"
    assert comparison["count"] == 2
    assert comparison["runs"][0]["label"] == "fast"
    assert comparison["winners"]["best_score"] == "fast"
    assert comparison["winners"]["lowest_latency"] == "fast"
    assert comparison["winners"]["lowest_total_tokens"] == "fast"
    assert comparison["runs"][0]["route_score"] > comparison["runs"][1]["route_score"]
    assert comparison["recommendations"] == [
        "prefer fast for the highest aggregate API LLM route score"
    ]


def test_compare_api_llm_trace_runs_exposes_route_tradeoffs(tmp_path) -> None:
    compact = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        model="compact-model",
        create_session=False,
    )
    compact.record_response(
        {
            "model": "compact-model",
            "output_text": "Compact route entered Z-space.",
            "status": "completed",
            "usage": {"prompt_tokens": 8, "completion_tokens": 8, "total_tokens": 16},
        },
        prompt="compact route",
        latency_ms=100.0,
    )
    compact_path = tmp_path / "compact.jsonl"
    compact.write_jsonl(compact_path)

    expanded = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        model="expanded-model",
        create_session=False,
    )
    expanded.record_response(
        {
            "model": "expanded-model",
            "output_text": (
                "Expanded route entered Z-space with additional context for a "
                "near-best tradeoff comparison."
            ),
            "status": "completed",
            "usage": {"prompt_tokens": 8, "completion_tokens": 18, "total_tokens": 26},
        },
        prompt="expanded route",
        latency_ms=180.0,
    )
    expanded_path = tmp_path / "expanded.jsonl"
    expanded.write_jsonl(expanded_path)

    comparison = st.compare_api_llm_trace_runs(
        {"compact": compact_path, "expanded": expanded_path},
        near_best_tolerance=0.25,
    )
    rows = {row["label"]: row for row in comparison["runs"]}

    assert comparison["near_best_tolerance"] == 0.25
    assert {row["label"] for row in comparison["near_best"]} == {
        "compact",
        "expanded",
    }
    assert "compare near-best routes within 0.250" in comparison["recommendations"][1]
    assert comparison["winners"]["highest_efficiency"] == "compact"
    assert comparison["winners"]["highest_quality"] in {"compact", "expanded"}
    assert comparison["winners"]["highest_text_quality"] in {"compact", "expanded"}
    assert comparison["selection_profiles"]["balanced"]["label"] in {
        "compact",
        "expanded",
    }
    assert comparison["selection_profiles"]["efficiency"]["label"] == "compact"
    assert comparison["selection_profiles"]["latency"]["label"] == "compact"
    assert 0.0 <= comparison["selection_profiles"]["quality"]["score"] <= 1.0
    assert rows["compact"]["latency_cost"] < rows["expanded"]["latency_cost"]
    assert rows["compact"]["token_cost"] < rows["expanded"]["token_cost"]
    assert rows["compact"]["health_penalty"] == 0.0
    assert "grounded" in rows["expanded"]["selection_scores"]
    assert rows["compact"]["prompt_coverage_mean"] > 0.0
    assert rows["compact"]["text_quality_score"] > 0.0
    assert 0.0 <= rows["expanded"]["quality_score"] <= 1.0
    assert 0.0 <= rows["expanded"]["efficiency_score"] <= 1.0
    assert comparison["selection_semantics"]["semantic_owner"] == (
        "st-core::runtime::api_llm_route_policy"
    )
    assert comparison["selection_semantics"]["semantic_backend"] == "rust"
    assert comparison["selection_semantics"]["score_formula_version"] == (
        "spiraltorch.api_llm_route_policy.score.v1"
    )


def test_api_llm_trace_route_policy_treats_missing_costs_as_unknown(tmp_path) -> None:
    missing_path = tmp_path / "missing.jsonl"
    st.write_api_llm_trace_jsonl(
        [
            {
                "provider": "example",
                "model": "missing-cost-model",
                "prompt": "compare route evidence",
                "text": "Route evidence was compared.",
                "finish_reason": "stop",
            }
        ],
        missing_path,
    )
    observed_path = tmp_path / "observed.jsonl"
    st.write_api_llm_trace_jsonl(
        [
            {
                "provider": "example",
                "model": "observed-cost-model",
                "prompt": "compare route evidence",
                "text": "Route evidence was compared.",
                "finish_reason": "stop",
                "latency_ms": 100.0,
                "usage": {"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9},
            }
        ],
        observed_path,
    )

    comparison = st.compare_api_llm_trace_runs(
        {"missing": missing_path, "observed": observed_path},
        near_best_tolerance=1.0,
    )
    rows = {row["label"]: row for row in comparison["runs"]}

    assert rows["missing"]["latency_ms_mean"] is None
    assert rows["missing"]["total_tokens"] is None
    assert rows["missing"]["latency_cost"] == pytest.approx(0.5)
    assert rows["missing"]["token_cost"] == pytest.approx(0.5)
    assert comparison["winners"]["lowest_latency"] == "observed"
    assert comparison["winners"]["lowest_total_tokens"] == "observed"
    assert "latency_cost" in rows["missing"]["selection_evidence"]["balanced"][
        "missing_metrics"
    ]


def test_api_llm_trace_route_policy_normalizes_token_cost_per_observation(
    tmp_path,
) -> None:
    event = {
        "provider": "example",
        "model": "token-cost-model",
        "prompt": "normalize route cost",
        "text": "Route cost was normalized.",
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9},
    }
    one_path = tmp_path / "one.jsonl"
    st.write_api_llm_trace_jsonl([event], one_path)
    repeated_path = tmp_path / "repeated.jsonl"
    st.write_api_llm_trace_jsonl([event] * 8, repeated_path)

    comparison = st.compare_api_llm_trace_runs(
        {"one": one_path, "repeated": repeated_path},
        near_best_tolerance=1.0,
    )
    rows = {row["label"]: row for row in comparison["runs"]}

    assert rows["one"]["total_tokens"] == pytest.approx(9.0)
    assert rows["repeated"]["total_tokens"] == pytest.approx(72.0)
    assert rows["one"]["token_cost"] == pytest.approx(rows["repeated"]["token_cost"])


def test_api_llm_trace_route_policy_requires_native_semantic_core(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "trace.jsonl"
    st.write_api_llm_trace_jsonl(
        [{"text": "Rust owns route semantics.", "finish_reason": "stop"}],
        path,
    )
    monkeypatch.setattr(st, "_rs", None)

    with pytest.raises(RuntimeError, match="require the compiled Rust core"):
        st.compare_api_llm_trace_runs({"route": path})


def test_api_llm_trace_route_policy_rejects_native_formula_drift(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "trace.jsonl"
    st.write_api_llm_trace_jsonl(
        [{"text": "Rust owns route semantics.", "finish_reason": "stop"}],
        path,
    )

    class _DriftedCore:
        @staticmethod
        def _api_llm_route_policy_evaluate(_request):
            return {
                "kind": "spiraltorch.api_llm_route_policy",
                "contract_version": "spiraltorch.api_llm_route_policy.v1",
                "semantic_owner": "st-core::runtime::api_llm_route_policy",
                "semantic_backend": "rust",
                "score_formula_version": "spiraltorch.api_llm_route_policy.score.v0",
            }

    monkeypatch.setattr(st, "_rs", _DriftedCore())
    with pytest.raises(RuntimeError, match="untrusted contract"):
        st.compare_api_llm_trace_runs({"route": path})


def test_api_llm_trace_route_policy_rejects_incomplete_native_ranking(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "trace.jsonl"
    st.write_api_llm_trace_jsonl(
        [{"text": "Rust owns route semantics.", "finish_reason": "stop"}],
        path,
    )
    native_evaluate = st._rs._api_llm_route_policy_evaluate

    class _IncompleteCore:
        @staticmethod
        def _api_llm_route_policy_evaluate(request):
            payload = dict(native_evaluate(request))
            payload["ranked_labels"] = []
            return payload

    monkeypatch.setattr(st, "_rs", _IncompleteCore())
    with pytest.raises(RuntimeError, match="inconsistent ranking"):
        st.compare_api_llm_trace_runs({"route": path})


def test_api_llm_trace_route_policy_rejects_invalid_near_best_tolerance(
    tmp_path,
) -> None:
    path = tmp_path / "trace.jsonl"
    st.write_api_llm_trace_jsonl(
        [{"text": "Rust owns route semantics.", "finish_reason": "stop"}],
        path,
    )

    with pytest.raises(ValueError, match="near_best_tolerance"):
        st.compare_api_llm_trace_runs({"route": path}, near_best_tolerance=-0.1)


def test_compare_api_llm_trace_runs_surfaces_wasm_context_tradeoffs(tmp_path) -> None:
    low_loss_context = st.api_llm_wasm_context_partials(
        _canvas_wasm_report(last_loss=0.02, stability=0.94),
        gradient_dim=4,
    )
    low_loss = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        model="low-loss-model",
        create_session=False,
    )
    low_loss.run_prompts(
        ["Use browser context."],
        lambda _prompt: {
            "model": "low-loss-model",
            "output_text": "Low loss browser context entered Z-space.",
            "status": "completed",
            "usage": {"prompt_tokens": 8, "completion_tokens": 7, "total_tokens": 15},
        },
        context_partials=low_loss_context,
    )
    low_path = tmp_path / "low-loss.jsonl"
    low_loss.write_jsonl(low_path)

    high_loss_context = st.api_llm_wasm_context_partials(
        _canvas_wasm_report(
            last_loss=0.18,
            stability=0.62,
            webgpu_device_ready=False,
        ),
        gradient_dim=4,
    )
    high_loss = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        model="high-loss-model",
        create_session=False,
    )
    high_loss.run_prompts(
        ["Use browser context."],
        lambda _prompt: {
            "model": "high-loss-model",
            "output_text": "High loss browser context entered Z-space.",
            "status": "completed",
            "usage": {"prompt_tokens": 8, "completion_tokens": 7, "total_tokens": 15},
        },
        context_partials=high_loss_context,
    )
    high_path = tmp_path / "high-loss.jsonl"
    high_loss.write_jsonl(high_path)

    summary = st.summarize_api_llm_trace_events(low_path)
    assert summary["wasm_context"]["observed_count"] == 1
    assert summary["wasm_context"]["families"] == {"canvas": 1}
    assert summary["wasm_context"]["loss"]["mean"] == pytest.approx(0.02)
    assert summary["wasm_context"]["stability_hint"]["mean"] == pytest.approx(0.94)
    assert summary["wasm_context"]["webgpu_device_ready"]["ready_rate"] == pytest.approx(
        1.0
    )

    comparison = st.compare_api_llm_trace_runs(
        {"low-loss": low_path, "high-loss": high_path},
        near_best_tolerance=1.0,
    )
    rows = {row["label"]: row for row in comparison["runs"]}

    assert comparison["wasm_context"]["observed_runs"] == 2
    assert comparison["wasm_context"]["observed_run_rate"] == pytest.approx(1.0)
    assert comparison["wasm_context"]["families"] == {"canvas": 2}
    assert comparison["winners"]["lowest_wasm_loss"] == "low-loss"
    assert comparison["winners"]["highest_wasm_stability_hint"] == "low-loss"
    assert comparison["winners"]["highest_wasm_webgpu_device_ready"] == "low-loss"
    assert rows["low-loss"]["wasm_family"] == "canvas"
    assert rows["low-loss"]["wasm_loss_mean"] == pytest.approx(0.02)
    assert rows["low-loss"]["wasm_webgpu_device_ready_rate"] == pytest.approx(1.0)
    assert rows["high-loss"]["wasm_loss_mean"] == pytest.approx(0.18)
    assert rows["high-loss"]["wasm_webgpu_device_ready_rate"] == pytest.approx(0.0)
    assert any(
        "lowest browser-side WASM context loss" in recommendation
        for recommendation in comparison["recommendations"]
    )


def test_compare_api_llm_trace_runs_flags_prompt_text_quality(tmp_path) -> None:
    aligned = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        model="aligned-model",
        create_session=False,
    )
    aligned.record_response(
        {
            "model": "aligned-model",
            "output_text": "Z-space routing audits latency, tokens, and prompt coverage.",
            "status": "completed",
            "usage": {"prompt_tokens": 8, "completion_tokens": 9, "total_tokens": 17},
        },
        prompt="Audit Z-space routing latency tokens and prompt coverage",
        latency_ms=150.0,
    )
    aligned_path = tmp_path / "aligned.jsonl"
    aligned.write_jsonl(aligned_path)

    off_topic = st.ApiLLMZSpaceRuntime(
        [0.12, -0.04, 0.33, -0.11],
        provider="example",
        model="off-topic-model",
        create_session=False,
    )
    off_topic.record_response(
        {
            "model": "off-topic-model",
            "output_text": "Bananas repeat bananas repeat bananas repeat.",
            "status": "completed",
            "usage": {"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14},
        },
        prompt="Audit Z-space routing latency tokens and prompt coverage",
        latency_ms=120.0,
    )
    off_topic_path = tmp_path / "off-topic.jsonl"
    off_topic.write_jsonl(off_topic_path)

    comparison = st.compare_api_llm_trace_runs(
        {"aligned": aligned_path, "off-topic": off_topic_path},
        near_best_tolerance=1.0,
    )
    rows = {row["label"]: row for row in comparison["runs"]}

    assert comparison["winners"]["highest_text_quality"] == "aligned"
    assert comparison["selection_profiles"]["grounded"]["label"] == "aligned"
    assert rows["aligned"]["prompt_coverage_mean"] > rows["off-topic"]["prompt_coverage_mean"]
    assert rows["aligned"]["text_quality_score"] > rows["off-topic"]["text_quality_score"]
    assert rows["off-topic"]["repetition_rate_mean"] > rows["aligned"]["repetition_rate_mean"]
