# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(
    getattr(st, "_rs", None) is None,
    reason="the choice-orbit contract requires the compiled Rust extension",
)


def runtime():
    return st.ApiLLMZSpaceRuntime([0.3, -0.1, 0.1, 0.3], create_session=False)


def completed(text):
    return {"output_text": text, "status": "completed"}


def test_readout_exports_and_control():
    assert {"choice_orbit_orders", "zspace_choice_orbit", "ApiLLMChoiceOrbit"} <= set(st.__all__)
    rows = [[1, 0, 0], [1, 0, 0], [1, 0, 0]]
    out = st.zspace_choice_orbit(rows)
    assert out["orders"] == st.choice_orbit_orders(3) == [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    assert out["semantic_owner"] == "st-core::inference::choice_orbit"
    assert out["selected"] is None
    assert out["probabilities"] == pytest.approx([1 / 3] * 3)
    assert out["balanced"] and out["logit_gradient"] is None
    assert out["coherence"]["control"]["spectral_pressure"] == pytest.approx(0)
    fixed = st.zspace_choice_orbit(rows, orders=[[0, 1, 2]] * 3)
    assert not fixed["balanced"] and fixed["selected"] == 0
    assert fixed["dispersion"] == 0


def test_native_gradient_is_in_the_original_display_slots():
    rows = [[2.3, -0.8, 0.2], [0.1, 2.0, -0.7]]
    options = dict(orders=[[0, 2, 1], [1, 0, 2]], input_kind="logits")
    result = st.zspace_choice_orbit(rows, **options)
    grad = result["logit_gradient"]
    assert abs(grad[1][2]) > 1e-5
    for v, row in enumerate(grad):
        assert sum(row) == pytest.approx(0, abs=1e-14)
        for i, g in enumerate(row):
            samples = []
            for sign in (-1, 1):
                changed = [list(r) for r in rows]
                changed[v][i] += sign * 1e-5
                samples.append(st.zspace_choice_orbit(changed, **options)["dispersion"])
            assert (samples[1] - samples[0]) / 2e-5 == pytest.approx(g, abs=1e-9)


def test_point_mass_votes_explain_sharpening_with_no_ranking_change():
    out = st.zspace_choice_orbit([[9, 0, 0], [0, 0, 3], [0, 0, 1]])
    assert out["point_mass_votes"] == [2, 1, 0]
    assert out["probabilities"] == pytest.approx([0.8, 0.2, 0.0])
    assert out["arithmetic"] == pytest.approx([2 / 3, 1 / 3, 0.0])
    assert out["selected"] == out["arithmetic_selected"] == 0
    assert out["orientation"] is None


def test_mirrored_local_scores_separate_direction_from_slot_agreement():
    choices = ("cove", "tower", "tide")
    views = st.choice_orbit_views("Choices: is just text.", choices, mirrored=True)
    assert len(views) == 6 and len({v.displayed for v in views}) == 6
    assert views[3].displayed == ("cove", "tide", "tower")
    assert [list(v.order) for v in views] == st.choice_orbit_orders(3, mirrored=True)
    scores = []
    for i, view in enumerate(views):
        canonical = [70, 65, 26] if i < 3 else [58, 77, 26]
        scores.append([canonical[j] for j in view.order])
    result = st.zspace_choice_orbit(scores, orders=[v.order for v in views])
    contrast = result["orientation"]
    assert contrast["forward_selected"] == 0
    assert contrast["reverse_selected"] == 1
    assert contrast["stable_selected"] is None
    assert contrast["within"] == 0
    assert contrast["between"] == pytest.approx(result["dispersion"])
    assert contrast["between"] > 0 and result["point_mass_votes"] is None


def test_mirrored_prompt_budget_and_typed_replay():
    rt = runtime()
    options = ["one", "two", "three"]
    table = {
        v.prompt: dict(zip("ABC", [int(i == 1) for i in v.order]))
        for v in st.choice_orbit_views("choose", options, mirrored=True)
    }

    def invoke(prompt, **kwargs):
        assert kwargs == {"temperature": 0}
        return completed(json.dumps(table[prompt]))

    with pytest.raises(ValueError, match="max_calls"):
        rt.call_choice_orbit(invoke, "choose", options, max_calls=5, mirrored=True)
    with pytest.raises(ValueError, match="must not override"):
        rt.call_choice_orbit(invoke, "choose", options, max_calls=6,
                             runtime_adapter={"request": {"input": "stale"}})
    assert not rt.traces
    answer = rt.call_choice_orbit(
        invoke, "choose", options, max_calls=6, mirrored=True,
        runtime_adapter=iter([{"request": {"temperature": 0}}]),
    )
    assert len(rt.traces) == 6
    assert answer.orientation_choice == answer.choice == "two"
    assert answer.readout["point_mass_votes"] == [0, 6, 0]
    replay = st.ApiLLMChoiceOrbit.from_traces("choose", options, rt.traces, mirrored=True)
    assert replay.readout == answer.readout
    with pytest.raises(ValueError, match="one trace"):
        st.ApiLLMChoiceOrbit.from_traces("choose", options, rt.traces)
    with pytest.raises(ValueError):
        st.choice_orbit_orders(2, mirrored=True)
    with pytest.raises(TypeError):
        st.choice_orbit_orders(3, mirrored=1)


@pytest.mark.parametrize("kwargs", [
    {"rows": [[1, 0]]},
    {"rows": [[1, 0], [0, 0]]},
    {"rows": [[1, 0], [float("inf"), 1]]},
    {"rows": [[1, 0], [float("nan"), 1]]},
    {"rows": [[1, 0], [True, 1]]},
    {"rows": [[1, 2], [0, 1]], "input_kind": "scores"},
    {"rows": [[1, 2], [0, 1]], "orders": [[0, 0], [0, 1]]},
    {"rows": [[1, 2], [0, 1]], "orders": [[0, 1], [1, 2]]},
    {"rows": [[1, 2], [0, 1]], "orders": [[0, 1]]},
])
def test_bad_input_rejected(kwargs):
    with pytest.raises(ValueError):
        st.zspace_choice_orbit(**kwargs)


def test_native_ingress_limit_and_maximum_orbit():
    orders = st.choice_orbit_orders(64)
    assert st.zspace_choice_orbit([[1] * 64] * 64, orders=orders)["balanced"]
    with pytest.raises(ValueError, match="budget"):
        st.zspace_choice_orbit([[1] * 200] * 64)
    with pytest.raises(ValueError):
        st.choice_orbit_orders(65)


def test_hosted_style_orbit_only_sends_presentations_and_reuses_coherence():
    rt = runtime()
    displayed = []

    def respond(prompt):
        choices = json.loads(prompt.split("Choices: ")[1].splitlines()[0])
        displayed.append(list(choices.values()))
        row = {label: 8 if name == "moon" else 1 for label, name in choices.items()}
        return completed(json.dumps(row, sort_keys=True))

    answer = rt.call_choice_orbit(respond, "Which satellite?", ["sea", "moon", "sky"], max_calls=3)
    assert displayed == [
        ["sea", "moon", "sky"], ["moon", "sky", "sea"], ["sky", "sea", "moon"]
    ]
    assert tuple(rt.traces) == answer.traces
    assert tuple(t.prompt for t in answer.traces) == st.choice_orbit_prompts(
        "Which satellite?", answer.choices
    )
    assert answer.scores == ((1, 8, 1), (8, 1, 1), (1, 1, 8))
    assert answer.choice == "moon"
    assert answer.readout["probabilities"] == pytest.approx([0.1, 0.8, 0.1])
    observation = answer.partial()
    assert observation.origin == "api_llm:choice_orbit"
    assert observation.metrics["coherence_mean"] == pytest.approx(1.0)
    plain = runtime().record_response(completed("next"))
    fused = runtime().record_response(completed("next"), context_partials=[observation])
    assert fused.inference.fusion["sources"][0]["origin"] == observation.origin
    assert fused.inference.fusion["metrics"]["drs"] != plain.inference.fusion["metrics"]["drs"]


def test_budget_or_bad_choices_never_issue_a_request():
    def unexpected(_):
        pytest.fail("unexpected invocation")

    for args, limit in [(["a", "b"], 1), (["a", "b"], 2.0), (["a", " a"], 2),
                        (["a", " "], 2), (["a"], 1), ("ab", 2), (list(range(27)), 27)]:
        with pytest.raises((TypeError, ValueError)):
            runtime().call_choice_orbit(unexpected, "choose", args, max_calls=limit)


def test_offline_replay_rejects_a_swapped_or_incomplete_deck():
    choices = ("north", "south", "west")
    answer = runtime().call_choice_orbit(
        lambda _: completed('{"A":1,"B":0,"C":0}'), "choose", choices, max_calls=3
    )
    a, b, c = answer.traces
    replay = st.ApiLLMChoiceOrbit.from_traces
    assert replay("choose", choices, answer.traces).readout == answer.readout
    assert answer.choice is None
    for invalid in [(b, a, c), (a, c), (a, b, replace(c, model="other"))]:
        with pytest.raises(ValueError):
            replay("choose", choices, invalid)
    with pytest.raises(ValueError, match="prompt mismatch"):
        replay("another question", choices, answer.traces)


@pytest.mark.parametrize("bad", [
    completed('{"A":1,"A":2,"B":0,"C":1}'),
    completed('{"A":1,"B":0}'),
    completed('{"A":1,"B":0,"C":3,"why":"leak"}'),
    completed('{"A":0,"B":0,"C":0}'),
    completed('{"A":true,"B":0,"C":1}'),
    completed('{"A":1000,"B":0,"C":1}'),
    completed('{"A":1,"B":NaN,"C":0}'),
    completed('{"A":"70","B":0,"C":1}'),
    completed("not JSON"),
    {"output_text": '{"A":1,"B":0,"C":1}', "status": "incomplete"},
    {"output_text": '{"A":1,"B":0,"C":1}'},
])
def test_bad_reply_stops_on_its_view_and_preserves_partial_traces(bad):
    rt = runtime()
    replies = iter([completed('{"A":1,"B":0,"C":0}'), bad])
    with pytest.raises(ValueError, match="view 1"):
        rt.call_choice_orbit(lambda _: next(replies), "?", ["x", "y", "z"], max_calls=3)
    assert len(rt.traces) == 2


def test_strict_responses_preserves_parameters_and_stops_without_retry():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) > 1:
            raise ValueError("Unsupported parameter: 'text'")
        return completed('{"A":1,"B":0,"C":0}')

    client = SimpleNamespace(responses=SimpleNamespace(create=create), max_retries=0)
    invoke = st.make_openai_responses_invoke(
        client=client, strict_request=True, model="fixture", text={"format": {}}, store=False,
    )
    rt = runtime()
    with pytest.raises(ValueError, match="Unsupported parameter"):
        rt.call_choice_orbit(invoke, "?", ["x", "y", "z"], max_calls=3)
    assert len(rt.traces) == 1 and len(calls) == 2
    assert calls[0]["input"] != calls[1]["input"]
    assert all(c["text"] == {"format": {}} and c["store"] is False for c in calls)
    assert invoke.last_request_filter is None
    with pytest.raises(ValueError, match="overriding"):
        invoke("?", input="stale")
    assert len(calls) == 2

    def fixed(input, model):
        pytest.fail("strict mode must not silently strip arguments")

    other = SimpleNamespace(responses=SimpleNamespace(create=fixed))
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        rt.call_openai_responses("?", client=other, model="fixed", strict_request=True, store=False)


_PAIR = '{"A":4,"B":2}'
_REVERSED = '{"A":2,"B":4}'


def _response_message(**kwargs):
    message = dict(
        type="message", role="assistant", status="completed",
        content=[dict(type="output_text", text=_PAIR)],
    )
    return {**message, **kwargs}


def _chat(**changes):
    message = {"role": "assistant", "content": _PAIR, **changes}
    return {"choices": [{"message": message, "finish_reason": "stop"}]}


def _chat_choice(**changes):
    return {"choices": [{**_chat()["choices"][0], **changes}]}


def _messages():
    return {"role": "assistant", "content": [{"type": "text", "text": _PAIR}], "stop_reason": "end_turn"}


@pytest.mark.parametrize("bad", [
    {**_chat(), "status": "failed"},
    {**_chat(), "output_text": _PAIR},
    _chat_choice(text=_REVERSED),
    _chat_choice(content=_REVERSED),
    _chat_choice(output_text=_REVERSED),
    _chat_choice(delta={"content": _REVERSED}),
    _chat(text=_REVERSED),
    _chat(output_text=_REVERSED),
    {**_chat(), "message": {"content": _REVERSED}},
    _chat(refusal="declined"),
    _chat(tool_calls=[{"id": 1}]),
    {"choices": _chat()["choices"] * 2},
    {"status": "completed", "output": [_response_message(status="incomplete")]},
    {"status": "completed", "output": [_response_message(text=_REVERSED)]},
    {"status": "completed", "output": [_response_message(content=[
        {"type": "output_text", "text": _PAIR, "output_text": _REVERSED},
    ])]},
    {"status": "completed", "output": [_response_message(), _response_message()]},
    {**completed(_PAIR), "output": [_response_message(), {"type": "tool_call"}]},
    {**completed(_PAIR), "output": [_response_message(content=[
        {"type": "output_text", "text": _PAIR}, {"type": "refusal", "refusal": "no"},
    ])]},
    {**completed(_PAIR), "error": {"message": "failed"}},
    {**_messages(), "content": [*_messages()["content"], {"type": "tool_use"}]},
    {**_messages(), "content": [{"type": "text", "text": _PAIR, "output_text": _REVERSED}]},
])
def test_ambiguous_envelopes_do_not_score_or_replay(bad):
    rt = runtime()
    with pytest.raises(ValueError, match="view 0"):
        rt.call_choice_orbit(lambda _: bad, "?", ["x", "y"], max_calls=2)
    assert len(rt.traces) == 1
    assert rt.traces[0].response_metadata["choice_orbit"]["answer_family"] is None
    with pytest.raises(ValueError, match="envelope"):
        st.ApiLLMChoiceOrbit.from_traces("?", ["x", "y"], rt.traces * 2)


@pytest.mark.parametrize("negative", [
    {"message": {"tool_calls": [{"id": 1}]}},
    {"delta": {"content": _REVERSED}},
    {"message": {"content": _REVERSED}},
    {"message": {"role": "user"}},
])
def test_sdk_conflict_does_not_certify_an_answer(negative):
    choice = SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content=_PAIR),
        model_dump=lambda: negative,
    )
    test_ambiguous_envelopes_do_not_score_or_replay(SimpleNamespace(choices=[choice]))


def test_sdk_wire_forbidden_field_cannot_hide_behind_empty_attributes():
    message = SimpleNamespace(
        content=_PAIR, function_call={},
        model_dump=lambda: {"function_call": {"name": "f", "arguments": "{}"}},
    )
    test_ambiguous_envelopes_do_not_score_or_replay(_chat_choice(message=message))


def test_sdk_wire_record_is_not_a_sequence_of_messages():
    from collections import namedtuple

    message = namedtuple("Message", ["content"])(_PAIR)
    choice = SimpleNamespace(
        message=message, finish_reason="stop",
        model_dump=lambda: {"message": {"content": _PAIR}},
    )
    rt = runtime()
    answer = rt.call_choice_orbit(
        lambda _: SimpleNamespace(choices=[choice]), "?", ["x", "y"], max_calls=2,
    )
    assert answer.scores == ((4, 2), (4, 2))
    assert st.ApiLLMChoiceOrbit.from_traces("?", ["x", "y"], rt.traces).scores == answer.scores


def test_identical_chat_alias_is_one_replayable_answer():
    rt = runtime()
    answer = rt.call_choice_orbit(lambda _: _chat_choice(text=_PAIR), "?", ["x", "y"], max_calls=2)
    assert answer.scores == ((4, 2), (4, 2))
    assert st.ApiLLMChoiceOrbit.from_traces("?", ["x", "y"], rt.traces).scores == answer.scores


_FACTORIES = [
    (st.make_openai_responses_invoke, "responses", {"status": "completed", "output": [
        {"type": "reasoning"}, _response_message(),
    ]}),
    (st.make_openai_chat_invoke, "chat", _chat()),
    (st.make_anthropic_messages_invoke, "messages", _messages()),
]


def _client(create, retries=0):
    endpoint = SimpleNamespace(create=create)
    return SimpleNamespace(
        max_retries=retries, responses=endpoint, messages=endpoint,
        chat=SimpleNamespace(completions=endpoint),
    )


@pytest.mark.parametrize("factory,family,reply", _FACTORIES)
def test_orbit_adapter_one_attempt_even_when_default_is_permissive(factory, family, reply):
    calls = []

    def fail(**request):
        calls.append(request)
        raise ValueError("Unsupported parameter: 'temperature'")

    rt = runtime()
    invoke = factory(client=_client(fail), model="alias", temperature=0.1)
    with pytest.raises(ValueError, match="Unsupported"):
        rt.call_choice_orbit(invoke, "?", ["x", "y"], max_calls=2)
    assert len(calls) == 1 and not rt.traces
    assert invoke.last_request_filter is None
    for other in (
        factory(client=_client(fail, 2), model="alias"),
        factory(client=_client(fail), model="alias", extra_body={"model": "wrong"}),
        factory(client=_client(fail), model="alias", stream=True),
        factory(client=_client(fail), model="alias", n=2),
        factory(client=_client(fail), model="alias", input="fixed"),
    ):
        with pytest.raises(ValueError):
            rt.call_choice_orbit(other, "?", ["x", "y"], max_calls=2)
    with pytest.raises(ValueError, match="model disagree"):
        rt.call_choice_orbit(invoke, "?", ["x", "y"], max_calls=2,
                             runtime_adapter={"request": {"model": "other"}})
    rt.model = "not-alias"
    with pytest.raises(ValueError, match="model disagree"):
        rt.call_choice_orbit(invoke, "?", ["x", "y"], max_calls=2)
    assert len(calls) == 1 and not rt.traces

    def constructor(**kwargs):
        assert kwargs == {"max_retries": 0}

        def create(**req):
            calls.append(req)
            return SimpleNamespace(**reply, model="resolved")

        return _client(create)

    rt.model = "alias"
    invoke = factory(client_factory=constructor, model="alias", temperature=0.1)
    orbit = rt.call_choice_orbit(invoke, "?", ["x", "y"], max_calls=2)
    assert orbit.scores == ((4, 2), (4, 2))
    for req, trace in zip(calls[1:], orbit.traces):
        assert req["model"] == trace.model == "alias"
        assert req["temperature"] == 0.1
        prompt = req["input"] if family == "responses" else req["messages"][-1]["content"]
        assert trace.prompt == prompt
        evidence = trace.response_metadata["choice_orbit"]
        assert evidence["endpoint"] == evidence["answer_family"] == family
        assert evidence["requested_model"] == "alias"
        assert evidence["observed_model"] == "resolved"


@pytest.mark.parametrize("reply", [
    {**_chat(), "type": "refusal"}, {**_messages(), "type": "refusal"},
    _chat(type="refusal"), _chat_choice(type="refusal"),
])
def test_choice_non_answer_across_families(reply):
    rt = runtime()
    with pytest.raises(ValueError, match="envelope"):
        rt.call_choice_orbit(lambda _: reply, "?", ["x", "y"], max_calls=2)
    assert len(rt.traces) == 1
    assert rt.summary()["refusal_count"] == 1
    assert rt.summary()["completed_count"] == 0


@pytest.mark.parametrize("smoothing", [1.5, -0.5, float("nan")])
def test_choice_preflight_checks_projection_before_invoke(smoothing):
    seen = []
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        rt = st.ApiLLMZSpaceRuntime([0.3, -0.1, 0.1, 0.3], create_session=False, smoothing=smoothing)
        rt.call_choice_orbit(
            lambda prompt: seen.append(prompt) or completed(_PAIR), "?", ["x", "y"], max_calls=2,
        )
    assert seen == []


@pytest.mark.parametrize(("reply", "reason"), [
    ({**completed(_PAIR), "output": [_response_message(status="incomplete")]}, "incomplete"),
    ({**_chat(), "stop_reason": "refusal"}, "refusal"),
])
def test_choice_conflicting_success_signals_do_not_survive_replay(tmp_path, reply, reason):
    rt = runtime()
    with pytest.raises(ValueError, match="envelope"):
        rt.call_choice_orbit(lambda _: reply, "?", ["x", "y"], max_calls=2)
    assert len(rt.traces) == 1
    path = tmp_path / "conflict.jsonl"
    rt.write_jsonl(path)
    restored = st.load_api_llm_trace_events(path)
    assert restored[0]["finish_reason"] == reason
    summary = st.summarize_api_llm_trace_events(path)
    assert summary["completion_rate"] == 0
    assert summary[reason + "_rate"] == 1


def test_choice_rejects_unencodable_prompts_before_calling():
    calls = []
    with pytest.raises(ValueError):
        runtime().call_choice_orbit(
            lambda p: calls.append(p) or completed(_PAIR), "\ud800", ["x", "y"], max_calls=2,
        )
    assert calls == []


def test_choice_client_error_is_not_a_completed_view_even_on_replay(tmp_path):
    rt = runtime()
    reply = {**completed(_PAIR), "stop_details": {"category": "client_error"}}
    with pytest.raises(ValueError):
        rt.call_choice_orbit(lambda _: reply, "?", ["x", "y"], max_calls=2)
    assert len(rt.traces) == 1
    assert rt.traces[0].finish_reason == "incomplete"
    valid = runtime()
    valid.call_choice_orbit(lambda _: completed(_PAIR), "?", ["x", "y"], max_calls=2)
    path = tmp_path / "example.jsonl"
    valid.write_jsonl(path)
    events = st.load_api_llm_trace_events(path)
    events[0]["response_metadata"]["stop_details"] = {"category": "client_error"}
    with pytest.raises(ValueError):
        st.ApiLLMChoiceOrbit.from_events("?", ["x", "y"], events)


def test_choice_nested_refusal_not_counted_as_completed():
    rt = runtime()
    message = _response_message(content=[
        {"type": "output_text", "text": _PAIR}, {"type": "refusal", "refusal": "no"},
    ])
    reply = {**completed(_PAIR), "output": [message]}
    with pytest.raises(ValueError, match="envelope"):
        rt.call_choice_orbit(lambda _: reply, "?", ["x", "y"], max_calls=2)
    assert rt.summary()["refusal_count"] == 1
    assert rt.summary()["completed_count"] == 0


def test_choice_explicit_truncation_not_hidden_by_refusal():
    rt = runtime()
    reply = _chat(refusal="declined")
    reply["choices"][0]["finish_reason"] = "length"
    with pytest.raises(ValueError, match="envelope"):
        rt.call_choice_orbit(lambda _: reply, "?", ["x", "y"], max_calls=2)
    assert rt.traces[0].finish_reason == "length"
    assert rt.summary()["incomplete_count"] == 1


def test_choice_retained_single_use_context_survives_direct_recording():
    rt = runtime()
    rt.record_response(
        completed(_PAIR), context_partials={"gradient": iter([1., 2., 3., 4.])}, clear=False,
    )
    answer = rt.call_choice_orbit(lambda _: completed(_PAIR), "?", ["x", "y"], max_calls=2)
    assert [len(t.inference.fusion["sources"]) for t in answer.traces] == [3, 1]


def test_choice_callback_reports_only_explicitly_requested_model():
    def invoke(prompt, *, model="B"):
        return {**completed(_PAIR), "model": model}

    rt = runtime()
    rt.model = "A"
    for request in ({}, {"model": "A"}):
        answer = rt.call_choice_orbit(
            invoke, "?", ["x", "y"], max_calls=2, runtime_adapter={"request": request},
        )
        for trace in answer.traces:
            info = trace.response_metadata["choice_orbit"]
            assert info["requested_model"] == request.get("model")
            assert info["observed_model"] == request.get("model", "B")
            assert info["runtime_model"] == trace.model == "A"
        assert st.ApiLLMChoiceOrbit.from_traces("?", ["x", "y"], answer.traces).scores == answer.scores


def test_changes_in_observed_model_or_family_stop_even_with_fixed_runtime_label():
    for other in (completed(_PAIR), {**completed(_PAIR), "model": "other"}, {**_chat(), "model": "v1"}):
        rt = runtime()
        rt.model = "alias"
        replies = iter([{**completed(_PAIR), "model": "v1"}, other])
        with pytest.raises(ValueError, match="view 1"):
            rt.call_choice_orbit(lambda _: next(replies), "?", ["x", "y"], max_calls=2)
        assert len(rt.traces) == 2


def test_preflight_suppressed_context_and_failed_fusion_isolation():
    bad = {"metrics": {"speed": "bad"}}
    rt = runtime()
    queued = rt.pipeline.add_partial({"speed": 0.25})
    with pytest.raises((ValueError, TypeError)):
        rt.call_choice_orbit(lambda _: pytest.fail("must not send"), "?", ["x", "y"],
                             max_calls=2, runtime_adapter={"context_partial": bad})
    with pytest.raises((ValueError, TypeError)):
        rt.record_response(completed(_PAIR), context_partials=[bad])
    assert not rt.traces and rt.pipeline._partials == [queued]
    rt.pipeline.clear()
    result = rt.call_choice_orbit(
        lambda _: completed(_PAIR), "?", ["x", "y"], max_calls=2, context_prompt=True,
        runtime_adapter={"context_partial": {"metrics": {"speed": 0.1}, "weight": 0}},
    )
    assert result.traces[0].inference.fusion["sources"][0]["status"] == "suppressed"
    assert result.traces[0].prompt == st.choice_orbit_prompts("?", ["x", "y"])[0]


@pytest.mark.parametrize("queued", [False, True])
def test_choice_preflight_preserves_single_pass_gradient(queued):
    rt = runtime()
    sent = []

    def invoke(prompt):
        sent.append(prompt)
        return completed(_PAIR)

    context = {"gradient": iter([1.0, 2.0, 3.0, 4.0])}
    if queued:
        rt.pipeline.add_partial(context)
    result = rt.call_choice_orbit(
        invoke, "?", ["x", "y"], max_calls=2,
        runtime_adapter=None if queued else {"context_partial": context},
    )
    assert len(sent) == len(rt.traces) == len(result.traces) == 2
    assert [len(t.inference.fusion["sources"]) for t in result.traces] == (
        [2, 1] if queued else [2, 2]
    )


@pytest.mark.parametrize("extra", [
    {"type": "refusal"}, {"role": "user"}, {"type": "function_call"},
    {"text": {"format": {}, "message": {"content": _REVERSED}}},
    {"text": SimpleNamespace(format={}, message={"content": _REVERSED})},
])
def test_choice_rejects_explicit_non_answers_in_direct_responses(extra):
    rt = runtime()
    reply = {**completed(_PAIR), **extra}
    with pytest.raises(ValueError, match="envelope"):
        rt.call_choice_orbit(lambda _: reply, "?", ["x", "y"], max_calls=2)
    assert len(rt.traces) == 1
    assert rt.traces[0].response_metadata["choice_orbit"]["answer_family"] is None


def test_trace_jsonl_replay_binds_run_display_prompt_endpoint_and_text(tmp_path):
    choices = ["x", "y"]
    adapter = {"context_partial": {"metrics": {"speed": 0.4}}}
    kwargs = {"context_prompt": True, "runtime_adapter": adapter}
    rt = runtime()
    sent = []

    def invoke(prompt):
        sent.append(prompt)
        return completed(_PAIR)

    first = rt.call_choice_orbit(invoke, "?", choices, max_calls=2, **kwargs)
    assert [trace.prompt for trace in first.traces] == sent
    assert sent[0].startswith("SpiralTorch Z-space context:")
    rt.call_choice_orbit(invoke, "?", choices, max_calls=2, **kwargs)
    path = tmp_path / "events.jsonl"
    rt.write_jsonl(path)
    events = st.load_api_llm_trace_events(path)
    replay = st.ApiLLMChoiceOrbit.from_events
    assert replay("?", choices, events[:2], **kwargs).readout == first.readout
    with pytest.raises(ValueError, match="prompt mismatch"):
        replay("?", choices, events[:2])
    a, b = events[:2]
    for replacement in [
        {**b, "step": 3}, {**b, "text": '{"A":4,"B":1}'}, {**b, "schema": "unknown"},
        {**events[3], "step": 1}, {**b, "response_metadata": None},
        {**b, "response_metadata": {"choice_orbit": {**b["response_metadata"]["choice_orbit"],
                                                        "endpoint": "chat"}}},
    ]:
        with pytest.raises(ValueError):
            replay("?", choices, [a, replacement], **kwargs)


def test_partial_is_invariant_to_relabeling():
    def observation(options):
        table = {v.prompt: dict(zip("ABC", [dict(x=9, y=4, z=2)[key] for key in v.displayed]))
                 for v in st.choice_orbit_views("?", options)}
        result = runtime().call_choice_orbit(
            lambda p: completed(json.dumps(table[p])), "?", options, max_calls=3,
        )
        assert result.choice == "x"
        return result.partial()

    a, b = observation(["x", "y", "z"]), observation(["z", "x", "y"])
    assert "coherence_dominant" not in a.metrics
    assert a.metrics == pytest.approx(b.metrics)
    assert a.telemetry == pytest.approx(b.telemetry)


@pytest.mark.parametrize("method", [
    "call_openai_responses", "call_openai_chat", "call_anthropic_messages",
])
def test_provider_wrapper_rejects_conflicting_request_and_trace_models(method):
    calls = []

    def create(**request):
        calls.append(request)
        return completed(_PAIR)

    rt = runtime()
    invoke = getattr(rt, method)
    adapter = {"request": {"model": "B"}}
    with pytest.raises(ValueError, match="model"):
        invoke("?", model="A", client=_client(create), runtime_adapter=adapter)
    assert not calls and not rt.traces
    trace = invoke("?", client=_client(create), runtime_adapter=adapter)
    assert trace.model == calls[0]["model"] == "B"


def test_failed_mirror_is_not_a_completed_cyclic_run():
    rt = runtime()
    options = ["u", "v", "w"]

    def invoke(_):
        if len(rt.traces) == 3:
            raise TimeoutError("interrupted")
        return completed('{"A":1,"B":2,"C":3}')

    with pytest.raises(TimeoutError):
        rt.call_choice_orbit(invoke, "?", options, mirrored=True, max_calls=6)
    assert len(rt.traces) == 3
    with pytest.raises(ValueError, match="plan"):
        st.ApiLLMChoiceOrbit.from_traces("?", options, rt.traces)


def test_builtin_rejects_nonzero_or_unknown_client_retry_budget():
    for value in (2, None):
        client = vars(_client(lambda **kwargs: completed(_PAIR), value))
        if value is None:
            del client["max_retries"]
        invoke = st.make_openai_chat_invoke(client=client, model="trial")
        with pytest.raises(ValueError, match="max_retries"):
            runtime().call_choice_orbit(invoke, "?", ["x", "y"], max_calls=2)


def test_validated_block_must_be_the_actual_text_that_is_scored():
    for other in (
        {**_messages(), "text": '{"A":0,"B":6}'},
        {**_messages(), "content": [
            {"type": "thinking", "text": '{"A":0,"B":6}'}, *_messages()["content"],
        ]},
    ):
        with pytest.raises(ValueError, match="envelope"):
            runtime().call_choice_orbit(lambda _: other, "?", ["x", "y"], max_calls=2)


@pytest.mark.parametrize("config", [
    {"format": {"type": "json_schema"}, "verbosity": "low"},
    SimpleNamespace(format=SimpleNamespace(type="text")),
])
def test_response_text_configuration_is_not_an_alternate_answer(config):
    reply = {"status": "completed", "output": [_response_message()], "text": config}
    rt = runtime()
    answer = rt.call_choice_orbit(lambda _: reply, "?", ["x", "y"], max_calls=2)
    assert answer.scores == ((4, 2), (4, 2))
    assert all(t.text == _PAIR for t in answer.traces)
    for bad in ('{"A":1,"B":5}', {"text": "an alternate answer"}):
        with pytest.raises(ValueError, match="envelope"):
            rt.call_choice_orbit(lambda _: {**reply, "text": bad}, "?", ["x", "y"], max_calls=2)


def test_suppressed_context_is_not_sent_by_regular_or_suite_calls():
    sent = []

    def invoke(prompt):
        sent.append(prompt)
        return completed(_PAIR)

    adapter = {"context_partial": {"metrics": {"speed": 0.1}, "origin": "unused", "weight": 0}}
    rt = runtime()
    rt.call(invoke, "first", runtime_adapter=adapter, context_prompt=True)
    rt.run_prompts(["second"], invoke, runtime_adapter=adapter, context_prompt=True)
    assert sent == ["first", "second"]
