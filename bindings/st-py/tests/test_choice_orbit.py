# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

import spiraltorch as st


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

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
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
