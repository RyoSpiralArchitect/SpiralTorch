# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test presentation bias offline; opt in explicitly to a paid Responses run."""

import argparse
import json

import spiraltorch as st


QUESTION = "Which of these animals can fly?"
CHOICES = ("tern", "seal", "crab")


def local_scorer(views):
    # A deliberately flawed scorer: a bonus for the neighbor just before crab.
    # No position-specific answer is supplied to the runtime.
    responses = {}
    for view in views:
        items = view.displayed
        scores = {
            label: {"tern": 7, "seal": 5, "crab": 1}[item]
            + 4 * (items[(i + 1) % len(items)] == "crab")
            for i, (label, item) in enumerate(zip("ABC", items))
        }
        responses[view.prompt] = {"output_text": json.dumps(scores), "status": "completed"}
    return responses.__getitem__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Make six paid calls instead of offline scoring")
    parser.add_argument("--model", help="Explicit model for the live run only")
    args = parser.parse_args()
    if args.live != bool(args.model):
        parser.error("live requests require both --live and --model MODEL")
    views = st.choice_orbit_views(QUESTION, CHOICES, mirrored=True)
    if args.live:
        invoke = st.make_openai_responses_invoke(
            model=args.model, client_kwargs={"max_retries": 0, "timeout": 30},
            store=False, max_output_tokens=128, strict_request=True,
        )
    else:
        invoke = local_scorer(views)
    runtime = st.ApiLLMZSpaceRuntime([0.3, -0.1, 0.1, 0.3], create_session=False)
    result = runtime.call_choice_orbit(invoke, QUESTION, CHOICES, max_calls=6, mirrored=True)
    assert st.ApiLLMChoiceOrbit.from_traces(
        QUESTION, CHOICES, runtime.traces, mirrored=True,
    ).readout == result.readout
    contrast = result.readout["orientation"]
    print("Choices:", CHOICES)
    for direction in ("forward", "reverse"):
        index = contrast[direction + "_selected"]
        print(direction, CHOICES[index] if index is not None else "tie")
    print("Pooled:", result.choice, "| Stable in both directions:", result.orientation_choice)
    print("Dispersion: within", contrast["within"], "| between", contrast["between"])
    if not args.live:
        assert result.choice == "tern" and result.orientation_choice is None
        assert contrast["within"] == 0 and contrast["between"] > 0


if __name__ == "__main__":
    main()
