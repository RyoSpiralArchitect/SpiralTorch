"""Cross-check synthetic checkpoint selection and resume on two Rust clients."""

import json
from pathlib import Path
import runpy
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def changed_terminal(raw):
    saved = json.loads(raw)
    case = saved["cases"][0]
    model = json.loads(case["model_json"])
    values = model["model"]["token"]["values"]
    # Change one low bit of the model, leaving the entire history unchanged.
    word = struct.unpack("!I", struct.pack("!f", values[0]))[0]
    values[0] = struct.unpack("!f", struct.pack("!I", word ^ 1))[0]
    case["model_json"] = json.dumps(model, allow_nan=False)
    return json.dumps(saved, allow_nan=False)


def check_state(state, different):
    assert state["schema"] == "spiraltorch.byte_corpus.checkpoint_comparison.v1"
    assert state["state_bits_equal"] is (not different)
    assert state["backbone"]["differing"] == int(different)
    if different:
        assert state["backbone"]["first"] == dict(case_index=0, parameter_index=0, word_index=0)


def main(glue):
    import spiraltorch as st

    fixture = runpy.run_path(str(HERE / "byte_lm_fixture.py"))["fixture"]()["selection"]
    assert fixture["source"] == "synthetic_contract"
    raw = fixture["checkpoint_jsons"]
    study = st.nn.ByteCorpusStudy.from_json(fixture["request_json"])
    checkpoints = [study.checkpoint_from_json(x) for x in raw]
    expected = fixture["expected_indices"]
    assert expected == {"plain": 1, "geometry": 0}
    policy = "fixed_window_frozen.v1"
    choices = {}
    for name, index in expected.items():
        artifact, report = study.select_checkpoint(checkpoints, name, policy=policy)
        selected = json.loads(report)["selected"]
        assert selected["candidate_index"] == index
        assert selected["artifact_id"] == artifact.artifact_id
        study.validate_artifact(checkpoints[index], artifact)
        choices[name] = [report, artifact.to_json()]

    states = dict(partial=fixture["non_boundary_json"], changed=changed_terminal(raw[-1]))
    handles = {key: study.checkpoint_from_json(value) for key, value in states.items()}
    handles["full"] = checkpoints[-1]
    triples = [("partial", "full", "full"), ("full", "full", "full"),
               ("changed", "full", "full"), ("full", "changed", "full"),
               ("full", "full", "changed")]
    comparisons = []
    for saved, full, resumed in triples:
        report = study.compare_resume_checkpoints(handles[saved], handles[full], handles[resumed])
        comparison = json.loads(report)
        assert comparison["schema"] == "spiraltorch.byte_corpus.resume_comparison.v1"
        check_state(comparison["terminal"], full != resumed)
        history = comparison["checkpoint_loss_history"]
        partial = saved == "partial"
        assert history["cursor"] == (1 if partial else 4)
        # Two cases, each with four training and three validation losses.
        prefix = dict(compared=4 if partial else 14, different=0, first=None)
        assert history["saved_vs_full"] == history["saved_vs_resumed"] == prefix
        assert history["after_cursor"] == dict(compared=10 if partial else 0, different=0, first=None)
        check = comparison["saved_vs_resumed_terminal"]
        if partial:
            assert check is None
        else:
            check_state(check, saved != resumed)
        comparisons.append(report)

    # The peer gets inputs only. The inner JSON strings must match verbatim.
    inputs = dict(request=fixture["request_json"], checkpoints=raw, states=states, triples=triples,
                  names=list(expected), policy=policy)
    peer = subprocess.run(
        ["node", str(HERE / "byte_lm_checkpoint_peer.mjs"), str(glue.resolve(strict=True))],
        input=json.dumps(inputs, allow_nan=False).encode(), stdout=subprocess.PIPE,
        check=True, timeout=60,
    )
    result = json.loads(peer.stdout)
    assert result["choices"] == choices, "checkpoint report or model bytes differ"
    assert result["comparisons"] == comparisons, "resume comparison bytes differ"
    assert not {"torch", "numpy", "transformers"}.intersection(sys.modules)
    print(json.dumps({"source": fixture["source"], "indices": expected,
                      "matching_comparisons": len(comparisons), "changed_backbone_words": 1}))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("usage: python -IB byte_lm_checkpoint_bridge.py PATH_TO_GLUE.js")
    main(Path(sys.argv[1]))
