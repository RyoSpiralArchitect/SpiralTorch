"""Issue and receive a CPU Python/WASM seeded generation checkpoint on generated weights."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SCHEMA = "spiraltorch.bound_role_wasm_exchange.v1"
PORTABLE = ("portable_libm_exp_f64.v1", "portable_libm_tanh_f32.v1")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checkpoint(cursor):
    payload, pin = cursor.checkpoint_with_id()
    require(pin == "sha256:" + sha256(payload.encode()).hexdigest(), "checkpoint hash mismatch")
    return dict(payload=payload, id=pin)


def setup(st, directory):
    spec = json.loads((HERE / "native_bound_role_case.json").read_bytes())
    fixture = json.loads((HERE / "native_causal_lm_cache_fixture.json").read_bytes())
    config = next(c["config"] for c in fixture["cases"] if c["name"] == "ordinary/plain")
    path = directory / "weights.safetensors"
    path.write_bytes(base64.b64decode(fixture["weights"], validate=True))
    model = st.NativeCausalLm.from_gpt2(config, st.SafeTensorArchive(path))
    require((model.host_attention_exp, model.host_gelu_tanh) == PORTABLE, "nonportable arithmetic")
    model = model.with_readout_accumulator(spec["accumulator"]).with_forward_readout_storage(spec["storage"])
    model = model.with_keyed_damped_prefix_transport(spec["path"], spec["geometry_json"])
    seed = model.prepare_bound_role_prefix(
        spec["path"], spec["prefix"], bind_positions=spec["binding"]["positions"],
        axes=spec["binding"]["axes"], max_cache_values=spec["cap"],
    )
    readout = seed.bind_suffix(spec["suffix"], **spec["route"])
    return spec, seed, readout, spec["prefix"] + spec["suffix"]


def issue(st, spec, seed, readout, ids, path):
    artifact = st.NativeCausalLmBoundRoleArtifact.from_readouts(
        [readout], spec["shared"], spec["role"], spec["gain"], site=spec["site"],
    )
    cursor = artifact.generator(readout, ids, spec["config_json"])
    count = json.loads(spec["config_json"])["max_new_tokens"]
    reports = [cursor.step() for _ in range(spec["cut"])]
    at_cut = checkpoint(cursor)
    reports.extend(cursor.step() for _ in range(spec["cut"], count))
    require(len(reports) == count and cursor.finish_reason == "length", "incomplete native generation")
    alternative_ids = list(spec["suffix"])
    alternative_ids[spec["route"]["position"] - len(spec["prefix"])] = spec["route"]["negative_id"]
    alternative = seed.bind_suffix(alternative_ids, **spec["route"])
    source = st.NativeCausalLmBoundRoleArtifact.from_readouts(
        [readout], spec["shared"], spec["role"], spec["gain"], site="normalized",
    )
    plan = dict(target_pairs=[[7, 3], [7, 3], [4, 4], [7, 3]], max_distance=0.125,
                role_release=dict(hold_steps=1, fade_steps=2, final_scale=0))
    report, candidate = source.propose_release_step(readout, alternative, json.dumps(plan))
    require(report["step"]["status"] == "accepted" and candidate is not None, "release step was not accepted")
    trained = dict(report=report, artifact=dict(id=candidate.artifact_id, payload=candidate.to_json()))
    case = {k: v for k, v in plan.items() if k != "max_distance"}
    guard = dict(guard_only=True, target_pairs=[[7, 3], [7, 3]],
                 role_release=dict(hold_steps=1, fade_steps=1, final_scale=0.5))
    bank = source.prepare_release_bank(
        [(readout, alternative), (readout, alternative)], json.dumps(dict(cases=[case, guard])),
    )
    bank_report, bank_artifact = bank.propose(source, max_distance=plan["max_distance"])
    require(bank_report["step"]["status"] == "accepted" and bank_artifact is not None
            and bank_artifact.to_json() == candidate.to_json(), "release bank disagrees with the single step")
    bank_proof = dict(report=bank_report, artifact=dict(id=bank_artifact.artifact_id,
                                                        payload=bank_artifact.to_json()))
    calibration = dict(guard, guard_only=False, calibrate=True, target_pairs=[[3, 9], [3, 9]])
    calibrated = source.prepare_release_bank(
        [(readout, alternative), (readout, alternative)],
        json.dumps(dict(cases=[case, calibration], calibration_min_cosine=0.125)),
    )
    turn, turned_artifact = calibrated.propose(source, max_distance=plan["max_distance"])
    require(turn["calibration"]["status"] == "turned" and turned_artifact is not None, "missing calibrated turn")
    turn_proof = dict(report=turn, artifact=dict(id=turned_artifact.artifact_id,
                                                 payload=turned_artifact.to_json()))
    prepared = readout.prepare_continuation(json.dumps(
        dict(targets=[dict(token_id=7, foil_id=3), dict(token_id=4), dict(token_id=1)]),
    ))
    continuation_score = prepared.score(artifact, role_release_json=json.dumps(
        dict(hold_steps=1, fade_steps=2, final_scale=0),
    ))
    nll_report, nll_candidate = artifact.propose_continuation_nll_step(
        [prepared], json.dumps(dict(cases=[dict(role_release=dict(hold_steps=1, fade_steps=2, final_scale=0))],
                                    max_distance=0.0625)),
    )
    require(nll_report["status"] == "accepted" and nll_candidate is not None, "continuation NLL step was refused")
    require(nll_report["checks"][0]["before"] == continuation_score, "continuation baseline differs")
    nll_update = dict(report=nll_report, artifact=dict(id=nll_candidate.artifact_id,
                                                        payload=nll_candidate.to_json()))
    with path.open("x", encoding="utf-8") as fp:
        json.dump(dict(schema=SCHEMA, artifact=dict(payload=artifact.to_json(), id=artifact.artifact_id),
                       cut=spec["cut"], logits=artifact.role_logits(readout),
                       reports=reports, checkpoint=at_cut, release_training=trained,
                       release_bank=bank_proof, release_calibration=turn_proof,
                       continuation_score=continuation_score, continuation_nll=nll_update), fp, allow_nan=False)
        fp.write("\n")


def receive(st, readout, ids, source, reply):
    native = json.loads(source.read_bytes())
    wasm = json.loads(reply.read_bytes())
    require(native["schema"] == SCHEMA and 0 <= wasm["max_delta"] <= 2e-12, "invalid peer report")
    a = native["artifact"]
    artifact = st.NativeCausalLmBoundRoleArtifact.from_json(a["payload"], expected_id=a["id"])
    cut = native["checkpoint"]
    reference = artifact.restore_generator(readout, cut["payload"], expected_id=cut["id"], prompt_ids=ids)
    first = reference.step()
    require(first == native["reports"][native["cut"]], "reference first step differs")
    require(checkpoint(reference) == wasm["checkpoint"], "peer checkpoint differs")
    c = wasm["checkpoint"]
    received = artifact.restore_generator(readout, c["payload"], expected_id=c["id"], prompt_ids=ids)
    require(checkpoint(received) == c and received.evaluated_token_count == len(ids) + native["cut"],
            "restored frontier differs")
    actual, expected = received.step(), reference.step()
    require(actual is not None and actual == expected == native["reports"][native["cut"] + 1],
            "restored next step differs")
    require(received.finished and received.finish_reason == "length" and received.step() is None,
            "restored cursor did not finish")
    require(received.generated_ids == [r["token_id"] for r in native["reports"]], "token history differs")
    print(json.dumps(dict(schema=SCHEMA, native_to_wasm=native["checkpoint"]["id"],
                          wasm_to_native=c["id"], ids=received.generated_ids,
                          max_report_delta=wasm["max_delta"], resumed_in_python=1), allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("issue", "receive"))
    p.add_argument("source", type=Path)
    p.add_argument("reply", type=Path, nargs="?")
    p.add_argument("--client", type=Path)
    a = p.parse_args()
    if a.client:
        sys.path.insert(0, str(a.client.resolve()))
    import spiraltorch as st
    if a.client:
        native = Path(sys.modules["spiraltorch.spiraltorch"].__file__).resolve()
        require(native == a.client.resolve() / "spiraltorch/spiraltorch.abi3.so", "unexpected extension")
    with tempfile.TemporaryDirectory() as directory:
        spec, seed, readout, ids = setup(st, Path(directory))
        if a.mode == "issue":
            issue(st, spec, seed, readout, ids, a.source)
        else:
            receive(st, readout, ids, a.source, a.reply)
        require(not {"torch", "numpy", "transformers"} & sys.modules.keys(), "unexpected framework import")


if __name__ == "__main__":
    main()
