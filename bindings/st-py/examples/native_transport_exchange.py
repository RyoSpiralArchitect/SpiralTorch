"""Train on a tiny fixture in Python, continue in WASM, then read it back."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path

import spiraltorch as st
from spiraltorch import restore_native_geometry, save_native_geometry

FIXTURE = Path(__file__).resolve().parents[2]/"st-wasm/tests/native_causal_lm_cache_fixture.json"
SITE = "transformer.h.1.mlp"
PROMPT, TAIL, MENU = [3, 1, 9, 5, 2, 10], 7, [7, 8]


def base_model():
    fixture = json.loads(FIXTURE.read_bytes())
    cfg = next(c["config"] for c in fixture["cases"] if c["name"] == "ordinary/plain")
    return st.NativeCausalLm.from_gpt2(cfg, st.SafeTensorArchive.from_bytes(base64.b64decode(fixture["weights"])))


def step(model, ids, gold):
    grad = model.geometry_token_menu_gradients(ids, MENU, gold_index=gold, mix=1.)
    return model.step_adaptation_sgd(grad, mode="geometry", learning_rate=1/256)


def logits(model):
    ids = PROMPT + [TAIL]
    return model.forward(ids, [1, len(ids)], last_only=True).values()


def start(dest, arm):
    base = base_model()
    # No substitute for an absent keyed operator on an older package.
    attach = base.with_keyed_damped_prefix_transport if arm == "keyed" else base.with_damped_prefix_transport
    dest.mkdir(mode=0o700, exist_ok=False)
    m = attach(SITE, json.dumps(dict(initial_gate=0., strength=.5, retention=.75,
                                     rotation="quarter_turn", learnable_retention=False)))
    mid = step(m, PROMPT, 0)
    pin = save_native_geometry(mid, dest/"python-geometry.json")
    control = step(mid, [6, 3, 4], 1)
    request = dict(arm=arm, fixture=sha256(FIXTURE.read_bytes()).hexdigest(), base=base.base_model_identity,
                   pre=pin, before=logits(mid), control=control.geometry_artifact_id, after=logits(control))
    with (dest/"request.json").open("x", encoding="utf-8") as f:
        json.dump(request, f, allow_nan=False)
    return dict(arm=arm, checkpoint=pin, scope="artificial model; includes independent Python control")


def verify(dest):
    request, reply = (json.loads((dest/name).read_bytes()) for name in ("request.json", "reply.json"))
    if request["pre"] != reply["pre"] or request["fixture"] != sha256(FIXTURE.read_bytes()).hexdigest():
        raise ValueError("reply does not belong to this fixture and checkpoint")
    base = base_model()
    if request["base"] != base.base_model_identity or reply["post"] == reply["pre"]:
        raise ValueError("wrong base or no WASM update")
    restored = restore_native_geometry(base, dest/"wasm-geometry.json", expected_id=reply["post"])
    schema = {"uniform": "spiraltorch.damped_prefix_transport.v1", "keyed": "spiraltorch.keyed_damped_prefix_transport.v1"}
    placement, = json.loads(restored.geometry_artifact().to_json())["placements"]
    if placement["path"] != SITE or placement["recipe"]["schema"] != schema[request["arm"]]:
        raise ValueError("WASM returned a different kind of geometry")
    cached = st.NativeCausalLmContext(restored, PROMPT).with_suffix([TAIL]).logits().values()
    def error(left, right):
        if len(left) != 11 or len(right) != 11:
            raise ValueError("unexpected vocabulary")
        deltas = [abs(a-b) for a,b in zip(left, right)]
        if not all(x <= 3e-6 for x in deltas):
            raise ValueError("cross-runtime difference exceeds fixture tolerance")
        return max(deltas)
    return dict(arm=request["arm"], scope="artificial model; not a language-quality measure",
                python_to_wasm_id=request["pre"], wasm_to_python_id=restored.geometry_artifact_id,
                independent_end_bytes_equal=request["control"] == restored.geometry_artifact_id,
                max_abs_python_to_wasm=error(request["before"], reply["before"]),
                max_abs_independent_endpoint=error(request["after"], reply["after"]),
                max_abs_wasm_full_vs_cached=error(reply["after"], reply["cached"]),
                max_abs_wasm_to_python=error(logits(restored), reply["after"]),
                max_abs_wasm_to_python_cached=error(cached, reply["after"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    first = modes.add_parser("start")
    first.add_argument("directory", type=Path)
    first.add_argument("--arm", required=True, choices=("uniform", "keyed"))
    modes.add_parser("verify").add_argument("directory", type=Path)
    args = parser.parse_args()
    result = start(args.directory, args.arm) if args.command == "start" else verify(args.directory)
    print(json.dumps(result, indent=2, allow_nan=False))
