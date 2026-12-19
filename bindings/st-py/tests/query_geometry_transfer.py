"""CPU-only interoperability test. Pass the Node-target wasm-bindgen JS path."""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import subprocess

import spiraltorch as st

ROOT = Path(__file__).resolve().parents[2]
NODE = ROOT / "st-wasm" / "tests"
CASE = json.loads((ROOT / "fixtures/query_geometry.json").read_text())
WEIGHTS = json.loads((NODE / "native_causal_lm_cache_fixture.json").read_text())
BASES = (
    "metric",
    "axis:0",
    "energy",
    "signed_cosine",
    "signed_tangent",
    "signed_poincare",
)


def model():
    return st.NativeCausalLm.from_gpt2(
        WEIGHTS["cases"][0]["config"],
        st.SafeTensorArchive.from_bytes(base64.b64decode(WEIGHTS["weights"])),
    )


def step(router):
    return router.qkv_loss_gradients(CASE["windows"], [2, 5], labels=CASE["labels"])


def observe(router):
    x = CASE["windows"][:4]
    loss = step(router)
    assert loss.target_tokens == 5
    cached = (
        router.prefill(x[:2], max_cache_values=4096).with_suffix(x[2:]).next_logits()
    )
    return loss, {
        "parameters": router.parameters,
        "weights": router.qkv_weights,
        "loss": [loss.loss],
        "gradient": loss.gradients,
        "qkv": loss.qkv_gradients,
        "logits": router.forward(x, [1, 4], last_only=True)[0],
        "cached": cached,
    }


def run(base, energy, basis, incoming=None, *, adamw=False):
    if incoming is None:
        bind = base.query_energy if energy else base.query_geometry
        controls = {k: CASE[k] for k in ("curvature", "radius", "raw_gain", "decay")}
        gate = bind(CASE["layer"], CASE["parameters"], **controls).with_score_basis(
            basis
        )
        if adamw:
            opt = gate.adamw(0.9, 0.999, 1e-5)
            opt = opt.step(step(gate), 1 / 256, 1 / 512, 0, 0.01)
            opt = opt.step(step(opt.router()), 1 / 256, 0, 0, 0.01)
        else:
            state = step(gate).sgd_joint(0.125, 0.125)
    else:
        raw = base64.b64decode(incoming["bytes"], validate=True)
        if adamw:
            opt = base.restore_query_adamw(raw, incoming["pin"])
        else:
            state = base.restore_query_geometry(raw, incoming["pin"])
    if adamw:
        assert opt.steps == (2, 1) and opt.revision == 2
        state = opt.router()
    assert state.score_basis == basis and state.uses_innovation_energy == energy
    data, pin = (opt if adamw else state).checkpoint_with_id()
    assert pin == "sha256:" + hashlib.sha256(data).hexdigest()
    if incoming is not None:
        assert data == raw and pin == incoming["pin"]
    gradient, before = observe(state)
    if adamw:
        advanced = opt.step(gradient, 1 / 256, 1 / 512, 0, 0.01)
        assert advanced.steps == (3, 2) and advanced.revision == 3
        next_gate = advanced.router()
    else:
        next_gate = gradient.sgd_joint(0.125, 0.125)
    _, after = observe(next_gate)
    return {
        "adamw": adamw,
        "energy": energy,
        "basis": basis,
        "pin": pin,
        "bytes": base64.b64encode(data).decode("ascii"),
        "before": before,
        "after": after,
    }


def max_gap(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def check(source, dest, direction):
    fields = {
        "parameters": 6,
        "weights": 27,
        "loss": 1,
        "gradient": 6,
        "qkv": 27,
        "logits": 11,
        "cached": 11,
    }
    for key in ("energy", "basis", "pin", "bytes", "adamw"):
        assert source[key] == dest[key], (direction, key)
    for key in ("parameters", "weights"):
        assert source["before"][key] == dest["before"][key]
    errors = {}
    for point in ("before", "after"):
        a, b = source[point], dest[point]
        cache_gap = 0.0
        for obs in (a, b):
            for k, n in fields.items():
                assert len(obs[k]) == n and all(map(math.isfinite, obs[k]))
            cache_gap = max(cache_gap, max_gap(obs["cached"], obs["logits"]))
        errors[point] = {k: max_gap(a[k], b[k]) for k in fields}
        errors[point]["cache_vs_full"] = cache_gap
        assert max(errors[point].values()) <= 1e-5, (direction, point, errors)
    print(
        json.dumps(
            {
                "direction": direction,
                "optimizer": "adamw" if source["adamw"] else "sgd",
                "basis": source["basis"],
                "energy": source["energy"],
                "pin": source["pin"],
                "max_abs": errors,
            }
        ),
        flush=True,
    )


def main(package, *, adamw=False):
    if not __debug__:
        raise RuntimeError("This test requires Python assertions")
    cases = [(energy, basis) for energy in (False, True) for basis in BASES]
    native = model()
    sent = [run(native, *case, adamw=adamw) for case in cases]
    js = subprocess.run(
        [
            "node",
            str(NODE / "query_geometry_transfer.cjs"),
            str(Path(package).resolve()),
        ],
        input=json.dumps(sent, allow_nan=False),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=60,
    )
    replies = json.loads(js.stdout)
    fresh = model()
    for case, original, reply in zip(cases, sent, replies, strict=True):
        check(original, reply["restored"], "python-to-wasm")
        check(
            reply["native"],
            run(fresh, *case, reply["native"], adamw=adamw),
            "wasm-to-python",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package")
    parser.add_argument(
        "--adamw", action="store_true", help="resume AdamW instead of SGD"
    )
    args = parser.parse_args()
    main(args.package, adamw=args.adamw)
