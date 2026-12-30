"""Cross the native/WASM boundary with artificial scores, no decoder or GPU."""
import json
import math
from itertools import product
from pathlib import Path
import struct
import subprocess
import sys

FLAGS = ("roundtable", "golden", "desire", "topos", "blackcat")
WINDOW = b"\x00K=1;\xffK=0;?K="
PROBE = b"\xffK=0;\x00K=1;\xffK="
LOGITS = [-20.0] * 256
LOGITS[48] = LOGITS[49] = 0.0


def adapters():
    from spiraltorch.nn import ByteCouncil

    for bits in product([False, True], repeat=len(FLAGS)):
        config = dict(zip(FLAGS, bits))
        model = ByteCouncil(**config)
        model.observe(WINDOW, LOGITS, 49)
        yield config, model


def request():
    return {
        "window": list(WINDOW),
        "probe": list(PROBE),
        "logits": list(LOGITS),
        "cases": [
            {"config": config, "original": model.to_bytes().hex()}
            for config, model in adapters()
        ],
    }


def compare(model, actual, window=WINDOW):
    expected = model.predict(window, LOGITS)
    assert expected.keys() == actual.keys()
    for key in expected.keys() - {"logits"}:
        assert actual[key] == expected[key], key
    # JS receives shortest decimal representations of f32 scores.
    assert struct.pack("<256f", *expected["logits"]) == struct.pack("<256f", *actual["logits"])


def check(sent, replies):
    from spiraltorch.nn import ByteCouncil

    if not __debug__:
        raise RuntimeError("run the contract with Python assertions enabled")
    assert sent["window"] == list(WINDOW) and sent["probe"] == list(PROBE)
    assert sent["logits"] == LOGITS
    assert len(sent["cases"]) == len(replies) == 2 ** len(FLAGS)
    restored = []
    for case, row, bits in zip(sent["cases"], replies, product([False, True], repeat=len(FLAGS))):
        config = dict(zip(FLAGS, bits))
        assert case["config"] == row["config"] == config
        # Compare with what crossed the boundary, not a local re-creation.
        original = bytes.fromhex(case["original"])
        assert bytes.fromhex(row["echo"]) == original, ("transport", config)
        model = ByteCouncil.from_bytes(original)
        assert model.observations == 1 and model.to_bytes() == original
        compare(model, row["before"])
        resumed = ByteCouncil.from_bytes(bytes.fromhex(row["updated"]))
        assert resumed.observations == 2 and resumed.to_bytes().hex() == row["updated"]
        compare(resumed, row["after"])
        compare(resumed, row["probe"], PROBE)
        restored.append((config, row, model, resumed))

    # Finish all transport checks before testing numerical reproducibility.
    for config, row, model, resumed in restored:
        # This fixed probe also requires an identical next update starting
        # from those bytes. It is not a universal floating-point guarantee.
        metrics = model.observe(WINDOW, LOGITS, 48)
        assert row["metrics"].keys() == metrics.keys()
        for key, value in metrics.items():
            if key in ("gate_step_l2", "raw_nll", "selected_nll"):
                assert math.isclose(value, row["metrics"][key], rel_tol=1e-12, abs_tol=1e-12), key
            else:
                assert value == row["metrics"][key], key
        compare(model, row["after"])
        compare(model, row["probe"], PROBE)
        assert resumed.to_bytes() == model.to_bytes(), ("independent update", config)
    return {"roundtrips": len(replies), "independent_updates_bit_identical": len(restored)}


def main(glue):
    if not __debug__:
        raise RuntimeError("run the contract with Python assertions enabled")
    peer = Path(__file__).with_name("byte_lm_council_peer.mjs")
    sent = request()
    raw = subprocess.check_output(
        ["node", str(peer), str(Path(glue).resolve())],
        input=json.dumps(sent, allow_nan=False).encode("ascii"),
        timeout=120,
    )
    print(json.dumps(check(sent, json.loads(raw))))


if __name__ == "__main__":
    main(sys.argv[1])
