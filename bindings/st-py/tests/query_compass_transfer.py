"""Replay Rust compass, diagonal, payload or self-bias via Python and Node/WASM."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess

import spiraltorch as st


ODD = ("odd_poincare", "odd_past")


def payload_frames(report, wasm):
    plan = report["plan"]
    frames = plan["frames"]
    test = plan["test"]
    independent = plan["schema"] == "st.query_compass_self.v1"
    bases = ("odd_past",) if independent else (*ODD, "signed_cosine")
    assert len(test) == 768 and len(report["trials"]) == 12 * len(bases)
    assert [(f["oblique"], f["current"]) for f in frames] == list(
        itertools.product((False, True), repeat=2)
    )
    # One complete pair per read, key pressure and bank. Cycle the symbol,
    # stronger role and slot order independently of the predictions.
    indices = []
    for r, level, bank in itertools.product(range(3), range(4), range(2)):
        symbol = (r + level + bank) % 4
        swap = (level + bank) % 2
        strong = (r + level // 2 + bank) % 2
        group = (4 * r + level) * 2 + bank
        i = 32 * group + 8 * symbol + 4 * swap + 2 * strong
        assert test[i][4] == bank * 4 + symbol
        assert test[i + 1][4] == bank * 4 + (symbol + 2) % 4
        indices.extend((i, i + 1))
    for index, frame in enumerate(frames):
        trials = [t for t in report["trials"] if t["frame"] == index]
        expected = set(itertools.product(bases, (17, 41, 97)))
        for trial in trials:
            expected.remove((trial["basis"], trial["seed"]))
            assert ("zero_replay" in trial) == independent
            assert ("diagonal_replay" in trial) == (not independent and trial["basis"] in ODD)
        assert not expected
        yield check_frame(
            wasm, frame, frame["archive"], test, indices, trials, payload=True
        )


def check(report, wasm):
    plan = report["plan"]
    if plan["schema"] in {"st.query_compass_payload.v1", "st.query_compass_self.v1"}:
        results = list(payload_frames(report, wasm))
        total = 4608 if plan["schema"] == "st.query_compass_self.v1" else 11520
        assert sum(r["reads"] for r in results) == total
        print(json.dumps(dict(frames=results)))
        return
    frame = plan["frames"][0]
    diagonal = plan["schema"] == "st.query_compass_diagonal.v1"
    assert diagonal or plan["schema"] == "st.query_compass.v1"
    assert frame["radius"] == 1 and not frame["quarter"]
    test = plan["test"]
    if diagonal:
        # One opposite-label pair, all reads, key pressures and slot orders.
        bases = ODD
        indices = [i for i in range(len(test)) if test[i - i % 2][-1] == 0]
        assert len(indices) == 96
        assert all(test[i][-1] == (i % 2) * 3 for i in indices)
    else:
        bases = ("axis:0", "signed_cosine", "signed_tangent", "signed_poincare")
        indices = [0, 1]
    trials = report["trials"]
    expected = set(
        itertools.product(bases, (17, 41, 97), (True,) if diagonal else (False, True))
    )
    for trial in trials:
        expected.remove((trial["basis"], trial["seed"], trial["joint"]))
    assert not expected
    result = check_frame(wasm, frame, plan["training_archive"], test, indices, trials)
    assert result["reads"] == (4608 if diagonal else 192)
    print(json.dumps(result))


def check_frame(wasm, frame, archive, test, indices, trials, *, payload=False):
    archive = bytes(archive)
    assert hashlib.sha256(archive).hexdigest() == frame["sha256"]
    config = json.dumps(frame["config"])
    base = st.NativeCausalLm.from_gpt2(config, st.SafeTensorArchive.from_bytes(archive))
    prompts = [test[i][:-1] for i in indices]
    assert len(set(map(tuple, prompts))) == len(prompts)
    assert all(x[1:] == y[1:] for x, y in zip(prompts[::2], prompts[1::2], strict=True))
    requests = []
    native = []
    for trial in trials:
        raw, pin = bytes(trial["checkpoint"]), trial["id"]
        assert pin == "sha256:" + hashlib.sha256(raw).hexdigest()
        gate = base.restore_query_geometry(raw, pin)
        assert gate.score_basis == trial["basis"]
        data, saved_id = gate.checkpoint_with_id()
        assert data == raw and saved_id == pin
        modes = [("direct", gate)]
        if "zero_replay" in trial:
            assert gate.self_bias == trial["self_bias"]
            modes.append(("zero_replay", gate.with_self_bias(0.0)))
        elif trial["basis"] in ODD:
            assert {trial["basis"], trial["replay_basis"]} == set(ODD)
            modes.append(
                ("diagonal_replay", gate.with_score_basis(trial["replay_basis"]))
            )
        for field, router in modes:
            request = {k: trial[k] for k in ("checkpoint", "basis", "id")}
            requests.append(dict(request, read_basis=router.score_basis,
                                 self_bias=gate.self_bias, reset=field == "zero_replay"))
            samples = [
                (
                    router.forward(x, [1, len(x)], last_only=True)[0],
                    router.prefill(x[:2], max_cache_values=4096)
                    .with_suffix(x[2:])
                    .next_logits(),
                )
                for x in prompts
            ]
            record = trial[field] if payload else trial[field][0]
            native.append(([record["logits"][i] for i in indices], samples))
    peer = (
        Path(__file__).resolve().parents[2] / "st-wasm/tests/query_compass_transfer.cjs"
    )
    result = subprocess.run(
        ["node", str(peer), str(wasm.resolve())],
        input=json.dumps(
            dict(
                config=config, archive=list(archive), prompts=prompts, requests=requests
            )
        ),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=30,
    )
    other = json.loads(result.stdout)
    errors = {"python": 0.0, "wasm": 0.0}
    reads = 0
    for request, (symbols, py), js in zip(requests, native, other, strict=True):
        assert js["id"] == request["id"]
        assert js["read_basis"] == request["read_basis"]
        assert js["self_bias"] == (0.0 if request["reset"] else request["self_bias"])
        for short, first, second in zip(symbols, py, js["reads"], strict=True):
            assert (
                len(short) == (8 if payload else 6) and len(first) == len(second) == 2
            )
            assert all(map(math.isfinite, short))
            target = short + [0.0] * (frame["config"]["vocab_size"] - len(short))
            for name, routes in (("python", first), ("wasm", second)):
                for logits in routes:
                    assert all(map(math.isfinite, logits))
                    err = max(abs(a - b) for a, b in zip(logits, target, strict=True))
                    assert err <= 1e-5, (name, request["id"], err)
                    errors[name] = max(errors[name], err)
                    reads += 1
    return dict(checkpoints=len(trials), reads=reads, max_error=errors)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wasm", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    check(json.loads(args.report.read_bytes()), args.wasm)
