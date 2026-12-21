"""Replay trusted switch, discovery or alignment reports via Python and Node/WASM."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess

import spiraltorch as st


def prompts_for(plan):
    cases = []
    for field in ("conflict", "agree"):
        assert len(plan[field]) == 3072
        for r, level, bank in itertools.product(range(3), range(4), range(2)):
            # One intact octet for each query amplitude, key pressure and bank.
            group = (4 * r + level) * 2 + bank
            start = 128 * group + 8 * ((r + level + bank) % 16)
            cases.extend((field, i) for i in range(start, start + 8))
    prompts = [plan[field][i][:4] for field, i in cases]
    assert len(set(map(tuple, prompts))) == len(prompts) == 384
    return cases, prompts


def compact(logits, weights):
    assert len(logits) == 178 and not any(logits[8:])
    assert len(weights) in (3, 12)
    return [*logits[:8], *weights[-3:]]


def fit_directions(base, plan):
    anchor = plan["anchor"]
    start = base.restore_query_blend(bytes(anchor["checkpoint"]), anchor["id"])
    rows = [plan["train"][i] for i in plan["fit_indices"]]
    assert len(rows) == 64
    ids = list(itertools.chain.from_iterable(rows))
    fitted = start.fit_query_directions(ids, [64, 5], pair_mix=0.5)
    assert fitted.parameters == [0.0] * 6
    return dict(anchor=anchor, ids=ids, directions=fitted.query_directions)


def check(report, wasm):
    plan = report["plan"]
    discovery = plan["schema"] == "st.query_compass_discovery.v1"
    competition = plan["schema"] == "st.query_compass_competition.v1"
    proxy = plan["schema"] == "st.query_compass_proxy.v1"
    parity = plan["schema"] == "st.query_compass_parity.v1"
    mass = plan["schema"] == "st.query_compass_mass.v1"
    frozen = mass or plan["schema"] == "st.query_compass_frozen.v1"
    alignment = (
        frozen
        or parity
        or proxy
        or competition
        or plan["schema"] == "st.query_compass_alignment.v1"
    )
    assert discovery or alignment or plan["schema"] == "st.query_compass_switch.v1"
    archive = bytes(plan["archive"])
    assert hashlib.sha256(archive).hexdigest() == plan["sha256"]
    config = json.dumps(plan["config"])
    base = st.NativeCausalLm.from_gpt2(config, st.SafeTensorArchive.from_bytes(archive))
    cases, prompts = prompts_for(plan)
    axes = {"static": None, "radial": None, "nuisance": 4, "instruction": 3}
    fit = None
    if discovery:
        axes = {"axis3": 3, "axis4": 4, "oracle": None, "sham": None, "learned": None}
    derived = {}
    if frozen:
        axes = dict.fromkeys(("amplitude", "radial_even", "radial_odd"))
        if mass:
            axes = dict.fromkeys(
                ("amplitude", "radial_odd", "read_odd", "mass_even", "mass_odd")
            )
            assert plan["vocabulary_pairs"] == [0, 4, 1, 5, 2, 6, 3, 7]
        assert plan["direction_fit_predictions"] == 0
        assert plan["arms"] == list(axes)
        pins = dict(zip((17, 41, 97), plan["parent_ids"], strict=True))
    elif proxy:
        axes = dict.fromkeys(("additive", "square", "amplitude", "proxy"))
        assert plan["proxy"] == {"parent": "amplitude", "map": [1, -8], "updates": 0}
        derived["proxy"] = "amplitude"
    elif parity:
        derived = {
            "even_removed": "radial_even",
            "odd_removed": "radial_odd",
        }
        assert plan["ablations"] == [[parent, name] for name, parent in derived.items()]
        axes = dict.fromkeys(("amplitude", *derived.values(), *derived))
    elif competition:
        axes = dict.fromkeys(("additive", "signed", "amplitude", "competition"))
    elif alignment:
        axes = dict.fromkeys(("direction", "magnitude", "additive", "signed"))
    if (discovery or alignment) and not frozen:
        fit = fit_directions(base, plan)
    expected = set(itertools.product(axes, (17, 41, 97)))
    parents = {
        (t["seed"], t["arm"]): {"id": t["id"], "checkpoint": t["checkpoint"]}
        for t in report["trials"]
        if t["arm"] in derived.values() or (frozen and t["arm"] == "amplitude")
    }
    requests = []
    native = []
    for trial in report["trials"]:
        arm = trial["arm"]
        expected.remove((arm, trial["seed"]))
        raw, pin = bytes(trial["checkpoint"]), trial["id"]
        assert pin == "sha256:" + hashlib.sha256(raw).hexdigest()
        blend = base.restore_query_blend(raw, pin)
        assert blend.query_axis == axes[arm]
        assert blend.checkpoint_with_id() == (raw, pin)
        directions = blend.query_directions
        frozen_parent = None
        pairs = None
        assert (directions is not None) == (
            alignment or (discovery and axes[arm] is None)
        )
        if frozen:
            assert len(trial["trace"]) == (
                0 if arm in ("amplitude", "read_odd") else 64
            )
            original = parents[trial["seed"], "amplitude"]
            assert original["id"] == pins[trial["seed"]]
            if arm != "amplitude":
                frozen_parent = original
                restored = blend.without_amplitude_interaction()
                if mass and arm != "radial_odd":
                    pairs = plan["vocabulary_pairs"]
                assert restored.checkpoint_with_id() == (
                    bytes(original["checkpoint"]),
                    original["id"],
                )
        elif arm == "learned" or alignment:
            assert directions == fit["directions"]
        if alignment:
            mode = "square" if arm == "proxy" else arm
            if pairs:
                mode = "radial_even" if arm == "mass_even" else "radial_odd"
            if parity and arm in derived:
                mode = "amplitude"
            assert blend.feature_kind == (
                "query_directions" if arm == "direction" else "query_value_" + mode
            )
        parent = None
        if arm in derived:
            assert not trial["trace"]
            parent = parents[trial["seed"], derived[arm]]
            fitted = base.restore_query_blend(bytes(parent["checkpoint"]), parent["id"])
            mapped = (
                fitted.without_amplitude_interaction()
                if parity
                else fitted.with_amplitude_proxy(*plan["proxy"]["map"])
            )
            assert mapped.checkpoint_with_id() == (raw, pin)
        requests.append(
            dict(
                parent=parent,
                frozen_parent=frozen_parent,
                pairs=pairs,
                axis=axes[arm],
                id=pin,
                checkpoint=list(raw),
                directions=directions,
                kind=blend.feature_kind,
            )
        )
        samples = []
        for prompt in prompts:
            full = blend.forward(prompt, [1, 4], last_only=True)
            cached = blend.prefill(prompt[:2], max_cache_values=4096).with_suffix(
                prompt[2:]
            )
            direct, weights = full
            suffix = cached.next_logits()
            if pairs:
                prior, _ = restored.forward(prompt, [1, 4], last_only=True)
                branch = restored.prefill(
                    prompt[:2], max_cache_values=4096
                ).with_suffix(prompt[2:])
                direct = blend.pair_mass_logits(prior, direct, pairs)
                suffix = blend.pair_mass_logits(branch.next_logits(), suffix, pairs)
            samples.append(
                [compact(direct, weights), compact(suffix, cached.last_weights)]
            )
        native.append(samples)
    assert not expected
    peer = (
        Path(__file__).resolve().parents[2] / "st-wasm/tests/query_switch_transfer.cjs"
    )
    result = subprocess.run(
        ["node", str(peer), str(wasm.resolve())],
        input=json.dumps(
            dict(
                config=config,
                archive=list(archive),
                prompts=prompts,
                requests=requests,
                fit=fit,
            )
        ),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=120,
    )
    errors = {"python": 0.0, "wasm": 0.0}
    reads = 0
    reply = json.loads(result.stdout)
    if fit is not None:
        errors["direction"] = max(
            abs(a - b)
            for a, b in zip(fit["directions"], reply["directions"], strict=True)
        )
        assert errors["direction"] <= 1e-5
    for trial, py, js in zip(
        report["trials"], native, reply["predictions"], strict=True
    ):
        assert js["id"] == trial["id"]
        for (field, i), a, b in zip(cases, py, js["reads"], strict=True):
            target = trial[field]["logits"][i] + trial[field]["read_weights"][i]
            assert len(target) == 11 and all(map(math.isfinite, target))
            for name, modes in (("python", a), ("wasm", b)):
                assert len(modes) == 2
                for values in modes:
                    assert all(map(math.isfinite, values))
                    err = max(abs(x - y) for x, y in zip(values, target, strict=True))
                    assert err <= 1e-5, (name, js["id"], field, i, err)
                    errors[name] = max(errors[name], err)
                    reads += 1
    assert reads == len(axes) * 3 * len(prompts) * 2 * 2
    print(json.dumps(dict(checkpoints=len(requests), reads=reads, max_error=errors)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wasm", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    check(json.loads(args.report.read_bytes()), args.wasm)
