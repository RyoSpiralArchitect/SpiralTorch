# SPDX-License-Identifier: AGPL-3.0-or-later
"""Calibrate a transported map on eight labeled synthetic training examples."""

import argparse
import base64
import hashlib
import json
import math
import struct
from collections import Counter

from query_pair_anchors import load

TRAIN = (128, 130, 208, 210, 2176, 2178, 2256, 2258)
FRAMES = ("quarter", "dense")
PARENTS = ("cross", "binding", "frame", "alignment")


def other(row):
    # Exchange items, never the source bank.
    j = row[-1]
    x, y = row[2] % 4, row[3] % 4
    assert x != y and j % 4 in (x, y)
    return 4 * (j // 4) + (y if j % 4 == x else x)


def prepare(inputs):
    from query_pair_anchors import prepare as paired_anchors

    cross, binding, frames, alignment = (load(*inputs[i:i+2]) for i in range(0, 8, 2))
    pins = dict(zip(PARENTS, inputs[1:8:2], strict=True))
    anchors = paired_anchors(cross, binding, frames, {k: pins[k] for k in PARENTS[:3]})
    assert alignment["schema"] == "st.query_pair_alignment.fit.v1"
    encoded = json.dumps(anchors, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == alignment["anchors"]
    examples = [binding["train"][i] for i in TRAIN]
    assert Counter(row[-1] for row in examples) == dict.fromkeys(range(8), 1)
    result = dict(schema="st.query_pair_orientation.sample.v1", config=anchors["config"],
                  archive=anchors["archive"], pins=pins, examples=examples, orders=[])
    for obs, fit in zip(frames["orders"], alignment["orders"], strict=True):
        assert obs["seed"] == fit["seed"] and obs["parent"] == fit["parent"]
        entry = dict(seed=obs["seed"], parent=obs["parent"], samples=[])
        for name, t in zip(FRAMES, fit["targets"], strict=True):
            raw = base64.b64decode(obs[name]["features"], validate=True)
            f = [x for i in TRAIN for x in struct.unpack_from("<52f", raw, 4*52*i)]
            z = [obs[name]["logits"][i] for i in TRAIN]
            entry["samples"].append(dict(features=f, logits=z, matched=t["binding"]["weights"],
                                         swapped=t["swapped"]["weights"]))
        result["orders"].append(entry)
    return result


def calibrate(policy, examples, record):
    from query_mass_calibration import padded
    from query_pair_binding import PAIRS, STRIDE, WIDTH

    features, z = record["features"], padded(record["logits"])
    y = [r[-1] for r in examples]
    wrong = [other(examples[0]), *y[1:]]
    prior = record["swapped"]

    def solve(logits, labels, f, weights):
        fit = policy.calibrate_pair_binding(len(labels), logits, labels, PAIRS, f, weights)
        return dict(gain=fit.gain, informative=fit.informative_rows, weights=fit.weights)

    # Counterbalance each observation with an exactly opposite cue but
    # identical logits, label and value support. No extra decoder reads.
    mirror = [-x if i % STRIDE < WIDTH else x for i, x in enumerate(features)]
    return dict(binding=solve(z, y, features, prior),
                preserved=solve(z, y, features, record["matched"]),
                noisy=solve(z, wrong, features, prior),
                balanced=solve(z+z, y+y, features+mirror, prior),
                refit=policy.fit_pair_binding(len(y), z, y, PAIRS, features))


def panels(plan):
    from query_pair_alignment import fresh

    # Opposed symbols were tested at pressure offsets two and one. The
    # coupling, tempering and binding predecessors used adjacent symbols.
    seen = set()
    tests = {}
    for panel, rows in fresh(plan).items():
        out = []
        for a, cue, x, y, b, j in rows:
            assert (y-x) % 4 == 2 and ((y-8)//32 - (x-8)//32) % 4 == 1
            right = 8 + 32 * (((x-8)//32 + 3) % 4) + (y-8) % 32
            prompt = (a, cue, x, right, b)
            assert prompt not in seen
            seen.add(prompt)
            out.append([*prompt, j])
        assert len(out) == 2048 and Counter(r[-1] for r in out) == dict.fromkeys(range(8), 256)
        tests[panel] = out
    return tests


def compare(rows, output):
    from query_pair_frame import max_gap
    from query_pair_coupling import measure

    logits, m = output["logits"], output["metrics"]
    # Expected risk if an item label (not its source) flips with probability 1/8.
    # This is an analytical sensitivity check, not another set of predictions.
    risk = {}
    for arm, scores in logits.items():
        gaps = [z[row[-1]] - z[other(row)] for row, z in zip(rows, scores, strict=True)]
        risk[arm] = m[arm]["nll"] + math.fsum(gaps) / (8*len(rows))
    expected = measure(rows, logits["matched"])[1]
    gap = max(max_gap(logits[arm], logits["matched"]) for arm in ("binding", "preserved"))
    recovered = gap <= 2e-4 and all(measure(rows, logits[arm])[1] == expected
                                   for arm in ("binding", "preserved"))
    return dict(recovered=recovered, gap=gap, risk=risk,
                abstained=logits["balanced"] == logits["base"],
                improved=m["binding"]["nll"] < m["swapped"]["nll"] and not m["swapped"]["lost"],
                noise_helped=risk["noisy"] < risk["binding"])


def run(model, sample, pin, inputs):
    from query_mass_distill import restore
    from query_pair_binding import SEEDS, WIDTH
    from query_pair_frame import score

    result = dict(schema="st.query_pair_orientation.fit.v1", sample=pin, orders=[])
    if not inputs:
        gate = model.query_geometry(0, [0.] * (WIDTH+1), curvature=-1., radius=0.8, raw_gain=2., decay=0.5)
        policy = gate.blend(gate, gate, [0.] * 6)
        for seed, src in zip(SEEDS, sample["orders"], strict=True):
            assert seed == src["seed"] and len(src["samples"]) == 2
            fits = [calibrate(policy, sample["examples"], s) for s in src["samples"]]
            result["orders"].append(dict(seed=seed, parent=src["parent"], fits=fits))
        return result

    assert sample == prepare(inputs[:8])
    cross, frame, temper, fitted = (load(*inputs[i:i+2]) for i in (0, 4, 8, 10))
    assert load(*inputs[2:4])["source"]["temper"] == inputs[9]
    assert temper["source"]["cross"] == inputs[1]
    assert fitted["schema"] == result["schema"] and fitted["sample"] == pin
    tests = panels(cross["plan"])
    result.update(schema="st.query_pair_orientation.score.v1", panels=tests, fit_sha256=inputs[-1])
    jobs = zip(SEEDS, sample["orders"], frame["orders"], temper["orders"], fitted["orders"], strict=True)
    for seed, src, known, prior, fit_record in jobs:
        assert seed == src["seed"] == known["seed"] == prior["seed"] == fit_record["seed"]
        assert src["parent"] == known["parent"] == prior["parent"] == fit_record["parent"]
        entry = dict(seed=seed, parent=src["parent"], gates={})
        for name, saved, raw in zip(FRAMES, fit_record["fits"], src["samples"], strict=True):
            policy = restore(model, known[name])
            maps = {k: saved[k]["weights"] for k in ("binding", "preserved", "noisy", "balanced")}
            maps.update(refit=saved["refit"], matched=raw["matched"], swapped=raw["swapped"])
            entry[name] = {k: score(policy, rows, prior["fits"]["local"], maps) for k, rows in tests.items()}
            entry["gates"][name] = {k: compare(rows, entry[name][k]) for k, rows in tests.items()}
            assert policy.checkpoint_with_id() == (bytes(known[name]["checkpoint"]), known[name]["id"])
        result["orders"].append(entry)
    result["passes"] = {k: sum(g[k] for o in result["orders"]
                               for group in o["gates"].values() for g in group.values())
                        for k in ("recovered", "abstained", "improved", "noise_helped")}
    return result


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", nargs=8, metavar="PINNED",
                       help="cross, binding, frames, alignment, each followed by SHA256")
    modes.add_argument("--fit", nargs=2, metavar=("SAMPLE", "SHA256"))
    modes.add_argument("--score", nargs=14, metavar="PINNED",
                       help="sample, cross, binding, frames, alignment, temper, fit, each followed by SHA256")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.prepare)
    else:
        import spiraltorch as st

        path, pin, *inputs = args.fit or args.score
        sample = load(path, pin)
        assert sample["schema"] == "st.query_pair_orientation.sample.v1"
        archive = st.SafeTensorArchive.from_bytes(bytes(sample["archive"]))
        model = st.NativeCausalLm.from_gpt2(json.dumps(sample["config"]), archive)
        result = run(model, sample, pin, inputs)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
