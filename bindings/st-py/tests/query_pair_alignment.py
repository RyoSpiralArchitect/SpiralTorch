# SPDX-License-Identifier: AGPL-3.0-or-later
"""Transport a frozen synthetic readout using only matched Q anchors to infer the frame."""

import argparse
import json
import math
from collections import Counter

import spiraltorch as st

from query_mass_distill import pinned, restore
from query_pair_binding import PAIRS, SEEDS, STRIDE, WIDTH, digest, panels, prompts
from query_pair_coupling import measure
from query_pair_frame import challenge, max_gap, score
from query_pair_tempering import heldout


def fit(policy, source, target, weights):
    n = 128
    for f in (source, target):
        assert len(f) == n * STRIDE
        assert not any(v for i, v in enumerate(f) if i % STRIDE >= 2 * WIDTH)
    # Opposite cue in the training quartet; other prompt coordinates fixed.
    swapped = [target[(i ^ 2)*STRIDE + k] for i in range(n) for k in range(STRIDE)]
    assert all(v == (-target[i] if i % STRIDE < WIDTH else target[i]) for i, v in enumerate(swapped))

    def solve(rows):
        t = policy.fit_pair_alignment(n, PAIRS, source, rows)
        assert t.frame is None and t.ranks == [2]
        return dict(ranks=t.ranks, errors=t.max_relative_errors, weights=t.transport_pair_binding(weights))

    def cue_only(xs):
        return [v if i % STRIDE < WIDTH else 0. for i, v in enumerate(xs)]

    partial = policy.fit_pair_alignment(n, PAIRS, cue_only(source), cue_only(target))
    assert partial.ranks == [1]
    try:
        partial.transport_pair_binding(weights)
    except ValueError as exc:
        assert "not supported" in str(exc)
    else:
        raise AssertionError("map with missing slot direction was accepted")
    try:
        policy.fit_pair_alignment(n, PAIRS, source, swapped[:STRIDE] + target[STRIDE:])
    except ValueError as exc:
        assert "common head-local isometry" in str(exc)
    else:
        raise AssertionError("one inconsistent correspondence was accepted")
    return dict(binding=solve(target), swapped=solve(swapped), missing_rejected=True, inconsistent_rejected=True)


def fresh(plan):
    previous = panels(plan)
    _, binding, _ = prompts(previous)
    earlier = challenge(binding)
    used = {tuple(r[:5]) for sets in (previous, heldout(previous), binding) for h in sets.values()
            for group in h.values() for r in group}
    used.update(tuple(r[:5]) for rows in earlier.values() for r in rows)
    assert len(used) == 73728
    tests = {}
    for panel, rows in earlier.items():
        out = []
        for a, cue, x, y, b, j in rows:
            # One pressure step instead of two. Keep diametrically opposed
            # symbols, token roles, source IDs and the sign of each key.
            right = 8 + 32 * (((x-8)//32 + 1) % 4) + (y-8) % 32
            prompt = (a, cue, x, right, b)
            assert prompt not in used
            used.add(prompt)
            assert (right - x) % 4 == 2
            item, = (u for u in (x, right) if (u-8)//8 % 2 == cue-136)
            bank = (b-138)//5 % 2 if (a < 158) == (b < 158) else x % 8 // 4
            assert j == item % 4 + 4*bank
            out.append([*prompt, j])
        assert len(out) == 2048 and Counter(r[-1] for r in out) == dict.fromkeys(range(8), 256)
        tests[panel] = out
    return tests


def compare(rows, result, error):
    logits = result["logits"]
    m = result["metrics"]
    gap = max_gap(logits["binding"], logits["oracle"])
    complete = {k: measure(rows, z)[1] for k, z in logits.items()}
    equivalent = error <= 2e-5 and gap <= 2e-4 and complete["binding"] == complete["oracle"]
    cue = all(m["binding"]["nll"] < m[k]["nll"] and not m[k]["lost"] for k in ("stale", "swapped"))
    return dict(equivalent=equivalent, cue=cue, max_gap=gap, map_error=error)


def run_score(model, anchors, inputs):
    from query_pair_anchors import prepare

    cross, binding, frame, temper, fitted = (pinned(*inputs[i:i+2]) for i in range(0, 10, 2))
    assert anchors["pins"] == dict(zip(("cross", "binding", "frame"), inputs[1:6:2], strict=True))
    assert anchors == prepare(cross, binding, frame, anchors["pins"])
    assert temper["schema"] == "st.query_pair_tempering.fit.v1"
    assert binding["source"]["temper"] == inputs[7]
    assert temper["source"]["cross"] == inputs[1]
    assert fitted["schema"] == "st.query_pair_alignment.fit.v1"
    assert fitted["anchors"] == digest(anchors)
    tests = fresh(cross["plan"])
    result = dict(schema="st.query_pair_alignment.score.v1", fit_sha256=inputs[-1],
                  anchors=digest(anchors), panels=tests, orders=[])
    jobs = zip(SEEDS, anchors["orders"], frame["orders"], temper["orders"], fitted["orders"], strict=True)
    for seed, src, known, prior, fit_record in jobs:
        assert seed == src["seed"] == known["seed"] == prior["seed"] == fit_record["seed"]
        assert src["parent"] == known["parent"] == prior["parent"] == fit_record["parent"]
        entry = dict(seed=seed, parent=src["parent"], gates={})
        for name, saved in zip(("quarter", "dense"), fit_record["targets"], strict=True):
            policy = restore(model, known[name])
            maps = dict(oracle=known[name]["moved"], stale=src["weights"],
                        binding=saved["binding"]["weights"], swapped=saved["swapped"]["weights"])
            error = math.dist(maps["binding"], maps["oracle"])
            entry[name] = {k: score(policy, rows, prior["fits"]["local"], maps) for k, rows in tests.items()}
            entry["gates"][name] = {k: compare(rows, entry[name][k], error) for k, rows in tests.items()}
            assert policy.checkpoint_with_id() == (bytes(known[name]["checkpoint"]), known[name]["id"])
        result["orders"].append(entry)
    result["passes"] = {k: sum(g[k] for o in result["orders"]
                               for group in o["gates"].values() for g in group.values())
                        for k in ("equivalent", "cue")}
    return result


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchors")
    parser.add_argument("sha256")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--fit", action="store_true")
    modes.add_argument("--score", nargs=10, metavar="PINNED",
                       help="cross, binding, frame, temper and fitted artifacts, each followed by SHA256")
    args = parser.parse_args()
    anchors = pinned(args.anchors, args.sha256)
    assert anchors["schema"] == "st.query_pair_anchors.v1"
    archive = st.SafeTensorArchive.from_bytes(bytes(anchors["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(anchors["config"]), archive)
    if args.fit:
        # Only the shape/limits of an untrained owner are used. No forward pass.
        gate = model.query_geometry(0, [0.] * (WIDTH+1), curvature=-1., radius=0.8, raw_gain=2., decay=0.5)
        policy = gate.blend(gate, gate, [0.] * 6)
        result = dict(schema="st.query_pair_alignment.fit.v1", anchors=digest(anchors), orders=[])
        for seed, src in zip(SEEDS, anchors["orders"], strict=True):
            assert seed == src["seed"] and len(src["targets"]) == 2
            targets = [fit(policy, src["source"], target, src["weights"]) for target in src["targets"]]
            result["orders"].append(dict(seed=seed, parent=src["parent"], targets=targets))
    else:
        result = run_score(model, anchors, args.score)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
