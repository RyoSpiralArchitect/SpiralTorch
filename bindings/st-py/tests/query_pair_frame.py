# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test carrying versus refitting a cue-to-slot map after an actual Q/K frame change."""

import argparse
import base64
import json
import math
import struct
from collections import Counter

import spiraltorch as st

from query_mass_distill import compact, pinned, restore
from query_pair_binding import PAIRS, SEEDS, WIDTH, digest, evaluate, panels, prompts, read
from query_pair_coupling import measure


def frames():
    # A quarter turn in each of twelve disjoint planes; old cue and slot
    # coordinates are inactive. The dense frame is a signed H8 x SO(3).
    def dense(i, j):
        g = ((2, 2, -1), (-1, 2, 2), (2, -1, 2))
        flip = ((i // 3) & (j // 3)).bit_count() + int(i in (0, 2))
        return (-1)**flip * g[i % 3][j % 3] / math.sqrt(72)

    def quarter(i, j):
        return int(i - j == 12) - int(j - i == 12)

    def packed(fn):
        values = [fn(i, j) for i in range(WIDTH) for j in range(WIDTH)]
        return list(struct.unpack("<576f", struct.pack("<576f", *values)))

    return {"quarter": packed(quarter), "dense": packed(dense)}


def challenge(previous):
    # Previous panels use adjacent symbols on a four-symbol ring. Test
    # diametrically opposed symbols, keeping roles and source IDs balanced.
    tests = {}
    seen = set()
    for pattern, halves in previous.items():
        for half, prior in halves.items():
            rows = []
            for a, cue, x, y, b, j in prior:
                if (y - x) % 4 != 1:
                    continue
                symbol = (x + 2) % 4
                right = y - y % 4 + symbol
                label = j if j % 4 == x % 4 else j - j % 4 + symbol
                prompt = (a, cue, x, right, b)
                assert prompt not in seen
                seen.add(prompt)
                rows.append([*prompt, label])
            assert len(rows) == 2048
            assert Counter(row[-1] for row in rows) == dict.fromkeys(range(8), 256)
            tests[pattern + "/" + half] = rows
    return tests


def serialize(features):
    return base64.b64encode(struct.pack(f"<{len(features)}f", *features)).decode("ascii")


def fit(model, policy, training, params, previous, frame):
    moved = policy.transport_pair_binding(previous, frame)
    rotated = policy.with_query_frame(frame)
    state, pin = rotated.checkpoint_with_id()
    restored = model.restore_query_blend(state, pin)
    assert restored.checkpoint_with_id() == (state, pin)
    z, f, count = read(restored, training, params)
    refit = restored.fit_pair_binding(len(training), z, [r[-1] for r in training], PAIRS, f)
    return dict(checkpoint=list(state), id=pin, logits=compact(z), features=serialize(f),
                prefixes=count, moved=moved, refit=refit, map_error=math.dist(moved, refit))


def score(policy, rows, params, maps):
    z, f, count = read(policy, rows, params)
    outputs = {"base": compact(z)}
    for arm, w in maps.items():
        outputs[arm] = compact(policy.binding_pair_logits(len(rows), z, PAIRS, f, w))
    return dict(prefixes=count, features=serialize(f), logits=outputs, metrics=evaluate(rows, outputs))


def max_gap(a, b):
    return max(abs(u-v) for x, y in zip(a, b, strict=True) for u, v in zip(x, y, strict=True))


def gates(rows, old, new, map_error):
    ref = old["logits"]
    out = new["logits"]
    metrics = new["metrics"]
    errors = {k: max_gap(ref["base" if k == "base" else "binding"], out[k])
              for k in ("base", "binding", "refit")}
    expected = measure(rows, ref["binding"])[1]
    complete = {k: measure(rows, z)[1] for k, z in out.items()}
    valid = (map_error <= 2e-5 and max(errors.values()) <= 2e-4
             and all(complete[k] == expected for k in ("binding", "refit")))
    cue = all(metrics[k]["nll"] < metrics["stale"]["nll"]
              and all(not a or b for a, b in zip(complete["stale"], complete[k], strict=True))
              for k in ("binding", "refit"))
    return dict(errors=errors, equivalent=valid, cue=cue)


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cross", "temper", "binding"):
        parser.add_argument(key)
        parser.add_argument(key + "_sha256")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit", action="store_true")
    group.add_argument("--score", nargs=2, metavar=("FIT", "SHA256"))
    args = parser.parse_args()
    cross = pinned(args.cross, args.cross_sha256)
    temper = pinned(args.temper, args.temper_sha256)
    binding = pinned(args.binding, args.binding_sha256)
    plan = cross["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    assert plan["maps"]["controlled"] == PAIRS
    train, old, prev = prompts(panels(plan))
    assert temper["schema"] == "st.query_pair_tempering.fit.v1"
    assert temper["source"]["cross"] == args.cross_sha256 and temper["source"]["panels"] == prev
    assert binding["schema"] == "st.query_pair_binding.fit.v1" and binding["train"] == train
    assert binding["source"] == dict(temper=args.temper_sha256, train=digest(train), panels=digest(old))
    matrices = frames()
    tests = challenge(old)
    source = dict(binding=args.binding_sha256, frames=digest(matrices), panels=digest(tests))
    result = dict(schema="st.query_pair_frame.fit.v1", source=source, frames=matrices, orders=[])
    if args.score:
        fitted = pinned(*args.score)
        assert fitted["schema"] == result["schema"] and fitted["source"] == source
        assert fitted["frames"] == matrices and len(fitted["orders"]) == 3
        result.update(schema="st.query_pair_frame.score.v1", panels=tests, fit_sha256=args.score[1])
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    jobs = zip(SEEDS, plan["parent_ids"], cross["groups"]["orders"],
               temper["orders"], binding["orders"], strict=True)
    for i, (seed, pin, saved, prior, trained) in enumerate(jobs):
        assert seed == saved["seed"] == prior["seed"] == trained["seed"]
        assert pin == saved["fits"][0]["id"] == prior["parent"] == trained["parent"]
        policy = restore(model, saved["fits"][0])
        entry = dict(seed=seed, parent=pin)
        params, w = prior["fits"]["local"], trained["weights"]
        if args.fit:
            for name, frame in matrices.items():
                entry[name] = fit(model, policy, train, params, w, frame)
        else:
            head = fitted["orders"][i]
            assert head["seed"] == seed and head["parent"] == pin
            entry["original"] = {k: score(policy, rows, params, dict(binding=w))
                                 for k, rows in tests.items()}
            entry["gates"] = {}
            for name in matrices:
                fit_record = head[name]
                rotated = restore(model, fit_record)
                maps = dict(binding=fit_record["moved"], refit=fit_record["refit"], stale=w)
                entry[name] = {k: score(rotated, rows, params, maps) for k, rows in tests.items()}
                entry["gates"][name] = {
                    k: gates(tests[k], entry["original"][k], entry[name][k], fit_record["map_error"])
                    for k in tests
                }
        assert policy.checkpoint_with_id() == (bytes(saved["fits"][0]["checkpoint"]), pin)
        result["orders"].append(entry)
    if args.score:
        result["passes"] = {k: sum(g[k] for o in result["orders"]
                                   for group in o["gates"].values() for g in group.values())
                            for k in ("equivalent", "cue")}
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
