# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn a cue-to-slot map on top of frozen source odds in a synthetic decoder."""

import argparse
import json
import math
from collections import Counter

import spiraltorch as st

from query_mass_distill import BATCH, compact, pinned, restore
from query_pair_coupling import PAIRS, SEEDS, digest, measure, panels
from query_pair_tempering import heldout

SLOTS = [1, 2, 3]
WIDTH = 24
STRIDE = 2 * WIDTH + len(PAIRS) // 2


def prompts(previous):
    old = heldout(previous)
    used = {tuple(r[:5]) for sets in (previous, old) for group in sets.values()
            for rows in group.values() for r in rows}
    assert len(used) == 49152
    train = [r for half in previous["train"].values() for r in half
             if (r[4] - 138) % 5 == 0 and (r[3] - r[2]) % 4 == 1]
    assert len(train) == 4096
    tests = {}
    for pattern in ("unequal", "parallel"):
        tests[pattern] = {}
        for half, prior in previous[pattern].items():
            rows = []
            for a, cue, x, y, b, j in prior:
                # Change the second key's pressure level, retaining its side,
                # role, bank and symbol. The new level differs by exactly two.
                z = 8 + 32 * (((x-8)//32 + 2) % 4) + (y-8) % 32
                prompt = (a, cue, x, z, b)
                assert prompt not in used
                used.add(prompt)
                rows.append([*prompt, j])
            assert len(rows) == 4096
            assert Counter(r[-1] for r in rows) == dict.fromkeys(range(8), 512)
            tests[pattern][half] = rows
    return train, tests, digest(old)


def read(policy, rows, params):
    signals = {a: policy.prefill_pair([a]).pair_signal for a in sorted({r[0] for r in rows})}
    logits, features = [], []
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i+BATCH]
        ids = [t for r in batch for t in r[:5]]
        raw, s, v, f = policy.forward_pair_binding(ids, [BATCH, 5], PAIRS, SLOTS)
        assert len(f) == BATCH * STRIDE
        base = policy.tempered_pair_logits(BATCH, raw, PAIRS, v, params["strength"])
        anchors = [signals[r[0]] for r in batch]
        logits.extend(policy.coupled_pair_logits(
            BATCH, base, PAIRS, s, anchors, v, params["weights"]["joint"], True
        ))
        features.extend(f)
    return logits, features, len(signals)


def exchanged(rows, features):
    # This control takes only the cue vector from an otherwise identical
    # prompt. Neither labels nor slot strengths participate in inference.
    lookup = {tuple(r[:5]): i * STRIDE for i, r in enumerate(rows)}
    assert len(lookup) == len(rows)
    out = list(features)
    for i, (a, cue, x, y, b, _) in enumerate(rows):
        src, dst = lookup[a, cue ^ 1, x, y, b], i * STRIDE
        assert features[src+WIDTH:src+STRIDE] == features[dst+WIDTH:dst+STRIDE]
        out[dst:dst+WIDTH] = features[src:src+WIDTH]
    return out


def evaluate(rows, outputs):
    stats = {}
    correct = {}
    for name, logits in outputs.items():
        stats[name], correct[name] = measure(rows, logits)
        symbols = []
        for r, z in zip(rows, logits, strict=True):
            mass = [math.exp(z[k]) + math.exp(z[k+4]) for k in range(4)]
            target = r[-1] % 4
            symbols.append(mass[target] > max(mass[:target]+mass[target+1:]))
        stats[name]["symbol"] = sum(symbols)
    for name, hits in correct.items():
        diff = Counter(int(i)-int(j) for i, j in zip(correct["binding"], hits, strict=True))
        stats[name].update(gained=diff[1], lost=diff[-1])
    return stats


def score(policy, rows, params, w):
    logits, f, count = read(policy, rows, params)
    out = {"base": compact(logits)}
    for k, values in (("binding", f), ("exchanged", exchanged(rows, f))):
        out[k] = compact(policy.binding_pair_logits(len(rows), logits, PAIRS, values, w))
    return dict(logits=out, metrics=evaluate(rows, out), features=f, prefixes=count)


def passes(groups):
    c, a = (groups[h]["metrics"] for h in ("conflict", "agree"))
    return all(c["binding"]["both"] > c[k]["both"]
               and c["binding"]["nll"] < c[k]["nll"]
               and not a[k]["lost"] and a["binding"]["nll"] < a[k]["nll"]
               for k in ("base", "exchanged"))


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cross", "training", "temper"):
        parser.add_argument(key)
        parser.add_argument(key + "_sha256")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit", action="store_true")
    group.add_argument("--score", nargs=2, metavar=("FIT", "SHA256"))
    args = parser.parse_args()
    cross = pinned(args.cross, args.cross_sha256)
    training = pinned(args.training, args.training_sha256)
    temper = pinned(args.temper, args.temper_sha256)
    plan = cross["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    assert plan["maps"]["controlled"] == PAIRS
    previous = panels(plan)
    assert training["schema"] == "st.query_pair_coupling.fit.v1"
    assert training["source"] == dict(cross=args.cross_sha256, panels=digest(previous))
    assert training["train"] == previous["train"]
    train, tests, old = prompts(previous)
    assert temper["schema"] == "st.query_pair_tempering.fit.v1"
    assert temper["source"] == dict(cross=args.cross_sha256, training=args.training_sha256, panels=old)
    source = dict(temper=args.temper_sha256, train=digest(train), panels=digest(tests))
    result = dict(schema="st.query_pair_binding.fit.v1", source=source, orders=[])
    if args.score:
        fitted = pinned(*args.score)
        assert fitted["schema"] == result["schema"] and fitted["source"] == source
        assert len(fitted["orders"]) == 3
        result.update(schema="st.query_pair_binding.score.v1", panels=tests, fit_sha256=args.score[1])
    else:
        result.update(train=train)
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    jobs = zip(SEEDS, plan["parent_ids"], cross["groups"]["orders"], temper["orders"], strict=True)
    for i, (seed, pin, saved, prior) in enumerate(jobs):
        assert seed == saved["seed"] == prior["seed"]
        assert pin == saved["fits"][0]["id"] == prior["parent"]
        policy = restore(model, saved["fits"][0])
        assert policy.feature_kind == "query_value_amplitude"
        entry = dict(seed=seed, parent=pin)
        params = prior["fits"]["local"]
        if args.fit:
            z, f, count = read(policy, train, params)
            w = policy.fit_pair_binding(len(train), z, [r[-1] for r in train], PAIRS, f)
            entry.update(logits=compact(z), features=f, weights=w, prefixes=count)
        else:
            head = fitted["orders"][i]
            assert head["seed"] == seed and head["parent"] == pin
            entry["gates"] = {}
            for name, halves in tests.items():
                entry[name] = {k: score(policy, rows, params, head["weights"])
                               for k, rows in halves.items()}
                entry["gates"][name] = passes(entry[name])
        assert policy.checkpoint_with_id() == (bytes(saved["fits"][0]["checkpoint"]), pin)
        result["orders"].append(entry)
    if args.score:
        result["passes"] = sum(sum(o["gates"].values()) for o in result["orders"])
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
