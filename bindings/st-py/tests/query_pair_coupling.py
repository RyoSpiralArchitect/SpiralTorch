# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn a two-instruction source switch; train and score in separate invocations."""

import argparse
import hashlib
import json
import math
from collections import Counter

import spiraltorch as st

from query_mass_distill import BATCH, compact, distribution, pinned, restore
from query_pair_routing import SEEDS

PAIRS = [0, 4, 1, 5, 2, 6, 3, 7]
ARMS = ("last", "additive", "joint")
CONTROLS = ("base", "last", "additive", "exchanged")


def panels(plan):
    """Use training IDs only. The first read selects the meaning of the final read."""
    used = set()
    out = {k: {"conflict": [], "agree": []} for k in ("train", "unequal", "parallel")}
    for cue, x, y, read, target in plan["train"]:
        assert (x - 8) // 32 == (y - 8) // 32
        assert x % 8 // 4 == y % 8 // 4
        past, now = x % 8 // 4, (read - 138) // 5 % 2
        half = "agree" if past == now else "conflict"
        index = (read - 138) % 5
        assert index in (0, 1)
        level = (y - 8) // 32
        for key in out:
            if key != "train" and index:
                continue
            z = y
            if key == "unequal":
                z += 32 * (3 - 2 * level)
            elif key == "parallel":
                z = 8 + ((y - 8) ^ 16)
            assert 8 <= z < 136 and z % 16 == y % 16
            # At test time both Q magnitudes are held out (index 3, Q=1).
            last = read if key == "train" else read + 3
            rad = 1 - index if key == "train" else 3
            nuisance = 1 - (read - 138) // 10 % 2
            for switch in (0, 1):
                anchor = 138 + 20 * switch + 10 * nuisance + 5 * past + rad
                use_now = bool(switch) == (last >= 158)
                answer = target % 4 + 4 * (now if use_now else past)
                prompt = (anchor, cue, x, z, last)
                assert prompt not in used
                used.add(prompt)
                out[key][half].append([*prompt, answer])
    for key, halves in out.items():
        for half, rows in halves.items():
            n = 8192 if key == "train" else 4096
            assert len(rows) == n
            assert Counter(r[-1] for r in rows) == dict.fromkeys(range(8), n // 8)
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                assert a[1:5] == b[1:5] and b[0] - a[0] == 20
                assert (a[-1] ^ b[-1]) == (4 if half == "conflict" else 0)
                for anchor, cue, x, y, last, answer in (a, b):
                    item = next(v for v in (x, y) if (v - 8) // 8 % 2 == cue - 136)
                    source = (last - 138) // 5 % 2 if (anchor < 158) == (last < 158) else x % 8 // 4
                    assert answer == item % 4 + 4 * source
    return out


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def read(policy, rows):
    # The prefix scalar is reusable across every continuation of that prefix.
    lookup = {token: policy.prefill_pair([token]).pair_signal for token in sorted({r[0] for r in rows})}
    anchors = [lookup[r[0]] for r in rows]
    raw, signals, contrasts = [], [], []
    for i in range(0, len(rows), BATCH):
        ids = [t for r in rows[i:i+BATCH] for t in r[:5]]
        z, s, v = policy.forward_pair_evidence(ids, [BATCH, 5], PAIRS)
        raw.extend(z)
        signals.extend(s)
        contrasts.extend(v)
    # This one-layer fixture must not expose the switch in the last signal
    # or the projected V contrast. A deeper decoder need not satisfy this.
    assert signals[::2] == signals[1::2]
    assert all(contrasts[i:i+4] == contrasts[i+4:i+8] for i in range(0, len(contrasts), 8))
    assert all(a < 0 < b for a, b in zip(anchors[::2], anchors[1::2], strict=True))
    return raw, signals, anchors, contrasts, len(lookup)


def fit(policy, rows):
    raw, s, a, v, count = read(policy, rows)
    labels = [r[-1] for r in rows]
    weights = {}
    for key in ARMS:
        t = [0.] * len(a) if key == "last" else a
        weights[key] = policy.fit_pair_coupling(len(rows), raw, labels, PAIRS, s, t, v, key == "joint")
    return dict(raw=compact(raw), signals=s, anchors=a, contrasts=v, weights=weights, prefixes=count)


def measure(rows, z):
    costs, hits, bank = [], [], []
    for row, logits in zip(rows, z, strict=True):
        j = row[-1]
        costs.append(distribution(logits)[0] - logits[j])
        hits.append(logits[j] > max(0., *logits[:j], *logits[j+1:]))
        bank.append(logits[j] > logits[j ^ 4])
    def complete(values):
        return [x and y for x, y in zip(values[::2], values[1::2], strict=True)]
    return dict(nll=math.fsum(costs) / len(costs), hits=sum(hits), both=sum(complete(hits)),
                bank_both=sum(complete(bank))), complete(hits)


def score(policy, rows, weights):
    raw, s, a, v, count = read(policy, rows)
    outputs = {"base": compact(raw)}
    for key in (*ARMS, "exchanged"):
        t = a
        if key == "last":
            t = [0.] * len(a)
        elif key == "exchanged":
            t = [a[i ^ 1] for i in range(len(a))]
        w = weights["joint" if key == "exchanged" else key]
        outputs[key] = compact(policy.coupled_pair_logits(
            len(rows), raw, PAIRS, s, t, v, w, key in ("joint", "exchanged")
        ))
    metrics, correct = {}, {}
    for k, z in outputs.items():
        metrics[k], correct[k] = measure(rows, z)
    for k in CONTROLS:
        diff = Counter(int(i) - int(j) for i, j in zip(correct["joint"], correct[k], strict=True))
        metrics[k].update(joint_gained=diff[1], joint_lost=diff[-1])
    return dict(metrics=metrics, logits=outputs, signals=s, anchors=a, contrasts=v, prefixes=count)


def passed(halves):
    c, a = (halves[k]["metrics"] for k in ("conflict", "agree"))
    return all(c["joint"]["both"] > c[k]["both"]
               and c["joint"]["nll"] < c[k]["nll"]
               and not a[k]["joint_lost"] for k in CONTROLS)


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cross")
    parser.add_argument("cross_sha256")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit", action="store_true")
    group.add_argument("--score", nargs=2, metavar=("FIT", "SHA256"))
    args = parser.parse_args()
    cross = pinned(args.cross, args.cross_sha256)
    plan = cross["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    assert plan["maps"]["controlled"] == PAIRS
    data = panels(plan)
    source = dict(cross=args.cross_sha256, panels=digest(data))
    result = dict(schema="st.query_pair_coupling.fit.v1", source=source, orders=[])
    train = data.pop("train")
    if args.score:
        fitted = pinned(*args.score)
        assert fitted["schema"] == result["schema"] and fitted["source"] == source
        assert len(fitted["orders"]) == 3
        result.update(schema="st.query_pair_coupling.score.v1", panels=data, fit_sha256=args.score[1])
    else:
        result.update(train=train)
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    for i, (seed, pin, saved) in enumerate(zip(
        SEEDS, plan["parent_ids"], cross["groups"]["orders"], strict=True
    )):
        assert seed == saved["seed"] and pin == saved["fits"][0]["id"]
        policy = restore(model, saved["fits"][0])
        assert policy.feature_kind == "query_value_amplitude"
        entry = dict(seed=seed, parent=pin)
        if args.fit:
            entry.update(fit(policy, train["conflict"] + train["agree"]))
        else:
            fitted_order = fitted["orders"][i]
            assert fitted_order["seed"] == seed and fitted_order["parent"] == pin
            entry["passed"] = {}
            for name, halves in data.items():
                entry[name] = {k: score(policy, rows, fitted_order["weights"]) for k, rows in halves.items()}
                entry["passed"][name] = passed(entry[name])
        assert policy.checkpoint_with_id() == (bytes(saved["fits"][0]["checkpoint"]), pin)
        result["orders"].append(entry)
    if args.score:
        result["passed"] = all(all(o["passed"].values()) for o in result["orders"])
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
