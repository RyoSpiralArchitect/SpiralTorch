# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare global and input-conditional binding gains on a synthetic label channel."""

import argparse
import json
import math
from collections import Counter, defaultdict

import spiraltorch as st

from query_mass_calibration import padded
from query_mass_distill import compact, pinned, restore
from query_pair_binding import PAIRS, SEEDS, SLOTS, STRIDE, digest, panels, prompts, read
from query_pair_coupling import measure
from query_pair_frame import challenge, serialize
from query_pair_orientation import other

CHANNELS = ("high", "low", "uniform")


def flipped_copies(channel, row):
    # This pressure variable is used to create training labels and to
    # compute evaluation risk, never passed to either gain estimator.
    strong = row[2] >= 72
    return {"high": 2*int(strong), "low": 2*int(not strong), "uniform": 1}[channel]


def subset(train):
    # Keep one intact source switch pair per cue / left item / final bank.
    # Cycle the nuisance settings using the symbol, before reading logits.
    groups = defaultdict(list)
    for i in range(0, len(train), 2):
        a, cue, x, y, b, _ = train[i]
        assert train[i+1][:5] == [a+20, cue, x, y, b]
        assert (x-8)//32 == (y-8)//32
        groups[cue, x, (b-138)//5 % 2].append(i)
    assert len(groups) == 512 and all(len(group) == 4 for group in groups.values())
    return [group[x % 4]+d for (_, x, _), group in groups.items() for d in (0, 1)]


def tests(plan):
    _, previous, _ = prompts(panels(plan))
    out = {}
    seen = set()
    for name, old in challenge(previous).items():
        rows = []
        for a, cue, x, y, b, label in old:
            # Opposed symbols at equal pressure levels. Earlier opposed
            # panels used offsets +2, +1 and +3, not zero.
            right = 8 + 32*((x-8)//32) + (y-8) % 32
            assert (right-x) % 4 == 2
            key = (a, cue, x, right, b)
            assert key not in seen
            seen.add(key)
            rows.append([*key, label])
        assert len(rows) == 2048 and name.startswith(("unequal/", "parallel/"))
        out[name.replace("unequal/", "opposite/")] = rows
    return out


def check_rows(rows):
    assert Counter(r[-1] for r in rows) == dict.fromkeys(range(8), len(rows)//8)
    for channel in CHANNELS:
        assert sum(flipped_copies(channel, r) for r in rows) == len(rows)
    for row in rows:
        a, cue, x, y, b, label = row
        selected, = (u for u in (x, y) if (u-8)//8 % 2 == cue-136)
        bank = (b-138)//5 % 2 if (a < 158) == (b < 158) else x % 8 // 4
        assert label == selected % 4 + 4*bank


def fit(policy, record, train, indices):
    rows = [train[i] for i in indices]
    z = padded([record["logits"][i] for i in indices])
    f = [v for i in indices for v in record["features"][i*STRIDE:(i+1)*STRIDE]]
    w = record["weights"]
    x = policy.binding_pair_commitments(len(rows), z, PAIRS, f)
    n = 8 * len(rows)
    scores, features = z*8, f*8
    results = {}
    for channel in CHANNELS:
        labels = [other(r) if copy < flipped_copies(channel, r) else r[-1]
                  for copy in range(8) for r in rows]
        global_fit = policy.calibrate_pair_binding(n, scores, labels, PAIRS, features, w)
        profile = policy.fit_pair_binding_profile(n, scores, labels, PAIRS, features, w)
        results[channel] = dict(global_gain=global_fit.gain, profile=profile,
                                informative=global_fit.informative_rows)
    return dict(commitments=x, fits=results)


def metrics(rows, logits, channel):
    summary, hits = measure(rows, logits)
    deltas = [flipped_copies(channel, r)*(z[r[-1]]-z[other(r)])/8
              for r, z in zip(rows, logits, strict=True)]
    summary["risk"] = summary["nll"] + math.fsum(deltas)/len(rows)
    return summary, hits


def cached(policy, row, params, w, profile):
    head = policy.prefill_pair(row[:1])
    tail = head.with_suffix(row[1:5])
    v = tail.pair_value_contrasts(PAIRS)
    z = policy.tempered_pair_logits(1, tail.next_logits(), PAIRS, v, params["strength"])
    z = policy.coupled_pair_logits(1, z, PAIRS, [tail.pair_signal], [head.pair_signal],
                                   v, params["weights"]["joint"], True)
    f = tail.pair_binding_features(PAIRS, SLOTS)
    return compact(policy.profiled_binding_logits(1, z, PAIRS, f, w, profile))[0]


def score(policy, rows, params, w, learned):
    z, f, count = read(policy, rows, params)
    n = len(rows)
    x = policy.binding_pair_commitments(n, z, PAIRS, f)
    result = dict(prefixes=count, features=serialize(f), base=compact(z), commitments=x, channels={})
    for channel, gains in learned["fits"].items():
        arms = dict(scalar=[gains["global_gain"]]*2, profile=gains["profile"])
        logits = {k: compact(policy.profiled_binding_logits(n, z, PAIRS, f, w, g))
                  for k, g in arms.items()}
        a, ha = metrics(rows, logits["scalar"], channel)
        b, hb = metrics(rows, logits["profile"], channel)
        result["channels"][channel] = dict(logits=logits, scalar=a, profile=b,
                                           lost=sum(i and not j for i, j in zip(ha, hb, strict=True)),
                                           gained=sum(j and not i for i, j in zip(ha, hb, strict=True)))
    profile = learned["fits"]["high"]["profile"]
    result["cached"] = [cached(policy, rows[i], params, w, profile) for i in (0, 1, n-2, n-1)]
    return result


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cross", "binding"):
        parser.add_argument(key)
        parser.add_argument(key + "_sha256")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--fit", action="store_true")
    modes.add_argument("--score", nargs=4, metavar=("TEMPER", "SHA256", "FIT", "FIT_SHA256"))
    args = parser.parse_args()
    cross = pinned(args.cross, args.cross_sha256)
    binding = pinned(args.binding, args.binding_sha256)
    plan = cross["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    assert binding["schema"] == "st.query_pair_binding.fit.v1"
    assert plan["maps"]["controlled"] == PAIRS
    train, _, _ = prompts(panels(plan))
    assert train == binding["train"]
    ids = subset(train)
    check_rows([train[i] for i in ids])
    source = dict(cross=args.cross_sha256, binding=args.binding_sha256, indices=ids)
    result = dict(schema="st.query_pair_commitment.fit.v1", source=source, orders=[])
    if args.score:
        temper = pinned(*args.score[:2])
        fitted = pinned(*args.score[2:])
        assert binding["source"]["temper"] == args.score[1]
        assert temper["source"]["cross"] == args.cross_sha256
        assert fitted["schema"] == result["schema"] and fitted["source"] == source
        assert len(fitted["orders"]) == len(temper["orders"]) == len(SEEDS)
        evaluation = tests(plan)
        for rows in evaluation.values():
            check_rows(rows)
        result.update(schema="st.query_pair_commitment.score.v1", fit_sha256=args.score[3],
                      panels=evaluation, panels_sha256=digest(evaluation))
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    jobs = zip(SEEDS, plan["parent_ids"], cross["groups"]["orders"], binding["orders"], strict=True)
    for i, (seed, pin, saved, trained) in enumerate(jobs):
        assert seed == saved["seed"] == trained["seed"]
        assert pin == saved["fits"][0]["id"] == trained["parent"]
        policy = restore(model, saved["fits"][0])
        entry = dict(seed=seed, parent=pin)
        if args.fit:
            entry.update(fit(policy, trained, train, ids))
        else:
            learned, temp = fitted["orders"][i], temper["orders"][i]
            assert learned["parent"] == temp["parent"] == pin
            assert learned["seed"] == temp["seed"] == seed
            entry["panels"] = {k: score(policy, rows, temp["fits"]["local"], trained["weights"], learned)
                               for k, rows in evaluation.items()}
        assert policy.checkpoint_with_id() == (bytes(saved["fits"][0]["checkpoint"]), pin)
        result["orders"].append(entry)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
