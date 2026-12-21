# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixed-budget, grouped calibration design on previously collected synthetic reads."""

import argparse
import base64
import json
import struct
from collections import defaultdict

import spiraltorch as st

from query_mass_calibration import padded
from query_mass_distill import compact, pinned, restore
from query_pair_binding import PAIRS, SEEDS, STRIDE, digest, panels, prompts, read
from query_pair_commitment import CHANNELS, check_rows, flipped_copies, metrics, other, subset
from query_pair_concordance import cached, pack, shifted
from query_pair_exposure import stronger
from query_pair_frame import serialize

METHODS = ("shuffle", "extreme", "design")


def evaluation(plan):
    result = {}
    for key, old in shifted(plan, curve=True).items():
        rows = []
        for a, cue, x, y, b, label in old:
            assert (a - 138) // 10 % 2 != (b - 138) // 10 % 2
            anchor = a + (10 if (a - 138) // 10 % 2 == 0 else -10)
            rows.append([anchor, cue, x, y, b, label])
        check_rows(rows)
        result[key] = rows
    return result


def decode(raw, width, n):
    data = base64.b64decode(raw, validate=True)
    assert len(data) == 4 * width * n
    return [list(row) for row in struct.iter_unpack(f"<{width}f", data)]


def select(policy, inputs, original, pool, features, weights, r):
    # Only the five input IDs and stored pre-binding reads enter this step.
    n = len(inputs)
    assert all(len(row) == 5 for row in inputs)
    f = [v for row in features for v in row]
    factors = policy.binding_curve_factors(2*n, padded(original+pool), PAIRS, f*2, weights, r)
    axis = policy.binding_pair_concordances(n, padded(pool), PAIRS, f, weights)
    history, candidates = factors[:2*n], factors[2*n:]
    groups = defaultdict(list)
    for i in range(0, n, 2):
        a, cue, x, y, b = inputs[i]
        assert inputs[i+1] == [a+20, cue, x, y, b]
        # All policies exclude groups with no curvature at the reference.
        if any(candidates[i*2:i*2+4]):
            groups[(x-8)//32+1, cue].append(i//2)
    assert len(groups) == 6 and all(len(g) == 32 for g in groups.values())
    chosen = {k: [] for k in METHODS}
    for (level, _), ids in sorted(groups.items()):
        budget = {2: 16, 3: 8, 4: 8}[level]
        ids.sort(key=lambda i: digest(["binding-design-v1", inputs[2*i]]))
        chosen["shuffle"].extend(ids[:budget])
        ranked = sorted(ids, key=lambda i: min(axis[2*i:2*i+2]))
        chosen["extreme"].extend(ranked[:budget])
        block = [v for i in ids for v in candidates[4*i:4*i+4]]
        picked = policy.select_binding_curve_groups(history+block, len(history)//2, 2, budget)
        assert len(picked) == budget
        chosen["design"].extend(ids[k] for k in picked)
        for k in picked:
            history.extend(block[4*k:4*k+4])
    assert all(len(v) == len(set(v)) == 64 for v in chosen.values())
    return dict(chosen=chosen, factors=factors, axis=axis)


def fit(policy, rows, original, pool, features, weights, r, chosen):
    result = {}
    for method in METHODS:
        # Use the same row order convention regardless of acquisition order.
        group_ids = sorted(chosen[method])
        assert len(group_ids) == len(set(group_ids)) == 64
        assert all(0 <= i < len(rows)//2 for i in group_ids)
        selected = [2*i+d for i in group_ids for d in (0, 1)]
        train = rows + [rows[i] for i in selected]
        z = padded(original + [pool[i] for i in selected]) * 8
        f = [v for row in features + [features[i] for i in selected] for v in row] * 8
        result[method] = {}
        for c in CHANNELS:
            labels = [other(row) if j < flipped_copies(c, row) else row[-1]
                      for j in range(8) for row in train]
            assert sum(flipped_copies(c, row) for row in train) == len(train)
            gains = policy.fit_pair_binding_curve(len(labels), z, labels, PAIRS, f, weights,
                                                  reference_gain=r)
            assert gains[0] == r
            result[method][c] = gains
    return result


def score(policy, rows, params, w, fits):
    z, f, count = read(policy, rows, params)
    n = len(rows)
    args = (n, z, PAIRS, f, w)
    result = dict(prefixes=count, features=serialize(f), base=pack(compact(z)),
                  concordances=policy.binding_pair_concordances(*args), outputs={})
    for method, gains in fits.items():
        out = result["outputs"][method] = {}
        for c in CHANNELS:
            logits = compact(policy.curved_binding_logits(*args, gains[c]))
            summary, _ = metrics(rows, logits, c)
            out[c] = dict(summary, logits=pack(logits))
    gains = fits["design"]["uniform"]
    result["cached"] = [cached(policy, rows[i], params, w, gains, policy.curved_binding_logits)
                        for i in (0, 1, n-2, n-1)]
    return result


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cross", "binding", "baseline", "temper"):
        parser.add_argument(key)
        parser.add_argument(key + "_sha256")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--select", action="store_true")
    modes.add_argument("--fit", nargs=2, metavar=("SELECTION", "SHA256"))
    modes.add_argument("--score", nargs=2, metavar=("FIT", "SHA256"))
    args = parser.parse_args()
    cross = pinned(args.cross, args.cross_sha256)
    binding = pinned(args.binding, args.binding_sha256)
    baseline = pinned(args.baseline, args.baseline_sha256)
    temper = pinned(args.temper, args.temper_sha256)
    plan = cross["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    assert binding["schema"] == "st.query_pair_binding.fit.v1"
    assert baseline["schema"] == "st.query_pair_exposure.fit.v1"
    assert temper["schema"] == "st.query_pair_tempering.fit.v1"
    assert binding["source"]["temper"] == args.temper_sha256
    assert temper["source"]["cross"] == args.cross_sha256
    assert plan["maps"]["controlled"] == PAIRS
    train, _, _ = prompts(panels(plan))
    assert train == binding["train"]
    ids = subset(train)
    rows = [train[i] for i in ids]
    strong = stronger(rows)
    source = dict(cross=args.cross_sha256, binding=args.binding_sha256, indices=ids,
                  strong=digest(strong), temper=args.temper_sha256)
    previous = dict(baseline["source"])
    previous.pop("baseline")
    assert previous == source
    source["baseline"] = args.baseline_sha256
    phase = "select" if args.select else "fit" if args.fit else "score"
    result = dict(schema=f"st.query_pair_design.{phase}.v1", source=source, orders=[])
    if not args.select:
        path, pin = args.fit or args.score
        prev = pinned(path, pin)
        expected = "select" if args.fit else "fit"
        assert prev["schema"] == f"st.query_pair_design.{expected}.v1"
        assert prev["source"] == source and len(prev["orders"]) == len(SEEDS)
        result["previous_sha256"] = pin
    if args.score:
        tests = evaluation(plan)
        result.update(panels=tests, panels_sha256=digest(tests))
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    jobs = zip(SEEDS, plan["parent_ids"], cross["groups"]["orders"],
               binding["orders"], baseline["orders"], temper["orders"], strict=True)
    for i, (seed, parent, saved, trained, prior, temp) in enumerate(jobs):
        assert seed == saved["seed"] == trained["seed"] == prior["seed"] == temp["seed"]
        assert parent == saved["fits"][0]["id"] == trained["parent"] == prior["parent"] == temp["parent"]
        policy = restore(model, saved["fits"][0])
        entry = dict(seed=seed, parent=parent)
        w = trained["weights"]
        ref = prior["fits"]["original"]["uniform"]["curve"][0]
        assert ref > 0 and all(g["curve"][0] == ref for arm in prior["fits"].values()
                               for g in arm.values())
        if not args.select:
            last = prev["orders"][i]
            assert last["seed"] == seed and last["parent"] == parent
        if args.score:
            fits = dict(last["fits"])
            assert set(fits) == set(METHODS)
            for name in ("original", "mixed"):
                fits[name] = {c: prior["fits"][name][c]["curve"] for c in CHANNELS}
            entry["panels"] = {k: score(policy, panel, temp["fits"]["local"], w, fits)
                               for k, panel in tests.items()}
        else:
            features = decode(prior["features"], STRIDE, len(ids))
            assert all(f == trained["features"][j*STRIDE:j*STRIDE+STRIDE]
                       for f, j in zip(features, ids, strict=True))
            pool = decode(prior["strong"], 8, len(ids))
            original = [trained["logits"][j] for j in ids]
            if args.select:
                entry.update(select(policy, [row[:5] for row in strong], original, pool,
                                    features, w, ref))
            else:
                entry["fits"] = fit(policy, rows, original, pool, features, w, ref, last["chosen"])
        assert policy.checkpoint_with_id() == (bytes(saved["fits"][0]["checkpoint"]), parent)
        result["orders"].append(entry)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
