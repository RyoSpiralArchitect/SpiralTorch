# SPDX-License-Identifier: AGPL-3.0-or-later
"""One-factor transfers of the synthetic query-compass pair calibration."""

import argparse
import json
import math
from collections import Counter

import spiraltorch as st

from query_mass_calibration import padded
from query_mass_distill import BATCH, compact, distribution, pinned, restore

SEEDS = (17, 41, 97)
CONTROLS = ("parent", "tied", "split", "swapped", "nuisance")
PANELS = ("new_radius", "new_symbols")


def nuisance(row):
    # The orthogonal sign in switch_frame, independent of the requested source.
    return 1.0 if (row[3] - 138) // 10 % 2 else -1.0


def transfers(plan):
    """Cross the two missing cells without scoring the previous probes."""
    used = {tuple(r[:4]) for k in ("train", "agree", "conflict") for r in plan[k]}
    assert len(used) == 8192 + 2 * 3072
    panels = {k: {"conflict": [], "agree": []} for k in PANELS}
    for cue, x, y, read, answer in plan["train"]:
        assert 8 <= x < 136 and 8 <= y < 136 and 138 <= read < 178
        assert x % 8 // 4 == y % 8 // 4
        bank = x % 8 // 4
        other = (read - 138) // 5 % 2
        panel = "agree" if bank == other else "conflict"
        index = (read - 138) % 5
        assert index < 2 and (x - y) % 4 in (1, 3)
        if index == 0:
            for i in (2, 3, 4):
                panels["new_radius"][panel].append([cue, x, y, read + i, answer])
        # Each ordered antipodal pair has one clockwise adjacent precursor.
        if (y - x) % 4 == 1:
            z = y - y % 4 + (x + 2) % 4
            label = answer if answer % 4 == x % 4 else answer - answer % 4 + z % 4
            panels["new_symbols"][panel].append([cue, x, z, read, label])

    # Keep whole cue/source quartets together at a single radius. Stable
    # sorting preserves the training generator's order within each radius.
    for rows in panels["new_radius"].values():
        rows.sort(key=lambda r: (r[3] - 138) % 5)
    for name, halves in panels.items():
        for panel, rows in halves.items():
            assert len(rows) == (6144 if name == "new_radius" else 2048)
            for cue, x, y, read, answer in rows:
                key = (cue, x, y, read)
                assert key not in used
                used.add(key)
                # Independent check against the role encoded by each item's ID.
                items = {(v - 8) // 8 % 2: v for v in (x, y)}
                assert set(items) == {0, 1}
                symbol = items[cue - 136] % 4
                bank = x % 8 // 4
                other = (read - 138) // 5 % 2
                assert (bank == other) == (panel == "agree")
                assert answer == symbol + 4 * (other if read >= 158 else bank)
            for i in range(0, len(rows), 4):
                assert len({(x, y, (read - 138) % 20) for _, x, y, read, _ in rows[i:i+4]}) == 1
                assert [(r[0], r[3] >= 158) for r in rows[i:i+4]] == [
                    (136, False), (137, False), (136, True), (137, True)
                ]
    return panels


def read(policy, rows):
    raw, signals = [], []
    for i in range(0, len(rows), BATCH):
        ids = [t for r in rows[i:i+BATCH] for t in r[:4]]
        z, s = policy.forward_pair_rows(ids, [BATCH, 4])
        raw.extend(z)
        signals.extend(s)
    assert len(signals) == len(rows) and all(math.isfinite(s) for s in signals)
    return raw, signals


def fit(policy, rows, saved, teacher):
    raw, signals = read(policy, rows)
    assert compact(raw) == saved["training_logits"]
    targets = padded(teacher["targets"])
    fits = {}
    for name, s in (("routed", signals), ("nuisance", list(map(nuisance, rows)))):
        scales = policy.fit_routed_pair_scales(len(rows), raw, targets, saved["pairs"], s)
        fits[name] = dict(scales=scales, negative=sum(x < 0 for x in s))
    return dict(fits=fits, signals=signals)


def summary(rows, packed):
    costs, hits = [], []
    for r, z in zip(rows, packed, strict=True):
        y = r[-1]
        costs.append(distribution(z)[0] - z[y])
        hits.append(z[y] > max(0.0, *z[:y], *z[y+1:]))
    return dict(nll=math.fsum(costs) / len(rows), hits=sum(hits),
                complete=sum(all(hits[i:i+4]) for i in range(0, len(hits), 4)),
                by_source={k: math.fsum(costs[j::4] + costs[j+1::4]) / (len(rows)//2)
                           for k, j in (("past", 0), ("current", 2))})


def score(policy, rows, saved, fitted):
    raw, signals = read(policy, rows)
    n = len(rows)
    pairs = saved["pairs"]
    outputs = {"parent": compact(raw)}
    for arm in ("tied", "split"):
        outputs[arm] = compact(policy.pair_scale_logits(n, raw, pairs, *saved[arm]))
    scales = fitted["fits"]["routed"]["scales"]
    for arm, s, params in (
        ("routed", signals, scales),
        ("swapped", signals, scales[2:] + scales[:2]),
        ("nuisance", list(map(nuisance, rows)), fitted["fits"]["nuisance"]["scales"]),
    ):
        outputs[arm] = compact(policy.routed_pair_logits(n, raw, pairs, s, params))
    metrics = {k: summary(rows, z) for k, z in outputs.items()}
    sides = Counter(("current" if r[3] >= 158 else "past") + ("-" if s < 0 else "+")
                    for r, s in zip(rows, signals, strict=True))
    return dict(signals=signals, sides=sides, metrics=metrics, logits=outputs)


def passed(halves):
    c, a = (halves[k]["metrics"] for k in ("conflict", "agree"))
    return all(
        c["routed"]["nll"] < c[k]["nll"]
        and a["routed"]["nll"] <= a[k]["nll"] + 1e-6
        and all(m["routed"]["complete"] >= m[k]["complete"] for m in (c, a))
        for k in CONTROLS
    )

def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cross")
    parser.add_argument("cross_sha256")
    parser.add_argument("teacher")
    parser.add_argument("teacher_sha256")
    parser.add_argument("static")
    parser.add_argument("static_sha256")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit", action="store_true")
    group.add_argument("--score", nargs=2, metavar=("ROUTES", "SHA256"))
    args = parser.parse_args()
    cross = pinned(args.cross, args.cross_sha256)
    targets = pinned(args.teacher, args.teacher_sha256)
    static = pinned(args.static, args.static_sha256)
    source = dict(cross=args.cross_sha256, teachers=args.teacher_sha256)
    assert targets["schema"] == "st.query_mass_distill.fit.v1"
    assert targets["source_sha256"] == args.cross_sha256
    assert static["schema"] == "st.query_pair_scale.fit.v1" and static["source"] == source
    source["static"] = args.static_sha256
    plan = cross["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    assert plan["maps"]["controlled"] == [0, 4, 1, 5, 2, 6, 3, 7]
    result = dict(schema="st.query_pair_routing.fit.v1", source=source, orders=[])
    if args.score:
        fitted = pinned(*args.score)
        assert fitted["schema"] == result["schema"] and fitted["source"] == source
        assert len(fitted["orders"]) == 3
        panels = transfers(plan)
        result.update(schema="st.query_pair_routing.score.v1", panels=panels,
                      routes_sha256=args.score[1])
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    jobs = zip(SEEDS, plan["orders"], plan["parent_ids"], cross["groups"]["orders"],
               targets["orders"], static["orders"], strict=True)
    for i, (seed, order, pin, saved, teacher, fixed) in enumerate(jobs):
        assert seed == order["seed"] == saved["seed"] == teacher["seed"] == fixed["seed"]
        assert pin == saved["fits"][0]["id"] == teacher["parent"] == fixed["parent"]
        assert fixed["pairs"] == plan["maps"]["controlled"]
        assert sorted(order["indices"]) == list(range(8192))
        policy = restore(model, saved["fits"][0])
        assert policy.feature_kind == "query_value_amplitude"
        entry = dict(seed=seed, parent=pin)
        if args.fit:
            rows = [plan["train"][j] for j in order["indices"]]
            entry.update(fit(policy, rows, fixed, teacher))
        else:
            route = fitted["orders"][i]
            assert route["parent"] == pin and route["seed"] == seed
            entry["passed"] = {}
            for name, halves in panels.items():
                entry[name] = {k: score(policy, rows, fixed, route) for k, rows in halves.items()}
                entry["passed"][name] = passed(entry[name])
        assert policy.checkpoint_with_id() == (bytes(saved["fits"][0]["checkpoint"]), pin)
        result["orders"].append(entry)
    if args.score:
        result["passed"] = all(all(o["passed"].values()) for o in result["orders"])
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
