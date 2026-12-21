# SPDX-License-Identifier: AGPL-3.0-or-later
"""Temper a frozen pair readout before learning the two-instruction coupling."""

import argparse
import json
from collections import Counter

import spiraltorch as st

from query_mass_calibration import padded
from query_mass_distill import compact, pinned, restore
from query_pair_coupling import ARMS, PAIRS, SEEDS, digest, measure, panels, read

MODES = ("raw", "uniform", "local")
JOINT = "local/joint"
CONTROLS = ("raw/joint", "local/base", "local/last", "local/additive", "local/exchanged")


def heldout(previous):
    """Cross two new instruction magnitudes with both item pressure patterns."""
    used = {tuple(r[:-1]) for halves in previous.values() for rows in halves.values() for r in rows}
    assert len(used) == 32768
    out = {}
    for pattern in ("unequal", "parallel"):
        for offset in (-1, 1):
            name = f"{pattern}_{3+offset}_{3-offset}"
            out[name] = {}
            for half, old in previous[pattern].items():
                rows = []
                for a, cue, x, y, r, label in old:
                    # Keep one orientation per symbol, not both cyclic neighbours.
                    if (y - x) % 4 != 1:
                        continue
                    assert (a - 138) % 5 == (r - 138) % 5 == 3
                    prompt = (a + offset, cue, x, y, r - offset)
                    assert prompt not in used
                    used.add(prompt)
                    rows.append([*prompt, label])
                assert len(rows) == 2048
                assert Counter(r[-1] for r in rows) == dict.fromkeys(range(8), 256)
                for a, b in zip(rows[::2], rows[1::2], strict=True):
                    assert a[1:5] == b[1:5] and b[0] - a[0] == 20
                    assert (a[-1] ^ b[-1]) == (4 if half == "conflict" else 0)
                out[name][half] = rows
    return out


def temper(policy, n, raw, v, mode, strength):
    if mode == "raw":
        assert strength == 0.
        return raw
    evidence = v if mode == "local" else [1.] * len(v)
    return policy.tempered_pair_logits(n, raw, PAIRS, evidence, strength)


def fit(policy, rows, prior):
    # Reuse the archived training reads, not any of the earlier probe scores.
    n = len(rows)
    raw = padded(prior["raw"])
    s, t, v = (prior[k] for k in ("signals", "anchors", "contrasts"))
    labels = [r[-1] for r in rows]
    fits = {}
    for mode in MODES:
        alpha = 0.
        if mode != "raw":
            evidence = v if mode == "local" else [1.] * len(v)
            alpha = policy.fit_pair_tempering(n, raw, labels, PAIRS, evidence)
        base = temper(policy, n, raw, v, mode, alpha)
        weights = {}
        for arm in ARMS:
            anchors = t if arm != "last" else [0.] * n
            weights[arm] = policy.fit_pair_coupling(
                n, base, labels, PAIRS, s, anchors, v, arm == "joint"
            )
        if mode == "raw":
            for k, w in weights.items():
                assert max(abs(x-y) for x, y in zip(w, prior["weights"][k], strict=True)) < 1e-9
        fits[mode] = dict(strength=alpha, weights=weights)
    return fits


def score(policy, rows, fits):
    n = len(rows)
    raw, s, t, v, prefixes = read(policy, rows)
    outputs = {}
    for mode in MODES:
        params = fits[mode]
        base = temper(policy, n, raw, v, mode, params["strength"])
        outputs[f"{mode}/base"] = compact(base)
        arms = (*ARMS, "exchanged") if mode == "local" else ARMS
        for arm in arms:
            anchors = t
            if arm == "last":
                anchors = [0.] * n
            elif arm == "exchanged":
                anchors = [t[i ^ 1] for i in range(n)]
            interaction = arm in ("joint", "exchanged")
            w = params["weights"]["joint" if interaction else arm]
            outputs[f"{mode}/{arm}"] = compact(policy.coupled_pair_logits(
                n, base, PAIRS, s, anchors, v, w, interaction
            ))
    metrics, correct = {}, {}
    for k, z in outputs.items():
        metrics[k], correct[k] = measure(rows, z)
    for k, success in correct.items():
        diff = Counter(int(i)-int(j) for i, j in zip(correct[JOINT], success, strict=True))
        metrics[k].update(local_gained=diff[1], local_lost=diff[-1])
    return dict(metrics=metrics, logits=outputs, signals=s, anchors=t, contrasts=v, prefixes=prefixes)


def gates(halves):
    c, a = (halves[k]["metrics"] for k in ("conflict", "agree"))
    # Separate the evidence for a joint rule from the comparison with a
    # globally softened prior: the latter can also solve both questions.
    joint = all(c[JOINT]["both"] > c[k]["both"] and c[JOINT]["nll"] < c[k]["nll"]
                and not a[k]["local_lost"] for k in CONTROLS)
    k = "uniform/joint"
    local = (c[JOINT]["both"] >= c[k]["both"] and not a[k]["local_lost"]
             and a[JOINT]["nll"] < a[k]["nll"]
             and c[JOINT]["nll"] + a[JOINT]["nll"] < c[k]["nll"] + a[k]["nll"])
    return dict(joint=joint, local=local)


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cross", "training"):
        parser.add_argument(key)
        parser.add_argument(key + "_sha256")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit", action="store_true")
    group.add_argument("--score", nargs=2, metavar=("FIT", "SHA256"))
    args = parser.parse_args()
    cross = pinned(args.cross, args.cross_sha256)
    training = pinned(args.training, args.training_sha256)
    plan = cross["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    assert plan["maps"]["controlled"] == PAIRS
    previous = panels(plan)
    assert training["schema"] == "st.query_pair_coupling.fit.v1"
    assert training["source"] == dict(cross=args.cross_sha256, panels=digest(previous))
    assert training["train"] == previous["train"]
    tests = heldout(previous)
    source = dict(cross=args.cross_sha256, training=args.training_sha256, panels=digest(tests))
    result = dict(schema="st.query_pair_tempering.fit.v1", source=source, orders=[])
    if args.score:
        fitted = pinned(*args.score)
        assert fitted["schema"] == result["schema"] and fitted["source"] == source
        assert len(fitted["orders"]) == 3
        result.update(schema="st.query_pair_tempering.score.v1", panels=tests, fit_sha256=args.score[1])
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    jobs = zip(SEEDS, plan["parent_ids"], cross["groups"]["orders"], training["orders"], strict=True)
    for i, (seed, pin, saved, prior) in enumerate(jobs):
        assert seed == saved["seed"] == prior["seed"]
        assert pin == saved["fits"][0]["id"] == prior["parent"]
        policy = restore(model, saved["fits"][0])
        assert policy.feature_kind == "query_value_amplitude"
        entry = dict(seed=seed, parent=pin)
        if args.fit:
            rows = training["train"]["conflict"] + training["train"]["agree"]
            entry["fits"] = fit(policy, rows, prior)
        else:
            f = fitted["orders"][i]
            assert f["seed"] == seed and f["parent"] == pin
            entry["gates"] = {}
            for name, halves in tests.items():
                entry[name] = {k: score(policy, rows, f["fits"]) for k, rows in halves.items()}
                entry["gates"][name] = gates(entry[name])
        assert policy.checkpoint_with_id() == (bytes(saved["fits"][0]["checkpoint"]), pin)
        result["orders"].append(entry)
    if args.score:
        result["passes"] = {k: sum(g[k] for o in result["orders"] for g in o["gates"].values())
                            for k in ("joint", "local")}
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
