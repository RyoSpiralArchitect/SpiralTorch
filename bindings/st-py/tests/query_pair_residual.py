# SPDX-License-Identifier: AGPL-3.0-or-later
"""Signed V residuals on a synthetic switch with held-out attention pressures."""

import argparse
import hashlib
import json

import spiraltorch as st

from query_mass_calibration import padded
from query_mass_distill import BATCH, compact, pinned, restore
from query_pair_routing import SEEDS, summary

CONTROLS = ("parent", "tied", "split", "routed", "magnitude", "reversed")


def pressures(plan):
    """Change the pressures of the second item without changing the question."""
    used = {tuple(r[:4]) for k in ("train", "agree", "conflict") for r in plan[k]}
    assert len(used) == 8192 + 2 * 3072
    panels = {k: {"conflict": [], "agree": []} for k in ("unequal", "parallel")}
    for cue, x, y, read, label in plan["train"]:
        assert 8 <= x < 136 and 8 <= y < 136 and 138 <= read < 178
        assert x % 8 // 4 == y % 8 // 4
        assert (read - 138) % 5 < 2 and (x - y) % 4 in (1, 3)
        level = (y - 8) // 32
        assert level == (x - 8) // 32
        assert (y - 8) // 16 % 2 != (x - 8) // 16 % 2
        bank, other = x % 8 // 4, (read - 138) // 5 % 2
        half = "agree" if bank == other else "conflict"
        # Mirror level 0..3, or toggle only the sign bit at the same level.
        for key, z in (("unequal", y + 32 * (3 - 2 * level)),
                       ("parallel", 8 + ((y - 8) ^ 16))):
            assert (cue, x, z, read) not in used
            used.add((cue, x, z, read))
            assert 8 <= z < 136 and (z - y) % 16 == 0
            items = {(v - 8) // 8 % 2: v for v in (x, z)}
            assert set(items) == {0, 1}
            assert label == items[cue - 136] % 4 + 4 * (other if read >= 158 else bank)
            panels[key][half].append([cue, x, z, read, label])
    for halves in panels.values():
        for rows in halves.values():
            assert len(rows) == 4096
            for i in range(0, len(rows), 4):
                group = rows[i:i + 4]
                assert len({(x, y, (read - 138) % 20) for _, x, y, read, _ in group}) == 1
                assert [(r[0], r[3] >= 158) for r in group] == [
                    (136, False), (137, False), (136, True), (137, True)
                ]
    return panels


def digest(panels):
    data = json.dumps(panels, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def read(policy, rows, pairs):
    raw, signals, contrasts = [], [], []
    for i in range(0, len(rows), BATCH):
        ids = [t for r in rows[i:i+BATCH] for t in r[:4]]
        z, s, v = policy.forward_pair_evidence(ids, [BATCH, 4], pairs)
        raw.extend(z)
        signals.extend(s)
        contrasts.extend(v)
    assert len(signals) == len(rows) and len(contrasts) == len(rows) * 4
    return raw, signals, contrasts


def fit(policy, rows, fixed, route, teacher):
    pairs = fixed["pairs"]
    raw, s, v = read(policy, rows, pairs)
    assert compact(raw) == fixed["training_logits"] and s == route["signals"]
    z = policy.pair_scale_logits(len(rows), raw, pairs, *fixed["tied"])
    targets = padded(teacher["targets"])
    gains = {key: policy.fit_pair_residual(len(rows), z, targets, pairs, feature, v)
             for key, feature in (("signed", s), ("magnitude", list(map(abs, s))))}
    return dict(gains=gains, signals=s, contrasts=v, tied=compact(z))


def changes(rows, before, after):
    """Strict full-vocabulary and within-answer-pair transitions, ties lose."""
    gained = lost = pair_gained = pair_lost = 0
    for row, a, b in zip(rows, before, after, strict=True):
        j = row[-1]
        old, new = (z[j] > max(0., *z[:j], *z[j+1:]) for z in (a, b))
        gained += new and not old
        lost += old and not new
        old, new = (z[j] > z[j ^ 4] for z in (a, b))
        pair_gained += new and not old
        pair_lost += old and not new
    return dict(gained=gained, lost=lost, pair_gained=pair_gained, pair_lost=pair_lost)


def score(policy, rows, fixed, route, gains):
    pairs, n = fixed["pairs"], len(rows)
    raw, s, v = read(policy, rows, pairs)
    tied = policy.pair_scale_logits(n, raw, pairs, *fixed["tied"])
    scales = route["fits"]["routed"]["scales"]
    outputs = dict(parent=compact(raw), tied=compact(tied),
                   split=compact(policy.pair_scale_logits(n, raw, pairs, *fixed["split"])),
                   routed=compact(policy.routed_pair_logits(n, raw, pairs, s, scales)))
    for k, feature, gain in (("signed", s, gains["signed"]),
                             ("magnitude", list(map(abs, s)), gains["magnitude"]),
                             ("reversed", s, -gains["signed"])):
        outputs[k] = compact(policy.pair_residual_logits(n, tied, pairs, feature, v, gain))
    metrics = {k: summary(rows, z) for k, z in outputs.items()}
    delta = {k: changes(rows, outputs[k], outputs["signed"]) for k in CONTROLS}
    return dict(signals=s, contrasts=v, logits=outputs, metrics=metrics, changes=delta)


def passed(halves):
    c, a = (halves[k]["metrics"] for k in ("conflict", "agree"))
    return all(
        c["signed"]["nll"] < c[k]["nll"]
        and a["signed"]["nll"] <= a[k]["nll"] + 1e-6
        and all(not h["changes"][k]["lost"] for h in halves.values())
        for k in CONTROLS
    )


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cross", "teachers", "static", "routes"):
        parser.add_argument(key)
        parser.add_argument(key + "_sha256")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit", action="store_true")
    group.add_argument("--score", nargs=2, metavar=("GAINS", "SHA256"))
    args = parser.parse_args()
    cross = pinned(args.cross, args.cross_sha256)
    targets = pinned(args.teachers, args.teachers_sha256)
    static = pinned(args.static, args.static_sha256)
    routes = pinned(args.routes, args.routes_sha256)
    source = dict(cross=args.cross_sha256, teachers=args.teachers_sha256)
    assert targets["schema"] == "st.query_mass_distill.fit.v1"
    assert targets["source_sha256"] == args.cross_sha256
    assert static["schema"] == "st.query_pair_scale.fit.v1" and static["source"] == source
    source["static"] = args.static_sha256
    assert routes["schema"] == "st.query_pair_routing.fit.v1" and routes["source"] == source
    source["routes"] = args.routes_sha256
    plan = cross["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    assert plan["maps"]["controlled"] == [0, 4, 1, 5, 2, 6, 3, 7]
    panels = pressures(plan)
    source["panels"] = digest(panels)
    result = dict(schema="st.query_pair_residual.fit.v1", source=source, orders=[])
    if args.score:
        fitted = pinned(*args.score)
        assert fitted["schema"] == result["schema"] and fitted["source"] == source
        assert len(fitted["orders"]) == 3
        result.update(schema="st.query_pair_residual.score.v1", panels=panels,
                      gains_sha256=args.score[1])
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    jobs = zip(SEEDS, plan["orders"], plan["parent_ids"], cross["groups"]["orders"],
               targets["orders"], static["orders"], routes["orders"], strict=True)
    for i, (seed, order, pin, saved, teacher, fixed, route) in enumerate(jobs):
        assert seed == order["seed"] == saved["seed"] == teacher["seed"] == fixed["seed"] == route["seed"]
        assert pin == saved["fits"][0]["id"] == teacher["parent"] == fixed["parent"] == route["parent"]
        assert fixed["pairs"] == plan["maps"]["controlled"]
        assert sorted(order["indices"]) == list(range(8192))
        policy = restore(model, saved["fits"][0])
        assert policy.feature_kind == "query_value_amplitude"
        entry = dict(seed=seed, parent=pin)
        if args.fit:
            rows = [plan["train"][j] for j in order["indices"]]
            entry.update(fit(policy, rows, fixed, route, teacher))
        else:
            fit_row = fitted["orders"][i]
            assert fit_row["parent"] == pin and fit_row["seed"] == seed
            entry["passed"] = {}
            for name, halves in panels.items():
                entry[name] = {k: score(policy, rows, fixed, route, fit_row["gains"])
                               for k, rows in halves.items()}
                entry["passed"][name] = passed(entry[name])
        assert policy.checkpoint_with_id() == (bytes(saved["fits"][0]["checkpoint"]), pin)
        result["orders"].append(entry)
    if args.score:
        deltas = [order[name][half]["changes"]["tied"] for order in result["orders"]
                  for name, halves in panels.items() for half in halves]
        result["corrected"] = any(d["gained"] for d in deltas) and not any(d["lost"] for d in deltas)
        result["passed"] = result["corrected"] and all(
            all(o["passed"].values()) for o in result["orders"]
        )
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
