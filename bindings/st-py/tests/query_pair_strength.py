# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test continuous versus discrete binding profiles under a change in item evidence."""

import json
import math
import struct
from pathlib import Path

from query_mass_distill import compact
from query_pair_anchored import KNOTS
from query_pair_binding import PAIRS, STRIDE, WIDTH
from query_pair_commitment import other
from query_pair_concordance import pack
from query_pair_crossed import frozen_parents, intervene, read_inputs
from query_pair_factorial import REGIMES
from query_pair_focus import CAP, TRANSFER, UNIT
from query_pair_path import routes
from query_pair_radial import SPAN
from query_pair_router import controls, prototypes
from query_pair_support import score_many
from query_pair_width import CONFUSION, TUNE, labels, settings

TRAIN = (.75, .875, .96875)
CHECK = (.8125, .9375, .625)
PANELS = ("inset", "central", "edge_low", "edge_high")
CORNERS = {"00": (0., 0.), "01": (0., 1.), "10": (1., 0.), "11": (1., 1.)}


def attenuate(features, strength):
    """Change only the projected item contrasts, rounding once as at the F32 boundary."""
    if not 0 < strength <= 1 or not features or len(features) % STRIDE:
        raise ValueError("expected complete binding features and strength in (0, 1]")
    out = list(features)
    fmt = struct.Struct("<4f")
    for i in range(2 * WIDTH, len(out), STRIDE):
        out[i:i+4] = fmt.unpack(fmt.pack(*(x * strength for x in out[i:i+4])))
    return out


def choose_corner(costs):
    if set(costs) != CORNERS.keys() or not all(map(math.isfinite, costs.values())):
        raise ValueError("expected four finite calibration costs")
    # Prefer the start route on a tie, regardless of report ordering.
    return min(CORNERS, key=costs.get)


def panels(policy, rows, base, features, weights, centers, *, train):
    symbol = 2 if train else 3
    ids = [i for i, row in enumerate(rows) if row[2] % 4 == symbol]
    assert len(ids) == 256
    strengths = TRAIN if train else CHECK
    positions = TUNE if train else {key: TRANSFER[key] for key in PANELS}
    for phase, levels in positions.items():
        part, z, f, info = intervene(policy, rows, base, features, weights, ids, levels)
        axes = controls((part, z, f, info), centers)
        for strength in strengths:
            yield phase, strength, (part, z, attenuate(f, strength), info["affinity"], axes)


def route_path(policy, cue, t, focused, params):
    fixed = routes(policy, cue, t, *params, {0, 32})
    return fixed[32], fixed[0], focused


def evaluate(policy, batch, weights, curves, path, profiles, probabilities, *, keep_logits):
    rows, z, features, t, _ = batch
    n = len(rows)
    start, end, focused = path
    reads, index, seen = [], {}, {}
    for name, pair in profiles.items():
        route = policy.signed_binding_path_mix_weights(n, start, end, focused, UNIT, pair)
        key = tuple(route)
        if key not in seen:
            scores = compact(policy.routed_binding_mix_logits(
                n, z, PAIRS, features, weights, *curves, route, UNIT, second_coordinates=t,
            ))
            record = dict(scores=score_many(rows, scores, probabilities))
            if keep_logits:
                record["logits"] = pack(scores)
            seen[key] = len(reads)
            reads.append(record)
        index[name] = seen[key]
    return dict(index=index, reads=reads)


def calibrate(batches, policy, weights, prior, fits):
    rows, z, features, t, cue = [], [], [], [], []
    for part, logits, f, affinity, axes in batches:
        rows.extend(part)
        z.extend(logits)
        features.extend(f)
        t.extend(affinity)
        cue.extend(axes["cue"])
    n = len(rows)
    assert n == len(TRAIN) * len(TUNE) * 512
    focused = policy.binding_focus_coordinates(n, t, SPAN, CAP)
    y, alt = [r[-1] for r in rows], [other(r) for r in rows]
    table = {law: [] for law in REGIMES}
    for law in REGIMES:
        for r, *params in settings(prior, fits, law):
            path = route_path(policy, cue, t, focused, params)
            # Exchange the two sides within each position/strength panel.
            by_panel = [labels(b[-1], law, r) for b in batches]
            probs = [[x for part in group for x in part] for group in zip(*by_panel, strict=True)]
            fixed = evaluate(policy, (rows, z, features, t, None), weights, prior["curves"],
                             path, CORNERS, probs, keep_logits=False)
            choices = []
            for j, p in enumerate(probs):
                costs = {key: fixed["reads"][i]["scores"][j]["risk"]
                         for key, i in fixed["index"].items()}
                args = (n, z, y, alt, p, PAIRS, features, weights, *prior["curves"], *path[:2])
                common = policy.fit_soft_pair_binding_path(*args, second_coordinates=t)
                signed = policy.fit_soft_pair_binding_signed_path(
                    *args, focused, UNIT, second_coordinates=t,
                )
                choices.append(dict(costs=costs, corner=choose_corner(costs),
                                    common=common, signed=signed))
            table[law].append(choices)
    return table


def compare(batch, policy, weights, prior, fits, old, learned):
    rows, z, _, t, axes = batch
    focused = policy.binding_focus_coordinates(len(rows), t, SPAN, CAP)
    table = {law: [] for law in REGIMES}
    for law in REGIMES:
        for r, *params in settings(prior, fits, law):
            path = route_path(policy, axes["cue"], t, focused, params)
            profiles = dict(CORNERS)
            for j, (previous, current) in enumerate(zip(old[law][r], learned[law][r], strict=True)):
                profiles[f"old{j}"] = previous[:2]
                profiles[f"corner{j}"] = CORNERS[current["corner"]]
                profiles[f"common{j}"] = [current["common"][0]] * 2
                profiles[f"signed{j}"] = current["signed"][:2]
            table[law].append(evaluate(policy, batch, weights, prior["curves"], path,
                                       profiles, labels(axes, law, r), keep_logits=True))
    return dict(base=pack(compact(z)), affinity=t, table=table)


def main():
    pins, inputs = read_inputs(__doc__, ("crossed", "factorial", "retention", "refit"))
    *inputs, crossed, factorial, retention, refit = inputs
    source = dict(pins)
    del source["refit"]
    assert refit["schema"] == "st.query_pair_refit.v1"
    assert refit["cap"] == CAP and refit["span"] == list(SPAN)
    assert refit["confusion"] == list(CONFUSION) and refit["knots"] == list(KNOTS)
    assert all(refit["source"][k] == v for k, v in source.items())
    for name, record in (("retention", retention), ("factorial", factorial), ("crossed", crossed)):
        del source[name]
        assert record["schema"] == f"st.query_pair_{name}.v1" and record["source"] == source
    meta = dict(schema="st.query_pair_strength.v1", source=pins, span=SPAN, cap=CAP,
                confusion=CONFUSION, train=TRAIN, check=CHECK, tune=TUNE,
                panels={k: TRANSFER[k] for k in PANELS})
    jobs, fitted = [], []
    for record, expert, prior, saved, old in zip(
        frozen_parents(pins, *inputs), crossed["orders"], factorial["orders"],
        retention["orders"], refit["orders"], strict=True,
    ):
        seed, parent, policy, rows, base, features, weights, ref = record
        for item in (expert, prior, saved, old):
            assert (item["seed"], item["parent"]) == (seed, parent)
        curves = [expert["fits"]["uniform"]["opposition"], expert["fits"]["source"]["affinity"]]
        assert prior["curves"] == curves and curves[0][0] == curves[1][0] == ref
        assert prior["centers"] == [list(v) for v in prototypes(rows, features)]
        assert saved["calibration"]["levels"] == list(SPAN)
        shared = policy, weights, prior, saved["calibration"]["fits"]
        data = policy, rows, base, features, weights, prior["centers"]
        batches = [b for _, _, b in panels(*data, train=True)]
        table = calibrate(batches, *shared)
        fitted.append(dict(seed=seed, parent=parent, table=table))
        jobs.append((policy.checkpoint_with_id(), data, shared, old["table"]))
    with Path("strength-fits.json").open("x") as out:
        json.dump(dict(meta, orders=fitted), out, allow_nan=False, separators=(",", ":"))

    report = dict(meta, orders=[])
    for (pin, data, shared, old), frozen in zip(jobs, fitted, strict=True):
        records = []
        for phase, strength, batch in panels(*data, train=False):
            result = compare(batch, *shared, old, frozen["table"])
            records.append(dict(phase=phase, strength=strength, **result))
        assert data[0].checkpoint_with_id() == pin
        report["orders"].append(dict(seed=frozen["seed"], parent=frozen["parent"], records=records))
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
