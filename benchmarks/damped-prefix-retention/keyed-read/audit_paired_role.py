"""Replay the registered gates from saved vocabulary rows; no extension or model execution."""

import argparse
import base64
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy
import struct


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_pair(entries, frame):
    a, b, left, right = frame
    require(
        a[1:] == b[1:] and a[0] % 2 == 0 and b[0] == a[0] + 1,
        "not an opposite-marker pair",
    )
    require(
        (left, right) == (a[2], a[5]) and left != right and len(entries) == 2,
        "bad candidates/lanes",
    )
    pair = []
    for row, gold, foil in zip(entries, (left, right), (right, left)):
        z = row["logits"]
        require(len(z) == 11 and all(math.isfinite(x) for x in z), "invalid logit row")
        mx = max(z)
        nll = math.log(math.fsum(math.exp(v - mx) for v in z)) + (mx - z[gold])
        margin = z[gold] - z[foil]
        require(
            row["margin"] == margin and math.isclose(nll, row["nll"], rel_tol=1e-15),
            "incorrect lane score",
        )
        require(row["top1"] is (z.index(mx) == gold), "incorrect top1")
        pair.append((margin, nll))
    return pair


def check_summary(pairs, advertised):
    n = len(pairs)
    m = [(a[0], b[0]) for a, b in pairs]
    counts = dict(
        pairs=n,
        both_correct=sum(x > 0 and y > 0 for x, y in m),
        both_wrong=sum(x < 0 and y < 0 for x, y in m),
        same_payload=sum(x * y < 0 for x, y in m),
        tied=sum(x * y == 0 for x, y in m),
    )
    avg = dict(
        mean_nll=math.fsum(q[1] for pair in pairs for q in pair) / (2 * n),
        mean_worst_margin=math.fsum(min(p) for p in m) / n,
    )
    require(all(counts[k] == advertised[k] for k in counts), "incorrect matched counts")
    require(
        all(
            math.isclose(avg[k], advertised[k], rel_tol=1e-15, abs_tol=1e-15)
            for k in avg
        ),
        "incorrect means",
    )
    return {**counts, **avg}


def embedding_table(fixture):
    archive = base64.b64decode(json.loads(fixture)["weights"], validate=True)
    start = 8 + struct.unpack_from("<Q", archive)[0]
    e = json.loads(archive[8:start])["wte.weight"]
    n, w = e["shape"]
    require(e["dtype"] == "F32" and n == 11 and w == 3, "unexpected embedding table")
    return [
        list(
            map(
                Fraction,
                struct.unpack_from(
                    "<3f", archive, start + e["data_offsets"][0] + i * w * 4
                ),
            )
        )
        for i in range(n)
    ]


def route_coordinate(table, token, route):
    def dist(i, j):
        return sum((x - y) ** 2 for x, y in zip(table[i], table[j]))

    a, b = route["positive_id"], route["negative_id"]
    q = max(-1, min(1, (dist(token, b) - dist(token, a)) / dist(a, b)))
    return struct.unpack("<f", struct.pack("<f", float(q)))[0]


def audit():
    api = runpy.run_path(str(REPO / "examples/learn_paired_role_cue.py"))
    plan_bytes = api["PLAN"].read_bytes()
    plan = json.loads(plan_bytes)
    raw = (ROOT / "paired-role-results.json").read_bytes()
    run = json.loads(raw)
    inputs = json.loads((ROOT / "paired-role-inputs.json").read_bytes())
    folds = inputs["folds"]
    require(
        folds == api["schedule"](plan)
        and api["digest"](folds)
        == plan["input_id"]
        == inputs["input_id"]
        == run["input_id"],
        "input mismatch",
    )
    require(
        hashlib.sha256(plan_bytes).hexdigest() == run["plan_sha256"], "plan mismatch"
    )
    fixture = (
        REPO / "bindings/st-wasm/tests/native_causal_lm_cache_fixture.json"
    ).read_bytes()
    require(
        hashlib.sha256(fixture).hexdigest() == plan["fixture_sha256"],
        "fixture mismatch",
    )
    table = embedding_table(fixture)
    arms = plan["arms"]
    n = sum(len(f["train"]) for f in folds)
    m = sum(len(f["test"]) for f in folds)
    k = plan["steps"]
    budget = dict(
        axis_fits=len(folds),
        axis_training_rows=2 * n,
        ce_lane_gradients=4 * n * k,
        paired_gradients=3 * n * k,
        cue_updates=5 * k * len(folds),
        scored_logits=2 * m * len(arms),
        decoder_updates=0,
    )
    require(
        budget == plan["budget"] == run["counts"] and len(folds) == len(run["folds"]),
        "work or fold mismatch",
    )
    all_pairs = {arm: [] for arm in arms}
    reports = []
    for inputs, f in zip(folds, run["folds"]):
        summaries = {}
        for arm in arms:
            scores = f["scores"][arm]
            require(len(scores) == len(inputs["test"]), "wrong pair count")
            pairs = [
                checked_pair(lanes, frame)
                for lanes, frame in zip(scores, inputs["test"])
            ]
            summaries[arm] = check_summary(pairs, f["summary"][arm])
            all_pairs[arm].extend(pairs)
        shared = f["vectors"]["shared"][0]
        zero = [0.0] * len(shared)
        require(
            f["vectors"]["neutral"] == [zero, zero]
            and f["vectors"]["shared"][1] == zero
            and all(f["vectors"][a][0] == shared for a in arms[2:]),
            "shared control changed",
        )
        weakest = summaries["weakest_lane"]
        primary = all(
            weakest["both_correct"] > summaries[c]["both_correct"]
            for c in ("ce", "shared")
        )
        nll_ok = weakest["mean_nll"] <= summaries["shared"]["mean_nll"]
        require(
            (primary, nll_ok) == (f["primary"], f["nll_ok"]), "incorrect fold gates"
        )
        route = f["fit"]["route"]
        seen = {row[0] for frame in inputs["train"] for row in frame[:2]}
        markers = [p[0] for p in inputs["test"][0][:2]]
        require(
            not seen.intersection(markers)
            and {route["positive_id"], route["negative_id"]} <= seen,
            "route split mismatch",
        )
        reports.append(
            dict(
                primary=primary,
                nll_ok=nll_ok,
                posthoc_held_marker_coordinates=[
                    route_coordinate(table, x, route) for x in markers
                ],
            )
        )
    summary = {
        arm: check_summary(v, run["summary"][arm]) for arm, v in all_pairs.items()
    }
    require(
        (run["primary"], run["nll_ok"])
        == (all(f["primary"] for f in reports), all(f["nll_ok"] for f in reports)),
        "incorrect pooled decision",
    )
    return dict(
        result_sha256=hashlib.sha256(raw).hexdigest(),
        input_id=run["input_id"],
        counts=budget,
        primary=run["primary"],
        nll_ok=run["nll_ok"],
        folds=reports,
        summary=summary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False)
    if args.output is None:
        print(data)
    else:
        with args.output.open("x") as f:
            print(data, file=f)
