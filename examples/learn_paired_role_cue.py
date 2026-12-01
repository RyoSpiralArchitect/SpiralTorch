"""Learn an instruction residual on frozen keyed history, with matched alternative objectives."""

import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
PLAN = (
    HERE.parent / "benchmarks/damped-prefix-retention/keyed-read/paired-role-plan.json"
)


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def schedule(plan):
    used, folds = set(), []
    for f in plan["folds"]:
        held = f["held_pair"]
        parts = {}
        for part in ("train", "test"):
            pairs = []
            for code in f[part + "_fillers"]:
                if not 0 <= code < 32 or code in used:
                    raise ValueError("invalid or reused filler")
                used.add(code)
                n = [9 + ((code >> i) & 1) for i in range(5)]
                for left, right in permutations(plan["payloads"], 2):
                    suffix = [n[0], left, n[1], n[2], right, n[3], n[4]]
                    for j in range(3):
                        if (j == held) == (part == "test"):
                            pairs.append(
                                [[2 * j, *suffix], [2 * j + 1, *suffix], left, right]
                            )
            parts[part] = pairs
        folds.append(parts)
    return folds


def descend(v, grads, step):
    if not grads or any(len(g) != len(v) for g in grads):
        raise ValueError("invalid cue gradient width")
    cols = list(zip(*grads))
    direction = [math.fsum(col) / len(col) for col in cols]
    norm = math.hypot(*direction)
    if len(v) != len(cols) or not (0 < norm < math.inf):
        raise ValueError("unusable registered cue update")
    return [x - step * dx / norm for x, dx in zip(v, direction)]


def summarize(scores):
    margins = [(a["margin"], b["margin"]) for a, b in scores]
    return dict(
        pairs=len(scores),
        both_correct=sum(min(x, y) > 0 for x, y in margins),
        both_wrong=sum(max(x, y) < 0 for x, y in margins),
        same_payload=sum((x > 0 and y < 0) or (x < 0 and y > 0) for x, y in margins),
        tied=sum(x == 0 or y == 0 for x, y in margins),
        mean_worst_margin=math.fsum(min(x, y) for x, y in margins) / len(scores),
        mean_nll=math.fsum(s["nll"] for pair in scores for s in pair)
        / (2 * len(scores)),
    )


def study(plan, folds):
    api = runpy.run_path(str(HERE / "learn_keyed_next_token_cue.py"))
    scoring = runpy.run_path(str(HERE / "learn_token_cue_axis.py"))["score"]
    if (
        hashlib.sha256(api["FIXTURE"].read_bytes()).hexdigest()
        != plan["fixture_sha256"]
    ):
        raise ValueError("fixture changed")
    counts = Counter(dict.fromkeys(plan["budget"], 0))
    results, pooled = [], {a: [] for a in plan["arms"]}
    site, g, cap = plan["site"], plan["gain"], plan["cap"]
    for f in folds:
        m = api["public_model"]().with_forward_readout_storage("original_packed")
        rows = [
            (ids, y)
            for a, b, left, right in f["train"]
            for ids, y in ((a, left), (b, right))
        ]
        fit = m.fit_token_cue_axis(
            site,
            [x for ids, _ in rows for x in ids],
            [len(ids) for ids, _ in rows],
            [y for _, y in rows],
            position=0,
            gain=g,
            max_cache_values=cap,
        )
        counts["axis_fits"] += 1
        counts["axis_training_rows"] += fit["examples"]
        if fit["route"] is None:
            raise ValueError("training-only fit produced no axis")

        def read(ids):
            return m.prepare_token_routed_readout(
                site, ids, max_cache_values=cap, **fit["route"]
            )

        train = [(read(a), read(b), left, right) for a, b, left, right in f["train"]]
        zero = [0.0] * train[0][0].width

        def learn(b, arm):
            v = zero
            for _ in range(plan["steps"]):
                grads = []
                for a, c, left, right in train:
                    if arm in ("shared", "ce"):
                        q, d, key = (
                            (v, zero, "shared_gradient")
                            if arm == "shared"
                            else (b, v, "role_gradient")
                        )
                        grads.extend(
                            p.role_cue_nll_gradient(q, d, y, g)[key]
                            for p, y in ((a, left), (c, right))
                        )
                        counts["ce_lane_gradients"] += 2
                    else:
                        grads.append(
                            a.paired_role_cue_gradient(c, b, v, left, right, g, arm)[
                                "role_gradient"
                            ]
                        )
                        counts["paired_gradients"] += 1
                v = descend(v, grads, plan["step_l2"])
                counts["cue_updates"] += 1
            return v

        shared = learn(zero, "shared")
        vectors = {"neutral": (zero, zero), "shared": (shared, zero)}
        for arm in plan["arms"][2:]:
            vectors[arm] = (shared, learn(shared, arm))
        per = {a: [] for a in vectors}
        for a, c, left, right in f["test"]:
            lanes = [(read(a), left, right), (read(c), right, left)]
            for arm, (b, d) in vectors.items():
                pair = []
                for p, y, foil in lanes:
                    z = p.role_cue_logits(b, d, g)
                    pair.append(dict(logits=z, **scoring(z, {"gold": y, "foil": foil})))
                    counts["scored_logits"] += 1
                per[arm].append(pair)
        summary = {arm: summarize(v) for arm, v in per.items()}
        for arm, v in per.items():
            pooled[arm].extend(v)
        primary = all(
            summary["weakest_lane"]["both_correct"] > summary[x]["both_correct"]
            for x in ("shared", "ce")
        )
        nll_ok = summary["weakest_lane"]["mean_nll"] <= summary["shared"]["mean_nll"]
        results.append(
            dict(
                fit=fit,
                vectors=vectors,
                scores=per,
                summary=summary,
                primary=primary,
                nll_ok=nll_ok,
            )
        )
    if counts != plan["budget"]:
        raise ValueError(("unexpected work", dict(counts)))
    return dict(
        schema="spiraltorch.paired_role_retrieval.v1",
        plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
        input_id=digest(folds),
        counts=dict(counts),
        folds=results,
        primary=all(f["primary"] for f in results),
        nll_ok=all(f["nll_ok"] for f in results),
        summary={arm: summarize(v) for arm, v in pooled.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="write exclusively; never replace an earlier run"
    )
    args = parser.parse_args()
    plan = json.loads(PLAN.read_bytes())
    folds = schedule(plan)
    if digest(folds) != plan["input_id"]:
        raise ValueError("registered prefixes or split changed")
    report = (
        dict(input_id=digest(folds), folds=folds)
        if args.plan_only
        else study(plan, folds)
    )
    data = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if args.output is None:
        print(data)
    else:
        with args.output.open("x") as dest:
            print(data, file=dest)
