"""Fit an input axis on training next-token gradients, then compare untouched retrieval frames."""

import argparse
from collections import Counter
from itertools import permutations
import hashlib
import json
import math
from pathlib import Path
import random
import runpy

BENCH = (
    Path(__file__).resolve().parents[1]
    / "benchmarks/damped-prefix-retention/keyed-read"
)
PLAN = BENCH / "axis-retrieval-plan.json"


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def materialize(p):
    used, folds = set(), []
    markers, payloads, noise = p["markers"], p["payloads"], p["noise"]
    for j, seed in enumerate(p["seeds"]):
        rng = random.Random(seed)
        held = [2 * j, 2 * j + 1]
        fold = dict(seed=seed, held=held)
        for part in ("train", "test"):
            rows = []
            allowed = [m for m in markers if m not in held or part == "test"]
            for k in range(p["frames_per_partition"]):
                code = rng.randrange(32)
                while code in used:
                    code = rng.randrange(32)
                used.add(code)
                n = [noise[(code >> i) & 1] for i in range(5)]
                for t, (left, right) in enumerate(permutations(payloads, 2)):
                    for rank, m in enumerate(allowed):
                        ids = [m, left, n[0], n[1], right, n[2], n[3], n[4]]
                        gold, foil = (left, right) if m % 2 == 0 else (right, left)
                        row = dict(ids=ids, gold=gold, foil=foil)
                        if part == "train":
                            row["sham"] = (
                                left if (rank < 2) == ((k + t) % 2 == 0) else right
                            )
                        rows.append(row)
            fold[part] = rows
        folds.append(fold)
    return folds


def select(m, rows, label, plan):
    return m.fit_token_cue_axis(
        plan["site"],
        [x for r in rows for x in r["ids"]],
        [len(r["ids"]) for r in rows],
        [r[label] for r in rows],
        position=plan["position"],
        gain=plan["gain"],
        max_cache_values=plan["max_cache_values"],
    )


def score(logits, row):
    y, z = row["gold"], row["foil"]
    top = max(logits)
    return dict(
        nll=top - logits[y] + math.log(math.fsum(math.exp(x - top) for x in logits)),
        margin=logits[y] - logits[z],
        top1=logits.index(top) == y,
    )


def aggregate(items):
    # Pair the even/odd markers within each original held-out pair, not by row order.
    pairs = {}
    for row, s in items:
        marker, *tail = row["ids"]
        key = (marker // 2, *tail)
        pair = pairs.setdefault(key, {})
        if marker % 2 in pair:
            raise ValueError("duplicate marker role in a matched frame")
        pair[marker % 2] = s["margin"]
    if not pairs or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("incomplete matched frame")
    return dict(
        n=len(items),
        mean_nll=math.fsum(s["nll"] for _, s in items) / len(items),
        top1=sum(s["top1"] for _, s in items),
        pairs=len(pairs),
        both_correct=sum(min(pair.values()) > 0.0 for pair in pairs.values()),
    )


class TrainingRead:
    def __init__(self, read, counts):
        self.read, self.counts = read, counts

    def token_nll_gradient(self, *args):
        g = self.read.token_nll_gradient(*args)
        self.counts["cue_gradient_queries"] += 1
        return g


def study(plan, folds):
    api = runpy.run_path(str(Path(__file__).with_name("learn_keyed_next_token_cue.py")))
    if (
        hashlib.sha256(api["FIXTURE"].read_bytes()).hexdigest(),
        api["GAIN"],
        api["STEPS"],
        api["DISTANCE"],
        api["SITE"],
    ) != (
        plan["fixture_sha256"],
        plan["gain"],
        plan["steps"],
        plan["step_l2"],
        plan["site"],
    ):
        raise ValueError("fixture or optimizer differs from registered plan")
    counts = Counter({key: 0 for key in plan["budget"]})
    output, pooled = [], {arm: {"seen": [], "unseen": []} for arm in plan["arms"]}
    for f in folds:
        m = api["public_model"]().with_forward_readout_storage("original_packed")
        fits = {}
        for arm, label in [("fitted", "gold"), ("sham", "sham")]:
            fit = select(m, f["train"], label, plan)
            fits[arm] = fit
            counts["axis_fits"] += 1
            counts["origin_gradient_queries"] += fit["examples"]
            if fit["route"] is None:
                raise ValueError("no measurable axis on registered training rows")
        train_ids = sorted({r["ids"][0] for r in f["train"]})
        routes = dict(
            neutral=None,
            shared=None,
            fitted=fits["fitted"]["route"],
            sham=fits["sham"]["route"],
            fixed=dict(
                position=plan["position"],
                positive_id=train_ids[0],
                negative_id=train_ids[1],
            ),
        )

        def read(ids, arm):
            route = routes[arm]
            options = dict(max_cache_values=plan["max_cache_values"])
            if route is None:
                return m.prepare_keyed_readout(plan["site"], ids, **options)
            return m.prepare_token_routed_readout(plan["site"], ids, **options, **route)

        cues = {"neutral": [0.0] * 3}
        for arm in plan["arms"]:
            if arm == "neutral":
                continue
            rows = [
                (TrainingRead(read(r["ids"], arm), counts), r["gold"])
                for r in f["train"]
            ]
            cues[arm] = api["fit"](rows, 3, -1)
            counts["cue_updates"] += plan["steps"]
        arms = {}
        for arm in plan["arms"]:
            seen, unseen, per_prefix = [], [], []
            for row in f["test"]:
                # The test target is used by the scorer, never to select or prepare the route.
                logits = read(row["ids"], arm).logits(cues[arm], plan["gain"])
                counts["scored_logits"] += 1
                s = score(logits, row)
                per_prefix.append(s)
                (unseen if row["ids"][0] in f["held"] else seen).append((row, s))
            pooled[arm]["seen"].extend(seen)
            pooled[arm]["unseen"].extend(unseen)
            arms[arm] = dict(
                cue=cues[arm],
                seen=aggregate(seen),
                unseen=aggregate(unseen),
                per_prefix=per_prefix,
            )
        u = {a: v["unseen"] for a, v in arms.items()}
        benefit = (
            u["fitted"]["mean_nll"] < u["neutral"]["mean_nll"]
            and u["fitted"]["both_correct"] > u["neutral"]["both_correct"]
        )
        axis = all(
            u["fitted"]["mean_nll"] < u[a]["mean_nll"]
            for a in ("fixed", "shared", "sham")
        )
        output.append(
            dict(
                seed=f["seed"],
                fits=fits,
                routes=routes,
                arms=arms,
                benefit=benefit,
                axis_choice=axis,
            )
        )
    if counts != plan["budget"]:
        raise ValueError(("unexpected work", counts))
    return dict(
        schema="spiraltorch.fitted_axis_retrieval.v1",
        plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
        input_id=digest(folds),
        counts=dict(counts),
        folds=output,
        benefit_gate=all(f["benefit"] for f in output),
        axis_choice_gate=all(f["axis_choice"] for f in output),
        arms={
            a: {part: aggregate(rs) for part, rs in groups.items()}
            for a, groups in pooled.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="materialize inputs without a model or native extension",
    )
    args = parser.parse_args()
    plan = json.loads(PLAN.read_bytes())
    folds = materialize(plan)
    if digest(folds) != plan["input_id"]:
        raise ValueError("registered training and evaluation inputs changed")
    obj = (
        {"input_id": digest(folds), "folds": folds}
        if args.plan_only
        else study(plan, folds)
    )
    print(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False))
