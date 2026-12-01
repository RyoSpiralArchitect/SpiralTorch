"""Compare the native continuous input coordinate against two polarity-only controls."""
import argparse
from collections import Counter
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import random
import runpy


BASE = Path(__file__).resolve().parents[1] / "benchmarks/damped-prefix-retention/keyed-read"
PLAN = BASE / "cue-magnitude-plan.json"


def fingerprint(obj):
    wire = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(wire.encode("ascii")).hexdigest()


def materialize(plan):
    markers = [i for i in range(plan["vocab"]) if i not in (plan["positive_id"], plan["negative_id"])]
    folds, used = [], set()
    for j, seed in enumerate(plan["seeds"]):
        rng = random.Random(seed)
        fold = {"seed": seed, "held_out": [m for i, m in enumerate(markers) if (i // 3 + i % 3) % 3 == j]}
        noise_vocab = [i for i in range(plan["vocab"]) if i not in fold["held_out"]]
        for part in ("train", "test"):
            rows = []
            for _ in range(plan["suffixes_per_partition"]):
                while True:
                    tail = tuple(rng.choice(noise_vocab) for _ in range(plan["noise_tokens"]))
                    if tail not in used:
                        used.add(tail)
                        break
                for i, marker in enumerate(markers):
                    if part == "test" or marker not in fold["held_out"]:
                        rows.append([[marker, *tail], plan["targets"][i % 3]])
            fold[part] = rows
        folds.append(fold)
    return folds


def side(s):
    return "positive" if s > 0 else "negative" if s < 0 else "zero"


def radii(train_scales):
    def rms(xs):
        return math.sqrt(math.fsum(x*x for x in xs) / len(xs))
    values = {key: rms([s for s in train_scales if side(s) == key] or train_scales)
              for key in ("positive", "negative")}
    return dict(values, zero=0.)


class Response:
    """Let all arms share the same prepared Rust object and the exact same optimizer."""
    def __init__(self, p, arm, calibration, counts):
        scale = p.cue_route["scale"]
        radius = {"neutral": None, "coordinate": None, "unit_polarity": 1.,
                  "rms_polarity": calibration[side(scale)]}[arm]
        self._logits = partial(p.logits, polarity_radius=radius)
        self._gradient = partial(p.token_nll_gradient, polarity_radius=radius)
        self.counts = counts

    def logits(self, *args):
        logits = self._logits(*args)
        self.counts["scored_logits"] += 1
        return logits

    def token_nll_gradient(self, *args):
        result = self._gradient(*args)
        self.counts["native_gradient_calls"] += 1
        return result


def summary(rows):
    return dict(n=len(rows), mean_nll=math.fsum(r["nll"] for r in rows)/len(rows),
                top1=sum(r["target_rank"] == 1 for r in rows))


def wins(arms):
    return all(arms["coordinate"]["mean_nll"] < arms[a]["mean_nll"]
               for a in ("unit_polarity", "rms_polarity"))


def study(plan, folds):
    api = runpy.run_path(str(Path(__file__).with_name("learn_keyed_next_token_cue.py")))
    if (hashlib.sha256(api["FIXTURE"].read_bytes()).hexdigest(), api["SITE"], api["GAIN"],
        api["STEPS"], api["DISTANCE"]) != (plan["fixture_sha256"], plan["site"], plan["gain"],
                                          plan["steps"], plan["step_l2"]):
        raise ValueError("fixture or fixed optimizer has changed")
    counts = Counter(model_updates=0, cue_updates=0, native_gradient_calls=0, scored_logits=0)
    by_marker, unseen, seen = {}, {a: [] for a in plan["arms"]}, {a: [] for a in plan["arms"]}
    runs = []
    for fold in folds:
        model = api["public_model"]()
        identity = (model.base_model_identity, model.geometry_artifact_id)

        def prepare(rows):
            return [(model.prepare_token_routed_readout(
                plan["site"], ids, position=plan["position"], positive_id=plan["positive_id"],
                negative_id=plan["negative_id"], max_cache_values=plan["max_cache_values"]), target)
                    for ids, target in rows]

        train = prepare(fold["train"])
        width = train[0][0].width
        if width != 3:
            raise ValueError("unexpected frozen decoder width")
        calibration = radii([p.cue_route["scale"] for p, _ in train])
        cues = {}
        for arm in plan["arms"]:
            if arm == "neutral":
                cues[arm] = [0.] * width
            else:
                rows = [(Response(p, arm, calibration, counts), t) for p, t in train]
                cues[arm] = api["fit"](rows, width, -1)
                counts["cue_updates"] += plan["steps"]
        test = prepare(fold["test"])
        arms = {}
        for arm, cue in cues.items():
            rows = [(Response(p, arm, calibration, counts), t) for p, t in test]
            scores = api["measure"](rows, cue)["per_prefix"]
            held = []
            for ((p, target), row), (ids, _) in zip(zip(test, scores), fold["test"]):
                marker = ids[0]
                scale = p.cue_route["scale"]
                if by_marker.setdefault(marker, scale) != scale:
                    raise ValueError("frozen input coordinate changed")
                if marker in fold["held_out"]:
                    unseen[arm].append((target, row))
                    held.append(row)
                else:
                    seen[arm].append(row)
            arms[arm] = dict(cue=cue, unseen=summary(held), per_prefix=scores)
        if (model.base_model_identity, model.geometry_artifact_id) != identity:
            raise ValueError("model identity changed")
        runs.append(dict(seed=fold["seed"], held_out=fold["held_out"], rms_radius=calibration, arms=arms,
                         base_id=identity[0], geometry_id=identity[1],
                         unseen_win=wins({k: v["unseen"] for k, v in arms.items()})))
    if dict(counts) != plan["budget"]:
        raise ValueError(("wrong work budget", counts))
    per_target = {str(t): {a: summary([r for y, r in unseen[a] if y == t]) for a in plan["arms"]}
                  for t in plan["targets"]}
    covered = any(len({abs(s) for s in by_marker.values() if side(s) == key}) >= 2
                  for key in ("positive", "negative"))
    return dict(schema="spiraltorch.cue_magnitude_comparison.v1",
                plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(), split_id=fingerprint(folds),
                counts=dict(counts), input_coordinates=by_marker, magnitude_coverage=covered,
                unseen={a: summary([r for _, r in rows]) for a, rows in unseen.items()},
                seen={a: summary(rows) for a, rows in seen.items()}, unseen_by_target=per_target, folds=runs,
                primary_gate_passed=covered and all(r["unseen_win"] for r in runs)
                and all(wins(a) for a in per_target.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true", help="emit fixed inputs without importing SpiralTorch")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_bytes())
    folds = materialize(plan)
    if fingerprint(folds) != plan["split_id"]:
        raise ValueError("inputs no longer match the frozen design")
    obj = {"split_id": fingerprint(folds), "folds": folds} if args.plan_only else study(plan, folds)
    print(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False))
