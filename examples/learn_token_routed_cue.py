"""Matched input-conditioned cue learning on a public synthetic decoder; no torch or numpy."""
import hashlib
import json
import math
from pathlib import Path
import random
import runpy
import sys

PLAN = Path(__file__).resolve().parents[1] / "benchmarks/damped-prefix-retention/keyed-read/token-route-plan.json"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest()


def materialize(plan):
    seen, splits = set(), []
    anchors = (plan["positive_id"], plan["negative_id"])
    for seed in plan["seeds"]:
        rng = random.Random(seed)
        draw = {"seed": seed}
        for part in ("train", "test"):
            items = []
            for _ in range(plan["groups_per_split"]):
                while True:
                    tail = tuple(rng.randrange(plan["vocab"]) for _ in range(plan["noise_tokens"]))
                    if tail not in seen:
                        seen.add(tail)
                        break
                items.extend([list((marker, nuisance) + tail), label]
                             for marker, label in zip(anchors, plan["targets"]) for nuisance in anchors)
            draw[part] = items
        splits.append(draw)
    return splits


def prepare(model, prompts, arm, plan):
    def read(ids):
        if arm in ("neutral", "shared"):
            return model.prepare_keyed_readout(plan["site"], ids, max_cache_values=256)
        return model.prepare_token_routed_readout(
            plan["site"], ids, position={"marker": 0, "distractor": 1}[arm],
            positive_id=plan["positive_id"], negative_id=plan["negative_id"], max_cache_values=256)
    # Labels are not passed to preparation or to inference.
    return [(read(ids), label) for ids, label in prompts]


def main(plan, splits):
    api = runpy.run_path(str(Path(__file__).with_name("learn_keyed_next_token_cue.py")))
    if (api["GAIN"], api["STEPS"], api["DISTANCE"]) != (plan["gain"], plan["steps"], plan["step_l2"]):
        raise ValueError("the shared-cue control no longer matches the frozen plan")
    if hashlib.sha256(api["FIXTURE"].read_bytes()).hexdigest() != plan["fixture_sha256"]:
        raise ValueError("wrong synthetic decoder fixture")
    runs, passed = [], True
    for split in splits:
        # Fresh model per split. Open evaluation contexts only after fitting all arms.
        model = api["public_model"]()
        frozen = model.geometry_artifact_id
        train = {arm: prepare(model, split["train"], arm, plan) for arm in plan["arms"]}
        width = train["shared"][0][0].width
        cues = {arm: ([0.] * width if arm == "neutral" else api["fit"](examples, width, -1))
                for arm, examples in train.items()}
        arms = {}
        for arm, cue in cues.items():
            test = prepare(model, split["test"], arm, plan)
            result = api["measure"](test, cue)
            by_target = {}
            for target in plan["targets"]:
                rows = [r for (_, label), r in zip(test, result["per_prefix"]) if label == target]
                by_target[str(target)] = math.fsum(r["nll"] for r in rows) / len(rows)
            arms[arm] = {"cue": cue, "train": api["measure"](train[arm], cue),
                         "test": result, "test_nll_by_target": by_target}
        ok = all(arms["marker"]["test_nll_by_target"][str(t)] < arms[ctl]["test_nll_by_target"][str(t)]
                 for t in plan["targets"] for ctl in ("shared", "distractor"))
        if model.geometry_artifact_id != frozen:
            raise ValueError("model identity changed")
        runs.append({"seed": split["seed"], "train_id": fingerprint(split["train"]),
                     "test_id": fingerprint(split["test"]), "arms": arms, "passed": ok})
        passed &= ok
    return {"schema": "spiraltorch.synthetic_token_route_study.v1", "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
            "split_id": fingerprint(splits), "runs": runs, "primary_gate_passed": passed,
            "model_updates": 0, "scope": "Marker location and both input anchors are given. Not a learned router or natural-language evaluation."}


if __name__ == "__main__":
    plan = json.loads(PLAN.read_bytes())
    splits = materialize(plan)
    if sys.argv[1:] == ["--plan-only"]:
        report = {"split_id": fingerprint(splits), "splits": splits}
    elif not sys.argv[1:]:
        report = main(plan, splits)
    else:
        raise SystemExit("usage: learn_token_routed_cue.py [--plan-only]")
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False))
