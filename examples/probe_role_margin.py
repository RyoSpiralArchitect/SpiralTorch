"""Compare trained, mirrored and per-frame label-informed role moves on training prefixes only."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import runpy
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "benchmarks/damped-prefix-retention/keyed-read"
PLAN = ROOT / "role-margin-plan.json"
INPUT = ROOT / "role-margin-train.json"


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def checked_source(plan, name):
    data = (ROOT / name).read_bytes()
    if digest(data) != plan["source_hashes"][name]:
        raise ValueError("wrong frozen source: " + name)
    return json.loads(data)


def materialize(plan):
    parent = checked_source(plan, "paired-role-plan.json")
    rows = checked_source(plan, "paired-role-inputs.json")["folds"]
    saved = checked_source(plan, "paired-role-results.json")["folds"]
    folds = []
    for i, spec in enumerate(parent["folds"]):
        f, fit = saved[i], saved[i]["fit"]
        b, d = f["vectors"]["weakest_lane"]
        if f["vectors"]["shared"] != [b, [0.0] * len(d)]:
            raise ValueError("cue endpoint is not bound to the shared control")
        train = rows[i]["train"]
        seen = {p[0] for a, c, *_ in train for p in (a, c)}
        if len(train) != 36 or seen != set(range(6)) - {
            2 * spec["held_pair"],
            2 * spec["held_pair"] + 1,
        }:
            raise ValueError("misidentified training partition")
        if any(
            a[1:] != c[1:]
            or a[0] % 2
            or c[0] != a[0] + 1
            or [left, right] != [a[2], a[5]]
            for a, c, left, right in train
        ):
            raise ValueError("unmatched training pair")
        folds.append(
            dict(
                route=fit["route"],
                base_id=fit["base_id"],
                geometry_id=fit["geometry_id"],
                train=train,
                shared=list(map(f32, b)),
                learned=list(map(f32, d)),
            )
        )
    return dict(schema="spiraltorch.role_margin_training_inputs.v1", folds=folds)


def study(plan, data):
    api = runpy.run_path(str(HERE / "learn_keyed_next_token_cue.py"))
    if digest(api["FIXTURE"].read_bytes()) != plan["fixture_sha256"]:
        raise ValueError("wrong model fixture")
    counts = Counter(dict.fromkeys(plan["budget"], 0))
    output = []
    for f in data["folds"]:
        m = api["public_model"]().with_forward_readout_storage("original_packed")
        if (m.base_model_identity, m.geometry_artifact_id) != (
            f["base_id"],
            f["geometry_id"],
        ):
            raise ValueError("wrong frozen decoder or geometry")
        counts["folds"] += 1
        shared, d = f["shared"], f["learned"]
        radius = math.hypot(*d)
        zero = [0.0] * len(d)
        trials = []
        for frame in f["train"]:
            a, c, left, right = frame
            lanes = [
                (
                    m.prepare_token_routed_readout(
                        plan["site"], ids, max_cache_values=plan["cap"], **f["route"]
                    ),
                    y,
                    z,
                )
                for ids, y, z in [(a, left, right), (c, right, left)]
            ]
            counts["prepared_prefixes"] += 2
            counts["pairs"] += 1

            def score(v):
                out = []
                for p, y, z in lanes:
                    logits = p.role_cue_logits(shared, v, plan["gain"])
                    out.append([logits[y], logits[z]])
                    counts["inference_logits"] += 1
                return out

            scores = {
                key: score(v)
                for key, v in [
                    ("shared", zero),
                    ("learned", d),
                    ("mirror", [-x for x in d]),
                ]
            }
            (g0, z0), (g1, z1) = scores["shared"]
            weak = int(math.fsum([g0, -z0, -g1, z1]) > 0)
            p, y, z = lanes[weak]
            probe = p.propose_role_cue_margin(
                shared,
                zero,
                y,
                z,
                plan["gain"],
                target_margin=plan["target_margin"],
                max_distance=radius,
            )
            counts["one_lane_proposals"] += 1
            scores["local"] = score(probe["candidate_role"])
            if any(
                list(map(f32, probe[k])) != scores[s][weak]
                for k, s in [("before_logits", "shared"), ("after_logits", "local")]
            ):
                raise ValueError("reported proposal did not match separate inference")
            trials.append(
                dict(
                    frame_id=digest(canonical(frame)),
                    weak=weak,
                    proposal=probe,
                    scores=scores,
                )
            )
        output.append(dict(radius=radius, trials=trials))
    if counts != plan["budget"]:
        raise ValueError(("unexpected work", counts))
    return dict(
        schema="spiraltorch.role_margin_training_probe.v1",
        plan_sha256=digest(PLAN.read_bytes()),
        training_id=digest(canonical(data)),
        folds=output,
        counts=dict(counts),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="extract training-only parameters and frames, no model",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_bytes())
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.prepare:
        result = materialize(plan)
    else:
        raw = INPUT.read_bytes()
        if digest(raw) != plan["training_extract_sha256"]:
            raise ValueError("training-only extraction changed")
        result = study(plan, json.loads(raw))
    with args.output.open("xb") as out:
        out.write(canonical(result) + b"\n")
