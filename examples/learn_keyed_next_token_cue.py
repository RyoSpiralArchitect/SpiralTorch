"""Fit a shared three-number cue to next-token labels with a frozen toy decoder."""
import base64
import hashlib
import json
import math
from pathlib import Path
import random

import spiraltorch as st


SITE = "transformer.h.1.mlp"
PROMPT = (3, 1, 9, 5, 2)
OPTIONS = '{"rotation":"quarter_turn","retention":0.75,"learnable_retention":false}'
FIXTURE = Path(__file__).resolve().parents[1] / "bindings/st-wasm/tests/native_causal_lm_cache_fixture.json"
SEED, STEPS, DISTANCE, GAIN = 20261129, 4, 1 / 16, 16.0


def public_model():
    fixture = json.loads(FIXTURE.read_bytes())
    config = next(c["config"] for c in fixture["cases"] if c["name"] == "ordinary/plain")
    weights = st.SafeTensorArchive.from_bytes(base64.b64decode(fixture["weights"], validate=True))
    return st.NativeCausalLm.from_gpt2(config, weights).with_keyed_damped_prefix_transport(SITE, OPTIONS)


def split():
    # The first symbol declares the next-token label; suffixes are independent noise.
    # Both halves have four examples for each label, not labels chosen from model outputs.
    rng = random.Random(SEED)
    rows = []
    for i in range(16):
        marker, target = ((3, 7), (5, 1))[i % 2]
        rows.append(((marker,) + tuple(rng.randrange(11) for _ in range(4)), target))
    if len({p for p, _ in rows}) != len(rows):
        raise ValueError("repeated synthetic prefix")
    return rows[:8], rows[8:]


def fit(train, width, sign):
    cue = [0.] * width
    for _ in range(STEPS):
        grads = [p.token_nll_gradient(cue, target, GAIN)["cue_gradient"] for p, target in train]
        if not all(len(g) == width for g in grads):
            raise ValueError("wrong gradient width")
        mean = [math.fsum(col) / len(grads) for col in zip(*grads)]
        norm = math.hypot(*mean)
        if not math.isfinite(norm) or norm == 0.:
            raise ValueError("no finite nonzero update")
        cue = [x + sign * DISTANCE * g / norm for x, g in zip(cue, mean)]
    return cue


def measure(prepared, cue):
    # Score forward logits, independently of the backward API used for fitting.
    rows = []
    for p, target in prepared:
        logits = p.logits(cue, GAIN)
        top = max(logits)
        nll = top - logits[target] + math.log(math.fsum(math.exp(x - top) for x in logits))
        rank = 1 + sum(x > logits[target] or (x == logits[target] and i < target)
                       for i, x in enumerate(logits))
        rows.append({"nll": nll, "target_rank": rank})
    return {"mean_nll": math.fsum(r["nll"] for r in rows) / len(rows),
            "top1": sum(r["target_rank"] == 1 for r in rows), "per_prefix": rows}


def main():
    model = public_model()
    train_ids, test_ids = split()
    def prepare(rows):
        return [(model.prepare_keyed_readout(SITE, ids, max_cache_values=256), y) for ids, y in rows]
    train = prepare(train_ids)
    width = train[0][0].width
    neutral = [0.] * width
    identity = model.geometry_artifact_id
    snapshots = [p.logits(neutral, GAIN) for p, _ in train]
    cues = {"unchanged": neutral, "descent": fit(train, width, -1), "ascent": fit(train, width, 1)}
    test = prepare(test_ids)
    arms = {k: {"cue": v, "train": measure(train, v), "test": measure(test, v)} for k, v in cues.items()}
    if identity != model.geometry_artifact_id or snapshots != [p.logits(neutral, GAIN) for p, _ in train]:
        raise ValueError("baseline predictions or geometry identity changed")
    return {"schema": "spiraltorch.synthetic_keyed_next_token_cue.v1",
            "scope": "Artificial decoder and marker labels; not evidence of natural-language quality",
            "fixture_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(), "geometry_id": identity,
            "site": SITE, "options": json.loads(OPTIONS), "seed": SEED, "gain": GAIN,
            "steps_per_moving_arm": STEPS, "step_l2": DISTANCE, "model_updates": 0,
            "train": train_ids, "test": test_ids, "arms": arms}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
