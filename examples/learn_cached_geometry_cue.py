"""Learn one shared hidden-space cue on frozen synthetic decoder histories."""
import base64
import json
import math
from pathlib import Path
import random

import spiraltorch as st


SITE = "transformer.h.1.mlp"
TEACHER = (1., -2., 3.)
STEPS, DISTANCE = 4, 1/16


def zip_equal(*rows):
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("mismatched cue or target width")
    return zip(*rows)


def make_contexts():
    fixture = Path(__file__).resolve().parents[1] / "bindings/st-wasm/tests/native_causal_lm_cache_fixture.json"
    data = json.loads(fixture.read_bytes())
    config = next(c["config"] for c in data["cases"] if c["name"] == "ordinary/plain")
    weights = st.SafeTensorArchive.from_bytes(base64.b64decode(data["weights"]))
    base = st.NativeCausalLm.from_gpt2(config, weights)
    model = base.with_keyed_damped_prefix_transport(SITE, json.dumps({
        "rotation": "quarter_turn", "retention": 0.75, "learnable_retention": False,
    }))
    rng = random.Random(20261128)
    ids = [tuple(rng.randrange(11) for _ in range(6)) for _ in range(16)]
    if len(set(ids)) != len(ids):
        raise ValueError("repeated artificial prefix")
    return [st.NativeCausalLmContext(model, prompt) for prompt in ids]


def fit(examples, sign):
    width = examples[0][0].keyed_prefix_width(SITE)
    cue = [0.] * width
    for _ in range(STEPS):
        grads = []
        for ctx, target in examples:
            read = ctx.read_keyed_prefix(SITE, cue)
            error = [v-y for v, y in zip_equal(read, target)]
            grads.append(ctx.read_keyed_prefix_cue_vjp(SITE, cue, error))
        mean = [math.fsum(column)/len(grads) for column in zip_equal(*grads)]
        norm = math.hypot(*mean)
        if not math.isfinite(norm) or not norm:
            raise ValueError("no finite nonzero cue gradient")
        cue = [q + sign*DISTANCE*d/norm for q, d in zip_equal(cue, mean)]
    return cue


def losses(examples, cue):
    return [math.fsum((v-y)**2 for v, y in zip_equal(ctx.read_keyed_prefix(SITE, cue), target))/2
            for ctx, target in examples]


def snapshot(ctx):
    return ctx.token_ids, ctx.cache_values, ctx.geometry_artifact_id, ctx.logits().values()


def main():
    contexts = make_contexts()
    before = [snapshot(ctx) for ctx in contexts]
    train = [(ctx, ctx.read_keyed_prefix(SITE, TEACHER)) for ctx in contexts[:8]]
    zero = [0.] * len(TEACHER)
    controls = {"unchanged": zero, "descent": fit(train, -1), "ascent": fit(train, 1)}
    test = [(ctx, ctx.read_keyed_prefix(SITE, TEACHER)) for ctx in contexts[8:]]
    baseline = losses(test, zero)
    report = {}
    for arm, cue in controls.items():
        observed = baseline if arm == "unchanged" else losses(test, cue)
        report[arm] = dict(cue=cue, train_loss=math.fsum(losses(train, cue))/len(train),
                           test_loss=math.fsum(observed)/len(test), test_per_prefix=observed,
                           test_better_than_unchanged=sum(a < b for a,b in zip_equal(observed, baseline)))
    if [snapshot(ctx) for ctx in contexts] != before:
        raise ValueError("a decoder's tokens, storage, geometry identity or logits changed")
    return dict(scope="Artificial hidden-read targets, not language-model quality", teacher=TEACHER,
                train_prefixes=8, test_prefixes=8, steps_per_moving_arm=STEPS, step_l2=DISTANCE,
                model_updates=0, decoder_contexts_unchanged=True, geometry_id=contexts[0].geometry_artifact_id,
                arms=report)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
