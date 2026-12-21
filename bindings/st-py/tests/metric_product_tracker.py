"""Does evidence carried between batches follow persistent changes or just lag?"""

import argparse
import json
import math
from pathlib import Path
import runpy

choice = runpy.run_path(str(Path(__file__).with_name("metric_product_choice.py")))
fixture = choice["fixture"]
METRICS = choice["METRICS"]


def plan(archive, projective=False):
    p = choice["plan"](archive, projective)
    rows = [p["windows"][i:i + 4] for i in range(0, len(p["windows"]), 4)]
    batches = [[row for row in rows if row[2] == cue] for cue in [6, 7]]
    if any(len(group) != 12 for group in batches):
        raise ValueError("need two balanced cue batches")
    streams = {}
    for block in (1, 4):
        for first in (0, 1):
            streams[f"block{block}_start{first}"] = [
                first ^ ((t // block) % 2) for t in range(p["steps"])
            ]
    return dict(
        config=p["config"], sha256=p["sha256"], dimension=p.get("dimension", 2),
        shared=p["shared"], distances=p["distances"]["fisher_rao"],
        radius=p["radius"], raw_gain=p["raw_gain"], decay=p["decay"],
        masked_tokens=p["masked_tokens"], metrics=METRICS, slope=p["rates"]["every"][2],
        batches=[[x for row in group for x in row] for group in batches],
        prompts=p["prompts"], answers=p["answers"],
        streams=streams, costs=dict(greedy=0, carry=0.25, reset=0.25, patient=1),
    )


def native(p, archive):
    import spiraltorch as st

    model = st.NativeCausalLm.from_gpt2(
        json.dumps(p["config"]), st.SafeTensorArchive.from_bytes(archive)
    )

    def chart(name, gain):
        return (
            model.metric_encoder(0, p["dimension"], p["shared"], [gain], curvature=-1, radius=p["radius"])
            .with_chart_source("token").with_masked_chart_tokens(p["masked_tokens"])
            .with_product_metric(name)
        )

    gate = model.query_geometry(
        0, [0.0] * (1 + p["config"]["n_embd"]), curvature=-1,
        radius=p["radius"], raw_gain=p["raw_gain"], decay=p["decay"],
    )
    ids = [x for prompt in p["prompts"] for x in prompt]
    batch = [len(p["batches"][0]) // 4, 4]
    results = {}
    for name, stream in p["streams"].items():
        for arm in [*METRICS, *p["costs"]]:
            left = chart(*p["distances"][0]).with_query_policy(gate)
            right = chart(*p["distances"][1])
            if arm in METRICS:
                right = right.with_product_metric(arm)
            pair = left.product(right)
            row = dict(path=[], logits=[], params=[], cached=[])
            if arm in p["costs"]:
                row.update(losses=[], credit=[], work=[])
            results[f"{name}/{arm}"] = row
            tracker = None
            for cue in stream:
                row["logits"].extend(pair.forward(ids, [len(p["prompts"]), 3])[0])
                windows = p["batches"][cue]
                labels = [x if j % 4 == 3 else -100 for j, x in enumerate(windows)]
                if arm in p["costs"]:
                    if tracker is None or arm == "reset":
                        tracker = pair.track_metric_policy(1, p["costs"][arm])
                    tracker = tracker.step(
                        windows, batch, intercept_rate=0, slope_rate=p["slope"], labels=labels,
                    )
                    if tracker.metrics[0] != right.product_metric or tracker.target_tokens != batch[0]:
                        raise ValueError("incoming metric or mask changed")
                    row["losses"].extend(tracker.losses)
                    row["credit"].extend(tracker.credit)
                    row["work"].extend([tracker.steps, tracker.switches, tracker.forward_passes])
                    previous = left
                    left, right = tracker.left, tracker.right
                    # An ordinary full-gradient step on the same incoming gate,
                    # independent of the policy-only training path.
                    control = pair.select_metric_gradients(windows, batch, 1, labels=labels)[2]
                    if control.metrics != tracker.metrics or control.losses != tracker.losses:
                        raise ValueError("nonidentical training trials")
                    check = previous.product(right).loss_gradients(windows, batch, labels=labels)[0]
                    if check.sgd_policy(0, p["slope"]).policy_parameters != left.policy_parameters:
                        raise ValueError("gate lost its warm start or trained on a different metric")
                else:
                    loss = pair.loss_gradients(windows, batch, labels=labels)[0]
                    left = loss.sgd_policy(0, p["slope"])
                row["path"].append(METRICS.index(right.product_metric))
                row["params"].extend(left.policy_parameters)
                pair = left.product(right)
            row["logits"].extend(pair.forward(ids, [len(p["prompts"]), 3])[0])
            for prompt in p["prompts"]:
                row["cached"].extend(pair.prefill(prompt[:2]).with_suffix(prompt[2:]).next_logits())
    return results


def replay(p, arm, row):
    """Check all choices from the observed training CE, without any probe labels."""
    n = len(row["path"])
    fields = {"path", "logits", "params", "cached"}
    if arm in METRICS:
        if row.keys() != fields or row["path"] != [METRICS.index(arm)] * n:
            raise ValueError("invalid fixed control")
        return 0, n
    if row.keys() != fields | {"losses", "credit", "work"}:
        raise ValueError("unexpected tracking fields")
    if any(len(row[k]) != 3*n for k in ("losses", "credit", "work")):
        raise ValueError("incomplete tracking history")
    cost = p["costs"][arm]
    current = METRICS.index(p["distances"][1][0])
    credit = [0.0] * 3
    switches = forwards = 0
    for t, actual in enumerate(row["path"]):
        order = [current, *(j for j in range(3) if j != current)]
        ce = row["losses"][3*t:3*t+3]
        if not all(math.isfinite(x) and x >= 0 for x in ce):
            raise ValueError("invalid CE")
        guard = 8 * 2**-23 * max(1, ce[0])
        if arm == "reset":
            credit = [0.0] * 3
        trial = [max(0, c + ((ce[0] - x) - guard)) for c, x in zip(credit, ce, strict=True)]
        best = max(range(3), key=trial.__getitem__)
        pick = best if trial[best] > cost else 0
        current = order[pick]
        if current != actual:
            raise ValueError("choice differs from evidence")
        credit = [0.0] * 3 if pick or not cost else trial
        work = 3 + int(pick != 2)
        switches += int(pick != 0)
        forwards += work
        counts = [1, int(pick != 0), work] if arm == "reset" else [t + 1, switches, forwards]
        if row["work"][3*t:3*t+3] != counts or row["credit"][3*t:3*t+3] != credit:
            raise ValueError("wrong carry, reset or work")
    return switches, forwards


def score_stream(p, stream, row, switches, forwards):
    width = p["config"]["vocab_size"]
    size = len(p["prompts"]) * width
    z = row["logits"]
    n = len(stream)
    if (len(row["path"]) != n or len(z) != size * (n + 1)
            or len(row["params"]) != (p["config"]["n_embd"] + 1) * n
            or not all(map(math.isfinite, z + row["params"]))):
        raise ValueError("incomplete or nonfinite trajectory")
    delta = fixture["error"](z[-size:], row["cached"])
    # A probe is never used to update the gate or choose the metric.
    # Score the same cue immediately before and after the batch update.
    hits = [0, 0]
    ce = [0.0, 0.0]
    count = 0
    for t, cue in enumerate(stream):
        for i, prompt in enumerate(p["prompts"]):
            if prompt[2] != 6 + cue:
                continue
            count += 1
            for after in (0, 1):
                start = (t + after) * size + i * width
                logits = z[start:start + width]
                y = p["answers"][i]
                hits[after] += logits[y] > max(logits[:y] + logits[y+1:])
                top = max(logits)
                ce[after] += top - logits[y] + math.log(math.fsum(math.exp(v - top) for v in logits))
    return dict(
        before=hits[0], after=hits[1], count=count, switches=switches,
        before_ce=ce[0] / count, after_ce=ce[1] / count,
        forwards=forwards, backwards=n, cache_error=delta,
        final=fixture["predictions"](p, z[-size:])["correct"],
    )


def evaluate(p, results):
    scores = {}
    for name, stream in p["streams"].items():
        for arm in [*METRICS, *p["costs"]]:
            key = f"{name}/{arm}"
            row = results[key]
            scores[key] = score_stream(p, stream, row, *replay(p, arm, row))
    if results.keys() != scores.keys():
        raise ValueError("unexpected stream arms")
    return dict(
        observations=results, scores=scores,
        passed=all(s["cache_error"] <= fixture["TOL"] for s in scores.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument("--projective", action="store_true")
    args = fixture["comparison_args"](parser, __file__)
    archive = fixture["weights"]()
    p = plan(archive, args.projective)
    if args.plan:
        print(json.dumps(p))
        return
    args.compare(p, archive, args.wasm, native, evaluate, "metric_product_tracker.cjs")


if __name__ == "__main__":
    main()
