"""Factor exact suffix recall and per-distance gate storage on the same streams."""

import argparse
import json
import math
from pathlib import Path
import runpy

tracker = runpy.run_path(str(Path(__file__).with_name("metric_product_tracker.py")))
fixture = tracker["fixture"]
METRICS = tracker["METRICS"]


def plan(archive, projective=False):
    p = tracker["plan"](archive, projective)
    del p["costs"]
    p["banks"] = dict(global_shared=[0, False], global_split=[0, True],
                      cue_shared=[1, False], cue_split=[1, True])
    return p


def read(bank, prompts, row, final=False):
    for prompt in prompts:
        left, right = bank.recall(prompt)
        row["routes"].append(METRICS.index(right.product_metric))
        pair = left.product(right)
        row["logits"].extend(pair.forward(prompt, [1, len(prompt)])[0])
        if final:
            prefix = pair.prefill(prompt[:2])
            row["cached"].extend(prefix.with_suffix(prompt[2:]).next_logits())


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
    initial = chart(*p["distances"][0]).with_query_policy(gate)
    right = chart(*p["distances"][1])
    start = initial.product(right)
    results = {}
    for name, stream in p["streams"].items():
        for arm, (suffix, split) in p["banks"].items():
            bank = start.policy_bank(1, suffix, split)
            controls = {metric: initial for metric in METRICS}
            row = dict(routes=[], logits=[], cached=[], path=[], losses=[], params=[], work=[])
            results[f"{name}/{arm}"] = row
            for cue in stream:
                # Read before exposing the next training window to the bank.
                read(bank, p["prompts"], row)
                windows = p["batches"][cue]
                shape = [len(windows) // 4, 4]
                bank = bank.step(windows, shape, intercept_rate=0, slope_rate=p["slope"])
                # Independent full backward per distance. Neither these results
                # nor the probe outputs above are used in training.
                labels = [x if j % 4 == 3 else -100 for j, x in enumerate(windows)]
                proposals = {}
                for metric, ce in zip(bank.metrics, bank.losses, strict=True):
                    pair = controls[metric].product(right.with_product_metric(metric))
                    loss = pair.loss_gradients(windows, shape, labels=labels)[0]
                    if loss.loss != ce:
                        raise ValueError("candidate used the wrong stored gate")
                    proposals[metric] = loss.sgd_policy(0, p["slope"])
                winner = bank.metrics[bank.selected]
                learned = proposals[winner]
                if split:
                    controls[winner] = learned
                else:
                    controls = dict.fromkeys(METRICS, learned)
                left, selected = bank.recall(windows[:3])
                if selected.product_metric != winner or left.policy_parameters != learned.policy_parameters:
                    raise ValueError("wrong route or winning step")
                row["path"].append(METRICS.index(winner))
                row["losses"].extend(bank.losses)
                row["params"].extend(left.policy_parameters)
                row["work"].extend([bank.contexts, bank.steps, bank.forward_passes])
            read(bank, p["prompts"], row, final=True)
    return results


def replay(p, stream, suffix, row):
    """Check all reads against prior decisions only, then replay each update."""
    n = len(stream)
    if (len(row["routes"]) != len(p["prompts"]) * (n + 1)
            or len(row["work"]) != 3*n or len(row["losses"]) != 3*n or len(row["path"]) != n):
        raise ValueError("incomplete bank history")

    def key(prompt):
        return tuple(prompt[-suffix:]) if suffix else ()

    fallback = METRICS.index(p["distances"][1][0])
    memory = {}
    changes = forwards = 0
    for t in range(n + 1):
        for j, prompt in enumerate(p["prompts"]):
            if row["routes"][t*len(p["prompts"])+j] != memory.get(key(prompt), fallback):
                raise ValueError("recall used an unseen or stale decision")
        if t == n:
            break
        context = key(p["batches"][stream[t]][:3])
        incumbent = memory.get(context, fallback)
        order = [incumbent, *(i for i in range(3) if i != incumbent)]
        ce = row["losses"][3*t:3*t+3]
        if not all(math.isfinite(x) and x >= 0 for x in ce):
            raise ValueError("invalid trial loss")
        best = min(range(3), key=ce.__getitem__)
        if ce[0] - ce[best] <= 8 * 2**-23 * max(1, ce[0]):
            best = 0
        memory[context] = order[best]
        changes += int(best != 0)
        forwards += 3 + int(best != 2)
        if (row["path"][t] != order[best]
                or row["work"][3*t:3*t+3] != [len(memory), t + 1, forwards]):
            raise ValueError("wrong remembered metric, work or key count")
    return changes, forwards


def evaluate(p, results):
    scores = {}
    for name, stream in p["streams"].items():
        for arm, (suffix, _) in p["banks"].items():
            key = f"{name}/{arm}"
            row = results[key]
            scores[key] = tracker["score_stream"](p, stream, row, *replay(p, stream, suffix, row))
    if results.keys() != scores.keys():
        raise ValueError("unexpected bank arms")
    return dict(observations=results, scores=scores,
                passed=all(s["cache_error"] <= fixture["TOL"] for s in scores.values()))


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
    args.compare(p, archive, args.wasm, native, evaluate, "metric_product_bank.cjs")


if __name__ == "__main__":
    main()
