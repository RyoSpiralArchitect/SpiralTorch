"""Frozen cue aliases: isolate which metric is recalled on an unseen ID."""

import argparse
import json
import math
from pathlib import Path
import runpy

bank = runpy.run_path(str(Path(__file__).with_name("metric_product_bank.py")))
fixture = bank["fixture"]
VARIANTS = [0.875, -0.75, -0.875, 0.75]
SOURCES = ["neighbor", "distant", "ambiguous"]


def plan(archive, projective=False):
    p = bank["plan"](archive, projective)
    del p["banks"]
    p["streams"] = {k: v for k, v in p["streams"].items() if k.startswith("block1_")}
    p["config"]["vocab_size"] += len(VARIANTS)
    p["masked_tokens"] += list(range(8, 8 + len(VARIANTS)))
    pairs = [row[:2] for row in p["prompts"][::2]]
    p["prompts"] = [pair + [cue] for pair in pairs for cue in range(8, 8 + len(VARIANTS))]
    p["answers"] = [next(x for x in (a, b) if x % 2 == (VARIANTS[cue-8] > 0))
                    for a, b, cue in p["prompts"]]
    if any(max(batch) >= 8 for batch in p["batches"]):
        raise ValueError("unseen cue in training")

    # Search maps use only token features. The confound reverses the sign
    # on new cues but is identically zero for both training cues.
    def search(nuisance):
        row = [0.] * (1 + p["config"]["n_embd"])
        row[13], row[17] = 0.5, nuisance
        return row + [-x for x in row]

    p["maps"] = [search(0), search(-2)]
    p["fixed"] = "complex_projective" if projective else "fisher_rao"
    p["search"] = {k: [k, 0, False, 0.25] for k in p["metrics"]}
    p["search"].update(
        masked=["poincare", 0, True, 0.25], reversed=["poincare", 1, False, 0.25],
        strict=["poincare", 0, False, 0],
    )
    p["min_gap"] = 0.01
    p["sources"] = SOURCES
    return p


def native(p, archive):
    import spiraltorch as st

    model = st.NativeCausalLm.from_gpt2(
        json.dumps(p["config"]), st.SafeTensorArchive.from_bytes(archive)
    )

    def chart(metric, params, radius, gain, mask):
        return (
            model.metric_encoder(0, len(params) // (1 + p["config"]["n_embd"]), params,
                                 [gain], curvature=-1, radius=radius)
            .with_chart_source("token").with_masked_chart_tokens(mask).with_product_metric(metric)
        )

    left, right = [chart(k, p["shared"], p["radius"], g, p["masked_tokens"]) for k, g in p["distances"]]
    gate = model.query_geometry(0, [0.] * (1 + p["config"]["n_embd"]), curvature=-1,
                                radius=p["radius"], raw_gain=p["raw_gain"], decay=p["decay"])
    initial = left.with_query_policy(gate)
    lookups = {name: chart(k, p["maps"][i], 0.8, 0, p["masked_tokens"] if masked else [])
               for name, (k, i, masked, _) in p["search"].items()}
    output = {}

    def record(row, prompt, a, b):
        pair = a.product(b)
        row["metric"].append(p["metrics"].index(b.product_metric))
        row["params"].extend(a.policy_parameters)
        row["logits"].extend(pair.forward(prompt, [1, 3])[0])
        row["cached"].extend(pair.prefill(prompt[:2]).with_suffix(prompt[2:]).next_logits())

    def empty():
        return dict(metric=[], params=[], logits=[], cached=[])

    def fit_map(state, arm, row):
        aliases, anchors, ridge = p["alignments"][arm]
        align = state.align_views if p.get("paired_views") else state.align_chart
        fit = align(lookups[arm], aliases, anchors, ridge=ridge)
        lookup = fit.chart
        row["fit"] = [int(fit.applied), fit.paired_tokens, fit.protected_rank,
                      fit.anchor_drift, fit.before_squared, fit.proposal_squared]
        row["chart"] = lookup.parameters
        return lookup

    def probe(state, root, steps):
        for arm in ["default", "cue6", "cue7", *p["search"]]:
            row = output[f"{root}/{arm}"] = empty()
            lookup = fit_map(state, arm, row) if arm in p.get("alignments", {}) else lookups.get(arm)
            if arm in lookups:
                row.update(source=[], nearest=[], rival=[])
            for prompt in p["prompts"]:
                if arm not in lookups:
                    key = {"cue6": [6], "cue7": [7]}.get(arm, prompt)
                    record(row, prompt, *state.recall(key))
                    continue
                hit = state.recall_nearby(prompt, lookup, max_squared=p["search"][arm][-1],
                                          min_gap=p["min_gap"])
                row["source"].append(SOURCES.index(hit.source))
                row["nearest"].append(hit.nearest_squared)
                row["rival"].append(-1 if hit.rival_squared is None else hit.rival_squared)
                record(row, prompt, hit.left, hit.right)
        if (state.steps, state.contexts) != (steps, 2):
            raise ValueError("probe changed the bank")

    if "refine_radius" in p:
        frozen = initial.product(right).policy_bank(1, 1, True)
        for ids in p["batches"]:
            frozen = frozen.step(ids, [len(ids)//4, 4], intercept_rate=0, slope_rate=0)

        def step(state, index, name, radius=p["refine_radius"], anchors=()):
            ids = p["batches"][index]
            shape = [len(ids)//4, 4]
            labels = [x if j % 4 == 3 else -100 for j, x in enumerate(ids)]
            a, b = state.recall([6 + index])
            loss = a.product(b).loss_gradients(ids, shape, labels=labels)[1]
            request = p.get("rank_requests", {}).get(name)
            limit = p.get("unseen_limits", {}).get(name)
            if request:
                prompts = p["rank_sets"][request]
                options = dict(anchors=anchors, anchor_shape=[len(anchors), 1]) if anchors else {}
                if limit is not None:
                    options["max_unseen_norm"] = limit
                fit = state.refine_chart_ranked(
                    ids, shape, prompts, [len(prompts)//3, 3], radius=radius,
                    retain=p["retain"], **options,
                )
            elif anchors:
                fit = state.refine_chart_protected(ids, shape, anchors, [len(anchors), 1], radius=radius)
            else:
                fit = state.refine_chart(ids, shape, radius=radius)
            next_bank = fit.bank
            c, d = next_bank.recall([6 + index])
            end = c.product(d).loss_gradients(ids, shape, labels=labels)[1]
            output[name + "/update"] = dict(
                gradients=loss.gradients, initial=b.parameters, final=d.parameters,
                stats=[p["metrics"].index(fit.metric), fit.gradient_norm, int(fit.applied),
                       fit.before, fit.proposal, loss.loss, end.loss, next_bank.refinements],
            )
            if "guarded_steps" in p:
                refs = p["reference_ids"]
                output[name + "/update"].update(
                    protection=[fit.protected_rank, fit.anchor_drift,
                                next_bank.forward_passes - state.forward_passes],
                    reference_before=b.coordinates(refs, [len(refs), 1]),
                    reference_after=d.coordinates(refs, [len(refs), 1]),
                )
            if request:
                output[name + "/update"]["decision"] = [
                    fit.trials, fit.rank_rejections, fit.applied_radius, fit.retained_margin,
                ]
                if limit is not None:
                    output[name + "/update"]["visibility"] = [
                        fit.reference_rank, fit.visible_fraction, fit.unseen_norm,
                        fit.visibility_rejections,
                    ]
            return next_bank

        if "guarded_steps" in p:
            # Finish training all branches before reading evaluation prompts.
            states = {"frozen": frozen}
            for name, (radius, anchors) in p["guarded_steps"].items():
                states[name] = step(frozen, 1, name, radius, anchors)
            for name, bank in states.items():
                probe(bank, name, 2)
                if "rank_sets" in p:
                    a, b = bank.recall([7])
                    for key, ids in p["rank_sets"].items():
                        logits, _ = a.product(b).forward(ids, [len(ids)//3, 3], last_only=True)
                        output[name + "/cue7"]["rank_" + key] = logits
            return output

        even = step(frozen, 0, "even")
        odd = step(frozen, 1, "odd")
        both = step(even, 1, "both")
        for root, branch in (("frozen", frozen), ("even", even), ("odd", odd), ("both", both)):
            probe(branch, root, 2)
        return output

    if p.get("calibration_only"):
        state = initial.product(right).policy_bank(1, 1, False)
        for ids in p["batches"]:
            state = state.step(ids, [1, 4], intercept_rate=0, slope_rate=0)
        for arm in p["alignments"]:
            output[arm] = {}
            fit_map(state, arm, output[arm])
        return output

    for name, stream in p["streams"].items():
        fixed = right.with_product_metric(p["fixed"])
        trained = initial
        for cue in stream:
            ids = p["batches"][cue]
            labels = [x if j % 4 == 3 else -100 for j, x in enumerate(ids)]
            loss = trained.product(fixed).loss_gradients(ids, [len(ids)//4, 4], labels=labels)[0]
            trained = loss.sgd_policy(0, p["slope"])
        row = output[name + "/fixed"] = empty()
        for prompt in p["prompts"]:
            record(row, prompt, trained, fixed)
        for mode, split in (("shared", False), ("split", True)):
            state = initial.product(right).policy_bank(1, 1, split)
            for cue in stream:
                ids = p["batches"][cue]
                state = state.step(ids, [len(ids)//4, 4], intercept_rate=0, slope_rate=p["slope"])
            probe(state, f"{name}/{mode}", len(stream))
    return output


def expected_square(metric, amplitude, reference):
    """Scalar oracle for the two coordinates (x, -x) of this fixture only."""
    def coordinate(v):
        return 0.4 * v / math.sqrt(1 + 0.5*v*v)

    x, y = coordinate(amplitude), coordinate(reference)
    if metric == "poincare":
        return 4 * (math.atanh(math.sqrt(2)*x) - math.atanh(math.sqrt(2)*y))**2
    if metric == "complex_projective":
        return 2 * (x-y)**2 / ((1+2*x*x)*(1+2*y*y))
    if metric == "fisher_rao":
        return 4 * (math.atan(math.exp(x)) - math.atan(math.exp(y)))**2
    raise ValueError("unknown search metric")


def evaluate(p, results):
    scores = {}
    n = len(p["prompts"])
    vocab = p["config"]["vocab_size"]
    for name, row in results.items():
        z = row["logits"]
        if not all(math.isfinite(x) for values in row.values() for x in values):
            raise ValueError("nonfinite observation")
        if any(m not in range(len(p["metrics"])) for m in row["metric"]):
            raise ValueError("unknown selected metric")
        if len(z) != n*vocab or len(row["metric"]) != n or len(row["params"]) != n*(1+p["config"]["n_embd"]):
            raise ValueError("incomplete predictions")
        hits = 0
        ce = 0.
        for j, y in enumerate(p["answers"]):
            values = z[j*vocab:(j+1)*vocab]
            hits += values[y] > max(values[:y]+values[y+1:])
            ce += math.log(sum(math.exp(x-values[y]) for x in values))
        scores[name] = dict(correct=hits, ce=ce/n, cache_error=fixture["error"](z, row["cached"]))

    def verify(row, ref, j):
        for key in ("metric", "params", "logits"):
            width = len(row[key]) // n
            span = slice(j*width, (j+1)*width)
            if row[key][span] != ref[key][span]:
                raise ValueError("search changed more than the chosen metric and gate")

    expected = set()
    for name in p["streams"]:
        expected.add(name + "/fixed")
        for mode in ("shared", "split"):
            root = f"{name}/{mode}/"
            expected.update(root + k for k in ("cue6", "cue7", "default", *p["search"]))
            default = results[root + "default"]
            known = [results[root + k] for k in ("cue6", "cue7")]
            if default["metric"] != [p["metrics"].index(p["distances"][1][0])] * n:
                raise ValueError("unexpected exact match")
            for arm in p["search"]:
                row = results[root + arm]
                for j, (prompt, source, d, rival) in enumerate(zip(
                    p["prompts"], row["source"], row["nearest"], row["rival"], strict=True
                )):
                    conflict = known[0]["metric"][j] != known[1]["metric"][j]
                    cue = int(VARIANTS[prompt[-1]-8] > 0) ^ (arm == "reversed")
                    reason = "distant" if arm == "strict" else "neighbor"
                    if arm == "masked" and conflict:
                        reason = "ambiguous"
                    if source != SOURCES.index(reason) or (rival == -1) == conflict:
                        raise ValueError("wrong recall reason or missing competitor")
                    ref = 1 if cue else -1
                    amplitude = ref * abs(VARIANTS[prompt[-1]-8])
                    metric = p["search"][arm][0]
                    expected_d = 0 if arm == "masked" else expected_square(metric, amplitude, ref)
                    expected_r = 0 if arm == "masked" else expected_square(metric, amplitude, -ref)
                    if abs(d-expected_d) > 1e-5 or (conflict and abs(rival-expected_r) > 1e-5):
                        raise ValueError("search disagrees with scalar oracle")
                    if arm == "masked":
                        if d != 0 or (conflict and rival != 0):
                            raise ValueError("cue mask leaked")
                    elif not (0 < d <= 0.25 and (not conflict or rival-d > p["min_gap"])):
                        raise ValueError("unexpected alias separation")
                    verify(row, known[cue] if reason == "neighbor" else default, j)
    if expected != results.keys():
        raise ValueError("incomplete recall controls")
    return dict(observations=results, scores=scores,
                passed=all(s["cache_error"] <= fixture["TOL"] for s in scores.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument("--projective", action="store_true")
    args = fixture["comparison_args"](parser, __file__)
    archive = fixture["weights"](cue_variants=VARIANTS)
    p = plan(archive, args.projective)
    if args.plan:
        print(json.dumps(p))
        return
    args.compare(p, archive, args.wasm, native, evaluate, "metric_product_nearby.cjs")


if __name__ == "__main__":
    main()
